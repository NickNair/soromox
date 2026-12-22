"""Implicit forward derivatives of the generalized acceleration solve."""

import warp as wp

from ...common.buffers import _check_array, _require_forward_mode
from ...common.linear_solve import cholesky_solve_at
from .common import InertiaAction, LaunchInput

wp.set_module_options({"enable_backward": False})


@wp.func
def _solve_cholesky_row(
    factor: wp.array3d[wp.float64],
    state: int,
    rhs: wp.array2d[wp.float64],
    row: int,
):
    """Solve a system using the lower triangular factor of one state.

    Args:
        factor: Cholesky factors by state.
        state: Row owning the factor.
        rhs: Right hand sides to solve in place.
        row: State or derivative row to update.

    Returns:
        None. Stores the solution in the supplied row.
    """
    n = rhs.shape[1]
    for i in range(n):
        value = rhs[row, i]
        for j in range(i):
            value -= factor[state, i, j] * rhs[row, j]
        rhs[row, i] = value / factor[state, i, i]
    for k in range(n):
        i = n - 1 - k
        value = rhs[row, i]
        for j in range(i + 1, n):
            value -= factor[state, j, i] * rhs[row, j]
        rhs[row, i] = value / factor[state, i, i]


@wp.func
def _add_inertia_variation(
    state: int,
    i: int,
    d_inertia: wp.array3d[wp.float64],
    acceleration: wp.array2d[wp.float64],
    d_gravity: wp.array2d[wp.float64],
):
    """Complete the gravity column for the first planar direction.

    Args:
        state: State owning the first direction.
        i: Generalized force component.
        d_inertia: One mass matrix variation per state.
        acceleration: Solved accelerations.
        d_gravity: View of the first gravity direction for each state.

    Returns:
        None. Adds (dM) a to the gravity variation in place.
    """
    value = d_gravity[state, i]
    for j in range(acceleration.shape[1]):
        value += d_inertia[state, i, j] * acceleration[state, j]
    d_gravity[state, i] = value


@wp.kernel
def _acceleration(
    applied_force: wp.array2d[wp.float64],
    inertia: wp.array3d[wp.float64],
    bias: wp.array2d[wp.float64],
    gravity: wp.array2d[wp.float64],
    factor: wp.array3d[wp.float64],
    result: wp.array2d[wp.float64],
    first_inertia: wp.array3d[wp.float64],
    first_gravity: wp.array2d[wp.float64],
):
    """Factor the positive definite mass matrix once and solve for acceleration.

    Args:
        applied_force: Actuation plus external force minus passive force.
        inertia: Generalized inertia per state.
        bias: Convective forces.
        gravity: Generalized gravity terms.
        factor: Lower triangular workspace shared with the directional solves.
        result: Acceleration buffer.
        first_inertia: First mass matrix direction per planar state, or None.
        first_gravity: Corresponding gravity directions, or None for spatial rods.

    Returns:
        None. Writes one factor and one acceleration per state.
    """
    state = wp.tid()
    for i in range(applied_force.shape[1]):
        result[state, i] = applied_force[state, i] - bias[state, i] - gravity[state, i]
        for j in range(i + 1):
            value = inertia[state, i, j]
            for k in range(j):
                value -= factor[state, i, k] * factor[state, j, k]
            if i == j:
                factor[state, i, j] = (
                    wp.sqrt(value) if value > wp.float64(0.0) else wp.float64(wp.nan)
                )
            else:
                factor[state, i, j] = value / factor[state, j, j]
    _solve_cholesky_row(factor, state, result, state)
    if first_inertia:
        for i in range(result.shape[1]):
            _add_inertia_variation(state, i, first_inertia, result, first_gravity)


@wp.kernel
def _cooperative_acceleration(
    applied_force: wp.array2d[wp.float64],
    inertia: wp.array3d[wp.float64],
    bias: wp.array2d[wp.float64],
    gravity: wp.array2d[wp.float64],
    factor: wp.array3d[wp.float64],
    result: wp.array2d[wp.float64],
    first_inertia: wp.array3d[wp.float64],
    first_gravity: wp.array2d[wp.float64],
    rhs: wp.array2d[wp.float64],
    workspace: wp.array2d[wp.float64],
    status: wp.array[wp.int32],
):
    """Share a mass matrix factorization across a CUDA warp.

    Args:
        applied_force: Actuation plus external force minus passive force.
        inertia: Generalized mass matrix.
        bias: Convective force.
        gravity: Generalized gravity term.
        factor: Cholesky factors for the directional solves.
        result: Acceleration per state.
        first_inertia: First mass matrix direction per planar state, or None.
        first_gravity: Corresponding gravity directions, or None for spatial rods.
        rhs: Generalized force workspace.
        workspace: Forward substitution workspace.
        status: Flag set by the solver when a pivot fails.

    Returns:
        None. Writes the factors and accelerations.
    """
    state, lane = wp.tid()
    for i in range(lane, applied_force.shape[1], 32):
        rhs[state, i] = applied_force[state, i] - bias[state, i] - gravity[state, i]
    # The solver synchronizes before reading rhs. Do not silently regularize
    # singular dynamics, as that would also invalidate the derivatives.
    cholesky_solve_at(
        state,
        lane,
        inertia,
        rhs,
        wp.float64(2.2250738585072014e-308),
        factor,
        workspace,
        result,
        status,
    )
    if lane == 0 and status[state] != 0:
        factor[state, 0, 0] = wp.float64(wp.nan)
        for i in range(applied_force.shape[1]):
            result[state, i] = wp.float64(wp.nan)
    if first_inertia:
        # Lane zero finishes substitution before the warp reads acceleration.
        barrier = wp.tile_zeros(shape=(1,), dtype=wp.int32, storage="shared")
        wp.tile_scatter_masked(barrier, 0, 0, lane == 0)
        for i in range(lane, result.shape[1], 32):
            _add_inertia_variation(state, i, first_inertia, result, first_gravity)


@wp.kernel
def _solve_acceleration_tangent(
    d_applied_force: wp.array2d[wp.float64],
    d_bias: wp.array2d[wp.float64],
    d_gravity_inertia: wp.array2d[wp.float64],
    factor: wp.array3d[wp.float64],
    result: wp.array2d[wp.float64],
):
    """Solve M da = d_applied_force - d_bias - d_gravity - dM a for one seed.

    Args:
        d_applied_force: Directions of the net applied force.
        d_bias: Bias variations or the complete spatial force variations.
        d_gravity_inertia: Variation of gravity plus M a, or None if included in d_bias.
        factor: Cholesky factors from the primal solve.
        result: Acceleration directions grouped by state.

    Returns:
        None. Writes one directional derivative per seed row.
    """
    row = wp.tid()
    state = row // (result.shape[0] // factor.shape[0])
    for i in range(result.shape[1]):
        value = d_applied_force[row, i] - d_bias[row, i]
        if d_gravity_inertia:
            value -= d_gravity_inertia[row, i]
        result[row, i] = value
    _solve_cholesky_row(factor, state, result, row)


class AccelerationJVP:
    """Prepared forward dynamics for a dense batch with shared model properties."""

    def __init__(self, dynamics, rows):
        """Allocate factors per state and residual vectors per direction.

        Args:
            dynamics: Prepared dynamics evaluator for a single rod model.
            rows: Total number of derivative rows across all states.

        Returns:
            None. Binds the workspaces for repeated solves.
        """
        device = dynamics.owner.device
        self._terms = dynamics.allocate_outputs()
        states, n = dynamics._v
        self._factor = wp.empty((states, n, n), dtype=wp.float64, device=device)
        self._value = wp.empty((states, n), dtype=wp.float64, device=device)
        self._tangent = wp.empty((rows, n), dtype=wp.float64, device=device)
        planar = dynamics.owner.model.is_planar
        args = [
            None,
            self._terms.inertia,
            self._terms.bias,
            self._terms.gravity,
            self._factor,
            self._value,
            None,
            None,
        ]
        if device.is_cuda:
            self._rhs = wp.empty_like(self._value)
            self._workspace = wp.empty_like(self._value)
            self._status = wp.empty(states, dtype=wp.int32, device=device)
            self._primal = wp.launch_tiled(
                _cooperative_acceleration,
                dim=states,
                inputs=[*args, self._rhs, self._workspace, self._status],
                block_dim=32,
                device=device,
                record_cmd=True,
            )
        else:
            self._primal = wp.launch(
                _acceleration, states, args, device=device, record_cmd=True
            )
        # All directions for a state share its acceleration and factorization.
        action = InertiaAction()
        action.vector = self._value
        self._residual = dynamics._prepare_jvp(
            rows,
            False,
            action=action,
            primal=(self._terms, self._primal),
        )
        dots = self._residual.results[1]
        self._push = wp.launch(
            _solve_acceleration_tangent,
            rows,
            [
                None,
                dots.bias,
                dots.gravity if planar else None,
                self._factor,
                self._tangent,
            ],
            device=device,
            block_dim=32 if device.is_cuda else None,
            record_cmd=True,
        )

        self._force = LaunchInput(self._primal, 0)
        self._d_force = LaunchInput(self._push, 0)

    def __call__(self, q, v, dq, dv, *, applied_force, d_applied_force):
        """Evaluate acceleration and its directions outside a Warp tape.

        Args:
            q: Configurations shaped (E, Nq).
            v: Velocities shaped (E, Nv).
            dq: Configuration directions, (E * D, Nq).
            dv: Velocity directions, (E * D, Nv).
            applied_force: Actuation plus external force minus passive force, (E, Nv).
            d_applied_force: Total directions of the applied force, including
                state dependence, (E * D, Nv). Use zeros for a constant force.

        Returns:
            Reusable FP64 acceleration (E, Nv) and tangent (E * D, Nv) arrays.
            Directions for each state are consecutive.
        """
        _require_forward_mode()
        device = self._value.device
        _check_array(applied_force, self._value.shape, device)
        _check_array(d_applied_force, self._tangent.shape, device)
        self._force.bind(applied_force)
        self._residual(q, v, dq, dv)
        self._d_force.bind(d_applied_force)
        self._push.launch()
        return self._value, self._tangent

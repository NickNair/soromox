"""Shared primal and directional solves for forward dynamics."""

import warp as wp

from ...common.buffers import (
    LaunchInput,
    _check_array,
    _check_disjoint,
    _require_forward_mode,
)
from ...common.linear_solve import cholesky_solve_at, solve_cholesky_row

wp.set_module_options({"enable_backward": False})


@wp.func
def _add_inertia_variation(
    state: int,
    i: int,
    dinertia: wp.array3d[wp.float64],
    a: wp.array2d[wp.float64],
    dgravity: wp.array2d[wp.float64],
):
    """Complete the gravity column for the first planar direction.

    Args:
        state: State owning the first direction.
        i: Generalized force component.
        dinertia: One mass matrix variation per state.
        a: Solved accelerations.
        dgravity: View of the first gravity direction for each state.

    Returns:
        None. Adds (dM) a to the gravity variation in place.
    """
    value = dgravity[state, i]
    for j in range(a.shape[1]):
        value += dinertia[state, i, j] * a[state, j]
    dgravity[state, i] = value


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
    solve_cholesky_row(factor, state, result, state)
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
    dapplied_force: wp.array2d[wp.float64],
    dbias: wp.array2d[wp.float64],
    dgravity_inertia: wp.array2d[wp.float64],
    factor: wp.array3d[wp.float64],
    result: wp.array2d[wp.float64],
):
    """Solve M da = dapplied_force - dbias - dgravity - dM a for one seed.

    Args:
        dapplied_force: Directions of the net applied force, or None for zero.
        dbias: Bias variations or the complete inertial force variations.
        dgravity_inertia: Variation of gravity plus M a, or None if included in dbias.
        factor: Cholesky factors from the primal solve.
        result: Acceleration directions grouped by state.

    Returns:
        None. Writes one directional derivative per seed row.
    """
    row = wp.tid()
    state = row // (result.shape[0] // factor.shape[0])
    for i in range(result.shape[1]):
        value = -dbias[row, i]
        if dapplied_force:
            value += dapplied_force[row, i]
        if dgravity_inertia:
            value -= dgravity_inertia[row, i]
        result[row, i] = value
    solve_cholesky_row(factor, state, result, row)


class _AccelerationSolve:
    """Own the factorization and both solves for a single prepared operation."""

    def __init__(self, dynamics, *, directions):
        """Record the primal solve before the residual schedule is prepared.

        Args:
            dynamics: Dense rod dynamics evaluator.
            directions: Number of seed rows per state.

        Returns:
            None. Allocates factors per state and a solution per direction.
        """
        rows = dynamics._direction_rows(directions)
        self.terms = dynamics.allocate_outputs()
        batch_size, num_velocities = self.terms.bias.shape
        device = self.terms.bias.device
        self.factor = wp.empty_like(self.terms.inertia)
        self.value = wp.empty_like(self.terms.bias)
        self.tangent = wp.empty((rows, num_velocities), dtype=wp.float64, device=device)
        self.outputs = (self.value, self.tangent)
        self._q_shape = dynamics._q
        self._dq_shape = (rows, self._q_shape[1])
        self._bound = None
        args = [
            None,
            self.terms.inertia,
            self.terms.bias,
            self.terms.gravity,
            self.factor,
            self.value,
            None,
            None,
        ]
        if device.is_cuda:
            self._rhs = wp.empty_like(self.value)
            self._workspace = wp.empty_like(self.value)
            self._status = wp.empty(batch_size, dtype=wp.int32, device=device)
            self.primal = wp.launch_tiled(
                _cooperative_acceleration,
                dim=batch_size,
                inputs=[*args, self._rhs, self._workspace, self._status],
                block_dim=32,
                device=device,
                record_cmd=True,
            )
        else:
            self.primal = wp.launch(
                _acceleration, batch_size, args, device=device, record_cmd=True
            )
        self._force = LaunchInput(self.primal, 0)
        self._dforce = None

    def prepare_tangent(self, dbias, dgravity_inertia=None):
        """Record the directional solve with the residual buffers of one method.

        Args:
            dbias: Bias directions or the complete inertial force directions.
            dgravity_inertia: Separate gravity and inertia term for planar Jets.

        Returns:
            None. Binds the factor from the primal solve.
        """
        device = self.value.device
        self.tangent_solve = wp.launch(
            _solve_acceleration_tangent,
            self.tangent.shape[0],
            [None, dbias, dgravity_inertia, self.factor, self.tangent],
            device=device,
            block_dim=32 if device.is_cuda else None,
            record_cmd=True,
        )
        self._dforce = LaunchInput(self.tangent_solve, 0)

    def bind(self, q, v, applied_force, dq, dv, dapplied_force):
        """Validate inputs before either solve overwrites a reusable output.

        Args:
            q: Configurations.
            v: Velocities.
            applied_force: Net applied forces.
            dq: Optional configuration directions.
            dv: Optional velocity directions.
            dapplied_force: Optional force directions.

        Returns:
            None. Reuses bindings when all input arrays are unchanged.
        """
        _require_forward_mode()
        arrays = (q, v, applied_force, dq, dv, dapplied_force)
        if self._bound is not None and all(
            x is y for x, y in zip(arrays, self._bound, strict=True)
        ):
            return
        device = self.value.device
        _check_array(q, self._q_shape, device)
        _check_array(v, self.value.shape, device)
        _check_array(applied_force, self.value.shape, device)
        if dq is not None:
            _check_array(dq, self._dq_shape, device)
        for x in (dv, dapplied_force):
            if x is not None:
                _check_array(x, self.tangent.shape, device)
        _check_disjoint(self.outputs, arrays)
        self._force.bind(applied_force)
        if self._dforce is not None:
            self._dforce.bind(dapplied_force)
        self._bound = arrays

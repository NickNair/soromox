"""Shared primal and directional solves for forward dynamics."""

from functools import cache

import warp as wp

from ...common.buffers import (
    LaunchInput,
    _check_array,
    _check_disjoint,
    _require_forward_mode,
)
from ...common.linear_solve import solve_cholesky_row

wp.set_module_options({"enable_backward": False})

_WARP_SIZE = 32
_LANES_PER_DIRECTION = 8
_DIRECTIONS_PER_WARP = _WARP_SIZE // _LANES_PER_DIRECTION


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


@wp.func_native(
    """
#if defined(__CUDA_ARCH__)
    return __shfl_sync(0xffffffff, value, lane);
#else
    return value;
#endif
""",
    adj_snippet=" ",
)
def _broadcast(value: wp.float64, lane: int) -> wp.float64:
    """Broadcast one double within a CUDA warp. All 32 lanes must participate.

    Args:
        value: Calling lane's value.
        lane: Source lane within the warp.

    Returns:
        Value from the source lane.
    """
    ...


@cache
def _tiled_acceleration_kernel(size: int):
    """Prepare one Cholesky factorization and acceleration solve per warp.

    Args:
        size: Number of velocities.

    Returns:
        Kernel specialized to the largest panels required by this mass matrix.
    """
    # The leading panel takes the remainder, so every subsequent panel is full.
    # Pad the shared row strides to avoid bank conflicts on column accesses.
    stride = min(size, _WARP_SIZE) + 1
    below_stride = min(max(size - _WARP_SIZE, 0), _WARP_SIZE) + 1
    panels = (size + _WARP_SIZE - 1) // _WARP_SIZE

    @wp.kernel(module="unique", enable_backward=False)
    def _tiled_acceleration(
        applied_force: wp.array2d[wp.float64],
        inertia: wp.array3d[wp.float64],
        bias: wp.array2d[wp.float64],
        gravity: wp.array2d[wp.float64],
        factor: wp.array3d[wp.float64],
        result: wp.array2d[wp.float64],
        first_inertia: wp.array3d[wp.float64],
        first_gravity: wp.array2d[wp.float64],
        workspace: wp.array2d[wp.float64],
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
            workspace: Forward substitution workspace.

        Returns:
            None. Writes the factors and accelerations.
        """
        state, lane = wp.tid()
        n = wp.static(size)
        diagonal_tile = wp.tile_zeros(
            shape=(_WARP_SIZE, wp.static(stride)), dtype=wp.float64, storage="shared"
        )
        below = wp.tile_zeros(
            shape=(_WARP_SIZE, wp.static(below_stride)),
            dtype=wp.float64,
            storage="shared",
        )
        solved = wp.tile_zeros(shape=(_WARP_SIZE,), dtype=wp.float64, storage="shared")
        failed = bool(False)  # noqa: UP018 - Warp requires a mutable loop variable.
        # Each lane factors one row. Broadcast the diagonal pivot and solve
        # the corresponding entry of L y = f - bias - gravity immediately.
        for panel in range(panels):
            end = n - (panels - 1 - panel) * _WARP_SIZE
            base = wp.max(0, end - _WARP_SIZE)
            count = end - base
            i = wp.min(base + lane, n - 1)
            residual = applied_force[state, i] - bias[state, i] - gravity[state, i]
            for j in range(base):
                residual -= factor[state, i, j] * workspace[state, j]
            for j in range(count):
                x = inertia[state, i, base + j]
                for k in range(base):
                    x -= factor[state, i, k] * factor[state, base + j, k]
                for k in range(j):
                    x -= diagonal_tile[lane, k] * diagonal_tile[j, k]
                pivot = _broadcast(x, j)
                if pivot <= wp.float64(2.2250738585072014e-308):
                    failed = True
                    pivot = wp.float64(2.2250738585072014e-308)
                root = wp.sqrt(pivot)
                y = x / root
                if lane == j:
                    y = root
                    residual = residual / root
                if lane < j:
                    y = wp.float64(0.0)
                wp.tile_scatter_masked(diagonal_tile, lane, j, y, True)
                if lane < count:
                    factor[state, i, base + j] = y
                scaled = _broadcast(residual, j)
                if lane > j:
                    residual -= scaled * y
            if lane < count:
                workspace[state, i] = residual

            # Complete the columns below this diagonal panel before advancing.
            # Only the diagonal panel and one block below it live in shared memory.
            for offset in range(end, n, _WARP_SIZE):
                row = offset + lane
                for j in range(count):
                    x = inertia[state, row, base + j]
                    for k in range(base):
                        x -= factor[state, row, k] * factor[state, base + j, k]
                    for k in range(j):
                        x -= below[lane, k] * diagonal_tile[j, k]
                    y = x / diagonal_tile[j, j]
                    wp.tile_scatter_masked(below, lane, j, y, True)
                    factor[state, row, base + j] = y
                    factor[state, base + j, row] = wp.float64(0.0)
            wp.tile_scatter_masked(solved, lane, residual, True)

        # Solve L.T a = y in reverse order. The last diagonal panel is still
        # resident. Each masked scatter synchronizes the warp before reuse.
        for reverse_panel in range(panels):
            end = n - reverse_panel * _WARP_SIZE
            base = wp.max(0, end - _WARP_SIZE)
            count = end - base
            if reverse_panel > 0:
                for col in range(count):
                    a = factor[state, base + wp.min(lane, count - 1), base + col]
                    wp.tile_scatter_masked(diagonal_tile, lane, col, a, True)
            i = wp.min(base + lane, n - 1)
            residual = workspace[state, i]
            for k in range(count):
                j = count - 1 - k
                if lane == j:
                    for col in range(j + 1, count):
                        residual -= diagonal_tile[col, lane] * solved[col]
                    for col in range(base + count, n):
                        residual -= factor[state, col, i] * result[state, col]
                    residual = residual / diagonal_tile[lane, lane]
                wp.tile_scatter_masked(solved, j, residual, lane == j)
            if lane < count:
                if failed:
                    residual = wp.float64(wp.nan)
                result[state, i] = residual
            wp.tile_scatter_masked(solved, lane, residual, True)
        # A failed pivot invalidates the entire state, including every seed.
        if failed and lane == 0:
            factor[state, 0, 0] = wp.float64(wp.nan)
        if first_inertia:
            for j in range(lane, n, _WARP_SIZE):
                _add_inertia_variation(state, j, first_inertia, result, first_gravity)

    return _tiled_acceleration


@cache
def _tiled_tangent_kernel(n: int):
    """Prepare forward and backward substitution for four seeds per warp.

    Args:
        n: Number of velocities.

    Returns:
        Kernel that reuses the primal factors for all directions.
    """
    # Each lane owns up to four entries of the current tile in registers.
    entries = min(
        (n + _LANES_PER_DIRECTION - 1) // _LANES_PER_DIRECTION, _DIRECTIONS_PER_WARP
    )
    width = entries * _LANES_PER_DIRECTION
    panels = (n + width - 1) // width
    vec = wp.types.vector(length=entries, dtype=wp.float64)

    @wp.kernel(module="unique", enable_backward=False)
    def _tiled_tangent(
        dapplied_force: wp.array2d[wp.float64],
        dbias: wp.array2d[wp.float64],
        dgravity_inertia: wp.array2d[wp.float64],
        factor: wp.array3d[wp.float64],
        result: wp.array2d[wp.float64],
    ):
        """Solve the directional systems using eight lanes per right hand side.

        Args:
            dapplied_force: Applied force variations, or None.
            dbias: Bias or complete inertial force variations.
            dgravity_inertia: Separate gravity and inertia term for planar Jets.
            factor: Lower triangular Cholesky factors per state.
            result: Acceleration directions grouped by state.

        Returns:
            None. Stores the intermediate and final solutions in result.
        """
        block, lane = wp.tid()
        local = lane % _LANES_PER_DIRECTION
        offset = lane - local
        row = _DIRECTIONS_PER_WARP * block + lane // _LANES_PER_DIRECTION
        # Inactive lanes still participate in every shuffle and barrier.
        # Clamp reads to a valid row and write only the active rows.
        source = wp.min(row, result.shape[0] - 1)
        state = source // (result.shape[0] // factor.shape[0])
        barrier = wp.tile_zeros(shape=(1,), dtype=wp.int32, storage="shared")

        # Forward substitution. Read preceding tiles from the output buffer,
        # then broadcast each newly solved component within its group.
        for tile in range(panels):
            base = tile * width
            residual = vec()
            diagonal = vec()
            for k in range(wp.static(entries)):
                i = wp.min(base + k * _LANES_PER_DIRECTION + local, n - 1)
                v = -dbias[source, i]
                if dapplied_force:
                    v += dapplied_force[source, i]
                if dgravity_inertia:
                    v -= dgravity_inertia[source, i]
                residual[k] = v
                diagonal[k] = factor[state, i, i]
            for j in range(base):
                solved_value = result[source, j]
                for k in range(wp.static(entries)):
                    i = wp.min(base + k * _LANES_PER_DIRECTION + local, n - 1)
                    residual[k] -= solved_value * factor[state, i, j]
            for g in range(wp.static(entries)):
                start = base + g * _LANES_PER_DIRECTION
                end = wp.min(start + _LANES_PER_DIRECTION, n)
                for j in range(start, end):
                    if local == j % _LANES_PER_DIRECTION:
                        residual[g] = residual[g] / diagonal[g]
                    solved_value = _broadcast(
                        residual[g], offset + j % _LANES_PER_DIRECTION
                    )
                    for k in range(wp.static(entries)):
                        if wp.static(k >= g):
                            index = base + local + k * _LANES_PER_DIRECTION
                            x = factor[state, wp.min(index, n - 1), j]
                            if index > j:
                                residual[k] -= solved_value * x
            for k in range(wp.static(entries)):
                index = base + local + k * _LANES_PER_DIRECTION
                if row < result.shape[0] and index < n:
                    result[row, index] = residual[k]
            wp.tile_scatter_masked(barrier, 0, 0, lane == 0)

        # Back substitution traverses both tiles and rows in reverse.
        for reverse_panel in range(panels):
            base = (panels - 1 - reverse_panel) * width
            residual = vec()
            diagonal = vec()
            for k in range(wp.static(entries)):
                i = base + k * _LANES_PER_DIRECTION + local
                if row < result.shape[0] and i < n:
                    residual[k] = result[row, i]
                diagonal[k] = factor[state, wp.min(i, n - 1), wp.min(i, n - 1)]
            for distance in range(n - base - width):
                j = n - 1 - distance
                solved_value = result[source, j]
                for k in range(wp.static(entries)):
                    i = wp.min(base + k * _LANES_PER_DIRECTION + local, n - 1)
                    residual[k] -= solved_value * factor[state, j, i]
            for reverse_group in range(wp.static(entries)):
                g = wp.static(entries - 1 - reverse_group)
                start = base + g * _LANES_PER_DIRECTION
                end = wp.min(start + _LANES_PER_DIRECTION, n)
                for step in range(end - start):
                    j = end - 1 - step
                    if local == j % _LANES_PER_DIRECTION:
                        residual[g] = residual[g] / diagonal[g]
                    solved_value = _broadcast(
                        residual[g], offset + j % _LANES_PER_DIRECTION
                    )
                    for k in range(wp.static(entries)):
                        if wp.static(k <= g):
                            index = base + local + k * _LANES_PER_DIRECTION
                            x = factor[state, j, wp.min(index, n - 1)]
                            if index < j:
                                residual[k] -= solved_value * x
            for k in range(wp.static(entries)):
                index = base + local + k * _LANES_PER_DIRECTION
                if row < result.shape[0] and index < n:
                    result[row, index] = residual[k]
            wp.tile_scatter_masked(barrier, 0, 0, lane == 0)

    return _tiled_tangent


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
        if device.is_cuda and num_velocities:
            self._workspace = wp.empty_like(self.value)
            self.primal = wp.launch_tiled(
                _tiled_acceleration_kernel(num_velocities),
                dim=batch_size,
                inputs=[*args, self._workspace],
                block_dim=_WARP_SIZE,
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
        rows, num_velocities = self.tangent.shape
        args = [None, dbias, dgravity_inertia, self.factor, self.tangent]
        if device.is_cuda and num_velocities:
            self.tangent_solve = wp.launch_tiled(
                _tiled_tangent_kernel(num_velocities),
                dim=(rows + _DIRECTIONS_PER_WARP - 1) // _DIRECTIONS_PER_WARP,
                inputs=args,
                device=device,
                block_dim=_WARP_SIZE,
                record_cmd=True,
            )
        else:
            self.tangent_solve = wp.launch(
                _solve_acceleration_tangent, rows, args, device=device, record_cmd=True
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

# ruff: noqa: UP018
"""SE(2) GVS assembly with parallel node, column and projection launches."""

import warp as wp

from ...common.magnus import magnus_jacobian_action
from ...common.planar_inertia import planar_mass_action, planar_momentum_wrench
from ...common.se2 import (
    PlanarMotion,
    _load_planar_vector,
    _planar_spin,
    _rotate_planar_vector,
    compose_planar_motion,
)
from ...rod.cells.grid import GVSCellGrid, PlanarCellData
from ...rod.cells.planar import (
    cell_kinematics_from_samples,
    make_planar_samples,
)

wp.set_module_options({"enable_backward": False})


planar_samples = make_planar_samples(PlanarCellData, with_acceleration=False)


@wp.kernel
def _local(
    grid: PlanarCellData,
    q: wp.array2d[wp.float64],
    v: wp.array2d[wp.float64],
    motion: wp.array2d[PlanarMotion],
    columns: wp.array3d[wp.vec3d],
):
    """Evaluate the Magnus step for one state and joint or cell.

    Args:
        grid: Packed nodes in chain order, including both Gauss samples.
        q: Configuration rows, including the base coordinates when floating.
        v: Generalized velocity rows in the same order.
        motion: Output array of relative body motions by state and node.
        columns: Output array of local body Jacobian columns by state and node.

    Returns:
        None. Writes the motion and the columns in the node's exit frame.
    """
    e, node = wp.tid()
    x1, x2, v1, v2, a1, a2 = planar_samples(grid, q, v, v, e, node)
    x1 += grid.reference[node, 0]
    x2 += grid.reference[node, 1]
    X, T, vel, bias, _, _, _, alpha, weight = cell_kinematics_from_samples(
        x1, x2, v1, v2, a1, a2, grid.lengths[node]
    )
    motion[e, node] = PlanarMotion(X, X * vel, X * bias)
    tangent = X * T
    for i in range(grid.columns.shape[1]):
        columns[e, node, i] = tangent * magnus_jacobian_action(
            x1, x2, grid.basis[node, 0, i], grid.basis[node, 1, i], alpha, weight
        )


@wp.kernel
def _propagate(
    grid: PlanarCellData,
    q: wp.array2d[wp.float64],
    v: wp.array2d[wp.float64],
    motion: wp.array2d[PlanarMotion],
    columns: wp.array3d[wp.vec3d],
    jac: wp.array3d[wp.vec3d],
    forces: wp.array3d[wp.vec3d],
):
    """Sweep one body Jacobian, velocity bias or gravity column along the rod.

    Args:
        grid: Node inertias, gravity and the support of each internal coordinate.
        q: Configuration rows supplying the floating base angle.
        v: Velocity rows supplying the floating base twist and column count.
        motion: Relative body motion at each node for every state.
        columns: Local contributions to the body Jacobian at each node.
        jac: Output body Jacobian indexed by state, velocity column and node.
        forces: Output wrenches in the same layout, with two extra columns.

    Returns:
        None. Writes the Jacobian and its inertia weighted columns, followed
        by the bias and gravity wrenches in the last two force columns.
    """
    e, col = wp.tid()
    n = v.shape[1]
    base = 0
    value, velocity = wp.vec3d(), wp.vec3d()
    if col == n + 1:
        value = -grid.gravity[0]
    if grid.floating:
        base = 3
        angle = -q[e, 0]
        if col < 3:
            value[col] = wp.float64(1.0)
        value = _rotate_planar_vector(angle, value)
        if col == n:
            velocity = _rotate_planar_vector(angle, _load_planar_vector(v, e))
            value = -_planar_spin(velocity[0], velocity)
    span = wp.vec3i()
    if col >= base and col < n:
        span = grid.ranges[col - base]
    for node in range(motion.shape[1]):
        step = motion[e, node]
        value = step.transform * value
        if node >= span[0] and node < span[0] + span[1]:
            value += columns[e, node, span[2]]
        if col == n:
            velocity, value = compose_planar_motion(
                step, step.transform * velocity, value
            )
        force = planar_mass_action(grid.weighted_inertias, node, value)
        if col == n:
            force += planar_momentum_wrench(
                velocity, planar_mass_action(grid.weighted_inertias, node, velocity)
            )
        if col < n:
            jac[e, col, node] = value
        forces[e, col, node] = force


@wp.kernel
def _project(
    jac: wp.array3d[wp.vec3d],
    forces: wp.array3d[wp.vec3d],
    inertia: wp.array3d[wp.float64],
    bias: wp.array2d[wp.float64],
    gravity: wp.array2d[wp.float64],
):
    """Project the node wrenches onto one generalized coordinate.

    Args:
        jac: Body Jacobian columns for each state and node.
        forces: Inertia, velocity bias and gravity wrenches at each node.
        inertia: Output mass matrices, one per state.
        bias: Output generalized forces due to velocity.
        gravity: Output generalized gravity forces.

    Returns:
        None. Each thread sums the node contributions to one output entry.
    """
    e, row, col = wp.tid()
    n = bias.shape[1]
    total = wp.float64(0.0)
    for node in range(jac.shape[2]):
        total += wp.dot(jac[e, row, node], forces[e, col, node])
    if col < n:
        inertia[e, row, col] = total
    elif col == n:
        bias[e, row] = total
    else:
        gravity[e, row] = total


def prepare_planar_dynamics(grid: GVSCellGrid, batch_size: int):
    """Prepare planar GVS dynamics with a private workspace.

    Args:
        grid: Planar joints and cells on the evaluator's device.
        batch_size: Number of states sharing the grid.

    Returns:
        A reusable ``launch(q, v, outputs)`` callable that writes the inertia,
        velocity bias and gravity arrays supplied by the caller.
    """
    data, device = grid.data, grid.device
    n = grid.operands.num_velocities
    nodes = data.lengths.shape[0]
    motion = wp.empty((batch_size, nodes), dtype=PlanarMotion, device=device)
    columns = wp.empty(
        (*motion.shape, data.columns.shape[1]), dtype=wp.vec3d, device=device
    )
    jac = wp.empty((batch_size, n, nodes), dtype=wp.vec3d, device=device)
    forces = wp.empty((batch_size, n + 2, nodes), dtype=wp.vec3d, device=device)

    def launch(q, v, outputs):
        """Assemble the dynamics terms for the current batch.

        Args:
            q: Configuration rows including any floating base coordinates.
            v: Generalized velocity rows.
            outputs: Inertia, velocity bias and gravity buffers, in that order.

        Returns:
            None. Writes the three buffers on the grid's device.
        """
        if n:
            wp.launch(
                _local, motion.shape, [data, q, v, motion, columns], device=device
            )
            wp.launch(
                _propagate,
                (batch_size, n + 2),
                [data, q, v, motion, columns, jac, forces],
                device=device,
            )
            wp.launch(
                _project, (batch_size, n, n + 2), [jac, forces, *outputs], device=device
            )

    return launch

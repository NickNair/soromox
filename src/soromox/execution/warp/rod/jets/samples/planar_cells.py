# ruff: noqa: UP018
"""SE(2) Jets for GVS material samples with shared full-cell histories."""

import warp as wp

from ....common.magnus import magnus_weights
from ...cells.grid import PlanarCellData
from ...samples.planar_cells import PlanarCellSamplesData, partial_basis
from ..bindings import SampleBindings
from ..cells.planar import (
    PlanarCellJetData,
    basis_pair,
    magnus_direction,
    magnus_increment,
    model_data,
)
from ..common import J, model_at, seed_states
from ..motion.planar import integrated_step, rotate, rotation_coefficients

wp.set_module_options({"enable_backward": False, "max_unroll": 1})


@wp.func
def _basis(
    model: PlanarCellJetData,
    data: PlanarCellSamplesData,
    grid: PlanarCellData,
    node: int,
    segment: int,
    cell: int,
    slot: int,
    start: wp.float64,
    width: wp.float64,
    partial: bool,
):
    """Read a full cell or evaluate the two shortened interval samples.

    Args:
        model: Physical Jets.
        data: Reference geometry.
        grid: Node data.
        node: Packed node.
        segment: Link index.
        cell: Cell index or minus one for a joint.
        slot: Local column index.
        start: Entrance fraction.
        width: Fraction of the link being sampled.
        partial: Evaluate the basis at the partial interval nodes.

    Returns:
        Basis vector Jets at the two Magnus nodes.
    """
    if not partial:
        return basis_pair(model, grid, node, segment, cell, slot)
    axis, a, b = partial_basis(data, segment, slot, start, width)
    left, right = J.vec3(), J.vec3()
    if axis >= 0:
        scale = J.constant(wp.float64(1.0))
        if axis == 0 and data.scaled:
            scale = scale / model.segment_lengths[segment]
        left[axis] = scale * a
        right[axis] = scale * b
    return left, right


@wp.kernel
def _steps(
    models: wp.array[PlanarCellJetData],
    data: PlanarCellSamplesData,
    grid: PlanarCellData,
    q: wp.array2d[J.scalar],
    segments: wp.array[wp.int32],
    cells: wp.array[wp.int32],
    fractions: wp.array[wp.float64],
    delta: wp.array2d[J.vec3],
    transform: wp.array2d[J.mat33],
    columns: wp.array3d[J.vec3],
):
    """Evaluate every complete step once and one partial step per sample.

    Args:
        models: Physical arrays in direction order.
        data: Sample geometry.
        grid: Complete chain.
        q: Configuration Jets.
        segments: Segment indices.
        cells: Cell indices within segments.
        fractions: Sample fractions in the reference rod.
        delta: Relative pose Jets.
        transform: Inverse adjoint Jets.
        columns: Local body Jacobian columns.

    Returns:
        None. Sample steps follow the complete node steps in the workspace.
    """
    e, item = wp.tid()
    model = model_at(models, e)
    count = grid.sources.shape[0]
    partial = item >= count
    node = int(item)
    start, width = wp.float64(0.0), wp.float64(0.0)
    if partial:
        p = item - count
        node = data.first[segments[p]] + cells[p]
        start = data.points[segments[p], cells[p]]
        width = fractions[p] - start
    source = grid.sources[node][0]
    segment = source // (model.cells + 1)
    cell = source % (model.cells + 1) - 1
    length = J.constant(wp.float64(1.0))
    if cell >= 0:
        if not partial:
            width = model.cell_widths[segment, cell]
        length = model.segment_lengths[segment] * width
    x = J.constant_vec3(grid.reference[node, 0])
    y = J.constant_vec3(grid.reference[node, 1])
    for i in range(grid.columns.shape[1]):
        a, b = _basis(model, data, grid, node, segment, cell, i, start, width, partial)
        value = q[e, grid.columns[node, i]]
        x += a * value
        y += b * value
    h, k = magnus_weights(length)
    omega = magnus_increment(x, y, h, k)
    coeff = rotation_coefficients(omega[0].value, wp.float64(0.0), False)
    step, X, T, _ = integrated_step(omega, wp.float64(1.0), coeff)
    delta[e, item] = step
    transform[e, item] = X
    for i in range(grid.columns.shape[1]):
        a, b = _basis(model, data, grid, node, segment, cell, i, start, width, partial)
        columns[e, item, i] = T * magnus_direction(x, y, a, b, h, k)


@wp.func
def _advance(current: J.vec3, step: J.vec3):
    """Compose a body displacement with a world pose.

    Args:
        current: Entrance pose Jet.
        step: Relative pose Jet.

    Returns:
        Exit pose with a continuous angle.
    """
    return current + rotate(wp.cos(current[0]), wp.sin(current[0]), step)


@wp.kernel
def _chain(
    data: PlanarCellSamplesData,
    grid: PlanarCellData,
    q: wp.array2d[J.scalar],
    delta: wp.array2d[J.vec3],
    transform: wp.array2d[J.mat33],
    columns: wp.array3d[J.vec3],
    poses: wp.array2d[J.vec3],
    jac: wp.array3d[J.vec3],
):
    """Share the pose and body Jacobian at every complete cell boundary.

    Args:
        data: Mount pose.
        grid: Column support and base layout.
        q: Configuration Jets.
        delta: Local pose increments.
        transform: Inverse adjoints.
        columns: Local body Jacobian contributions.
        poses: World poses.
        jac: Body Jacobian history.

    Returns:
        None. Writes one column or the pose per row.
    """
    e, col = wp.tid()
    if col == q.shape[1]:
        pose = J.constant_vec3(data.base)
        if grid.floating:
            pose = J.make_vec3(q[e, 0], q[e, 1], q[e, 2])
        poses[e, 0] = pose
        for node in range(grid.sources.shape[0]):
            pose = _advance(pose, delta[e, node])
            poses[e, node + 1] = pose
    else:
        twist = J.vec3()
        span = wp.vec3i()
        base = 3 if grid.floating else 0
        if col < base:
            unit = wp.vec3d()
            unit[col] = wp.float64(1.0)
            twist = rotate(wp.cos(q[e, 0]), -wp.sin(q[e, 0]), J.constant_vec3(unit))
        else:
            span = grid.ranges[col - base]
        jac[e, col, 0] = twist
        for node in range(grid.sources.shape[0]):
            twist = transform[e, node] * twist
            if node >= span[0] and node < span[0] + span[1]:
                twist += columns[e, node, span[2]]
            jac[e, col, node + 1] = twist


@wp.kernel
def _samples(
    data: PlanarCellSamplesData,
    grid: PlanarCellData,
    segments: wp.array[wp.int32],
    cells: wp.array[wp.int32],
    delta: wp.array2d[J.vec3],
    transform: wp.array2d[J.mat33],
    columns: wp.array3d[J.vec3],
    poses: wp.array2d[J.vec3],
    jac: wp.array3d[J.vec3],
    out: wp.array3d[wp.float64],
    matrix: wp.array4d[wp.float64],
    dout: wp.array3d[wp.float64],
    dmatrix: wp.array4d[wp.float64],
):
    """Complete each partial step and rotate body columns to world axes.

    Args:
        data: Cell entrance indices.
        grid: Complete chain.
        segments: Segment of each sample.
        cells: Local cell index.
        delta: Local pose increments.
        transform: Inverse adjoints.
        columns: Local body columns.
        poses: Node poses.
        jac: Body Jacobians.
        out: Sample poses.
        matrix: Inertial Jacobians.
        dout: Pose directions.
        dmatrix: Jacobian directions.

    Returns:
        None. Writes values and directions for one sample.
    """
    e, p = wp.tid()
    node = data.first[segments[p]] + cells[p]
    item = grid.sources.shape[0] + p
    pose = _advance(poses[e, node], delta[e, item])
    c, s = wp.cos(pose[0]), wp.sin(pose[0])
    for r in range(3):
        out[e, p, r] = wp.atan2(s.value, c.value) if r == 0 else pose.value[r]
        dout[e, p, r] = pose.grad[r, 0]
    for col in range(jac.shape[1]):
        value = transform[e, item] * jac[e, col, node]
        offset = 3 if grid.floating else 0
        if col >= offset:
            span = grid.ranges[col - offset]
            if node >= span[0] and node < span[0] + span[1]:
                value += columns[e, item, span[2]]
        world = rotate(c, s, value)
        for r in range(3):
            matrix[e, p, r, col] = world.value[r]
            dmatrix[e, p, r, col] = world.grad[r, 0]


class PlanarCellSampleJVP:
    """Prepared planar GVS sampling with reusable Jet storage."""

    def __init__(self, recorder, locations, shape):
        """Allocate the complete and partial steps once per plan.

        Args:
            recorder: Planar rod bindings.
            locations: Fixed sample indices and fractions.
            shape: Direction rows and configuration width.
        """
        self.locations = locations
        self.data = recorder.geometry
        self.grid = recorder.grid.sampling_data
        self.bindings = SampleBindings(model_data, recorder)
        device = recorder.device
        rows, n = shape
        count = self.grid.sources.shape[0]
        shape = (rows, count + locations.cells.size)
        self.state = wp.empty((rows, n), dtype=J.scalar, device=device)
        self.steps = (
            wp.empty(shape, dtype=J.vec3, device=device),
            wp.empty(shape, dtype=J.mat33, device=device),
            wp.empty((*shape, self.grid.columns.shape[1]), dtype=J.vec3, device=device),
        )
        self.history = (
            wp.empty((rows, count + 1), dtype=J.vec3, device=device),
            wp.empty((rows, n, count + 1), dtype=J.vec3, device=device),
        )

    def __call__(self, q, dq, outputs, tangents, parameters):
        """Sample the current state with fresh configuration and physical seeds.

        Args:
            q: Configuration rows.
            dq: Seeds grouped by state.
            outputs: Planar sample arrays.
            tangents: Pose and Jacobian variations.
            parameters: Optional prepared physical Jets.

        Returns:
            None. Writes both supplied output bundles.
        """
        model = self.bindings.resolve(parameters, q.shape[0], dq.shape[0])
        rows = dq.shape[0]
        state = seed_states(q, dq, self.state)
        wp.launch(
            _steps,
            self.steps[0].shape,
            [model, self.data, self.grid, state, *self.locations, *self.steps],
            device=q.device,
        )
        wp.launch(
            _chain,
            (rows, q.shape[1] + 1),
            [self.data, self.grid, state, *self.steps, *self.history],
            device=q.device,
        )
        wp.launch(
            _samples,
            outputs.poses.shape[:2],
            [
                self.data,
                self.grid,
                *self.locations[:2],
                *self.steps,
                *self.history,
                *outputs,
                *tangents,
            ],
            device=q.device,
        )

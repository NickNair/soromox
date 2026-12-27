# ruff: noqa: UP018
"""Warp-autodifferentiable spatial rod dynamics with preserved node histories.

This optional path trades workspace and launches for a valid reverse pass.
Forward kernels keep backward compilation disabled. Recorded launchers live here
so normal execution does not compile the allocating differentiation schedule.

Dynamic loops use Warp's range replay, with nonlinear computations outside
loop-carried temporaries. Cell and joint kernels call shared local-term functions.
The tip-to-base sweep stores a separate composite wrench at each node so
backward replay can read both the child wrench and the local inertia action.
Only model construction converts host arrays; evaluation launches Warp kernels.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from soromox.execution.warp.common.floating_base import (
    _root_gravity,
    _root_jacobian_column,
    _root_motion,
    _root_rotation,
)
from soromox.execution.warp.common.joints import JointTermsData, joint_terms_at
from soromox.execution.warp.common.recorded import (
    RecordedLayout,
    RecordedSchedule,
    make_recorded_kernel,
    recorded_placeholder,
)
from soromox.execution.warp.common.spatial import (
    _column_vector,
    _force_action,
    _load_spatial_vector,
    _motion_action,
    _store_spatial_vector,
    momentum_wrench,
    projection_indices,
    transport_cell_motion,
    transport_joint_motion,
)
from soromox.execution.warp.common.spatial_inertia import spatial_mass_action
from soromox.execution.warp.rod.cells.grid import SpatialCellData
from soromox.execution.warp.rod.cells.spatial import (
    SpatialCellTermsData,
    _prepare_affine_cell,
    _write_affine_cell_column,
    cell_terms_at,
    parameterized_cell_column,
    parameterized_cell_terms_at,
)
from soromox.execution.warp.rod.operands import (
    SpatialCellOperands,
    SpatialPointOperands,
)
from soromox.execution.warp.rod.strain import RodStrainData


@wp.struct
class _NodeTerms:
    """Relative kinematic operators and mappings for retained chain traversal.

    Attributes:
        adjoint: Stacked inverse motion-adjoint matrices (items * 6, 6).
        adjoint_dot: Stacked joint adjoint time derivatives; unused for cells.
        tangent: Relative tangent columns (items * 6, local coordinates).
        tangent_dot: Relative tangent-derivative action on velocity (items * 6, 1).
        relative_velocity: Joint velocity in the parent frame or cell step
            velocity in the child frame (items * 6, 1).
        mapping: Global internal to local coordinate map, indexed by segment;
            negative entries indicate absent coordinates.
    """

    adjoint: wp.array2d[wp.float64]
    adjoint_dot: wp.array2d[wp.float64]
    tangent: wp.array2d[wp.float64]
    mapping: wp.array2d[wp.int32]
    relative_velocity: wp.array2d[wp.float64]
    tangent_dot: wp.array2d[wp.float64]


@wp.func
def _transport_state(
    node: int,
    parent: int,
    item: int,
    joint: bool,
    terms: _NodeTerms,
    bias: wp.array2d[wp.float64],
    vel: wp.array2d[wp.float64],
    g: wp.array2d[wp.float64],
):
    """Propagate body velocity, gravity and convective acceleration to one node.

    Args:
        node: Destination node index.
        parent: Segment entrance for a PCS point or preceding node for a cell.
        item: Flattened joint or cell index into the node terms.
        joint: Whether terms describe a joint rather than a Magnus cell.
        terms: Relative adjoint, tangent and coordinate mapping views for the node.
        bias: Writable (nodes, 6) convective-acceleration history.
        vel: Writable (nodes, 6) body spatial-velocity history.
        g: Writable (nodes, 6) body gravity history.

    Returns:
        result (None): Writes row node of bias, vel and g using the preceding node.
    """
    base = item * 6
    previous_bias = _load_spatial_vector(bias, parent)
    previous_velocity = _load_spatial_vector(vel, parent)
    previous_gravity = _load_spatial_vector(g, parent)
    relative_velocity = _column_vector(terms.relative_velocity, base, 0)
    derivative = _column_vector(terms.tangent_dot, base, 0)
    next_velocity, next_bias = wp.spatial_vectord(), wp.spatial_vectord()
    if joint:
        next_velocity, next_bias = transport_joint_motion(
            terms.adjoint,
            terms.adjoint_dot,
            base,
            previous_velocity,
            previous_bias,
            relative_velocity,
            derivative,
        )
    else:
        next_velocity, next_bias = transport_cell_motion(
            terms.adjoint,
            base,
            previous_velocity,
            previous_bias,
            derivative,
            relative_velocity,
        )
    _store_spatial_vector(bias, node, next_bias)
    _store_spatial_vector(vel, node, next_velocity)
    _store_spatial_vector(
        g, node, _motion_action(terms.adjoint, base, previous_gravity)
    )


@wp.func
def _transport_node(
    col: int,
    node: int,
    parent: int,
    segment: int,
    item: int,
    base_dofs: int,
    terms: _NodeTerms,
    jac: wp.array3d[wp.float64],
):
    """Propagate one Jacobian column from the preceding node.

    Args:
        col: Generalized velocity column owned by this invocation.
        node: Destination node index.
        parent: Segment entrance for a PCS point or preceding node for a cell.
        segment: Segment row used to map global coordinates to local basis columns.
        item: Flattened joint or cell index into the node terms.
        base_dofs: Six for a floating base, otherwise zero.
        terms: Relative adjoint, tangent and coordinate mapping views for the node.
        jac: Writable (nodes, 6, velocities) body Jacobian history.

    Returns:
        result (None): Writes jac[node, :, col] using the retained parent column.
    """
    local = -1
    if col >= base_dofs:
        local = terms.mapping[segment, col - base_dofs]
    column = wp.spatial_vectord()
    for k in range(6):
        column[k] = jac[parent, k, col]
        if local >= 0:
            column[k] += terms.tangent[item * 6 + k, local]
    value = _motion_action(terms.adjoint, item * 6, column)
    for row in range(6):
        jac[node, row, col] = value[row]


@wp.struct
class _RecordedDynamicsData:
    """Inputs and retained dynamics workspace for one heterogeneous rod.

    All floating arrays are FP64. Input/model arrays remain unchanged through
    backward; outputs are distinct views owned by the evaluation arena.

    Attributes:
        q: Input configuration (1, Nq).
        v: Input generalized velocity (1, Nv).
        floating: Whether q/v include spatial floating-base coordinates/velocities.
        direct_points: Evaluate each PCS distance from the segment entrance.
        points: Number of padded mass points per segment, including any tip.
        root_gravity: Six-vector gravity in the world frame for floating bases,
            otherwise the fixed base frame.
        link_mapping: Padded segment-local to global internal-coordinate map.
        dof_to_segment: Segment of each internal joint or strain coordinate,
            excluding floating base velocities.
        joint: JointTermsData binding inputs and retained relative joint outputs.
        cell: SpatialCellTermsData binding local states and retained relative cell
            outputs.
        joint_nodes: Shared traversal view of joint operators and coordinate
            mappings.
        cell_nodes: Shared traversal view of cell operators and coordinate mappings.
        jac: Node Jacobian history (nodes, 6, Nv). Force projections only
            need the six root columns for a floating base.
        bias: Writable body convective-acceleration history (nodes, 6).
        velocity: Writable body spatial-velocity history (nodes, 6).
        gravity: Writable body gravity history (nodes, 6).
        masses: Input weighted inertias (items, 6 or 36), with tip items in full
            layout.
        weighted_jac: Inertia actions (items, 6, columns). The column count
            is Nv for full dynamics and zero for forces alone.
        bias_wrench: Retained velocity-bias wrenches (items, 6).
        gravity_wrench: Retained weighted gravity vectors (items, 6).
        composite_wrenches: Subtree wrenches in each node's parent frame
            (nodes excluding the root, 6, columns + 2). The final columns hold
            the velocity bias and signed gravity wrenches.
        inertia: Output inertia matrix (1, Nv, Nv).
        coriolis: Output Coriolis-times-velocity (1, Nv).
        gravity_force: Output generalized gravity term (1, Nv).
    """

    q: wp.array2d[wp.float64]
    v: wp.array2d[wp.float64]
    floating: bool
    points: int
    direct_points: bool
    root_gravity: wp.array[wp.float64]
    link_mapping: wp.array2d[wp.int32]
    dof_to_segment: wp.array[wp.int32]
    joint: JointTermsData
    cell: SpatialCellTermsData
    joint_nodes: _NodeTerms
    cell_nodes: _NodeTerms
    jac: wp.array3d[wp.float64]
    bias: wp.array2d[wp.float64]
    velocity: wp.array2d[wp.float64]
    gravity: wp.array2d[wp.float64]
    masses: wp.array2d[wp.float64]
    weighted_jac: wp.array3d[wp.float64]
    bias_wrench: wp.array2d[wp.float64]
    gravity_wrench: wp.array2d[wp.float64]
    composite_wrenches: wp.array3d[wp.float64]
    inertia: wp.array3d[wp.float64]
    coriolis: wp.array2d[wp.float64]
    gravity_force: wp.array2d[wp.float64]


@wp.func
def _internal(frame: _RecordedDynamicsData, index: int):
    """Extract internal coordinates and velocities from a floating state.

    Args:
        frame: One rod's input views, immutable model data and retained output
            workspace.
        index: Internal coordinate index.

    Returns:
        result (None): Writes joint.q_internal and joint.v_internal at the selected coordinate.
    """
    q, v = frame.q, frame.v
    offset_q, offset_v = 7, 6
    q_internal, v_internal = frame.joint.q_internal, frame.joint.v_internal
    i = index
    q_internal[0, i] = q[0, offset_q + i]
    v_internal[0, i] = v[0, offset_v + i]


@wp.func
def _gather(frame: _RecordedDynamicsData, index: int):
    """Gather one padded segment-local coordinate and velocity.

    Args:
        frame: One rod's input views, immutable model data and retained output
            workspace.
        index: Flattened (segment, local coordinate) index.

    Returns:
        result (None): Writes cell.q_link and cell.v_link; inactive columns are zero.
    """
    q, v, mapping = frame.q, frame.v, frame.link_mapping
    offset_q = 7 if frame.floating else 0
    offset_v = 6 if frame.floating else 0
    q_link, v_link = frame.cell.q_link, frame.cell.v_link
    segment, local = index // mapping.shape[1], index % mapping.shape[1]
    column = mapping[segment, local]
    x = wp.float64(0.0)
    y = wp.float64(0.0)
    if column >= 0:
        x = q[0, offset_q + column]
        y = v[0, offset_v + column]
    q_link[segment, local] = x
    v_link[segment, local] = y


@wp.func
def recorded_joint_terms(frame: _RecordedDynamicsData, index: int):
    """Evaluate the joint operators for one segment.

    Args:
        frame: One rod's input views, immutable model data and retained output
            workspace.
        index: Segment index.

    Returns:
        result (None): Writes joint adjoint, adjoint derivative, local tangent and velocity
            terms.
    """
    joint_terms_at(frame.joint, index)


@wp.func
def recorded_cell_terms(frame: _RecordedDynamicsData, index: int):
    """Evaluate a single cell column per CUDA thread.

    Args:
        frame: Inputs and retained intermediate arrays for one rod.
        index: Flattened cell and operator column index.

    Returns:
        None. Stores the selected column and its associated motion terms.
    """
    data = frame.cell
    columns = wp.max(6, data.q_link.shape[1])
    item, column = index // columns, index % columns
    if data.strain.kinds.shape[0] > 0:
        parameterized_cell_column(data, item, column)
    else:
        cell, segment, state = _prepare_affine_cell(data, item)
        _write_affine_cell_column(data, item, column, cell, segment, state)


@wp.func(module="unique")
def _cpu_cell_terms(frame: _RecordedDynamicsData, index: int):
    """Reuse strain samples and cell operators across all columns on CPU.

    Args:
        frame: Inputs and retained intermediate arrays for one rod.
        index: Flattened segment and cell index.

    Returns:
        None. Writes all motion terms and operator columns for one cell.
    """
    if frame.cell.strain.kinds.shape[0] > 0:
        parameterized_cell_terms_at(frame.cell, index)
    else:
        cell_terms_at(frame.cell, index, 0, 1)


@wp.func
def _root(frame: _RecordedDynamicsData, index: int):
    """Initialize a rod's root using one quaternion rotation and body-motion action.

    Args:
        frame: Rod inputs and retained Jacobian, velocity, gravity and bias histories.
        index: Unused work index; the schedule launches one item per rod.

    Returns:
        result (None): Writes the complete root history. Floating roots rotate
            world-frame velocities and gravity and include the rotating-frame bias.
    """
    rotation = wp.mat33d()
    velocity = wp.spatial_vectord()
    bias = wp.spatial_vectord()
    gravity = wp.spatial_vectord()
    if frame.floating:
        rotation = _root_rotation(frame.q, 0)
        velocity, bias = _root_motion(rotation, frame.v, 0)
        gravity = _root_gravity(rotation, frame.root_gravity)
    else:
        for row in range(6):
            gravity[row] = frame.root_gravity[row]
    for column in range(frame.jac.shape[2]):
        values = _root_jacobian_column(rotation, column)
        for row in range(6):
            frame.jac[0, row, column] = values[row]
    for row in range(6):
        frame.velocity[0, row] = velocity[row]
        frame.gravity[0, row] = gravity[row]
        frame.bias[0, row] = bias[row]


@wp.func
def _transport_chain(frame: _RecordedDynamicsData, index: int):
    """Traverse the chain for one independent Jacobian column.

    Args:
        frame: Rod descriptors containing relative operators and retained history.
        index: Generalized velocity column owned by this work item.

    Returns:
        result (None): Writes the complete Jacobian column history.
    """
    cells = frame.cell.num_cells[0]
    base_dofs = 6 if frame.floating else 0
    # Nodes upstream of this coordinate have identically zero motion.
    start = int(0)
    if index >= base_dofs:
        start = frame.dof_to_segment[index - base_dofs]
    for node_index in range(1, start * (cells + 1) + 1):
        for k in range(6):
            frame.jac[node_index, k, index] = wp.float64(0.0)
    for segment in range(start, frame.joint_nodes.mapping.shape[0]):
        node = segment * (cells + 1) + 1
        _transport_node(
            index,
            node,
            node - 1,
            segment,
            segment,
            base_dofs,
            frame.joint_nodes,
            frame.jac,
        )
        for cell in range(cells):
            _transport_node(
                index,
                node + cell + 1,
                node if frame.direct_points else node + cell,
                segment,
                segment * cells + cell,
                base_dofs,
                frame.cell_nodes,
                frame.jac,
            )


@wp.func
def _transport_motion(frame: _RecordedDynamicsData, index: int):
    """Traverse body motion separately from the independent Jacobian columns.

    Args:
        frame: Rod descriptors containing relative operators and retained history.
        index: Unused work index; the schedule launches one work item per rod.

    Returns:
        result (None): Writes body velocity, convective acceleration and gravity
            histories without imposing their register requirements on column threads.
    """
    cells = frame.cell.num_cells[0]
    for segment in range(frame.joint_nodes.mapping.shape[0]):
        node = segment * (cells + 1) + 1
        _transport_state(
            node,
            node - 1,
            segment,
            True,
            frame.joint_nodes,
            frame.bias,
            frame.velocity,
            frame.gravity,
        )
        for cell in range(cells):
            _transport_state(
                node + cell + 1,
                node if frame.direct_points else node + cell,
                segment * cells + cell,
                False,
                frame.cell_nodes,
                frame.bias,
                frame.velocity,
                frame.gravity,
            )


@wp.func
def _mass_action(frame: _RecordedDynamicsData, index: int):
    """Apply each spatial inertia once per Jacobian column and body state.

    Args:
        frame: Rod inputs and retained node and projection workspace.
        index: Flattened mass point and column index, or just the mass point
            when computing forces alone.

    Returns:
        None. Writes the requested inertia columns. The first thread for each
        mass point also stores the bias and gravity wrenches.
    """
    # With no inertia columns, launch just one thread per mass point.
    columns = frame.weighted_jac.shape[2]
    width = wp.max(1, columns)
    item, col = index // width, index % width
    node = (
        (item // frame.points) * (frame.cell.num_cells[0] + 1) + item % frame.points + 2
    )
    if columns > 0:
        column = wp.spatial_vectord()
        for r in range(6):
            column[r] = frame.jac[node, r, col]
        weighted = spatial_mass_action(frame.masses, item, column)
        for r in range(6):
            frame.weighted_jac[item, r, col] = weighted[r]
    if col == 0:
        velocity = wp.spatial_vectord()
        acceleration = wp.spatial_vectord()
        gravity = wp.spatial_vectord()
        for r in range(6):
            velocity[r] = frame.velocity[node, r]
            acceleration[r] = frame.bias[node, r]
            gravity[r] = frame.gravity[node, r]
        momentum = spatial_mass_action(frame.masses, item, velocity)
        wrench = spatial_mass_action(
            frame.masses, item, acceleration
        ) + momentum_wrench(velocity, momentum)
        gravity_wrench = spatial_mass_action(frame.masses, item, gravity)
        for r in range(6):
            frame.bias_wrench[item, r] = wrench[r]
            frame.gravity_wrench[item, r] = gravity_wrench[r]


@wp.func
def _local_wrench(
    frame: _RecordedDynamicsData, item: int, column: int
) -> wp.spatial_vectord:
    """Load one local inertia action, bias wrench or signed gravity wrench.

    Args:
        frame: Retained dynamics data for one rod.
        item: Mass point index across all segments.
        column: Velocity column or one of the final two force columns.

    Returns:
        Wrench expressed in the mass point's body frame.
    """
    n = frame.weighted_jac.shape[2]
    wrench = wp.spatial_vectord()
    for k in range(6):
        if column < n:
            wrench[k] = frame.weighted_jac[item, k, column]
        elif column == n:
            wrench[k] = frame.bias_wrench[item, k]
        else:
            wrench[k] = -frame.gravity_wrench[item, k]
    return wrench


@wp.func
def _accumulate_wrenches(frame: _RecordedDynamicsData, column: int):
    """Sweep one column from the tip to the base, retaining every node.

    Args:
        frame: Local inertia actions, node transforms and retained wrench history.
        column: Velocity column or one of the final two force columns.

    Returns:
        None. Each node writes its composite wrench in its parent frame.
    """
    cells = frame.cell.num_cells[0]
    history = frame.composite_wrenches
    nodes = history.shape[0]
    # Read the child from its own slot. Warp replays this loop during backward.
    for reverse in range(nodes):
        node = nodes - 1 - reverse
        segment = node // (cells + 1)
        cell = node % (cells + 1) - 1
        wrench = wp.spatial_vectord()
        # PCS points are siblings. Only the tip carries the next segment.
        if frame.direct_points and cell < 0:
            for point in range(cells):
                for k in range(6):
                    wrench[k] += history[node + point + 1, k, column]
        elif reverse > 0 and (not frame.direct_points or cell == cells - 1):
            for k in range(6):
                wrench[k] = history[node + 1, k, column]
        if cell >= 0 and cell < frame.points:
            wrench += _local_wrench(frame, segment * frame.points + cell, column)
        parent = wp.spatial_vectord()
        if cell < 0:
            parent = _force_action(frame.joint.adjoint, segment * 6, wrench)
        else:
            parent = _force_action(
                frame.cell.adjoint, (segment * cells + cell) * 6, wrench
            )
        for k in range(6):
            history[node, k, column] = parent[k]


@wp.func
def _project(frame: _RecordedDynamicsData, index: int):
    """Project composite wrenches onto the root, joint and cell tangents.

    Args:
        frame: One rod's retained wrenches, tangent maps and outputs.
        index: Flat index of a mass entry or generalized force component.

    Returns:
        None. Writes one output and its symmetric counterpart where applicable.
    """
    n = frame.v.shape[1]
    # Full sectional and tip inertias have independently differentiable entries.
    # Mirroring their outputs would lose derivatives off the diagonal.
    columns = frame.weighted_jac.shape[2]
    full = frame.masses.shape[1] == 36
    row = int(0)
    column = int(0)
    if full or columns == 0:
        row, column = index % n, index // n
    else:
        row, column = projection_indices(n, index)
    offset = 6 if frame.floating else 0
    cells = frame.cell.num_cells[0]
    history = frame.composite_wrenches
    value = wp.float64(0.0)
    if row < offset:
        for k in range(6):
            value += frame.jac[0, k, row] * history[0, k, column]
    else:
        internal = row - offset
        segment = frame.dof_to_segment[internal]
        first = segment * (cells + 1)
        joint = frame.joint_nodes.mapping[segment, internal]
        if joint >= 0:
            for k in range(6):
                value += (
                    frame.joint.tangent_local[segment * 6 + k, joint]
                    * history[first, k, column]
                )
        local = frame.cell_nodes.mapping[segment, internal]
        if local >= 0:
            for reverse in range(cells):
                cell = cells - reverse - 1
                for k in range(6):
                    value += (
                        frame.cell.tangent_local[
                            (segment * cells + cell) * 6 + k, local
                        ]
                        * history[first + 1 + cell, k, column]
                    )
    # Keep these stores here. Replaying a separate writer during backward
    # can overwrite the primal outputs with the replayed loop accumulator.
    if column < columns:
        frame.inertia[0, row, column] = value
        if row != column and not full:
            frame.inertia[0, column, row] = value
    elif column == columns:
        frame.coriolis[0, row] = value
    else:
        frame.gravity_force[0, row] = value


_STAGES = (
    _internal,
    _gather,
    recorded_joint_terms,
    recorded_cell_terms,
    _root,
    _transport_chain,
    _transport_motion,
    _mass_action,
    _accumulate_wrenches,
    _project,
)
_KERNELS = tuple(
    make_recorded_kernel(function, _RecordedDynamicsData) for function in _STAGES
)
_CPU_KERNELS = tuple(
    make_recorded_kernel(_cpu_cell_terms, _RecordedDynamicsData)
    if stage is recorded_cell_terms
    else kernel
    for stage, kernel in zip(_STAGES, _KERNELS, strict=True)
)


class RecordedDynamics:
    """Evaluate one rod with Warp AD, retaining fresh intermediates per call.

    Model arrays are converted at construction. Evaluation and differentiation
    use Warp exclusively. Inputs have shapes (1, coordinates) and (1, velocities).
    Use RecordedDynamicsBatch for heterogeneous packed evaluation.
    """

    def __init__(
        self,
        operands: SpatialCellOperands | SpatialCellData,
        *,
        device="cpu",
        strain=None,
        point_operands: SpatialPointOperands | None = None,
        point_fractions=None,
    ):
        """Prepare immutable model arrays and a single-rod launch schedule.

        Construct outside the Tape. Model conversion may read host/JAX arrays;
        evaluation uses Warp only.

        Args:
            operands: Spatial cells and joints, or the prepared spatial grid data.
            device (str | wp.Device): Warp device or device alias for copied constants and recorded
                evaluation.
            strain: Native spatial strain terms or None for a fixed basis.
            point_fractions: Normalized PCS distances, or None for ordered cells.
            point_operands: Shared device constants for spatial PCS.

        Returns:
            result (None): Copies model constants to the device and caches workspace shapes.
        """
        self.device = wp.get_device(device)
        cells = operands if isinstance(operands, SpatialCellData) else None
        if cells is not None:
            if self.device != cells.device:
                raise ValueError("Cell data belongs to a different device")
            operands = cells.operands
        self.direct_points = point_fractions is not None
        self.operands = operands
        self.floating = operands.floating
        self.segments = int(operands.num_segments)
        self.cells = int(operands.num_cells)
        self.internal = int(operands.num_internal_dofs)
        self.velocities = int(operands.num_velocities)
        self.local = int(operands.max_dof)
        # A joint or strain coordinate belongs to exactly one segment.
        self.dof_to_segment = wp.array(
            np.searchsorted(
                np.asarray(operands.active_dofs_per_segment),
                np.arange(self.internal),
                side="right",
            ),
            dtype=wp.int32,
            device=self.device,
        )
        self.arrays = {}
        names = {
            "joint_basis": (self.segments * 6, self.local),
            "joint_reference": (self.segments, 6),
            "joint_local_to_global": None,
            "joint_global_to_local": None,
            "link_local_to_global": None,
            "link_global_to_local": None,
            "link_basis_z1_values": (self.segments * self.cells, self.local),
            "link_basis_z2_values": (self.segments * self.cells, self.local),
            "link_basis_rows": None,
            "link_constant_strain": None,
            "link_reference_z1": (self.segments * self.cells, 6),
            "link_reference_z2": (self.segments * self.cells, 6),
            "segment_lengths": None,
            "cell_widths": (self.segments * self.cells,),
        }
        if self.direct_points:
            # Keep PCS abscissae distinct from incremental GVS widths.
            del names["cell_widths"]
            self.arrays["point_fractions"] = wp.array(
                point_fractions, dtype=wp.float64, device=self.device
            )
        for name, shape in names.items():
            if cells is not None:
                shared = getattr(cells, name, None)
                if shared is not None:
                    self.arrays[name] = shared
                    continue
            value = np.asarray(getattr(operands, name))
            if shape is not None:
                value = value.reshape(shape)
            dtype = wp.int32 if value.dtype.kind in "iu" else wp.float64
            self.arrays[name] = wp.array(value, dtype=dtype, device=self.device)
        if cells is not None:
            self.masses = cells.weighted_inertias
            self.gravity = cells.gravity
        elif point_operands is None:
            mass = np.asarray(operands.weighted_inertias)
            self.masses = wp.array(
                mass.reshape((-1, mass.shape[-1])), dtype=wp.float64, device=self.device
            )
            self.gravity = wp.array(
                np.asarray(operands.gravity),
                dtype=wp.float64,
                device=self.device,
            )
        else:
            self.masses = point_operands.masses
            self.gravity = point_operands.gravity
        self.arrays["weighted_masses"] = self.masses
        self.points = self.masses.shape[0] // self.segments
        # Full spatial inertia requires both triangles for parameter gradients.
        n = self.velocities
        mass_entries = n * n if self.masses.shape[1] == 36 else n * (n + 1) // 2
        self.projection_count = mass_entries + 2 * n

        self.strain = RodStrainData() if strain is None else strain
        self.cell_lanes = 1 if self.device.is_cpu else max(6, self.local)
        self.cell_count = (
            cells.num_cells
            if cells is not None
            else wp.array([self.cells], dtype=wp.int32, device=self.device)
        )

        nodes, rows = (
            self.segments * (self.cells + 1) + 1,
            self.segments * self.cells * 6,
        )
        self.shapes = {
            "q_link": (self.segments, self.local),
            "v_link": (self.segments, self.local),
            "ja": (self.segments * 6, 6),
            "jad": (self.segments * 6, 6),
            "jt": (self.segments * 6, self.local),
            "jtd": (self.segments * 6, 1),
            "jv": (self.segments * 6, 1),
            "ca": (rows, 6),
            "ct": (rows, self.local),
            "cv": (rows, 1),
            "cs": (rows, 1),
            "cd": (rows, 1),
            "jac": (nodes, 6, self.velocities),
            "bias": (nodes, 6),
            "velocity": (nodes, 6),
            "gravity": (nodes, 6),
            "inertia": (1, self.velocities, self.velocities),
            "coriolis": (1, self.velocities),
            "gravity_force": (1, self.velocities),
            "weighted_jac": (self.masses.shape[0], 6, self.velocities),
            "bias_wrench": (self.masses.shape[0], 6),
            "gravity_wrench": (self.masses.shape[0], 6),
            "composite_wrenches": (nodes - 1, 6, self.velocities + 2),
        }
        if self.floating:
            self.shapes.update(
                q_internal=(1, self.internal), v_internal=(1, self.internal)
            )
        self._batch = RecordedDynamicsBatch([self])

    def _recording_layout(self, include_inertia):
        """Size the workspace and kernel launches for one spatial rod.

        Args:
            include_inertia: Whether to project mass matrix columns in addition
                to the two force columns.

        Returns:
            Buffer shapes and work counts in the order of the recording kernels.
        """
        columns = self.velocities if include_inertia else 0
        points = self.masses.shape[0]
        shapes = self.shapes
        if not include_inertia:
            # Only the floating root needs a Jacobian for force projection.
            shapes = dict(
                shapes,
                jac=(1, 6, 6 if self.floating else 0),
                weighted_jac=(points, 6, 0),
                inertia=(1, 0, 0),
                composite_wrenches=(*shapes["composite_wrenches"][:2], 2),
            )
        counts = (
            self.internal if self.floating else 0,
            self.segments * self.local,
            self.segments,
            self.segments * self.cells * self.cell_lanes,
            1,
            columns,
            1,
            points * max(1, columns),
            columns + 2,
            self.projection_count if include_inertia else 2 * self.velocities,
        )
        return shapes, counts

    def evaluate(self, q, v, *, parameters=None):
        """Evaluate inertia, velocity bias and gravity with native Warp gradients.

        Set requires_grad on differentiable inputs and call inside a Warp Tape.
        Retained intermediate storage belongs to this evaluation; do not change its
        inputs before backward.

        Args:
            q (wp.array): FP64 configuration array (1, num_coordinates) on the evaluator device.
            v (wp.array): FP64 velocity array (1, num_velocities) on the evaluator device.
            parameters: Prepared physical parameters or None to use the model constants.

        Returns:
            result (tuple[wp.array, wp.array, wp.array]): Tuple (M, C @ v, g) of fresh FP64
                arrays with shapes (1, Nv, Nv), (1, Nv), (1, Nv), where Nv includes
                floating-base velocities.

        Raises:
            ValueError: If input shapes, precision or devices do not match the
                evaluator.
        """
        return self._batch.evaluate([q], [v], parameters=[parameters])[0]

    def _frame(self, q, v, operands, buffers):
        """Build the prototype descriptor for one rod.

        Args:
            q: Configuration placeholder with shape `(1, Nq)`.
            v: Velocity placeholder with shape `(1, Nv)`.
            operands: Model constants and physical parameter placeholders.
            buffers: Named workspace and output views for this rod.

        Returns:
            Dynamics descriptor for the batch layout.
        """
        a = operands
        data = _RecordedDynamicsData()
        data.q, data.v, data.floating, data.points = q, v, self.floating, self.points
        data.direct_points = self.direct_points
        data.root_gravity, data.link_mapping = self.gravity, a["link_local_to_global"]
        data.dof_to_segment = self.dof_to_segment
        data.masses = a["weighted_masses"]
        joint = JointTermsData()
        joint.q_internal, joint.v_internal = (
            (buffers["q_internal"], buffers["v_internal"]) if self.floating else (q, v)
        )
        joint.basis, joint.reference = a["joint_basis"], a["joint_reference"]
        joint.local_to_global = a["joint_local_to_global"]
        joint.adjoint, joint.adjoint_dot, joint.tangent_local = (
            buffers["ja"],
            buffers["jad"],
            buffers["jt"],
        )
        joint.tangent_dot_v, joint.joint_velocity = buffers["jtd"], buffers["jv"]
        cell = SpatialCellTermsData()
        cell.strain = self.strain
        cell.q_link, cell.v_link = buffers["q_link"], buffers["v_link"]
        for field, name in [
            ("basis_z1", "link_basis_z1_values"),
            ("basis_z2", "link_basis_z2_values"),
            ("basis_rows", "link_basis_rows"),
            ("reference_z1", "link_reference_z1"),
            ("reference_z2", "link_reference_z2"),
            ("segment_lengths", "segment_lengths"),
            ("link_constant_strain", "link_constant_strain"),
        ]:
            setattr(cell, field, a[name])
        # The recorded local exponential takes a step from its parent.
        # A PCS point always has the segment entrance as its parent.
        cell.cell_widths = (
            a["point_fractions"].flatten() if self.direct_points else a["cell_widths"]
        )
        cell.num_cells = self.cell_count
        cell.adjoint, cell.tangent_local = buffers["ca"], buffers["ct"]
        cell.link_velocity, cell.step_velocity, cell.tangent_velocity_dot = (
            buffers["cv"],
            buffers["cs"],
            buffers["cd"],
        )
        data.joint, data.cell = joint, cell
        joint_nodes, cell_nodes = _NodeTerms(), _NodeTerms()
        for terms, local, mapping in (
            (joint_nodes, joint, a["joint_global_to_local"]),
            (cell_nodes, cell, a["link_global_to_local"]),
        ):
            terms.adjoint, terms.tangent, terms.mapping = (
                local.adjoint,
                local.tangent_local,
                mapping,
            )
            terms.adjoint_dot = joint.adjoint_dot
        joint_nodes.relative_velocity, joint_nodes.tangent_dot = (
            joint.joint_velocity,
            joint.tangent_dot_v,
        )
        cell_nodes.relative_velocity, cell_nodes.tangent_dot = (
            cell.step_velocity,
            cell.tangent_velocity_dot,
        )
        data.joint_nodes, data.cell_nodes = joint_nodes, cell_nodes
        for name in (
            "jac",
            "bias",
            "velocity",
            "gravity",
            "inertia",
            "coriolis",
            "gravity_force",
            "weighted_jac",
            "bias_wrench",
            "gravity_wrench",
            "composite_wrenches",
        ):
            setattr(data, name, buffers[name])
        return data


class RecordedDynamicsBatch:
    """Record heterogeneous rods together, with shared or independent physical parameters.

    Construct from single-model evaluators outside the Tape. Inputs and returned
    triples contain one native array view per rod. Shapes and base types may differ.
    Every call owns one packed workspace, preserving all nodes until backward.
    """

    _dense = False

    def __init__(
        self,
        evaluators,
        *,
        retain_kinematics=False,
        include_inertia=True,
        nodes_only=False,
    ):
        """Cache a packed schedule for heterogeneous dynamics evaluators.

        Args:
            evaluators (Sequence[RecordedDynamics]): Single-rod evaluators on
                one Warp device. Sizes and base types may differ.
            nodes_only: Stop at the node Jacobians for standalone kinematics.
            retain_kinematics (bool): Return node Jacobians and inverse adjoints
                for evaluating poses and Jacobians at material points.
            include_inertia: Compute and retain inertia columns. Dense force
                recordings can omit them when no samples are requested.

        Returns:
            None. Stores the evaluator order, launch schedule and workspace layout.

        Raises:
            ValueError: If evaluators is empty, devices differ or a recording
                without inertia requests samples or a heterogeneous batch.
        """
        self.evaluators = tuple(evaluators)
        if not self.evaluators:
            raise ValueError("Provide at least one dynamics evaluator")
        self.device = self.evaluators[0].device
        if any(e.device != self.device for e in self.evaluators):
            raise ValueError("All evaluators must use the same device")
        if not include_inertia and (retain_kinematics or not self._dense):
            raise ValueError("Force recordings require a dense batch without samples")
        self.include_inertia = include_inertia
        shapes, counts = [], []
        for evaluator in self.evaluators:
            buffers, work = evaluator._recording_layout(include_inertia)
            shapes.append(buffers)
            if nodes_only:
                # Sampling requires the node Jacobians, but no acceleration,
                # mass action or generalized force projection.
                last = _STAGES.index(_transport_chain) + 1
                work = (*work[:last], *((0,) * (len(work) - last)))
            counts.append(work)
        self.schedule = RecordedSchedule(
            _RecordedDynamicsData,
            _CPU_KERNELS if self.device.is_cpu else _KERNELS,
            counts,
            [row.values() for row in shapes],
            device=self.device,
        )

        self.parameter_names = (
            "segment_lengths",
            "link_basis_z1_values",
            "link_basis_z2_values",
            "weighted_masses",
        )
        self.defaults = [
            tuple(e.arrays[name] for name in self.parameter_names)
            for e in self.evaluators
        ]
        arena = self.schedule.arena()
        inputs, frames = [], []
        outputs = ("inertia", "coriolis", "gravity_force")
        rows, self._output_views = arena.allocate_rows(
            shapes,
            dense_fields=outputs if self._dense else (),
        )
        for e, defaults, buffers in zip(
            self.evaluators, self.defaults, rows, strict=True
        ):
            q = wp.empty(
                (1, e.internal + (7 if e.floating else 0)),
                dtype=wp.float64,
                device=self.device,
            )
            v = wp.empty((1, e.velocities), dtype=wp.float64, device=self.device)
            physical = [recorded_placeholder(x) for x in defaults]
            inputs.extend((q, v, *physical))
            operands = {
                **e.arrays,
                **dict(zip(self.parameter_names, physical, strict=True)),
            }
            frames.append(e._frame(q, v, operands, buffers))
        if self._dense:
            outputs = ()
        if retain_kinematics:
            outputs += ("jac", "joint.adjoint", "cell.adjoint")
        self.layout = RecordedLayout(frames, inputs, arena, outputs)

    def evaluate(self, q, v, *, parameters=None, output_references=False):
        """Record spatial dynamics with a shared launch schedule.

        Args:
            q (Sequence[wp.array]): Sequence of one-row configuration arrays, in evaluator order.
            v (Sequence[wp.array]): Sequence of one-row velocity arrays, in evaluator order.
            parameters: Sequence of prepared operand bundles or None entries. None
                for the sequence uses all authored operands.
            output_references (bool): Return buffer references for the next packed stage.
                The default returns Warp arrays.

        Returns:
            A heterogeneous batch returns one (inertia, bias, gravity) tuple
            per rod, followed within each tuple by any retained node arrays.
            With output_references, entries are bindings to the recorded arrays.
            A dense batch returns a tuple of batched terms and the retained
            histories. Its inertia entry is None when omitted.

        Raises:
            ValueError: If sequence lengths or any rod's input shape, precision or
                device are invalid.
        """
        parameters = [None] * len(self.evaluators) if parameters is None else parameters
        inputs = []
        for qi, vi, p, defaults in zip(q, v, parameters, self.defaults, strict=True):
            physical = defaults if p is None else p.bindings(self.parameter_names)
            inputs.extend((qi, vi, *physical))
        if self._dense:
            descriptors, terms, histories = self.layout.bind_dense(
                inputs, self._output_views
            )
            if not self.include_inertia:
                terms = (None, *terms[1:])
            outputs = terms, histories
        else:
            descriptors, outputs = self.layout.bind(
                inputs, output_references=output_references
            )
        self.schedule.launch_descriptors(descriptors)
        return outputs


class DenseDynamicsBatch(RecordedDynamicsBatch):
    """Return batched dynamics arrays and optional per-rod history for WarpEvaluator."""

    _dense = True

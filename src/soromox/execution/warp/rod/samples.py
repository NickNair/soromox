# ruff: noqa: SIM109, UP018
"""Pose and Jacobian operations for material samples along a spatial rod."""

from __future__ import annotations

import warp as wp

from soromox.execution.warp.common.lie_algebra.jacobian_coefficients import (
    spatial_left_jacobian_coefficients,
)
from soromox.execution.warp.common.magnus import magnus_jacobian_action
from soromox.execution.warp.common.se3 import (
    Vec6d,
    _ad_action,
    _adjoint_inverse_action,
    _exponential_transform,
    _forward_coefficients,
    _left_action,
    _translation,
)

from . import jets
from .basis import BASIS_FAMILY_FOURIER, _basis_slot_value
from .strain import (
    RodStrainData,
    strain_column,
    strain_value,
)

SPATIAL_DIM = 6


@wp.func
def _relative_pose_from_inverse_adjoint(
    adjoint: wp.array2d[wp.float64], base_row: int
) -> wp.mat44d:
    """Reconstruct one relative SE(3) pose from its inverse adjoint.

    Args:
        adjoint: Flattened inverse-adjoint matrix storage.
        base_row: First row of the selected six-by-six operator.

    Returns:
        Relative homogeneous transform represented by the operator.
    """

    result = wp.mat44d()
    for row in range(3):
        for column in range(3):
            result[row, column] = adjoint[base_row + column, row]
    p_hat = wp.mat33d()
    for row in range(3):
        for column in range(3):
            value = wp.float64(0.0)
            for k in range(3):
                value -= result[row, k] * adjoint[base_row + 3 + k, column]
            p_hat[row, column] = value
    result[0, 3] = p_hat[2, 1]
    result[1, 3] = p_hat[0, 2]
    result[2, 3] = p_hat[1, 0]
    result[3, 3] = wp.float64(1.0)
    return result


@wp.func
def _load_node_pose(node_pose: wp.array2d[wp.float64], node_item: int) -> wp.mat44d:
    """Load one homogeneous transform from flattened node storage.

    Args:
        node_pose: Flattened node-pose workspace.
        node_item: Selected node index.

    Returns:
        Four-by-four homogeneous transform at the node.
    """

    result = wp.mat44d()
    for row in range(4):
        for column in range(4):
            result[row, column] = node_pose[node_item * 4 + row, column]
    return result


@wp.func
def _store_node_pose(
    node_pose: wp.array2d[wp.float64], node_item: int, value: wp.mat44d
):
    """Store one homogeneous transform in flattened node storage.

    Args:
        node_pose: Flattened node-pose workspace.
        node_item: Destination node index.
        value: Four-by-four homogeneous transform to store.

    Returns:
        None. ``node_pose`` is updated in place.
    """

    for row in range(4):
        for column in range(4):
            node_pose[node_item * 4 + row, column] = value[row, column]


@wp.func
def _basis_width(
    basis_family: int,
    active_params: wp.array2d[wp.float64],
    order_params: wp.array2d[wp.float64],
    segment: int,
    row: int,
) -> int:
    """Return the padded coordinate width of one strain row.

    Args:
        basis_family: Integer basis-family identifier.
        active_params: Per-segment row activation parameters.
        order_params: Per-segment row basis orders.
        segment: Selected segment index.
        row: Selected spatial strain row.

    Returns:
        Number of local basis columns occupied by the row.
    """

    active = int(active_params[segment, row])
    order = int(order_params[segment, row])
    if basis_family == BASIS_FAMILY_FOURIER:
        return active * (2 * order + 1)
    return active * (order + 1)


@wp.func
def _basis_column_value(
    basis_type_index: wp.array[wp.int32],
    active_params: wp.array2d[wp.float64],
    order_params: wp.array2d[wp.float64],
    basis_rows: wp.array2d[wp.int32],
    segment_lengths: wp.array[wp.float64],
    scale_rotations: int,
    segment: int,
    column: int,
    s_normalized: wp.float64,
) -> wp.float64:
    """Evaluate one padded rod basis column.

    Args:
        basis_type_index: Basis-family identifier for every segment.
        active_params: Per-segment row activation parameters.
        order_params: Per-segment row basis orders.
        basis_rows: Spatial row occupied by each local column.
        segment_lengths: Physical link lengths.
        scale_rotations: Whether angular rows are divided by link length.
        segment: Selected segment index.
        column: Selected padded local basis column.
        s_normalized: Normalized segment coordinate.

    Returns:
        Scalar value of the requested sparse basis column.
    """

    value = _unscaled_column(
        basis_type_index,
        active_params,
        order_params,
        basis_rows,
        segment,
        column,
        s_normalized,
    )
    row = basis_rows[segment, column]
    if scale_rotations != 0 and row >= 0 and row < 3:
        value /= segment_lengths[segment]
    return value


@wp.func
def _unscaled_column(
    basis_type_index: wp.array[wp.int32],
    active_params: wp.array2d[wp.float64],
    order_params: wp.array2d[wp.float64],
    basis_rows: wp.array2d[wp.int32],
    segment: int,
    column: int,
    s_normalized: wp.float64,
) -> wp.float64:
    """Resolve the basis slot before applying any physical length scale.

    Args:
        basis_type_index: Basis family for each segment.
        active_params: Active strain components per segment.
        order_params: Basis orders for each strain component.
        basis_rows: Spatial component occupied by each local column.
        segment: Selected segment index.
        column: Padded local basis column.
        s_normalized: Normalized segment coordinate.

    Returns:
        Unscaled basis value or zero for a padding column.
    """
    row = basis_rows[segment, column]
    if row < 0:
        return wp.float64(0.0)
    basis_family = basis_type_index[segment]
    offset = int(0)
    previous_row = int(0)
    while previous_row < row:
        offset += _basis_width(
            basis_family, active_params, order_params, segment, previous_row
        )
        previous_row += 1
    slot = column - offset
    value = _basis_slot_value(
        basis_family, s_normalized, int(order_params[segment, row]), slot
    )
    return value


@wp.func
def write_sample_jacobian(
    strain: RodStrainData,
    q_internal: wp.array2d[wp.float64],
    environment: int,
    sample: int,
    segment: int,
    node_item: int,
    s_normalized_base: wp.float64,
    width: wp.float64,
    ds: wp.float64,
    magnus: Vec6d,
    xi1: Vec6d,
    xi2: Vec6d,
    pose: wp.mat44d,
    link_global_to_local: wp.array2d[wp.int32],
    link_basis_rows: wp.array2d[wp.int32],
    segment_lengths: wp.array[wp.float64],
    basis_type_index: wp.array[wp.int32],
    basis_active_params: wp.array2d[wp.float64],
    basis_order_params: wp.array2d[wp.float64],
    magnus_points: wp.array[wp.float64],
    scale_rotations_array: wp.array[wp.int32],
    constant_strain: bool,
    column_start: int,
    column_stride: int,
    node_jacobian: wp.array2d[wp.float64],
    jacobians: wp.array4d[wp.float64],
):
    """Write one spatial inertial Jacobian from a partial-cell state.

    Args:
        strain: Native strain descriptor used to evaluate configuration-dependent samples.
        q_internal: Batched internal configuration coordinates in native execution order.
        environment: Environment index.
        sample: Backbone-sample index.
        segment: Segment owning the sample.
        node_item: Flattened boundary-state index.
        s_normalized_base: Normalized coordinate at the active cell base.
        width: Normalized partial-cell width.
        ds: Physical partial-cell width.
        magnus: Partial-cell Magnus vector.
        xi1: Strain at the first partial-cell Magnus node.
        xi2: Strain at the second partial-cell Magnus node.
        pose: Absolute SE(3) pose at the sample.
        link_global_to_local: Active-to-local link-coordinate map.
        link_basis_rows: Spatial row occupied by each local basis column.
        segment_lengths: Physical link lengths.
        basis_type_index: Basis-family index for every segment.
        basis_active_params: Per-row basis activation parameters.
        basis_order_params: Per-row basis-order parameters.
        magnus_points: Two normalized Gauss points within a partial cell.
        scale_rotations_array: One-entry rotational-basis scaling flag.
        constant_strain: Use the constant basis and omit commutators.
        column_start: First Jacobian column assigned to the current thread.
        column_stride: Stride between successive columns on this thread.
        node_jacobian: Precomputed flattened boundary body Jacobians.
        jacobians: Caller-owned inertial-Jacobian output.

    Returns:
        None. One Jacobian output slice is written in place.
    """

    omega = wp.vec3d(magnus[0], magnus[1], magnus[2])
    linear = wp.vec3d(magnus[3], magnus[4], magnus[5])
    angle_sq = wp.dot(omega, omega)
    coefficients = spatial_left_jacobian_coefficients(angle_sq)
    exponential_coefficients = _forward_coefficients(angle_sq)
    translation = _translation(omega, linear, exponential_coefficients)
    alpha = ds * wp.float64(0.5)
    commutator_coefficient = wp.sqrt(wp.float64(3.0)) * ds * ds / wp.float64(12.0)
    x1 = s_normalized_base + magnus_points[0] * width
    x2 = s_normalized_base + magnus_points[1] * width
    # Retained floating histories also contain the six base velocity columns.
    base_columns = node_jacobian.shape[1] - jacobians.shape[3]
    for column in range(column_start, jacobians.shape[3], column_stride):
        tangent = Vec6d()
        local = link_global_to_local[segment, column]
        if local >= 0:
            if constant_strain:
                row_index = link_basis_rows[segment, local]
                direction = Vec6d()
                scale = ds
                if row_index < 3 and scale_rotations_array[0] != 0:
                    scale = ds / segment_lengths[segment]
                direction[row_index] = scale
                tangent = _left_action(magnus, direction, coefficients)
            elif strain.kinds.shape[0] > 0:
                basis_z1 = strain_column(
                    strain,
                    segment,
                    x1,
                    q_internal,
                    environment,
                    local,
                    segment_lengths[segment],
                )
                basis_z2 = strain_column(
                    strain,
                    segment,
                    x2,
                    q_internal,
                    environment,
                    local,
                    segment_lengths[segment],
                )
                magnus_basis = magnus_jacobian_action(
                    xi1, xi2, basis_z1, basis_z2, alpha, commutator_coefficient
                )
                tangent = _left_action(magnus, magnus_basis, coefficients)
            else:
                basis_row = link_basis_rows[segment, local]
                if basis_row >= 0:
                    value_z1 = _basis_column_value(
                        basis_type_index,
                        basis_active_params,
                        basis_order_params,
                        link_basis_rows,
                        segment_lengths,
                        scale_rotations_array[0],
                        segment,
                        local,
                        x1,
                    )
                    value_z2 = _basis_column_value(
                        basis_type_index,
                        basis_active_params,
                        basis_order_params,
                        link_basis_rows,
                        segment_lengths,
                        scale_rotations_array[0],
                        segment,
                        local,
                        x2,
                    )
                    basis_z1 = Vec6d()
                    basis_z2 = Vec6d()
                    basis_z1[basis_row] = value_z1
                    basis_z2[basis_row] = value_z2
                    magnus_basis = magnus_jacobian_action(
                        xi1, xi2, basis_z1, basis_z2, alpha, commutator_coefficient
                    )
                    tangent = _left_action(magnus, magnus_basis, coefficients)
        source = Vec6d()
        for k in range(SPATIAL_DIM):
            source[k] = (
                node_jacobian[node_item * SPATIAL_DIM + k, base_columns + column]
                + tangent[k]
            )
        body = _adjoint_inverse_action(
            omega,
            translation,
            angle_sq,
            exponential_coefficients,
            source,
        )
        for row in range(SPATIAL_DIM):
            local_row = row if row < 3 else row - 3
            offset = 0 if row < 3 else 3
            output = wp.float64(0.0)
            for k in range(3):
                output += pose[local_row, k] * body[offset + k]
            jacobians[environment, sample, row, column] = output


@wp.func
def segment_start_at(segment_lengths: wp.array[wp.float64], index: int) -> wp.float64:
    """Compute a physical segment boundary from preceding lengths.

    Args:
        segment_lengths: Physical segment lengths [m].
        index: Boundary index, including the terminal boundary.

    Returns:
        Arc length [m] of the boundary.
    """
    value = wp.float64(0.0)
    for j in range(index):
        value += segment_lengths[j]
    return value


@wp.func
def material_sample_at(
    segment_lengths: wp.array[wp.float64],
    segment_starts: wp.array[wp.float64],
    segment: int,
    fraction: wp.float64,
) -> wp.float64:
    """Map one fixed material coordinate to its current physical abscissa.

    Args:
        segment_lengths: Physical segment lengths [m].
        segment_starts: Cumulative segment boundaries [m].
        segment: Fixed segment identity.
        fraction: Normalized material coordinate in that segment.

    Returns:
        Physical sample position [m].
    """
    return segment_starts[segment] + fraction * segment_lengths[segment]


@wp.func
def _sample_interval(s: wp.float64, starts: wp.array[wp.float64], count: int):
    """Find the clamped segment index for a material sample.

    Args:
        s: Physical sample abscissa [m].
        starts: Cumulative segment starts, including the terminal boundary.
        count: Number of segments.

    Returns:
        Segment index. Derivatives apply within a segment.
    """
    segment = int(0)
    for i in range(count + 1):
        if s > starts[i]:
            segment = i
    return wp.max(0, wp.min(segment, count - 1))


@wp.func
def _sample_cell(
    s_normalized: wp.float64, points: wp.array2d[wp.float64], segment: int, count: int
):
    """Find the clamped integration cell of a normalized material coordinate.

    Args:
        s_normalized: Normalized coordinate in the segment.
        points: Per-segment normalized integration boundaries.
        segment: Selected segment index.
        count: Number of integration cells.

    Returns:
        Cell index. Derivatives apply within a cell.
    """
    cell = int(0)
    for i in range(count + 1):
        if s_normalized >= points[segment, i]:
            cell = i
    return wp.max(0, wp.min(cell, count - 1))


@wp.struct
class RodSamplesData:
    """Material points, rod state and buffers for spatial poses and Jacobians.

    Keep the arrays alive for every launch and captured graph. Homogeneous kernels receive this struct
    directly with batched fields spanning E worlds and shared structural fields.
    Packed kernels select it from a device array with E = 1 per descriptor; each
    descriptor may have its own structural dimensions and parameter values.

    Attributes:
        num_cells_array: One-entry array containing the padded cell count.
        segment_lengths: Physical link lengths.
        segment_starts: Cumulative link-start positions.
        integration_points: Normalized cell-boundary coordinates.
        magnus_points: Two normalized Gauss points within a partial cell.
        link_local_to_global: Padded local-to-active link-coordinate map.
        link_global_to_local: Active-to-local link-coordinate map.
        link_basis_rows: Spatial row occupied by every local basis column.
        link_constant_strain: INT32 flags for constant strain, one per segment.
        link_reference_z1: Reference strain at first Magnus nodes.
        link_reference_z2: Reference strain at second Magnus nodes.
        basis_type_index: Basis-family index for every segment.
        basis_active_params: Per-row basis activation parameters.
        basis_order_params: Per-row basis-order parameters.
        scale_rotations_array: One-entry rotational-basis scaling flag.
        strain: Native strain descriptor for configuration-dependent samples.
        epsilons: Exponential and tangent thresholds.
        q_internal: Batched internal configurations ``(E, D)``.
        s: Per-environment abscissae with shape ``(E, N)``.
        node_pose: Precomputed flattened node poses.
        node_jacobian: Precomputed flattened boundary body Jacobians.
        poses: Caller-owned SE(3) pose output.
        jacobians: Caller-owned inertial-Jacobian output.
    """

    num_cells_array: wp.array[wp.int32]
    segment_lengths: wp.array[wp.float64]
    segment_starts: wp.array[wp.float64]
    integration_points: wp.array2d[wp.float64]
    magnus_points: wp.array[wp.float64]

    link_local_to_global: wp.array2d[wp.int32]
    link_global_to_local: wp.array2d[wp.int32]
    link_basis_rows: wp.array2d[wp.int32]
    link_constant_strain: wp.array[wp.int32]
    link_reference_z1: wp.array2d[wp.float64]
    link_reference_z2: wp.array2d[wp.float64]
    basis_type_index: wp.array[wp.int32]
    basis_active_params: wp.array2d[wp.float64]
    basis_order_params: wp.array2d[wp.float64]
    scale_rotations_array: wp.array[wp.int32]
    strain: RodStrainData
    epsilons: wp.array[wp.float64]

    q_internal: wp.array2d[wp.float64]
    s: wp.array2d[wp.float64]
    node_pose: wp.array2d[wp.float64]
    node_jacobian: wp.array2d[wp.float64]

    poses: wp.array4d[wp.float64]
    jacobians: wp.array4d[wp.float64]


@wp.func
def _sample_strain_at(
    data: RodSamplesData, environment: int, segment: int, s_normalized: wp.float64
) -> Vec6d:
    """Evaluate the strain increment at a Magnus point.

    Args:
        data: Model and configuration arrays for the sample.
        environment: Configuration row.
        segment: Segment containing the sample.
        s_normalized: Normalized position in the segment.

    Returns:
        Six strain components relative to the reference strain.
    """
    if data.strain.kinds.shape[0] > 0:
        return strain_value(
            data.strain,
            segment,
            s_normalized,
            data.q_internal,
            environment,
            data.segment_lengths[segment],
        )
    result = Vec6d()
    for local in range(data.link_local_to_global.shape[1]):
        global_index = data.link_local_to_global[segment, local]
        row = data.link_basis_rows[segment, local]
        if global_index >= 0 and row >= 0:
            value = _basis_column_value(
                data.basis_type_index,
                data.basis_active_params,
                data.basis_order_params,
                data.link_basis_rows,
                data.segment_lengths,
                data.scale_rotations_array[0],
                segment,
                local,
                s_normalized,
            )
            result[row] += value * data.q_internal[environment, global_index]
    return result


@wp.func
def sample_cell_at(
    data: RodSamplesData,
    environment: int,
    sample: int,
    segment: int,
    cell: int,
    s_normalized: wp.float64,
    column_start: int,
    column_stride: int,
):
    """Evaluate the requested material outputs at a known cell coordinate.

    Args:
        data: Geometry, node history and output buffers.
        environment: Batch row.
        sample: Output sample index.
        segment: Segment containing the material point.
        cell: Cell containing the point within the segment.
        s_normalized: Material fraction of the current segment length.
        column_start: First Jacobian column for this thread. The thread starting at zero writes the pose.
        column_stride: Step between columns, equal to the number of threads per sample.

    Returns:
        None. Writes the pose and, when requested, its inertial Jacobian.
    """
    num_segments = data.segment_lengths.shape[0]
    num_cells = data.num_cells_array[0]
    length = data.segment_lengths[segment]
    s_normalized_base = data.integration_points[segment, cell]
    width = s_normalized - s_normalized_base
    ds = width * length
    node_item = (environment * num_segments + segment) * (num_cells + 1) + cell
    base_pose = _load_node_pose(data.node_pose, node_item)
    reference_item = segment * num_cells + cell
    xi1 = Vec6d()
    xi2 = Vec6d()
    magnus = Vec6d()
    constant_strain = data.link_constant_strain[segment] != 0
    if constant_strain:
        # Lie brackets of identical strains vanish, including their total derivative.
        xi1 = _sample_strain_at(data, environment, segment, s_normalized_base)
        for row in range(SPATIAL_DIM):
            xi1[row] += data.link_reference_z1[reference_item, row]
        magnus = ds * xi1
    else:
        xi1 = _sample_strain_at(
            data,
            environment,
            segment,
            s_normalized_base + data.magnus_points[0] * width,
        )
        xi2 = _sample_strain_at(
            data,
            environment,
            segment,
            s_normalized_base + data.magnus_points[1] * width,
        )
        for row in range(SPATIAL_DIM):
            xi1[row] += data.link_reference_z1[reference_item, row]
            xi2[row] += data.link_reference_z2[reference_item, row]
        commutator_coefficient = wp.sqrt(wp.float64(3.0)) * ds * ds / wp.float64(12.0)
        magnus = ds * wp.float64(0.5) * (
            xi1 + xi2
        ) + commutator_coefficient * _ad_action(xi1, xi2)
    relative = _exponential_transform(magnus)
    pose = base_pose * relative
    if column_start == 0 and data.poses.shape[3] > 0:
        for row in range(4):
            for column in range(4):
                data.poses[environment, sample, row, column] = pose[row, column]
    if data.jacobians.shape[3] > 0:
        write_sample_jacobian(
            data.strain,
            data.q_internal,
            environment,
            sample,
            segment,
            node_item,
            s_normalized_base,
            width,
            ds,
            magnus,
            xi1,
            xi2,
            pose,
            data.link_global_to_local,
            data.link_basis_rows,
            data.segment_lengths,
            data.basis_type_index,
            data.basis_active_params,
            data.basis_order_params,
            data.magnus_points,
            data.scale_rotations_array,
            constant_strain,
            column_start,
            column_stride,
            data.node_jacobian,
            data.jacobians,
        )


@wp.func
def rod_samples_at(data: RodSamplesData, environment: int, sample: int):
    """Write the pose and inertial Jacobian at one material sample.

    Args:
        data: Model, node states and output arrays for the selected batch.
        environment: Configuration row. Packed descriptors use row zero.
        sample: Sample index within that row.

    Returns:
        None. Writes the sample pose and inertial Jacobian to the output arrays.
    """
    num_segments = data.segment_lengths.shape[0]
    num_cells = data.num_cells_array[0]
    s = data.s[environment, sample]
    segment = _sample_interval(s, data.segment_starts, num_segments)
    length = data.segment_lengths[segment]
    s_normalized = wp.float64(0.0)
    if wp.abs(length) >= data.epsilons[0]:
        s_normalized = wp.clamp(
            (s - data.segment_starts[segment]) / length,
            wp.float64(0.0),
            wp.float64(1.0),
        )
    cell = _sample_cell(s_normalized, data.integration_points, segment, num_cells)
    sample_cell_at(data, environment, sample, segment, cell, s_normalized, 0, 1)


@wp.struct
class _DirectionalSamples:
    """Fixed material locations and sampling constants for a spatial rod.

    Attributes:
        sample_segments: Segment index of each sample.
        sample_cells: Cell containing each sample.
        sample_fractions: Normalized distance within the segment.
        base_transform: Transform of the mounted base.
        integration_points: Normalized integration nodes per segment.
        magnus_points: Two Magnus quadrature fractions.
        basis_type_index: Basis family for each segment.
        basis_active_params: Active component flags for each segment.
        basis_order_params: Polynomial orders for each active component.
        scale_rotations_array: Whether to scale angular basis functions by length.
    """

    sample_segments: wp.array[wp.int32]
    sample_cells: wp.array[wp.int32]
    sample_fractions: wp.array[wp.float64]
    base_transform: wp.array2d[wp.float64]
    integration_points: wp.array2d[wp.float64]
    magnus_points: wp.array[wp.float64]
    basis_type_index: wp.array[wp.int32]
    basis_active_params: wp.array2d[wp.float64]
    basis_order_params: wp.array2d[wp.float64]
    scale_rotations_array: wp.array[wp.int32]


@wp.func
def _directional_strain_at(
    model: jets.RodJetData,
    samples: _DirectionalSamples,
    q: wp.array2d[jets.J.scalar],
    environment: int,
    segment: int,
    fraction: wp.float64,
    column: int,
):
    """Evaluate a basis at a partial cell's quadrature point.

    Args:
        model: Geometry and strain data.
        samples: Material locations and basis metadata.
        q: Configuration Jets by environment.
        environment: Configuration row.
        segment: Segment index.
        fraction: Normalized arc length in the segment.
        column: Velocity column including the optional base.

    Returns:
        Strain increment and the selected coordinate derivative.
    """
    x, b = jets.SpatialVectorJet(), jets.SpatialVectorJet()
    base = 6 if model.floating else 0
    offset = 7 if model.floating else 0
    if model.strain.kinds.shape[0] > 0:
        return jets.strain_pair(
            model.strain,
            model.link_local_to_global,
            q,
            segment,
            fraction,
            model.segment_lengths[segment],
            column,
            environment,
            base,
        )
    else:
        for local in range(model.link_local_to_global.shape[1]):
            i = model.link_local_to_global[segment, local]
            r = model.link_basis_rows[segment, local]
            if i >= 0 and r >= 0:
                value = _unscaled_column(
                    samples.basis_type_index,
                    samples.basis_active_params,
                    samples.basis_order_params,
                    model.link_basis_rows,
                    segment,
                    local,
                    fraction,
                )
                scaled = jets.J.constant(value)
                if r < 3 and samples.scale_rotations_array[0] != 0:
                    scaled = scaled / model.segment_lengths[segment]
                x = jets.accumulate(x, r, q[environment, offset + i] * scaled)
                if base + i == column:
                    b = jets.accumulate(b, r, scaled)
    return x, b


@wp.func
def _directional_sample_cell(
    model: jets.RodJetData,
    samples: _DirectionalSamples,
    q: wp.array2d[jets.J.scalar],
    environment: int,
    sample: int,
    column: int,
):
    """Integrate the part of the last cell preceding a material sample.

    Args:
        model: Geometry and strain data.
        samples: Material locations and basis metadata.
        q: Configuration Jets by environment.
        environment: Configuration row.
        sample: Material sample index.
        column: Velocity column including the optional base.

    Returns:
        Partial Magnus increment and the selected coordinate derivative.
    """
    segment, cell = samples.sample_segments[sample], samples.sample_cells[sample]
    start = samples.integration_points[segment, cell]
    width = samples.sample_fractions[sample] - start
    h = model.segment_lengths[segment] * width
    x, b = _directional_strain_at(
        model,
        samples,
        q,
        environment,
        segment,
        start + samples.magnus_points[0] * width,
        column,
    )
    y, g = _directional_strain_at(
        model,
        samples,
        q,
        environment,
        segment,
        start + samples.magnus_points[1] * width,
        column,
    )
    for r in range(6):
        x = jets.accumulate(
            x,
            r,
            jets.J.constant(model.link_reference_z1[segment * model.cells + cell, r]),
        )
        y = jets.accumulate(
            y,
            r,
            jets.J.constant(model.link_reference_z2[segment * model.cells + cell, r]),
        )
    if model.link_constant_strain[segment] != 0:
        return jets.scale(x, h), jets.scale(b, h)
    k = wp.sqrt(wp.float64(3.0)) * h * h / wp.float64(12.0)
    a = h * wp.float64(0.5)
    return jets.add(
        jets.scale(jets.add(x, y), a), jets.scale(jets.bracket(x, y), k)
    ), jets.add(
        jets.scale(jets.add(b, g), a),
        jets.scale(jets.add(jets.bracket(x, g), jets.bracket(b, y)), k),
    )


@wp.func
def sample_column_jvp(
    model: jets.RodJetData,
    samples: _DirectionalSamples,
    q: wp.array2d[jets.J.scalar],
    poses: wp.array4d[wp.float64],
    jacobians: wp.array4d[wp.float64],
    d_poses: wp.array4d[wp.float64],
    d_jacobians: wp.array4d[wp.float64],
    environment: int,
    sample: int,
    coordinate: int,
):
    """Transport one directional body column to a fixed material sample."""
    root = wp.mat33d()
    for r in range(3):
        for j in range(3):
            root[r, j] = samples.base_transform[r, j]
    rot = jets.J.constant_quat(wp.quat_from_matrix(root))
    pos = jets.J.constant_vec3(
        wp.vec3d(
            samples.base_transform[0, 3],
            samples.base_transform[1, 3],
            samples.base_transform[2, 3],
        )
    )
    origin = jets.J.constant_vec3(wp.vec3d())
    if model.floating:
        base = wp.normalize(
            jets.J.make_quat(
                q[environment, 0],
                q[environment, 1],
                q[environment, 2],
                q[environment, 3],
            )
        )
        origin = jets.J.make_vec3(
            q[environment, 4], q[environment, 5], q[environment, 6]
        )
        pos = origin + wp.quat_rotate(base, pos)
        rot = base * rot
    y = jets.SpatialVectorJet()
    last = (
        samples.sample_segments[sample] * (model.cells + 1)
        + samples.sample_cells[sample]
        + 1
    )
    for node in range(last + 1):
        segment = node // (model.cells + 1)
        cell = node % (model.cells + 1) - 1
        x, b = jets.SpatialVectorJet(), jets.SpatialVectorJet()
        if node == last:
            x, b = _directional_sample_cell(
                model, samples, q, environment, sample, coordinate
            )
        else:
            x, rate, bias, b = jets.increment(
                model, segment, cell, coordinate, q, q, environment
            )
        rot = rot * jets.J.exp_map(x.w)
        # The right Jacobian applied to pure translation gives the shift
        # in child axes. The same transport advances a body Jacobian column.
        shift, unused = jets.transport(
            x,
            jets.SpatialVectorJet(),
            jets.SpatialVectorJet(jets.SpatialVectorJet().w, x.u),
            jets.SpatialVectorJet(),
            jets.SpatialVectorJet(),
            jets.SpatialVectorJet(),
            False,
        )
        pos = pos + wp.quat_rotate(rot, shift.u)
        y, unused2 = jets.transport(
            x,
            jets.SpatialVectorJet(),
            b,
            jets.SpatialVectorJet(),
            y,
            jets.SpatialVectorJet(),
            False,
        )
    result = jets.SpatialVectorJet(wp.quat_rotate(rot, y.w), wp.quat_rotate(rot, y.u))
    if model.floating and coordinate < 6:
        axis = jets.accumulate(
            jets.SpatialVectorJet(), coordinate, jets.J.constant(wp.float64(1.0))
        )
        result = jets.SpatialVectorJet(axis.w, axis.u + wp.cross(axis.w, pos - origin))
    for r in range(6):
        entry = jets.component(result, r)
        jacobians[environment, sample, r, coordinate] = entry.value
        d_jacobians[environment, sample, r, coordinate] = entry.grad[0]
    if coordinate == 0:
        for j in range(4):
            column = pos
            if j < 3:
                unit = wp.vec3d()
                unit[j] = wp.float64(1.0)
                column = wp.quat_rotate(rot, unit)
            for r in range(3):
                value = column[r]
                poses[environment, sample, r, j] = value.value
                d_poses[environment, sample, r, j] = value.grad[0]
            poses[environment, sample, 3, j] = wp.float64(int(j == 3))
            d_poses[environment, sample, 3, j] = wp.float64(0.0)


@wp.kernel(enable_backward=False, module="unique", module_options={"max_unroll": 1})
def _sample_jvp(
    model: jets.RodJetData,
    samples: _DirectionalSamples,
    q: wp.array2d[jets.J.scalar],
    poses: wp.array4d[wp.float64],
    jacobians: wp.array4d[wp.float64],
    d_poses: wp.array4d[wp.float64],
    d_jacobians: wp.array4d[wp.float64],
):
    """Transport a body column to a sample, rotating the result into world axes.

    Args:
        model: Geometry and strain data.
        samples: Material locations and basis metadata.
        q: Configuration Jets by environment.
        poses: Destination world transforms.
        jacobians: Destination geometric Jacobians.
        d_poses: Directional world transforms.
        d_jacobians: Directional geometric Jacobians.

    Returns:
        None. Writes each world transform and Jacobian and its variation.
    """
    environment, sample, coordinate = wp.tid()
    sample_column_jvp(
        model,
        samples,
        q,
        poses,
        jacobians,
        d_poses,
        d_jacobians,
        environment,
        sample,
        coordinate,
    )


def directional_samples(sampler):
    """Bind the fixed locations and basis metadata for a single rod."""
    samples = _DirectionalSamples()
    for name in _DirectionalSamples.vars:
        setattr(
            samples,
            name,
            sampler.constants[name]
            if name in sampler.constants
            else getattr(sampler, name),
        )
    return samples


def launch_kinematics_jvp(sampler, q, dq, outputs, tangents, parameters):
    """Bind fixed material locations and launch one thread per sample column.

    Args:
        sampler: Prepared material sampler for one spatial model.
        q: FP64 configurations.
        dq: Configuration directions.
        outputs: Destination poses and Jacobians.
        tangents: Destination variations of the same arrays.
        parameters: Optional physical operands for the model.

    Returns:
        None. Writes both result bundles.
    """
    model = jets.model_data(sampler.dynamics, parameters)
    samples = directional_samples(sampler)
    wp.launch(
        _sample_jvp,
        (q.shape[0], sampler.num_samples, sampler.dynamics.velocities),
        [model, samples, jets.seeded(q, dq), *outputs, *tangents],
        device=q.device,
    )

# ruff: noqa: UP018
"""Spatial integration cell operations used by forward and recorded rod dynamics."""

from __future__ import annotations

import warp as wp

from soromox.execution.warp.common.lie_algebra.jacobian_coefficients import (
    spatial_left_jacobian_coefficients,
    spatial_left_jacobian_derivatives,
)
from soromox.execution.warp.common.se3 import (
    Vec6d,
    _ad_action,
    _adjoint_inverse_action,
    _adjoint_inverse_entry,
    _forward_coefficients,
    _left_action,
    _left_total_derivative_action,
    _translation,
)
from soromox.execution.warp.rod.strain import (
    RodStrainData,
    StrainSample,
    strain_column,
    strain_sample,
)

SPATIAL_DIM = 6


@wp.func
def _load_sparse_column(
    values: wp.array2d[wp.float64],
    rows: wp.array2d[wp.int32],
    cell_item: int,
    segment: int,
    column: int,
) -> Vec6d:
    """Load one sparse spatial basis column.

    Args:
        values: Nonzero basis values for every cell and local column.
        rows: Spatial row occupied by each segment-local column.
        cell_item: Flattened segment-cell row in ``values``.
        segment: Segment row in ``rows``.
        column: Padded local basis-column index.

    Returns:
        Six-dimensional column with at most one nonzero entry.
    """
    result = Vec6d()
    row = rows[segment, column]
    if row >= 0:
        result[row] = values[cell_item, column]
    return result


@wp.func
def _dynamic_strain(
    basis_values: wp.array2d[wp.float64],
    basis_rows: wp.array2d[wp.int32],
    reference: wp.array2d[wp.float64],
    coordinates: wp.array2d[wp.float64],
    cell_item: int,
    segment: int,
    coordinate_item: int,
) -> Vec6d:
    """Assemble spatially varying strain at one integration cell endpoint.

    Args:
        basis_values: Nonzero strain-basis values for every cell.
        basis_rows: Spatial row occupied by each segment-local coordinate.
        reference: Reference strains for every flattened cell.
        coordinates: Batched padded segment-local coordinates.
        cell_item: Flattened segment-cell index.
        segment: Segment containing the cell.
        coordinate_item: Flattened environment-segment coordinate row.

    Returns:
        Six-dimensional strain at the selected cell endpoint.
    """
    value = Vec6d(
        reference[cell_item, 0],
        reference[cell_item, 1],
        reference[cell_item, 2],
        reference[cell_item, 3],
        reference[cell_item, 4],
        reference[cell_item, 5],
    )
    for column in range(coordinates.shape[1]):
        coordinate = coordinates[coordinate_item, column]
        row = basis_rows[segment, column]
        if row >= 0:
            value[row] += basis_values[cell_item, column] * coordinate
    return value


@wp.func
def _dynamic_strain_rate(
    basis_values: wp.array2d[wp.float64],
    basis_rows: wp.array2d[wp.int32],
    velocities: wp.array2d[wp.float64],
    cell_item: int,
    segment: int,
    coordinate_item: int,
) -> Vec6d:
    """Assemble spatially varying strain rate at one cell endpoint.

    Args:
        basis_values: Nonzero strain-basis values for every cell.
        basis_rows: Spatial row occupied by each segment-local coordinate.
        velocities: Batched padded segment-local velocities.
        cell_item: Flattened segment-cell index.
        segment: Segment containing the cell.
        coordinate_item: Flattened environment-segment velocity row.

    Returns:
        Six-dimensional strain rate at the selected cell endpoint.
    """
    value = Vec6d()
    for column in range(velocities.shape[1]):
        velocity = velocities[coordinate_item, column]
        row = basis_rows[segment, column]
        if row >= 0:
            value[row] += basis_values[cell_item, column] * velocity
    return value


# Shared helpers for recorded and configuration-dependent cell evaluation.
# A numeric aggregate keeps all intermediate values differentiable in Warp.
# User structs containing scalar/vector fields do not carry adjoints across calls.
_XI1 = wp.constant(0)
_XI2 = wp.constant(1)
_XID1 = wp.constant(2)
_XID2 = wp.constant(3)
_MAGNUS = wp.constant(4)
_MAGNUS_DOT = wp.constant(5)
_LENGTH = wp.constant(6)
_WIDTH = wp.constant(7)
_ALPHA = wp.constant(8)
_COMMUTATOR = wp.constant(9)
_ANGLE_SQ = wp.constant(10)
_LEFT_COEFFICIENTS = wp.constant(11)
_OMEGA = wp.constant(12)
_EXP_COEFFICIENTS = wp.constant(13)
_TRANSLATION = wp.constant(14)
_CONSTANT_STRAIN = wp.constant(15)
CellKinematics = wp.types.matrix(shape=(16, 6), dtype=wp.float64)


@wp.func
def magnus_jacobian_action(
    xi1: Vec6d,
    xi2: Vec6d,
    direction1: Vec6d,
    direction2: Vec6d,
    alpha: wp.float64,
    commutator_coefficient: wp.float64,
) -> Vec6d:
    """Apply the Jacobian of the Magnus map to strain directions at both nodes.

    The directions may come from a velocity, a perturbation or a basis column.

    Args:
        xi1: Physical strain at the first Magnus node.
        xi2: Physical strain at the second Magnus node.
        direction1: Strain direction at the first node.
        direction2: Strain direction at the second node.
        alpha: Half the physical cell length.
        commutator_coefficient: Magnus commutator coefficient.

    Returns:
        Cell-twist direction.
    """
    return alpha * (direction1 + direction2) + commutator_coefficient * (
        _ad_action(direction1, xi2) + _ad_action(xi1, direction2)
    )


@wp.func
def magnus_hessian_action(
    rate1: Vec6d,
    rate2: Vec6d,
    direction1: Vec6d,
    direction2: Vec6d,
    commutator_coefficient: wp.float64,
) -> Vec6d:
    """Apply the mixed second derivative of the Magnus map in its two strain samples.

    Pairs with ``magnus_jacobian_action``. Only the commutator term contributes,
    so the result is independent of the samples and symmetric in the two
    direction pairs.

    A caller differentiating the cell basis in the coordinates passes the strain
    directions along ``rate`` and ``dq``. That gives ``D(basis)[rate] @ dq``
    only for strain samples affine in the coordinates. For nonlinear samples,
    the caller must also add ``magnus_jacobian_action`` applied to the second
    variations of the samples along ``rate`` and ``dq``.

    Args:
        rate1: First strain direction at the first Magnus node.
        rate2: First strain direction at the second Magnus node.
        direction1: Second strain direction at the first Magnus node.
        direction2: Second strain direction at the second Magnus node.
        commutator_coefficient: Magnus commutator coefficient.

    Returns:
        Second-order cell-twist direction.
    """
    return commutator_coefficient * (
        _ad_action(rate1, direction2) - _ad_action(rate2, direction1)
    )


@wp.func
def cell_kinematics_from_samples(
    xi1: Vec6d,
    xid1: Vec6d,
    xi2: Vec6d,
    xid2: Vec6d,
    length: wp.float64,
    width: wp.float64,
    constant_strain: int,
) -> CellKinematics:
    """Shared Magnus/exponential algebra for sampled strains and their rates.

    Args:
        xi1: Physical strain at the first Magnus node.
        xid1: Strain rate at the first Magnus node.
        xi2: Physical strain at the second Magnus node.
        xid2: Strain rate at the second Magnus node.
        length: Physical reference link length in metres.
        width: Normalized cell width along the reference link.
        constant_strain: Whether constant strain permits the commutator-free cell shortcut.

    Returns:
        Prepared native cell geometry, tangent coefficients, and velocity operands.
    """
    alpha = length * width * wp.float64(0.5)
    commutator_coefficient = (
        wp.sqrt(wp.float64(3.0)) * length * length * width * width / wp.float64(12.0)
    )
    magnus = length * width * xi1
    magnus_dot = length * width * xid1
    if constant_strain == 0:
        magnus = alpha * (xi1 + xi2) + commutator_coefficient * _ad_action(xi1, xi2)
        magnus_dot = magnus_jacobian_action(
            xi1, xi2, xid1, xid2, alpha, commutator_coefficient
        )
    angle_sq = magnus[0] * magnus[0] + magnus[1] * magnus[1] + magnus[2] * magnus[2]
    coefficients = spatial_left_jacobian_coefficients(angle_sq)
    omega = wp.vec3d(magnus[0], magnus[1], magnus[2])
    linear = wp.vec3d(magnus[3], magnus[4], magnus[5])
    exponential_coefficients = _forward_coefficients(angle_sq)
    translation = _translation(omega, linear, exponential_coefficients)
    result = CellKinematics()
    result[_XI1] = xi1
    result[_XI2] = xi2
    result[_XID1] = xid1
    result[_XID2] = xid2
    result[_MAGNUS] = magnus
    result[_MAGNUS_DOT] = magnus_dot
    result[_LENGTH, 0] = wp.float64(length)
    result[_WIDTH, 0] = wp.float64(width)
    result[_ALPHA, 0] = wp.float64(alpha)
    result[_COMMUTATOR, 0] = wp.float64(commutator_coefficient)
    result[_ANGLE_SQ, 0] = wp.float64(angle_sq)
    result[_LEFT_COEFFICIENTS, 0] = coefficients[0]
    result[_LEFT_COEFFICIENTS, 1] = coefficients[1]
    result[_LEFT_COEFFICIENTS, 2] = coefficients[2]
    result[_LEFT_COEFFICIENTS, 3] = coefficients[3]
    result[_OMEGA, 0] = omega[0]
    result[_OMEGA, 1] = omega[1]
    result[_OMEGA, 2] = omega[2]
    result[_EXP_COEFFICIENTS, 0] = exponential_coefficients[0]
    result[_EXP_COEFFICIENTS, 1] = exponential_coefficients[1]
    result[_EXP_COEFFICIENTS, 2] = exponential_coefficients[2]
    result[_TRANSLATION, 0] = translation[0]
    result[_TRANSLATION, 1] = translation[1]
    result[_TRANSLATION, 2] = translation[2]
    result[_CONSTANT_STRAIN, 0] = wp.float64(constant_strain)
    return result


@wp.func
def evaluate_cell_kinematics(
    q_link: wp.array2d[wp.float64],
    v_link: wp.array2d[wp.float64],
    basis_z1: wp.array2d[wp.float64],
    basis_z2: wp.array2d[wp.float64],
    basis_rows: wp.array2d[wp.int32],
    reference_z1: wp.array2d[wp.float64],
    reference_z2: wp.array2d[wp.float64],
    segment_lengths: wp.array[wp.float64],
    cell_widths: wp.array[wp.float64],
    constant_strain: int,
    cell_item: int,
    segment: int,
    coordinate_item: int,
) -> CellKinematics:
    """Compute shared Magnus, exponential and velocity coefficients for one cell.

    Args:
        q_link: Padded segment-local coordinates, indexed by flattened
            environment/segment row.
        v_link: Velocities with the same row and local-column layout as q_link.
        basis_z1: Sparse basis values at first cell endpoints, shaped (cells, local
            columns).
        basis_z2: Sparse basis values at second cell endpoints in the same layout.
        basis_rows: Spatial row per segment/local column; negative entries denote
            padding.
        reference_z1: First-endpoint reference strains (cells, 6).
        reference_z2: Second-endpoint reference strains (cells, 6).
        segment_lengths: Physical segment lengths [m].
        cell_widths: Normalized cell widths, indexed by flattened cell.
        constant_strain: Whether this segment has spatially constant strain.
        cell_item: Flattened segment/cell index.
        segment: Segment index for lengths and basis row mappings.
        coordinate_item: Flattened environment/segment row in local state arrays.

    Returns:
        result (CellKinematics): CellKinematics value containing the local Lie terms; output
            arrays are not modified.
    """
    xi1 = _dynamic_strain(
        basis_z1, basis_rows, reference_z1, q_link, cell_item, segment, coordinate_item
    )
    xid1 = _dynamic_strain_rate(
        basis_z1, basis_rows, v_link, cell_item, segment, coordinate_item
    )
    xi2, xid2 = xi1, xid1
    if constant_strain == 0:
        xi2 = _dynamic_strain(
            basis_z2,
            basis_rows,
            reference_z2,
            q_link,
            cell_item,
            segment,
            coordinate_item,
        )
        xid2 = _dynamic_strain_rate(
            basis_z2, basis_rows, v_link, cell_item, segment, coordinate_item
        )
    return cell_kinematics_from_samples(
        xi1,
        xid1,
        xi2,
        xid2,
        segment_lengths[segment],
        cell_widths[cell_item],
        constant_strain,
    )


@wp.func
def cell_adjoint_entry(state: CellKinematics, row: int, column: int) -> wp.float64:
    """Read one inverse-adjoint entry from shared cell kinematics.

    Args:
        state: CellKinematics computed for the selected cell.
        row: Spatial output row in [0, 6).
        column: Spatial input column in [0, 6).

    Returns:
        result (wp.float64): Scalar entry of the cell's inverse motion adjoint.
    """
    return _adjoint_inverse_entry(
        wp.vec3d(state[_OMEGA, 0], state[_OMEGA, 1], state[_OMEGA, 2]),
        wp.vec3d(
            state[_TRANSLATION, 0], state[_TRANSLATION, 1], state[_TRANSLATION, 2]
        ),
        state[_ANGLE_SQ, 0],
        wp.vec3d(
            state[_EXP_COEFFICIENTS, 0],
            state[_EXP_COEFFICIENTS, 1],
            state[_EXP_COEFFICIENTS, 2],
        ),
        row,
        column,
    )


@wp.func
def cell_tangent_column(
    state: CellKinematics,
    basis_z1: wp.array2d[wp.float64],
    basis_z2: wp.array2d[wp.float64],
    basis_rows: wp.array2d[wp.int32],
    cell_item: int,
    segment: int,
    local_column: int,
) -> Vec6d:
    """Map a sparse strain-basis column through the cell exponential.

    Args:
        state: Shared CellKinematics value.
        basis_z1: Sparse basis values at first cell endpoints, shaped (cells, local
            columns).
        basis_z2: Sparse basis values at second cell endpoints in the same layout.
        basis_rows: Spatial row per segment/local column; negative entries denote
            padding.
        cell_item: Flattened segment/cell index.
        segment: Segment index for lengths and basis row mappings.
        local_column: Padded segment-local basis column.

    Returns:
        result (Vec6d): Six-vector tangent column in angular-linear order.
    """
    basis1 = _load_sparse_column(basis_z1, basis_rows, cell_item, segment, local_column)
    magnus_basis = state[_LENGTH, 0] * state[_WIDTH, 0] * basis1
    if state[_CONSTANT_STRAIN, 0] == 0:
        basis2 = _load_sparse_column(
            basis_z2, basis_rows, cell_item, segment, local_column
        )
        magnus_basis = magnus_jacobian_action(
            state[_XI1],
            state[_XI2],
            basis1,
            basis2,
            state[_ALPHA, 0],
            state[_COMMUTATOR, 0],
        )
    return _left_action(
        state[_MAGNUS],
        magnus_basis,
        wp.vec4d(
            state[_LEFT_COEFFICIENTS, 0],
            state[_LEFT_COEFFICIENTS, 1],
            state[_LEFT_COEFFICIENTS, 2],
            state[_LEFT_COEFFICIENTS, 3],
        ),
    )


@wp.func
def cell_velocity_from_bias(state: CellKinematics, magnus_basis_dot_v: Vec6d):
    """Tangent velocity and bias for either fixed or configuration-dependent fields.

    Args:
        state: Prepared cell Lie operators and tangent-map coefficients.
        magnus_basis_dot_v: Integrated-twist acceleration bias contracted with the
            local rates.

    Returns:
        Link strain velocity, cell spatial velocity, and contracted acceleration bias.
    """
    link = _left_action(
        state[_MAGNUS],
        state[_MAGNUS_DOT],
        wp.vec4d(
            state[_LEFT_COEFFICIENTS, 0],
            state[_LEFT_COEFFICIENTS, 1],
            state[_LEFT_COEFFICIENTS, 2],
            state[_LEFT_COEFFICIENTS, 3],
        ),
    )
    step = _adjoint_inverse_action(
        wp.vec3d(state[_OMEGA, 0], state[_OMEGA, 1], state[_OMEGA, 2]),
        wp.vec3d(
            state[_TRANSLATION, 0], state[_TRANSLATION, 1], state[_TRANSLATION, 2]
        ),
        state[_ANGLE_SQ, 0],
        wp.vec3d(
            state[_EXP_COEFFICIENTS, 0],
            state[_EXP_COEFFICIENTS, 1],
            state[_EXP_COEFFICIENTS, 2],
        ),
        link,
    )
    angle_sq_dot = wp.float64(2.0) * (
        state[_MAGNUS][0] * state[_MAGNUS_DOT][0]
        + state[_MAGNUS][1] * state[_MAGNUS_DOT][1]
        + state[_MAGNUS][2] * state[_MAGNUS_DOT][2]
    )
    derivative = _left_total_derivative_action(
        state[_MAGNUS],
        state[_MAGNUS_DOT],
        state[_MAGNUS_DOT],
        magnus_basis_dot_v,
        wp.vec4d(
            state[_LEFT_COEFFICIENTS, 0],
            state[_LEFT_COEFFICIENTS, 1],
            state[_LEFT_COEFFICIENTS, 2],
            state[_LEFT_COEFFICIENTS, 3],
        ),
        spatial_left_jacobian_derivatives(state[_ANGLE_SQ, 0]) * angle_sq_dot,
    )
    return link, step, derivative


@wp.func
def cell_velocity_terms(state: CellKinematics):
    """Compute the shared relative velocity and convective tangent terms.

    Args:
        state: CellKinematics containing strain values and rates at cell endpoints.

    Returns:
        result (tuple[Vec6d, Vec6d, Vec6d]): Tuple (link_velocity, step_velocity,
            tangent_dot_v) of spatial six-vectors. The step velocity is transported
            by the cell inverse adjoint; the last term is the time derivative of the
            tangent acting on velocity.
    """
    magnus_basis_dot_v = Vec6d()
    if state[_CONSTANT_STRAIN, 0] == 0:
        magnus_basis_dot_v = (
            wp.float64(2.0)
            * state[_COMMUTATOR, 0]
            * _ad_action(state[_XID1], state[_XID2])
        )
    return cell_velocity_from_bias(state, magnus_basis_dot_v)


@wp.struct
class RodCellTermsData:
    """Rod geometry, segment state and cell operator buffers for a batch.

    Array fields are non-owning views; the caller must retain their allocations
    for every launch and captured graph. Homogeneous kernels receive this struct
    directly with batched fields spanning E worlds and shared structural fields.
    Packed kernels select it from a device array with E = 1 per descriptor; each
    descriptor may have its own structural dimensions and parameter values.

    Attributes:
        num_cells: One-entry array containing cells per segment.
        segment_lengths: Physical segment lengths.
        cell_widths: Normalized integration-cell widths.
        link_constant_strain: INT32 flags for constant strain, one per segment.
        basis_rows: Spatial row occupied by each sparse basis column.
        basis_z1: Sparse basis values at the first Magnus node.
        basis_z2: Sparse basis values at the second Magnus node.
        reference_z1: Reference strains at first Magnus nodes.
        reference_z2: Reference strains at second Magnus nodes.
        strain: Native strain terms. An empty descriptor selects a fixed basis.
        q_link: Batched padded segment-local coordinates.
        v_link: Batched padded segment-local velocities.
        adjoint: Caller-owned flattened cell-adjoint output.
        tangent_local: Caller-owned flattened local-tangent output.
        link_velocity: Caller-owned flattened link-velocity output.
        step_velocity: Caller-owned flattened step-velocity output.
        tangent_velocity_dot: Caller-owned tangent-derivative action output.
    """

    num_cells: wp.array[wp.int32]
    segment_lengths: wp.array[wp.float64]
    cell_widths: wp.array[wp.float64]

    link_constant_strain: wp.array[wp.int32]
    basis_rows: wp.array2d[wp.int32]
    basis_z1: wp.array2d[wp.float64]
    basis_z2: wp.array2d[wp.float64]
    reference_z1: wp.array2d[wp.float64]
    reference_z2: wp.array2d[wp.float64]
    strain: RodStrainData

    q_link: wp.array2d[wp.float64]
    v_link: wp.array2d[wp.float64]

    adjoint: wp.array2d[wp.float64]
    tangent_local: wp.array2d[wp.float64]
    link_velocity: wp.array2d[wp.float64]
    step_velocity: wp.array2d[wp.float64]
    tangent_velocity_dot: wp.array2d[wp.float64]


@wp.func
def _write_cell_adjoint_column(
    data: RodCellTermsData, item: int, column: int, state: CellKinematics
):
    """Write one column of the inverse motion adjoint for a cell.

    Args:
        data: Cell inputs, operator arrays and velocity buffers.
        item: Flattened environment, segment and cell index.
        column: Column of the local operator to evaluate.
        state: Kinematic quantities evaluated at the cell's two Magnus nodes.

    Returns:
        None. Updates the selected column in the stacked adjoint array.
    """
    # Warp reserves the name 'adjoint' in generated reverse code.
    adjoint_array = data.adjoint
    for row in range(SPATIAL_DIM):
        adjoint_array[item * SPATIAL_DIM + row, column] = cell_adjoint_entry(
            state, row, column
        )


@wp.func
def _write_cell_motion(
    data: RodCellTermsData, item: int, link: Vec6d, step: Vec6d, derivative: Vec6d
):
    """Store the link velocity, step velocity and tangent derivative for one cell.

    Args:
        data: Cell inputs, operator arrays and velocity buffers.
        item: Flattened environment, segment and cell index.
        link: Spatial velocity of the link.
        step: Velocity contributed by the cell increment.
        derivative: Time derivative of the tangent map applied to the velocity.

    Returns:
        None. Writes all six components of each motion term.
    """
    for row in range(SPATIAL_DIM):
        data.link_velocity[item * SPATIAL_DIM + row, 0] = link[row]
        data.step_velocity[item * SPATIAL_DIM + row, 0] = step[row]
        data.tangent_velocity_dot[item * SPATIAL_DIM + row, 0] = derivative[row]


@wp.func
def _prepare_affine_cell(data: RodCellTermsData, item: int):
    """Evaluate the fixed basis at a cell using the selected world's coordinates.

    Args:
        data: Cell inputs, operator arrays and velocity buffers.
        item: Flattened environment, segment and cell index.

    Returns:
        Cell and segment indices and the evaluated cell kinematics.
    """
    coordinate = item // data.num_cells[0]
    segment = coordinate % data.segment_lengths.shape[0]
    cell = item % (data.segment_lengths.shape[0] * data.num_cells[0])
    state = evaluate_cell_kinematics(
        data.q_link,
        data.v_link,
        data.basis_z1,
        data.basis_z2,
        data.basis_rows,
        data.reference_z1,
        data.reference_z2,
        data.segment_lengths,
        data.cell_widths,
        data.link_constant_strain[segment],
        cell,
        segment,
        coordinate,
    )
    return cell, segment, state


@wp.func
def _write_affine_cell_column(
    data: RodCellTermsData,
    item: int,
    column: int,
    cell: int,
    segment: int,
    state: CellKinematics,
):
    """Write a fixed basis column. The first column also computes the cell motion.

    Args:
        data: Cell inputs, operator arrays and velocity buffers.
        item: Flattened environment, segment and cell index.
        column: Column of the local operator to evaluate.
        cell: Cell index within the rod's flattened basis samples.
        segment: Segment containing this cell.
        state: Kinematic quantities evaluated at the cell's two Magnus nodes.

    Returns:
        None. Writes the applicable operator columns and, for column zero, motion terms.
    """
    if column < SPATIAL_DIM:
        _write_cell_adjoint_column(data, item, column, state)
    if column < data.q_link.shape[1]:
        tangent = cell_tangent_column(
            state, data.basis_z1, data.basis_z2, data.basis_rows, cell, segment, column
        )
        for row in range(SPATIAL_DIM):
            data.tangent_local[item * SPATIAL_DIM + row, column] = tangent[row]
    if column == 0:
        link, step, derivative = cell_velocity_terms(state)
        _write_cell_motion(data, item, link, step, derivative)


@wp.func
def cell_terms_at(data: RodCellTermsData, item: int, lane: int, lanes: int):
    """Compute fixed basis operators once per thread and distribute the columns.

    Args:
        data: Cell inputs and output arrays.
        item: Flattened environment, segment and cell index.
        lane: First column assigned to the thread.
        lanes: Number of threads working on this cell.

    Returns:
        None. Populates the cell adjoint, tangent and velocity buffers.
    """
    cell, segment, state = _prepare_affine_cell(data, item)
    for column in range(lane, wp.max(SPATIAL_DIM, data.q_link.shape[1]), lanes):
        _write_affine_cell_column(data, item, column, cell, segment, state)


@wp.func
def _parameterized_cell_geometry(data: RodCellTermsData, item: int):
    """Resolve one cell and its two normalized Magnus sampling coordinates.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.
        item: Flattened simulation/segment/cell work-item index.

    Returns:
        Local item, segment, coordinate row, physical length, normalized width, and two
        node abscissae.
    """
    cells = data.reference_z1.shape[0] // data.segment_lengths.shape[0]
    local_item = item % data.reference_z1.shape[0]
    segment = local_item // cells
    environment = item // data.reference_z1.shape[0]
    coordinate = environment * data.segment_lengths.shape[0] + segment
    length, width = data.segment_lengths[segment], data.cell_widths[local_item]
    start = data.strain.starts[segment, local_item % cells]
    z1 = start + (wp.float64(0.5) - wp.sqrt(wp.float64(3.0)) / wp.float64(6.0)) * width
    z2 = start + (wp.float64(0.5) + wp.sqrt(wp.float64(3.0)) / wp.float64(6.0)) * width
    return local_item, segment, coordinate, length, width, z1, z2


@wp.func
def _complete_parameterized_cell(
    data: RodCellTermsData,
    local_item: int,
    first: StrainSample,
    second: StrainSample,
    length: wp.float64,
    width: wp.float64,
):
    """Add reference strain and construct the common SE(3) cell operators.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.
        local_item: Work-item index within the current model layout.
        first: Strain value, velocity, and acceleration-bias sample at the first node.
        second: Strain value, velocity, and acceleration-bias sample at the second node.
        length: Physical reference link length in metres.
        width: Normalized cell width along the reference link.

    Returns:
        The two completed physical strain-motion samples and prepared cell state.
    """
    for row in range(6):
        first[0, row] += data.reference_z1[local_item, row]
        second[0, row] += data.reference_z2[local_item, row]
    state = cell_kinematics_from_samples(
        first[0], first[1], second[0], second[1], length, width, 0
    )
    return first, second, state


@wp.func
def _prepare_parameterized_cell(data: RodCellTermsData, item: int):
    """Sample strain motion and prepare the shared SE(3) cell operators.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.
        item: Flattened simulation/segment/cell work-item index.

    Returns:
        Segment and coordinate indices, length, node abscissae, two samples, and
        prepared cell state.
    """
    local_item, segment, coordinate, length, width, z1, z2 = (
        _parameterized_cell_geometry(data, item)
    )
    first = strain_sample(
        data.strain, segment, z1, data.q_link, data.v_link, coordinate, length
    )
    second = strain_sample(
        data.strain, segment, z2, data.q_link, data.v_link, coordinate, length
    )
    first, second, state = _complete_parameterized_cell(
        data, local_item, first, second, length, width
    )
    return segment, coordinate, length, z1, z2, first, second, state


@wp.func
def _project_parameterized_cell_tangent(
    g1: Vec6d,
    g2: Vec6d,
    xi1: Vec6d,
    xi2: Vec6d,
    magnus: Vec6d,
    alpha: wp.float64,
    commutator: wp.float64,
    coefficients: wp.vec4d,
) -> Vec6d:
    """Apply the common Magnus and exponential tangent to two strain columns.

    Args:
        g1: Strain-coordinate Jacobian column at the first Magnus node.
        g2: Strain-coordinate Jacobian column at the second Magnus node.
        xi1: Physical strain at the first Magnus node.
        xi2: Physical strain at the second Magnus node.
        magnus: Integrated cell twist in angular-first order.
        alpha: Half of the physical cell length.
        commutator: Two-point Magnus commutator coefficient.
        coefficients: Four coefficients of the SE(3) left tangent map.

    Returns:
        One cell motion-subspace column in the tangent-map frame.
    """
    basis = magnus_jacobian_action(xi1, xi2, g1, g2, alpha, commutator)
    return _left_action(magnus, basis, coefficients)


@wp.func
def _parameterized_cell_tangent(
    data: RodCellTermsData,
    segment: int,
    coordinate: int,
    column: int,
    length: wp.float64,
    z1: wp.float64,
    z2: wp.float64,
    xi1: Vec6d,
    xi2: Vec6d,
    magnus: Vec6d,
    alpha: wp.float64,
    commutator: wp.float64,
    coefficients: wp.vec4d,
) -> Vec6d:
    """Project one strain Jacobian column through the prepared Magnus step.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.
        segment: Segment index or resolved segment parameters for this operation.
        coordinate: Row index of the local state buffer.
        column: Local generalized-coordinate column assigned to this thread.
        length: Physical reference link length in metres.
        z1: First normalized Magnus-node abscissa.
        z2: Second normalized Magnus-node abscissa.
        xi1: Physical strain at the first Magnus node.
        xi2: Physical strain at the second Magnus node.
        magnus: Integrated cell twist in angular-first order.
        alpha: Half of the physical cell length.
        commutator: Two-point Magnus commutator coefficient.
        coefficients: Four coefficients of the SE(3) left tangent map.

    Returns:
        One cell tangent column assembled from both strain-coordinate samples.
    """
    g1 = strain_column(
        data.strain, segment, z1, data.q_link, coordinate, column, length
    )
    g2 = strain_column(
        data.strain, segment, z2, data.q_link, coordinate, column, length
    )
    return _project_parameterized_cell_tangent(
        g1, g2, xi1, xi2, magnus, alpha, commutator, coefficients
    )


@wp.func
def _write_parameterized_cell_motion(
    data: RodCellTermsData,
    item: int,
    first: StrainSample,
    second: StrainSample,
    state: CellKinematics,
):
    """Write cell velocity and acceleration bias once per cell.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.
        item: Flattened simulation/segment/cell work-item index.
        first: Strain value, velocity, and acceleration-bias sample at the first node.
        second: Strain value, velocity, and acceleration-bias sample at the second node.
        state: Prepared cell Lie operators and tangent-map coefficients.

    Returns:
        None. Writes the results into the caller-owned native output arrays.
    """
    bias = state[_ALPHA, 0] * (first[2] + second[2]) + state[_COMMUTATOR, 0] * (
        _ad_action(first[2], second[0])
        + wp.float64(2.0) * _ad_action(first[1], second[1])
        + _ad_action(first[0], second[2])
    )
    link, step, derivative = cell_velocity_from_bias(state, bias)
    _write_cell_motion(data, item, link, step, derivative)


@wp.func
def _write_parameterized_cell_column(
    data: RodCellTermsData,
    item: int,
    column: int,
    segment: int,
    coordinate: int,
    length: wp.float64,
    z1: wp.float64,
    z2: wp.float64,
    first: StrainSample,
    second: StrainSample,
    state: CellKinematics,
):
    """Project one column using already prepared samples and cell operators.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.
        item: Flattened simulation/segment/cell work-item index.
        column: Local generalized-coordinate column assigned to this thread.
        segment: Segment index or resolved segment parameters for this operation.
        coordinate: Row index of the local state buffer.
        length: Physical reference link length in metres.
        z1: First normalized Magnus-node abscissa.
        z2: Second normalized Magnus-node abscissa.
        first: Strain value, velocity, and acceleration-bias sample at the first node.
        second: Strain value, velocity, and acceleration-bias sample at the second node.
        state: Prepared cell Lie operators and tangent-map coefficients.

    Returns:
        None. Writes the results into the caller-owned native output arrays.
    """
    if column < 6:
        _write_cell_adjoint_column(data, item, column, state)
    if column < data.q_link.shape[1]:
        tangent = _parameterized_cell_tangent(
            data,
            segment,
            coordinate,
            column,
            length,
            z1,
            z2,
            first[0],
            second[0],
            state[_MAGNUS],
            state[_ALPHA, 0],
            state[_COMMUTATOR, 0],
            wp.vec4d(
                state[_LEFT_COEFFICIENTS, 0],
                state[_LEFT_COEFFICIENTS, 1],
                state[_LEFT_COEFFICIENTS, 2],
                state[_LEFT_COEFFICIENTS, 3],
            ),
        )
        for row in range(6):
            data.tangent_local[item * 6 + row, column] = tangent[row]
    if column == 0:
        _write_parameterized_cell_motion(data, item, first, second, state)


@wp.func
def parameterized_cell_column(data: RodCellTermsData, item: int, column: int):
    """Column-parallel cell evaluation for CUDA and recorded differentiation.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.
        item: Flattened simulation/segment/cell work-item index.
        column: Local generalized-coordinate column assigned to this thread.

    Returns:
        None. Writes the results into the caller-owned native output arrays.
    """
    segment, coordinate, length, z1, z2, first, second, state = (
        _prepare_parameterized_cell(data, item)
    )
    _write_parameterized_cell_column(
        data, item, column, segment, coordinate, length, z1, z2, first, second, state
    )


# Compile the affine kernels independently: compiling them alongside the general
# samplers changes CPU optimizer decisions and slows batched linear evaluation.
# Both kernels still call the shared cell functions above.
@wp.func
def parameterized_cell_terms_at(data: RodCellTermsData, item: int):
    """Reuse the two strain samples and cell operators across all CPU columns.

    Args:
        data: Cell inputs and output arrays.
        item: Flattened environment, segment and cell index.

    Returns:
        None. Populates the cell adjoint, tangent and velocity buffers.
    """
    segment, coordinate, length, z1, z2, first, second, state = (
        _prepare_parameterized_cell(data, item)
    )
    _write_parameterized_cell_motion(data, item, first, second, state)
    tangent_array = data.tangent_local
    for column in range(SPATIAL_DIM):
        _write_cell_adjoint_column(data, item, column, state)
    for column in range(data.q_link.shape[1]):
        tangent = _parameterized_cell_tangent(
            data,
            segment,
            coordinate,
            column,
            length,
            z1,
            z2,
            first[0],
            second[0],
            state[_MAGNUS],
            state[_ALPHA, 0],
            state[_COMMUTATOR, 0],
            wp.vec4d(
                state[_LEFT_COEFFICIENTS, 0],
                state[_LEFT_COEFFICIENTS, 1],
                state[_LEFT_COEFFICIENTS, 2],
                state[_LEFT_COEFFICIENTS, 3],
            ),
        )
        for row in range(6):
            tangent_array[item * 6 + row, column] = tangent[row]

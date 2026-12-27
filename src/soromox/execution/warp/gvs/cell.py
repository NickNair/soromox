# ruff: noqa: UP018
"""Shape-generic Warp kernels for GVS link-cell dynamics.

The kernels keep spatial dimension six, but obtain the number of generalized
coordinates and local strain coordinates from array shapes. Runtime ``while``
loops prevent Warp from expanding work proportional to the number of segments
into the generated CUDA source.
"""

from __future__ import annotations

import warp as wp

from soromox.execution.warp.common.se3 import (
    _adjoint_inverse_entry,
)
from soromox.execution.warp.gvs.strain_parameterization import (
    strain_columns_from_derivatives,
    strain_sample_with_derivatives,
)
from soromox.execution.warp.rod.cells.spatial import (
    _ALPHA,
    _ANGLE_SQ,
    _COMMUTATOR,
    _EXP_COEFFICIENTS,
    _LEFT_COEFFICIENTS,
    _MAGNUS,
    _TRANSLATION,
    SPATIAL_DIM,
    CellKinematics,
    SpatialCellTermsData,
    _complete_parameterized_cell,
    _parameterized_cell_geometry,
    _prepare_parameterized_cell,
    _project_parameterized_cell_tangent,
    _write_cell_adjoint_column,
    _write_parameterized_cell_column,
    _write_parameterized_cell_motion,
    cell_terms_at,
    parameterized_cell_column,
    parameterized_cell_terms_at,
)
from soromox.execution.warp.rod.strain import StrainSample

wp.set_module_options({"enable_backward": False})


@wp.kernel(enable_backward=False, module="unique")
def homogeneous_cell_terms_kernel(data: SpatialCellTermsData):
    """Compute Lie operators for a homogeneous batch of cells.

    All worlds use the same structural dimensions and coordinate layout. Dimensions:
    E = worlds, S = segments, C = cells per segment.

    Shared across worlds: ``basis_z1``, ``basis_z2``, ``basis_rows``,
    ``reference_z1``, ``reference_z2``, ``segment_lengths``, ``cell_widths``,
    ``num_cells``, ``link_constant_strain``.

    State, computed operator, workspace and output arrays carry the world axis,
    either explicitly or flattened as documented by the struct. Values may differ by
    world.

    Launch with ``dim=E*S*C``: one thread per flattened world/segment/cell index.

    Args:
        data: Shared SpatialCellTermsData layout referencing the complete homogeneous
            batch (E worlds). See the struct for field shapes and ownership.

    Returns:
        None. All results are written to the caller-owned output arrays.
    """
    work_item = wp.tid()
    cell_terms_at(data, work_item, 0, 1)


@wp.kernel(enable_backward=False, module="unique")
def homogeneous_cooperative_cell_terms_kernel(data: SpatialCellTermsData):
    """Compute homogeneous cell operators with two CUDA threads per cell.

    All worlds use the same structural dimensions and coordinate layout. Dimensions:
    E = worlds, S = segments, C = cells per segment.

    Shared across worlds: ``basis_z1``, ``basis_z2``, ``basis_rows``,
    ``reference_z1``, ``reference_z2``, ``segment_lengths``, ``cell_widths``,
    ``num_cells``, ``link_constant_strain``.

    State, computed operator, workspace and output arrays carry the world axis,
    either explicitly or flattened as documented by the struct. Values may differ by
    world.

    Launch with ``dim=2*E*S*C`` and ``block_dim=128``. Adjacent thread pairs handle
    one flattened world/segment/cell index.

    Launch a one-dimensional grid of twice the number of cells. Threads
    share independent adjoint and tangent columns; no block barrier is required.

    Args:
        data: Shared SpatialCellTermsData layout referencing the complete homogeneous
            batch (E worlds). See the struct for field shapes and ownership.

    Returns:
        None. All results are written to the caller-owned output arrays.
    """
    item = wp.tid()
    cell_terms_at(data, item // 2, item % 2, 2)


@wp.kernel(enable_backward=False)
def packed_cell_terms_kernel(
    world_data: wp.array[SpatialCellTermsData], work_items: wp.array[wp.vec3i]
):
    """Compute general cell-local Lie data for one batched cell work item using packed world data.

    Each selected descriptor contains one world (E = 1). Structure and numerical
    model parameters may differ between worlds. Descriptors may share allocations
    when their values match.

    Launch with ``dim=len(work_items)``; each thread handles one work item.

    Args:
        world_data: Device array of per-world data views, including caller-owned
            outputs and workspaces. Keep every referenced allocation alive.
        work_items: INT32 triples ``(world_index, local_index, 0)``. The local
            index is local cell. The third component is reserved.

    Returns:
        None. All results are written to the caller-owned output arrays.
    """
    item = wp.tid()
    entry = work_items[item]
    data = world_data[entry[0]]
    if data.strain.kinds.shape[0] > 0:
        for column in range(0, wp.max(6, data.q_link.shape[1]), 1):
            parameterized_cell_column(data, entry[1], column)
    else:
        cell_terms_at(data, entry[1], 0, 1)


@wp.kernel(enable_backward=False)
def packed_cooperative_cell_terms_kernel(
    world_data: wp.array[SpatialCellTermsData], work_items: wp.array[wp.vec3i]
):
    """Compute general cell-local Lie data for one batched cell work item using packed world data.

    Each selected descriptor contains one world (E = 1). Structure and numerical
    model parameters may differ between worlds. Descriptors may share allocations
    when their values match.

    Launch with ``dim=(len(work_items), 2)`` and ``block_dim=128``.
    Two threads share each cell without a block barrier.

    Args:
        world_data: Device array of per-world data views, including caller-owned
            outputs and workspaces. Keep every referenced allocation alive.
        work_items: INT32 triples ``(world_index, local_index, 0)``. The local
            index is local cell. The third component is reserved.

    Returns:
        None. All results are written to the caller-owned output arrays.
    """
    item, lane = wp.tid()
    entry = work_items[item]
    data = world_data[entry[0]]
    if data.strain.kinds.shape[0] > 0:
        for column in range(lane, wp.max(6, data.q_link.shape[1]), 2):
            parameterized_cell_column(data, entry[1], column)
    else:
        cell_terms_at(data, entry[1], lane, 2)


def launch_homogeneous_cell_terms(
    q_link: wp.array2d[wp.float64],
    v_link: wp.array2d[wp.float64],
    basis_z1: wp.array2d[wp.float64],
    basis_z2: wp.array2d[wp.float64],
    basis_rows: wp.array2d[wp.int32],
    reference_z1: wp.array2d[wp.float64],
    reference_z2: wp.array2d[wp.float64],
    segment_lengths: wp.array[wp.float64],
    cell_widths: wp.array[wp.float64],
    num_cells: wp.array[wp.int32],
    link_constant_strain: wp.array[wp.int32],
    adjoint: wp.array2d[wp.float64],
    tangent_local: wp.array2d[wp.float64],
    link_velocity: wp.array2d[wp.float64],
    step_velocity: wp.array2d[wp.float64],
    tangent_velocity_dot: wp.array2d[wp.float64],
):
    """Launch parallel GVS link-cell Lie-operator evaluation in a homogeneous batch.

    All worlds use the same structural dimensions and coordinate layout.

    Shared across worlds: ``basis_z1``, ``basis_z2``, ``basis_rows``,
    ``reference_z1``, ``reference_z2``, ``segment_lengths``, ``cell_widths``,
    ``num_cells``, ``link_constant_strain``.

    State, computed operator, workspace and output arrays carry the world axis,
    either explicitly or flattened as documented in Args. Their values may differ by
    world.

    The launcher derives its work grid from these common dimensions and enqueues the
    homogeneous kernels on the current Warp stream.

    Args:
        q_link: Padded FP64 link coordinates with shape
            ``(batch_size * num_segments, max_dof)``.
        v_link: Padded link velocities with the same shape as ``q_link``.
        basis_z1: Sparse basis values at the first Magnus node.
        basis_z2: Sparse basis values at the second Magnus node.
        basis_rows: Spatial row index for each sparse local basis column.
        reference_z1: Reference strains at first Magnus nodes.
        reference_z2: Reference strains at second Magnus nodes.
        segment_lengths: FP64 length of every segment.
        cell_widths: Flattened width of every integration cell.
        num_cells: One-entry INT32 array containing cells per segment.
        link_constant_strain: INT32 flags for constant strain, one per segment.
        adjoint: Preallocated flattened cell-adjoint output.
        tangent_local: Preallocated flattened local-tangent output.
        link_velocity: Preallocated flattened link-velocity output.
        step_velocity: Preallocated flattened cell-step velocity output.
        tangent_velocity_dot: Preallocated flattened tangent derivative action.

    Returns:
        None. Outputs are written in place.

    Raises:
        ValueError: If the mask does not contain one entry per segment.
    """
    work_items = q_link.shape[0] * reference_z1.shape[0] // segment_lengths.shape[0]
    if link_constant_strain.shape != segment_lengths.shape:
        raise ValueError("link_constant_strain requires one flag per segment")
    cooperative = q_link.device.is_cuda
    data = SpatialCellTermsData()
    data.q_link = q_link
    data.v_link = v_link
    data.basis_z1 = basis_z1
    data.basis_z2 = basis_z2
    data.basis_rows = basis_rows
    data.reference_z1 = reference_z1
    data.reference_z2 = reference_z2
    data.segment_lengths = segment_lengths
    data.cell_widths = cell_widths
    data.num_cells = num_cells
    data.link_constant_strain = link_constant_strain
    data.adjoint = adjoint
    data.tangent_local = tangent_local
    data.link_velocity = link_velocity
    data.step_velocity = step_velocity
    data.tangent_velocity_dot = tangent_velocity_dot
    wp.launch(
        homogeneous_cooperative_cell_terms_kernel
        if cooperative
        else homogeneous_cell_terms_kernel,
        dim=work_items * 2 if cooperative else work_items,
        inputs=[data],
        block_dim=128,
    )


scalable_cell_terms = wp.jax_callable(launch_homogeneous_cell_terms, num_outputs=5)
__all__ = ["homogeneous_cell_terms_kernel", "launch_homogeneous_cell_terms"]


__all__ += [
    "homogeneous_cooperative_cell_terms_kernel",
    "packed_cell_terms_kernel",
    "packed_cooperative_cell_terms_kernel",
]


@wp.kernel(enable_backward=False)
def homogeneous_parameterized_cell_terms_kernel(data: SpatialCellTermsData):
    """Evaluate homogeneous parameterized cell terms kernel into caller-owned buffers.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.

    Returns:
        None. Writes the results into the caller-owned native output arrays.
    """
    item, column = wp.tid()
    parameterized_cell_column(data, item, column)


@wp.kernel(enable_backward=False)
def serial_parameterized_cell_terms_kernel(data: SpatialCellTermsData):
    """Evaluate serial parameterized cell terms kernel into caller-owned buffers.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.

    Returns:
        None. Writes the results into the caller-owned native output arrays.
    """
    parameterized_cell_terms_at(data, wp.tid())


@wp.struct
class _PreparedParameterizedCell:
    """Per-cell values shared by the CUDA column lanes within one launch."""

    segment: int
    coordinate: int
    length: wp.float64
    z1: wp.float64
    z2: wp.float64
    first: StrainSample
    second: StrainSample
    state: CellKinematics


@wp.func
def _prepare_parameterized_cell_tile(
    index: int, data: SpatialCellTermsData, offset: int
):
    """Prepared cell operands packed for cooperative tile sharing.

    Args:
        index: Flattened cell work index.
        data: Native operand structure containing inputs, workspace, and output
            references.
        offset: Scalar offset within the packed cell tile.

    Returns:
        Prepared cell operands packed for cooperative tile sharing.
    """
    item = offset + index
    prepared = _PreparedParameterizedCell()
    if item < data.q_link.shape[0] * data.strain.starts.shape[1]:
        segment, coordinate, length, z1, z2, first, second, state = (
            _prepare_parameterized_cell(data, item)
        )
        prepared.segment = segment
        prepared.coordinate = coordinate
        prepared.length = length
        prepared.z1 = z1
        prepared.z2 = z2
        prepared.first = first
        prepared.second = second
        prepared.state = state
    return prepared


@wp.kernel(enable_backward=False, module="unique")
def cooperative_parameterized_cell_terms_kernel(data: SpatialCellTermsData):
    """Prepare four cells once, then project each cell with eight CUDA lanes.

    The register tile evaluates preparation on four lanes. Its collective copy to
    shared memory synchronizes all 32 lanes before column projection. Invalid
    cells in the final block still participate in that copy, but never read or
    write global arrays. Shared values live only for this launch; changing states
    or replaying a graph always recomputes them.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.

    Returns:
        None. Writes the results into the caller-owned native output arrays.
    """
    block, lane = wp.tid()
    indices = wp.tile_arange(4, dtype=int)
    prepared = wp.tile_map(_prepare_parameterized_cell_tile, indices, data, block * 4)
    shared = wp.tile_zeros(4, dtype=_PreparedParameterizedCell, storage="shared")
    wp.tile_assign(shared, prepared)
    cell = wp.tile_extract(shared, lane // 8)
    item = block * 4 + lane // 8
    if item < data.q_link.shape[0] * data.strain.starts.shape[1]:
        for column in range(lane % 8, wp.max(6, data.q_link.shape[1]), 8):
            _write_parameterized_cell_column(
                data,
                item,
                column,
                cell.segment,
                cell.coordinate,
                cell.length,
                cell.z1,
                cell.z2,
                cell.first,
                cell.second,
                cell.state,
            )


# Compact projection state: xi1, xi2, Magnus twist, left coefficients,
# exponential coefficients, translation, and scalar cell geometry. Numeric storage
# lets JAX own the temporary buffer for the entire FFI call and CUDA graph replay.
CellProjection = wp.types.matrix(shape=(7, 6), dtype=wp.float64)


@wp.func
def _prepare_parameterized_cell_with_derivatives(
    data: SpatialCellTermsData,
    derivative_cache: wp.array3d[wp.float64],
    item: int,
):
    """Evaluate current strain motion and retain its analytical term derivatives.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.
        derivative_cache: Caller-owned nodal strain-gradient cache, indexed by cell,
            term, and derivative slot.
        item: Flattened simulation/segment/cell work-item index.

    Returns:
        Segment, length, node abscissae, strain samples, and cell state; term
        derivatives are also cached.
    """
    local_item, segment, coordinate, length, width, z1, z2 = (
        _parameterized_cell_geometry(data, item)
    )
    first = strain_sample_with_derivatives(
        data.strain,
        segment,
        z1,
        data.q_link,
        data.v_link,
        coordinate,
        length,
        derivative_cache,
        item,
        0,
    )
    second = strain_sample_with_derivatives(
        data.strain,
        segment,
        z2,
        data.q_link,
        data.v_link,
        coordinate,
        length,
        derivative_cache,
        item,
        1,
    )
    first, second, state = _complete_parameterized_cell(
        data, local_item, first, second, length, width
    )
    return segment, length, z1, z2, first, second, state


@wp.func
def evaluate_parameterized_cell(
    item: int,
    data: SpatialCellTermsData,
    derivative_cache: wp.array3d[wp.float64],
):
    """Reuse strain term derivatives across all columns in one CPU cell launch.

    Args:
        item: Cell index within the supplied arrays.
        data: Native operand structure containing inputs, workspace, and output
            references.
        derivative_cache: Caller-owned nodal strain-gradient cache, indexed by cell,
            term, and derivative slot.

    Returns:
        None. Writes the results into the caller-owned native output arrays.
    """
    segment, length, _, _, first, second, state = (
        _prepare_parameterized_cell_with_derivatives(data, derivative_cache, item)
    )
    _write_parameterized_cell_motion(data, item, first, second, state)
    tangent_array = data.tangent_local
    for column in range(SPATIAL_DIM):
        _write_cell_adjoint_column(data, item, column, state)
    for column in range(data.q_link.shape[1]):
        g1, g2 = strain_columns_from_derivatives(
            data.strain, segment, column, length, derivative_cache, item
        )
        tangent = _project_parameterized_cell_tangent(
            g1,
            g2,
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


@wp.kernel(enable_backward=False, module="unique")
def cached_serial_parameterized_cell_terms_kernel(
    data: SpatialCellTermsData, derivative_cache: wp.array3d[wp.float64]
):
    """Evaluate one complete cell per CPU thread for a dense batch.

    Args:
        data: Cell inputs and output buffers.
        derivative_cache: Strain derivatives at both Magnus nodes per cell and term.

    Returns:
        None. Writes cell motion, adjoints and tangents.
    """
    item = wp.tid()
    evaluate_parameterized_cell(item, data, derivative_cache)


@wp.func
def prepare_parameterized_cell(
    item: int,
    data: SpatialCellTermsData,
    projection_cache: wp.array[CellProjection],
    derivative_cache: wp.array3d[wp.float64],
):
    """Prepare each cell with one thread and retain only column-projection data.

    Args:
        item: Cell index within the supplied arrays.
        data: Native operand structure containing inputs, workspace, and output
            references.
        projection_cache: Caller-owned prepared-cell cache reused across coordinate
            columns.
        derivative_cache: Caller-owned nodal strain-gradient cache, indexed by cell,
            term, and derivative slot.

    Returns:
        None. Writes the results into the caller-owned native output arrays.
    """
    _, length, z1, z2, first, second, state = (
        _prepare_parameterized_cell_with_derivatives(data, derivative_cache, item)
    )
    _write_parameterized_cell_motion(data, item, first, second, state)
    projection = CellProjection()
    projection[0] = first[0]
    projection[1] = second[0]
    projection[2] = state[_MAGNUS]
    projection[3] = state[_LEFT_COEFFICIENTS]
    projection[4] = state[_EXP_COEFFICIENTS]
    projection[5] = state[_TRANSLATION]
    projection[6] = wp.spatial_vectord(
        state[_ALPHA, 0],
        state[_COMMUTATOR, 0],
        state[_ANGLE_SQ, 0],
        length,
        z1,
        z2,
    )
    projection_cache[item] = projection


@wp.kernel(enable_backward=False, module="unique")
def prepare_parameterized_cells_kernel(
    data: SpatialCellTermsData,
    projection_cache: wp.array[CellProjection],
    derivative_cache: wp.array3d[wp.float64],
):
    """Prepare one cell per CUDA thread for a dense batch.

    Args:
        data: Cell inputs and output buffers.
        projection_cache: Per-cell motion and projection coefficients.
        derivative_cache: Strain derivatives at both Magnus nodes per cell and term.

    Returns:
        None. Writes cell motion and the two caches.
    """
    item = wp.tid()
    prepare_parameterized_cell(item, data, projection_cache, derivative_cache)


@wp.func
def project_parameterized_column(
    item: int,
    column: int,
    data: SpatialCellTermsData,
    projection_cache: wp.array[CellProjection],
    derivative_cache: wp.array3d[wp.float64],
):
    """Project independent columns without reserving preparation registers.

    Args:
        item: Cell index within the supplied arrays.
        column: Spatial or local coordinate column.
        data: Native operand structure containing inputs, workspace, and output
            references.
        projection_cache: Caller-owned prepared-cell cache reused across coordinate
            columns.
        derivative_cache: Caller-owned nodal strain-gradient cache, indexed by cell,
            term, and derivative slot.

    Returns:
        None. Writes the results into the caller-owned native output arrays.
    """
    cell = projection_cache[item]
    magnus = cell[2]
    if column < 6:
        adjoint_array = data.adjoint
        for row in range(6):
            adjoint_array[item * 6 + row, column] = _adjoint_inverse_entry(
                wp.vec3d(magnus[0], magnus[1], magnus[2]),
                wp.vec3d(cell[5, 0], cell[5, 1], cell[5, 2]),
                cell[6, 2],
                wp.vec3d(cell[4, 0], cell[4, 1], cell[4, 2]),
                row,
                column,
            )
    if column < data.q_link.shape[1]:
        cells = data.strain.starts.shape[1]
        segment = (item // cells) % data.segment_lengths.shape[0]
        g1, g2 = strain_columns_from_derivatives(
            data.strain, segment, column, cell[6, 3], derivative_cache, item
        )
        tangent = _project_parameterized_cell_tangent(
            g1,
            g2,
            cell[0],
            cell[1],
            magnus,
            cell[6, 0],
            cell[6, 1],
            wp.vec4d(cell[3, 0], cell[3, 1], cell[3, 2], cell[3, 3]),
        )
        for row in range(6):
            data.tangent_local[item * 6 + row, column] = tangent[row]


@wp.kernel(enable_backward=False, module="unique")
def project_parameterized_cell_columns_kernel(
    data: SpatialCellTermsData,
    projection_cache: wp.array[CellProjection],
    derivative_cache: wp.array3d[wp.float64],
):
    """Project one cached column per CUDA thread for a dense batch.

    Args:
        data: Cell inputs and output buffers.
        projection_cache: Per-cell motion and projection coefficients.
        derivative_cache: Strain derivatives at both Magnus nodes per cell and term.

    Returns:
        None. Writes adjoint and tangent columns.
    """
    item, column = wp.tid()
    project_parameterized_column(item, column, data, projection_cache, derivative_cache)


def launch_parameterized_cell_terms(
    q_link: wp.array2d[wp.float64],
    v_link: wp.array2d[wp.float64],
    kinds: wp.array2d[wp.int32],
    coordinates: wp.array3d[wp.int32],
    basis: wp.array3d[wp.int32],
    weights: wp.array3d[wp.float64],
    starts: wp.array2d[wp.float64],
    angular_scaling: int,
    reference_z1: wp.array2d[wp.float64],
    reference_z2: wp.array2d[wp.float64],
    segment_lengths: wp.array[wp.float64],
    cell_widths: wp.array[wp.float64],
    adjoint: wp.array2d[wp.float64],
    tangent_local: wp.array2d[wp.float64],
    link_velocity: wp.array2d[wp.float64],
    step_velocity: wp.array2d[wp.float64],
    tangent_velocity_dot: wp.array2d[wp.float64],
    projection_cache: wp.array[CellProjection] = None,
    derivative_cache: wp.array3d[wp.float64] = None,
):
    """Evaluate cells using caller-owned outputs and an optional projection cache.

    A cache with one ``CellProjection`` record per cell and a derivative cache
    of shape ``(cells, terms, 6)`` enable separate CUDA preparation/projection
    launches. The latter stores three scalar coordinate derivatives per term
    at each Magnus node. CPU reuses the derivative cache within one serial cell
    launch and does not need a projection cache. CPU calls without derivatives
    resample columns; CUDA calls without both caches use shared block memory.
    Storage must remain valid through evaluation and graph replay. JAX owns the
    buffers as temporary FFI outputs.
    Dispatch reads array shapes and device properties, not configuration values.

    Args:
        q_link: Active link coordinates in public parameterization order, shape
            ``(n,)``.
        v_link: Link coordinate rates, shape ``(n,)``.
        kinds: Native strain term tags: padding, fixed basis, sigmoid, or Gaussian
            pulse.
        coordinates: Native term-to-local-coordinate index table.
        basis: Fixed-basis specification or native basis descriptors used by the
            operation.
        weights: Quadrature weights or strain-component weights as specified by the
            native operand layout.
        starts: Normalized start abscissae for integration cells.
        angular_scaling: Whether angular strain rows use inverse-link-length scaling.
        reference_z1: Physical reference strain samples at the first Magnus nodes.
        reference_z2: Physical reference strain samples at the second Magnus nodes.
        segment_lengths: Physical length of each segment, in metres.
        cell_widths: Normalized width of every integration cell.
        adjoint: Caller-owned inverse cell-adjoint output.
        tangent_local: Caller-owned local body motion-subspace output.
        link_velocity: Caller-owned physical link-strain velocity output.
        step_velocity: Caller-owned relative cell spatial-velocity output.
        tangent_velocity_dot: Caller-owned contracted cell acceleration-bias output.
        projection_cache: Caller-owned prepared-cell cache reused across coordinate
            columns.
        derivative_cache: Caller-owned nodal strain-gradient cache, indexed by cell,
            term, and derivative slot.

    Returns:
        None. Writes the results into the caller-owned native output arrays.
    """
    data = SpatialCellTermsData()
    data.q_link, data.v_link = q_link, v_link
    data.strain.kinds, data.strain.coordinates, data.strain.basis = (
        kinds,
        coordinates,
        basis,
    )
    data.strain.weights, data.strain.starts = weights, starts
    data.strain.angular_scaling = angular_scaling
    data.reference_z1, data.reference_z2 = reference_z1, reference_z2
    data.segment_lengths, data.cell_widths = segment_lengths, cell_widths
    data.adjoint, data.tangent_local = adjoint, tangent_local
    data.link_velocity, data.step_velocity, data.tangent_velocity_dot = (
        link_velocity,
        step_velocity,
        tangent_velocity_dot,
    )
    cells = q_link.shape[0] * starts.shape[1]
    has_derivatives = (
        derivative_cache is not None
        and derivative_cache.shape[0] >= cells
        and derivative_cache.shape[1] == kinds.shape[1]
        and derivative_cache.shape[2] == 6
    )
    if q_link.device.is_cpu:
        if has_derivatives:
            wp.launch(
                cached_serial_parameterized_cell_terms_kernel,
                dim=cells,
                inputs=[data, derivative_cache],
                device=q_link.device,
            )
        else:
            wp.launch(
                serial_parameterized_cell_terms_kernel,
                dim=cells,
                inputs=[data],
                device=q_link.device,
            )
    elif (
        projection_cache is not None
        and projection_cache.shape[0] >= cells
        and has_derivatives
    ):
        # Reuse term gradients from preparation across all projection columns.
        # Each stage can use all its lanes and has a smaller register footprint.
        wp.launch(
            prepare_parameterized_cells_kernel,
            dim=cells,
            inputs=[data, projection_cache, derivative_cache],
            block_dim=32,
            device=q_link.device,
        )
        wp.launch(
            project_parameterized_cell_columns_kernel,
            dim=(cells, max(6, q_link.shape[1])),
            inputs=[data, projection_cache, derivative_cache],
            block_dim=32,
            device=q_link.device,
        )
    else:
        wp.launch_tiled(
            cooperative_parameterized_cell_terms_kernel,
            dim=((cells + 3) // 4,),
            inputs=[data],
            block_dim=32,
            device=q_link.device,
        )


parameterized_cell_terms = wp.jax_callable(
    launch_parameterized_cell_terms, num_outputs=7
)

# ruff: noqa: UP018
"""Allocation-free Warp kernels for linear threadlike GVS actuation.

Both public launchers first prepare quadrature-point strains in a caller-owned
``(E, S, Q, 6)`` workspace. Matrix projection then writes every ``(E, D, A)``
entry exactly once. Fused CUDA force execution uses one 128-lane block per
environment and segment to reduce paths in parallel; the CPU fallback writes
one active coordinate per thread. Joint-only coordinates and inactive paths
are written as exact zeros without a separate clear launch.

The fixed two-launch sequences allocate nothing, call no JAX functions,
perform no synchronization or transfer, and are CUDA-graph-capturable.
"""

from __future__ import annotations

import warp as wp

from soromox.execution.warp.rod.strain import (
    RodStrainData,
    strain_column,
    strain_value,
)

wp.set_module_options({"enable_backward": False})

GVS_THREADLIKE_FORCE_BLOCK_DIM = 128


@wp.func
def threadlike_strain_component(
    q: wp.array2d[wp.float64],
    mapping: wp.array2d[wp.int32],
    basis: wp.array4d[wp.float64],
    reference: wp.array3d[wp.float64],
    environment: int,
    segment: int,
    point: int,
    row: int,
    offset: int,
) -> wp.float64:
    """Evaluate a spatial strain component for either execution schedule.

    Args:
        q: Configuration array (environments, coordinates), optionally including
            base coordinates.
        mapping: Segment-local to internal-coordinate map; negative entries are
            padding.
        basis: Length-scaled basis (segments, points, 6, local columns).
        reference: Reference strain (segments, points, 6).
        environment: Configuration row to read.
        segment: Segment containing the quadrature point.
        point: Interior quadrature point index.
        row: Spatial strain component in [0, 6).
        offset: Leading base-coordinate count: seven for a floating base, otherwise
            zero.

    Returns:
        result (wp.float64): Reference-plus-deformation strain component at the selected
            point.
    """
    value = reference[segment, point, row]
    for local in range(mapping.shape[1]):
        coordinate = mapping[segment, local]
        if coordinate >= 0:
            value += (
                basis[segment, point, row, local] * q[environment, offset + coordinate]
            )
    return value


@wp.func
def project_threadlike_moment(
    basis: wp.array4d[wp.float64],
    segment: int,
    point: int,
    local: int,
    moment: wp.spatial_vectord,
) -> wp.float64:
    """Project a routed wrench onto one strain-basis column.

    Args:
        basis: Length-scaled basis (segments, points, 6, local columns).
        segment: Segment index.
        point: Interior quadrature point index.
        local: Padded segment-local coordinate index.
        moment: Routed spatial wrench in angular-linear order.

    Returns:
        result (wp.float64): Scalar generalized contribution before quadrature weighting and
            actuator scaling.
    """
    value = wp.float64(0.0)
    for row in range(6):
        value += basis[segment, point, row, local] * moment[row]
    return value


@wp.func
def prepare_gvs_threadlike_strain_at(
    item: int,
    q_internal: wp.array2d[wp.float64],
    link_local_to_global: wp.array2d[wp.int32],
    link_basis: wp.array4d[wp.float64],
    reference_strain: wp.array3d[wp.float64],
    strain_workspace: wp.array4d[wp.float64],
):
    """Prepare each environment-segment-quadrature strain once.

    Explicit indices address the supplied array views. Homogeneous wrappers pass the
    full batch; packed wrappers pass one world's views and local indices.

    Args:
        item: Flattened environment-segment-quadrature index.
        q_internal: Batched internal configurations with shape ``(E, D)``.
        link_local_to_global: Padded link-local to active-coordinate map.
        link_basis: Length-scaled link basis with shape ``(S, Q, 6, L)``.
        reference_strain: Reference strain with shape ``(S, Q, 6)``.
        strain_workspace: Caller-owned output workspace ``(E, S, Q, 6)``.

    Returns:
        None. Prepared strains are written to ``strain_workspace``.
    """
    num_points = reference_strain.shape[1]
    num_segments = reference_strain.shape[0]
    point = item % num_points
    item = item // num_points
    segment = item % num_segments
    environment = item // num_segments
    for row in range(6):
        strain_workspace[environment, segment, point, row] = (
            threadlike_strain_component(
                q_internal,
                link_local_to_global,
                link_basis,
                reference_strain,
                environment,
                segment,
                point,
                row,
                0,
            )
        )


@wp.struct
class GVSThreadlikeStrainData:
    """State, strain bases and prepared quadrature strains for threadlike actuation.

    Array fields are non-owning views; the caller must retain their allocations
    for every launch and captured graph. Homogeneous kernels receive this struct
    directly with batched fields spanning E worlds and shared structural fields.
    Packed kernels select it from a device array with E = 1 per descriptor; each
    descriptor may have its own structural dimensions and parameter values.

    Attributes:
        q_internal: Batched internal configurations with shape ``(E, D)``.
        link_local_to_global: Padded link-local to active-coordinate map.
        link_basis: Length-scaled link basis with shape ``(S, Q, 6, L)``.
        reference_strain: Reference strain with shape ``(S, Q, 6)``.
        strain_workspace: Caller-owned output workspace ``(E, S, Q, 6)``.
    """

    q_internal: wp.array2d[wp.float64]
    link_local_to_global: wp.array2d[wp.int32]
    link_basis: wp.array4d[wp.float64]
    reference_strain: wp.array3d[wp.float64]
    strain_workspace: wp.array4d[wp.float64]


@wp.kernel(enable_backward=False)
def homogeneous_gvs_threadlike_strain_kernel(data: GVSThreadlikeStrainData):
    """Prepare quadrature strains for homogeneous tendon actuation.

    All worlds use the same structural dimensions and coordinate layout. Dimensions:
    E = worlds, S = segments, Q = quadrature points, D = coordinates.

    Shared across worlds: ``link_local_to_global``, ``link_basis``,
    ``reference_strain``.

    State, computed operator, workspace and output arrays carry the world axis,
    either explicitly or flattened as documented by the struct. Values may differ by
    world.

    Launch with ``dim=E*S*Q``: one thread per flattened world/segment/quadrature
    index.

    Args:
        data: Shared GVSThreadlikeStrainData layout referencing the complete homogeneous
            batch (E worlds). See the struct for field shapes and ownership.

    Returns:
        None. Prepared strains are written to ``strain_workspace``.
    """
    item = wp.tid()
    prepare_gvs_threadlike_strain_at(
        item,
        data.q_internal,
        data.link_local_to_global,
        data.link_basis,
        data.reference_strain,
        data.strain_workspace,
    )


@wp.kernel(enable_backward=False)
def packed_prepare_gvs_threadlike_strain_kernel(
    world_data: wp.array[GVSThreadlikeStrainData],
    work_items: wp.array[wp.vec3i],
):
    """Prepare each environment-segment-quadrature strain once using packed world data.

    Each selected descriptor contains one world (E = 1). Structure and numerical
    model parameters may differ between worlds. Descriptors may share allocations
    when their values match.

    Launch with ``dim=len(work_items)``; each thread handles one work item.

    Args:
        world_data: Device array of per-world data views, including caller-owned
            outputs and workspaces. Keep every referenced allocation alive.
        work_items: INT32 triples ``(world_index, local_index, 0)``. The local
            index is flattened segment-quadrature index. The third component is
            reserved.

    Returns:
        None. Prepared strains are written to ``strain_workspace``.
    """
    item = wp.tid()
    entry = work_items[item]
    data = world_data[entry[0]]
    prepare_gvs_threadlike_strain_at(
        entry[1],
        data.q_internal,
        data.link_local_to_global,
        data.link_basis,
        data.reference_strain,
        data.strain_workspace,
    )


@wp.func
def _gvs_local_moment(
    strain_workspace: wp.array4d[wp.float64],
    environment: int,
    segment: int,
    point: int,
    path: int,
    physical_points: wp.array2d[wp.float64],
    routing_intercepts: wp.array2d[wp.float64],
    routing_slopes: wp.array2d[wp.float64],
    epsilons: wp.array[wp.float64],
) -> wp.spatial_vectord:
    """Evaluate one routed local moment from a prepared GVS strain.

    Args:
        strain_workspace: Prepared quadrature strains ``(E, S, Q, 6)``.
        environment: Environment index.
        segment: Segment index.
        point: Interior quadrature-point index.
        path: Ordered routing-path index.
        physical_points: Global backbone coordinates ``(S, Q)``.
        routing_intercepts: Linear-routing intercept vectors ``(A, 3)``.
        routing_slopes: Linear-routing slope vectors ``(A, 3)``.
        epsilons: One-entry array containing the normalization threshold.

    Returns:
        Six-dimensional local moment and tangent basis.
    """
    s = physical_points[segment, point]
    offset = wp.vec3d(
        routing_intercepts[path, 0] + s * routing_slopes[path, 0],
        routing_intercepts[path, 1] + s * routing_slopes[path, 1],
        routing_intercepts[path, 2] + s * routing_slopes[path, 2],
    )
    slope = wp.vec3d(
        routing_slopes[path, 0],
        routing_slopes[path, 1],
        routing_slopes[path, 2],
    )
    omega = wp.vec3d(
        strain_workspace[environment, segment, point, 0],
        strain_workspace[environment, segment, point, 1],
        strain_workspace[environment, segment, point, 2],
    )
    linear = wp.vec3d(
        strain_workspace[environment, segment, point, 3],
        strain_workspace[environment, segment, point, 4],
        strain_workspace[environment, segment, point, 5],
    )
    tangent_raw = slope + wp.cross(omega, offset) + linear
    norm = wp.length(tangent_raw)
    tangent = wp.vec3d()
    if norm > epsilons[0]:
        tangent = tangent_raw / norm
    moment = wp.cross(offset, tangent)
    return wp.spatial_vectord(
        moment[0],
        moment[1],
        moment[2],
        tangent[0],
        tangent[1],
        tangent[2],
    )


@wp.func
def _find_link_coordinate(
    global_dof: int,
    link_global_to_local: wp.array2d[wp.int32],
) -> wp.vec2i:
    """Map an active coordinate to its owning link and local coordinate.

    Args:
        global_dof: Active generalized-coordinate index.
        link_global_to_local: Active-coordinate to link-local map.

    Returns:
        Pair ``(segment, local)`` or ``(-1, -1)`` for a joint coordinate.
    """
    segment = int(0)
    while segment < link_global_to_local.shape[0]:
        local = link_global_to_local[segment, global_dof]
        if local >= 0:
            return wp.vec2i(segment, local)
        segment += 1
    return wp.vec2i(-1, -1)


@wp.func
def gvs_threadlike_matrix_at(
    item: int,
    strain_workspace: wp.array4d[wp.float64],
    link_global_to_local: wp.array2d[wp.int32],
    link_basis: wp.array4d[wp.float64],
    physical_points: wp.array2d[wp.float64],
    integration_weights: wp.array2d[wp.float64],
    routing_intercepts: wp.array2d[wp.float64],
    routing_slopes: wp.array2d[wp.float64],
    path_start_segments: wp.array[wp.int32],
    path_end_segments: wp.array[wp.int32],
    coordinate_scales: wp.array[wp.float64],
    epsilons: wp.array[wp.float64],
    output: wp.array3d[wp.float64],
):
    """Integrate one complete environment-DOF-path matrix entry.

    Explicit indices address the supplied array views. Homogeneous wrappers pass the
    full batch; packed wrappers pass one world's views and local indices.

    Args:
        item: Flattened environment-coordinate-path index.
        strain_workspace: Prepared quadrature strains ``(E, S, Q, 6)``.
        link_global_to_local: Active-coordinate to link-local map.
        link_basis: Length-scaled link basis ``(S, Q, 6, L)``.
        physical_points: Global backbone coordinates ``(S, Q)``.
        integration_weights: Physical quadrature weights ``(S, Q)``.
        routing_intercepts: Linear-routing intercept vectors ``(A, 3)``.
        routing_slopes: Linear-routing slope vectors ``(A, 3)``.
        path_start_segments: Inclusive first segment for every path.
        path_end_segments: Inclusive last segment for every path.
        coordinate_scales: Signed or physical scale for every path.
        epsilons: One-entry array containing the normalization threshold.
        output: Caller-owned actuation matrix ``(E, D, A)``.

    Returns:
        None. Every matrix entry, including zeros, is written to ``output``.
    """
    num_paths = routing_intercepts.shape[0]
    num_dofs = link_global_to_local.shape[1]
    path = item % num_paths
    item = item // num_paths
    global_dof = item % num_dofs
    environment = item // num_dofs
    coordinate = _find_link_coordinate(global_dof, link_global_to_local)
    segment = coordinate[0]
    local = coordinate[1]
    value = wp.float64(0.0)
    if (
        local >= 0
        and segment >= path_start_segments[path]
        and (segment <= path_end_segments[path])
    ):
        point = int(0)
        while point < physical_points.shape[1]:
            local_moment = _gvs_local_moment(
                strain_workspace,
                environment,
                segment,
                point,
                path,
                physical_points,
                routing_intercepts,
                routing_slopes,
                epsilons,
            )
            projected = project_threadlike_moment(
                link_basis, segment, point, local, local_moment
            )
            value += integration_weights[segment, point] * projected
            point += 1
        value *= coordinate_scales[path]
    output[environment, global_dof, path] = value


@wp.struct
class GVSThreadlikeMatrixData:
    """Buffers for GVS threadlike matrix.

    Array fields are non-owning views; the caller must retain their allocations
    for every launch and captured graph. Homogeneous kernels receive this struct
    directly with batched fields spanning E worlds and shared structural fields.
    Packed kernels select it from a device array with E = 1 per descriptor; each
    descriptor may have its own structural dimensions and parameter values.

    Attributes:
        strain_workspace: Prepared quadrature strains ``(E, S, Q, 6)``.
        link_global_to_local: Active-coordinate to link-local map.
        link_basis: Length-scaled link basis ``(S, Q, 6, L)``.
        physical_points: Global backbone coordinates ``(S, Q)``.
        integration_weights: Physical quadrature weights ``(S, Q)``.
        routing_intercepts: Linear-routing intercept vectors ``(A, 3)``.
        routing_slopes: Linear-routing slope vectors ``(A, 3)``.
        path_start_segments: Inclusive first segment for every path.
        path_end_segments: Inclusive last segment for every path.
        coordinate_scales: Signed or physical scale for every path.
        epsilons: One-entry array containing the normalization threshold.
        output: Caller-owned actuation matrix ``(E, D, A)``.
    """

    strain_workspace: wp.array4d[wp.float64]
    link_global_to_local: wp.array2d[wp.int32]
    link_basis: wp.array4d[wp.float64]
    physical_points: wp.array2d[wp.float64]
    integration_weights: wp.array2d[wp.float64]
    routing_intercepts: wp.array2d[wp.float64]
    routing_slopes: wp.array2d[wp.float64]
    path_start_segments: wp.array[wp.int32]
    path_end_segments: wp.array[wp.int32]
    coordinate_scales: wp.array[wp.float64]
    epsilons: wp.array[wp.float64]
    output: wp.array3d[wp.float64]


@wp.kernel(enable_backward=False)
def homogeneous_gvs_threadlike_matrix_kernel(data: GVSThreadlikeMatrixData):
    """Integrate tendon actuation matrices for a homogeneous batch.

    All worlds use the same structural dimensions and coordinate layout. Dimensions:
    E = worlds, S = segments, Q = quadrature points, D = coordinates, A = actuator
    paths.

    Shared across worlds: ``link_global_to_local``, ``link_basis``,
    ``physical_points``, ``integration_weights``, ``routing_intercepts``,
    ``routing_slopes``, ``path_start_segments``, ``path_end_segments``,
    ``coordinate_scales``, ``epsilons``.

    State, computed operator, workspace and output arrays carry the world axis,
    either explicitly or flattened as documented by the struct. Values may differ by
    world.

    Launch with ``dim=E*D*A``: one thread per flattened world/coordinate/path index.

    Args:
        data: Shared GVSThreadlikeMatrixData layout referencing the complete homogeneous
            batch (E worlds). See the struct for field shapes and ownership.

    Returns:
        None. Every matrix entry, including zeros, is written to ``output``.
    """
    item = wp.tid()
    gvs_threadlike_matrix_at(
        item,
        data.strain_workspace,
        data.link_global_to_local,
        data.link_basis,
        data.physical_points,
        data.integration_weights,
        data.routing_intercepts,
        data.routing_slopes,
        data.path_start_segments,
        data.path_end_segments,
        data.coordinate_scales,
        data.epsilons,
        data.output,
    )


@wp.kernel(enable_backward=False)
def packed_gvs_threadlike_matrix_kernel(
    world_data: wp.array[GVSThreadlikeMatrixData],
    work_items: wp.array[wp.vec3i],
):
    """Integrate one complete environment-DOF-path matrix entry using packed world data.

    Each selected descriptor contains one world (E = 1). Structure and numerical
    model parameters may differ between worlds. Descriptors may share allocations
    when their values match.

    Launch with ``dim=len(work_items)``; each thread handles one work item.

    Args:
        world_data: Device array of per-world data views, including caller-owned
            outputs and workspaces. Keep every referenced allocation alive.
        work_items: INT32 triples ``(world_index, local_index, 0)``. The local
            index is flattened coordinate-path index. The third component is reserved.

    Returns:
        None. Every matrix entry, including zeros, is written to ``output``.
    """
    item = wp.tid()
    entry = work_items[item]
    data = world_data[entry[0]]
    gvs_threadlike_matrix_at(
        entry[1],
        data.strain_workspace,
        data.link_global_to_local,
        data.link_basis,
        data.physical_points,
        data.integration_weights,
        data.routing_intercepts,
        data.routing_slopes,
        data.path_start_segments,
        data.path_end_segments,
        data.coordinate_scales,
        data.epsilons,
        data.output,
    )


@wp.func
def gvs_threadlike_force_at(
    item: int,
    strain_workspace: wp.array4d[wp.float64],
    controls: wp.array2d[wp.float64],
    link_global_to_local: wp.array2d[wp.int32],
    link_basis: wp.array4d[wp.float64],
    physical_points: wp.array2d[wp.float64],
    integration_weights: wp.array2d[wp.float64],
    routing_intercepts: wp.array2d[wp.float64],
    routing_slopes: wp.array2d[wp.float64],
    path_start_segments: wp.array[wp.int32],
    path_end_segments: wp.array[wp.int32],
    coordinate_scales: wp.array[wp.float64],
    epsilons: wp.array[wp.float64],
    output: wp.array2d[wp.float64],
):
    """Reduce all paths for one active coordinate on Warp CPU.

    Explicit indices address the supplied array views. Homogeneous wrappers pass the
    full batch; packed wrappers pass one world's views and local indices.

    Args:
        item: Flattened environment-coordinate index.
        strain_workspace: Prepared quadrature strains ``(E, S, Q, 6)``.
        controls: Batched direct-effort controls ``(E, A)``.
        link_global_to_local: Active-coordinate to link-local map.
        link_basis: Length-scaled link basis ``(S, Q, 6, L)``.
        physical_points: Global backbone coordinates ``(S, Q)``.
        integration_weights: Physical quadrature weights ``(S, Q)``.
        routing_intercepts: Linear-routing intercept vectors ``(A, 3)``.
        routing_slopes: Linear-routing slope vectors ``(A, 3)``.
        path_start_segments: Inclusive first segment for every path.
        path_end_segments: Inclusive last segment for every path.
        coordinate_scales: Signed or physical scale for every path.
        epsilons: One-entry array containing the normalization threshold.
        output: Caller-owned generalized force ``(E, D)``.

    Returns:
        None. Every generalized-force entry is written to ``output``.
    """
    num_dofs = link_global_to_local.shape[1]
    global_dof = item % num_dofs
    environment = item // num_dofs
    coordinate = _find_link_coordinate(global_dof, link_global_to_local)
    segment = coordinate[0]
    local = coordinate[1]
    value = wp.float64(0.0)
    if local >= 0:
        path = int(0)
        while path < routing_intercepts.shape[0]:
            if (
                segment >= path_start_segments[path]
                and segment <= path_end_segments[path]
            ):
                effort = coordinate_scales[path] * controls[environment, path]
                point = int(0)
                while point < physical_points.shape[1]:
                    local_moment = _gvs_local_moment(
                        strain_workspace,
                        environment,
                        segment,
                        point,
                        path,
                        physical_points,
                        routing_intercepts,
                        routing_slopes,
                        epsilons,
                    )
                    projected = project_threadlike_moment(
                        link_basis, segment, point, local, local_moment
                    )
                    value += integration_weights[segment, point] * projected * effort
                    point += 1
            path += 1
    output[environment, global_dof] = value


@wp.struct
class GVSThreadlikeForceData:
    """Buffers for GVS threadlike force.

    Array fields are non-owning views; the caller must retain their allocations
    for every launch and captured graph. Homogeneous kernels receive this struct
    directly with batched fields spanning E worlds and shared structural fields.
    Packed kernels select it from a device array with E = 1 per descriptor; each
    descriptor may have its own structural dimensions and parameter values.

    Attributes:
        strain_workspace: Prepared quadrature strains ``(E, S, Q, 6)``.
        controls: Batched direct-effort controls ``(E, A)``.
        link_global_to_local: Active-coordinate to link-local map.
        link_basis: Length-scaled link basis ``(S, Q, 6, L)``.
        physical_points: Global backbone coordinates ``(S, Q)``.
        integration_weights: Physical quadrature weights ``(S, Q)``.
        routing_intercepts: Linear-routing intercept vectors ``(A, 3)``.
        routing_slopes: Linear-routing slope vectors ``(A, 3)``.
        path_start_segments: Inclusive first segment for every path.
        path_end_segments: Inclusive last segment for every path.
        coordinate_scales: Signed or physical scale for every path.
        epsilons: One-entry array containing the normalization threshold.
        output: Caller-owned generalized force ``(E, D)``.
    """

    strain_workspace: wp.array4d[wp.float64]
    controls: wp.array2d[wp.float64]
    link_global_to_local: wp.array2d[wp.int32]
    link_basis: wp.array4d[wp.float64]
    physical_points: wp.array2d[wp.float64]
    integration_weights: wp.array2d[wp.float64]
    routing_intercepts: wp.array2d[wp.float64]
    routing_slopes: wp.array2d[wp.float64]
    path_start_segments: wp.array[wp.int32]
    path_end_segments: wp.array[wp.int32]
    coordinate_scales: wp.array[wp.float64]
    epsilons: wp.array[wp.float64]
    output: wp.array2d[wp.float64]


@wp.kernel(enable_backward=False)
def homogeneous_gvs_threadlike_force_kernel(data: GVSThreadlikeForceData):
    """Integrate tendon forces for a homogeneous batch.

    All worlds use the same structural dimensions and coordinate layout. Dimensions:
    E = worlds, S = segments, Q = quadrature points, D = coordinates, A = actuator
    paths.

    Shared across worlds: ``link_global_to_local``, ``link_basis``,
    ``physical_points``, ``integration_weights``, ``routing_intercepts``,
    ``routing_slopes``, ``path_start_segments``, ``path_end_segments``,
    ``coordinate_scales``, ``epsilons``.

    State, computed operator, workspace and output arrays carry the world axis,
    either explicitly or flattened as documented by the struct. Values may differ by
    world.

    Launch with ``dim=E*D``: one thread per flattened world/coordinate index.

    Args:
        data: Shared GVSThreadlikeForceData layout referencing the complete homogeneous
            batch (E worlds). See the struct for field shapes and ownership.

    Returns:
        None. Every generalized-force entry is written to ``output``.
    """
    item = wp.tid()
    gvs_threadlike_force_at(
        item,
        data.strain_workspace,
        data.controls,
        data.link_global_to_local,
        data.link_basis,
        data.physical_points,
        data.integration_weights,
        data.routing_intercepts,
        data.routing_slopes,
        data.path_start_segments,
        data.path_end_segments,
        data.coordinate_scales,
        data.epsilons,
        data.output,
    )


@wp.kernel(enable_backward=False)
def packed_gvs_threadlike_force_kernel(
    world_data: wp.array[GVSThreadlikeForceData],
    work_items: wp.array[wp.vec3i],
):
    """Reduce all paths for one active coordinate on Warp CPU using packed world data.

    Each selected descriptor contains one world (E = 1). Structure and numerical
    model parameters may differ between worlds. Descriptors may share allocations
    when their values match.

    Launch with ``dim=len(work_items)``; each thread handles one work item.

    Args:
        world_data: Device array of per-world data views, including caller-owned
            outputs and workspaces. Keep every referenced allocation alive.
        work_items: INT32 triples ``(world_index, local_index, 0)``. The local
            index is generalized-coordinate index. The third component is reserved.

    Returns:
        None. Every generalized-force entry is written to ``output``.
    """
    item = wp.tid()
    entry = work_items[item]
    data = world_data[entry[0]]
    gvs_threadlike_force_at(
        entry[1],
        data.strain_workspace,
        data.controls,
        data.link_global_to_local,
        data.link_basis,
        data.physical_points,
        data.integration_weights,
        data.routing_intercepts,
        data.routing_slopes,
        data.path_start_segments,
        data.path_end_segments,
        data.coordinate_scales,
        data.epsilons,
        data.output,
    )


@wp.func
def gvs_threadlike_force_block_at(
    work_item: int,
    lane: int,
    strain_workspace: wp.array4d[wp.float64],
    controls: wp.array2d[wp.float64],
    link_local_to_global: wp.array2d[wp.int32],
    link_global_to_local: wp.array2d[wp.int32],
    link_basis: wp.array4d[wp.float64],
    physical_points: wp.array2d[wp.float64],
    integration_weights: wp.array2d[wp.float64],
    routing_intercepts: wp.array2d[wp.float64],
    routing_slopes: wp.array2d[wp.float64],
    path_start_segments: wp.array[wp.int32],
    path_end_segments: wp.array[wp.int32],
    coordinate_scales: wp.array[wp.float64],
    epsilons: wp.array[wp.float64],
    output: wp.array2d[wp.float64],
):
    """Reduce paths with one CUDA block per environment and segment.

    Explicit indices address the supplied array views. Homogeneous wrappers pass the
    full batch; packed wrappers pass one world's views and local indices.

    Args:
        work_item: Flattened environment-segment index.
        lane: Thread index within the cooperative work item.
        strain_workspace: Prepared quadrature strains ``(E, S, Q, 6)``.
        controls: Batched direct-effort controls ``(E, A)``.
        link_local_to_global: Padded link-local to active-coordinate map.
        link_global_to_local: Active-coordinate to link-local map.
        link_basis: Length-scaled link basis ``(S, Q, 6, L)``.
        physical_points: Global backbone coordinates ``(S, Q)``.
        integration_weights: Physical quadrature weights ``(S, Q)``.
        routing_intercepts: Linear-routing intercept vectors ``(A, 3)``.
        routing_slopes: Linear-routing slope vectors ``(A, 3)``.
        path_start_segments: Inclusive first segment for every path.
        path_end_segments: Inclusive last segment for every path.
        coordinate_scales: Signed or physical scale for every path.
        epsilons: One-entry array containing the normalization threshold.
        output: Caller-owned generalized force ``(E, D)``.

    Returns:
        None. Link-coordinate contributions are accumulated into ``output``;
        joint-only coordinates are written as exact zeros.
    """
    num_segments = link_local_to_global.shape[0]
    segment = work_item % num_segments
    environment = work_item // num_segments
    barrier = wp.tile_zeros(shape=(1,), dtype=wp.int32, storage="shared")
    local = lane
    while local < link_local_to_global.shape[1]:
        global_dof = link_local_to_global[segment, local]
        if global_dof >= 0:
            output[environment, global_dof] = wp.float64(0.0)
        local += wp.block_dim()
    if segment == 0:
        global_dof = lane
        while global_dof < output.shape[1]:
            coordinate = _find_link_coordinate(global_dof, link_global_to_local)
            if coordinate[1] < 0:
                output[environment, global_dof] = wp.float64(0.0)
            global_dof += wp.block_dim()
    wp.tile_scatter_masked(barrier, 0, int(0), lane == 0)
    num_points = physical_points.shape[1]
    path_point = lane
    while path_point < routing_intercepts.shape[0] * num_points:
        path = path_point // num_points
        point = path_point - path * num_points
        if segment >= path_start_segments[path] and segment <= path_end_segments[path]:
            local_moment = _gvs_local_moment(
                strain_workspace,
                environment,
                segment,
                point,
                path,
                physical_points,
                routing_intercepts,
                routing_slopes,
                epsilons,
            )
            effort_weight = (
                coordinate_scales[path]
                * controls[environment, path]
                * integration_weights[segment, point]
            )
            local = int(0)
            while local < link_local_to_global.shape[1]:
                global_dof = link_local_to_global[segment, local]
                if global_dof >= 0:
                    projected = project_threadlike_moment(
                        link_basis, segment, point, local, local_moment
                    )
                    wp.atomic_add(
                        output, environment, global_dof, effort_weight * projected
                    )
                local += 1
        path_point += wp.block_dim()


@wp.struct
class GVSThreadlikeForceBlockData:
    """Buffers for GVS threadlike force block.

    Array fields are non-owning views; the caller must retain their allocations
    for every launch and captured graph. Homogeneous kernels receive this struct
    directly with batched fields spanning E worlds and shared structural fields.
    Packed kernels select it from a device array with E = 1 per descriptor; each
    descriptor may have its own structural dimensions and parameter values.

    Attributes:
        strain_workspace: Prepared quadrature strains ``(E, S, Q, 6)``.
        controls: Batched direct-effort controls ``(E, A)``.
        link_local_to_global: Padded link-local to active-coordinate map.
        link_global_to_local: Active-coordinate to link-local map.
        link_basis: Length-scaled link basis ``(S, Q, 6, L)``.
        physical_points: Global backbone coordinates ``(S, Q)``.
        integration_weights: Physical quadrature weights ``(S, Q)``.
        routing_intercepts: Linear-routing intercept vectors ``(A, 3)``.
        routing_slopes: Linear-routing slope vectors ``(A, 3)``.
        path_start_segments: Inclusive first segment for every path.
        path_end_segments: Inclusive last segment for every path.
        coordinate_scales: Signed or physical scale for every path.
        epsilons: One-entry array containing the normalization threshold.
        output: Caller-owned generalized force ``(E, D)``.
    """

    strain_workspace: wp.array4d[wp.float64]
    controls: wp.array2d[wp.float64]
    link_local_to_global: wp.array2d[wp.int32]
    link_global_to_local: wp.array2d[wp.int32]
    link_basis: wp.array4d[wp.float64]
    physical_points: wp.array2d[wp.float64]
    integration_weights: wp.array2d[wp.float64]
    routing_intercepts: wp.array2d[wp.float64]
    routing_slopes: wp.array2d[wp.float64]
    path_start_segments: wp.array[wp.int32]
    path_end_segments: wp.array[wp.int32]
    coordinate_scales: wp.array[wp.float64]
    epsilons: wp.array[wp.float64]
    output: wp.array2d[wp.float64]


@wp.kernel(enable_backward=False)
def homogeneous_gvs_threadlike_force_block_kernel(data: GVSThreadlikeForceBlockData):
    """Integrate homogeneous tendon forces with 128 threads per segment.

    All worlds use the same structural dimensions and coordinate layout. Dimensions:
    E = worlds, S = segments, Q = quadrature points, D = coordinates, A = actuator
    paths.

    Shared across worlds: ``link_local_to_global``, ``link_global_to_local``,
    ``link_basis``, ``physical_points``, ``integration_weights``,
    ``routing_intercepts``, ``routing_slopes``, ``path_start_segments``,
    ``path_end_segments``, ``coordinate_scales``, ``epsilons``.

    State, computed operator, workspace and output arrays carry the world axis,
    either explicitly or flattened as documented by the struct. Values may differ by
    world.

    Launch with ``wp.launch_tiled(..., dim=E*S, block_dim=128)``. Exactly 128
    threads cooperate on each world/segment index.

    Args:
        data: Shared GVSThreadlikeForceBlockData layout referencing the complete homogeneous
            batch (E worlds). See the struct for field shapes and ownership.

    Returns:
        None. Link-coordinate contributions are accumulated into ``output``;
        joint-only coordinates are written as exact zeros.
    """
    work_item, lane = wp.tid()
    gvs_threadlike_force_block_at(
        work_item,
        lane,
        data.strain_workspace,
        data.controls,
        data.link_local_to_global,
        data.link_global_to_local,
        data.link_basis,
        data.physical_points,
        data.integration_weights,
        data.routing_intercepts,
        data.routing_slopes,
        data.path_start_segments,
        data.path_end_segments,
        data.coordinate_scales,
        data.epsilons,
        data.output,
    )


@wp.kernel(enable_backward=False)
def packed_gvs_threadlike_force_block_kernel(
    world_data: wp.array[GVSThreadlikeForceBlockData],
    work_items: wp.array[wp.vec3i],
):
    """Reduce paths with one CUDA block per environment and segment using packed world data.

    Each selected descriptor contains one world (E = 1). Structure and numerical
    model parameters may differ between worlds. Descriptors may share allocations
    when their values match.

    Launch with ``wp.launch_tiled(..., dim=len(work_items), block_dim=128)``.
    Each block cooperates on one work item; all lanes must participate.

    Args:
        world_data: Device array of per-world data views, including caller-owned
            outputs and workspaces. Keep every referenced allocation alive.
        work_items: INT32 triples ``(world_index, local_index, 0)``. The local
            index is local segment. The third component is reserved.

    Returns:
        None. Link-coordinate contributions are accumulated into ``output``;
        joint-only coordinates are written as exact zeros.
    """
    item, lane = wp.tid()
    entry = work_items[item]
    data = world_data[entry[0]]
    gvs_threadlike_force_block_at(
        entry[1],
        lane,
        data.strain_workspace,
        data.controls,
        data.link_local_to_global,
        data.link_global_to_local,
        data.link_basis,
        data.physical_points,
        data.integration_weights,
        data.routing_intercepts,
        data.routing_slopes,
        data.path_start_segments,
        data.path_end_segments,
        data.coordinate_scales,
        data.epsilons,
        data.output,
    )


def _launch_strain_preparation(
    q_internal,
    link_local_to_global,
    link_basis,
    reference_strain,
    strain_workspace,
):
    """Enqueue the shared first-stage GVS strain preparation.

    Args:
        q_internal: Batched internal configurations with shape ``(E, D)``.
        link_local_to_global: Padded link-local to active-coordinate map.
        link_basis: Length-scaled link basis ``(S, Q, 6, L)``.
        reference_strain: Reference strain ``(S, Q, 6)``.
        strain_workspace: Caller-owned output workspace ``(E, S, Q, 6)``.

    Returns:
        None. The launch is enqueued without synchronization.
    """
    data = GVSThreadlikeStrainData()
    data.q_internal = q_internal
    data.link_local_to_global = link_local_to_global
    data.link_basis = link_basis
    data.reference_strain = reference_strain
    data.strain_workspace = strain_workspace
    wp.launch(
        homogeneous_gvs_threadlike_strain_kernel,
        dim=q_internal.shape[0] * reference_strain.shape[0] * reference_strain.shape[1],
        inputs=[data],
        block_dim=128,
    )


def launch_homogeneous_gvs_threadlike_actuation_matrix(
    q_internal: wp.array2d[wp.float64],
    link_local_to_global: wp.array2d[wp.int32],
    link_global_to_local: wp.array2d[wp.int32],
    link_basis: wp.array4d[wp.float64],
    reference_strain: wp.array3d[wp.float64],
    physical_points: wp.array2d[wp.float64],
    integration_weights: wp.array2d[wp.float64],
    routing_intercepts: wp.array2d[wp.float64],
    routing_slopes: wp.array2d[wp.float64],
    path_start_segments: wp.array[wp.int32],
    path_end_segments: wp.array[wp.int32],
    coordinate_scales: wp.array[wp.float64],
    epsilons: wp.array[wp.float64],
    strain_workspace: wp.array4d[wp.float64],
    output: wp.array3d[wp.float64],
):
    """Launch gvs threadlike actuation matrix for a homogeneous batch.

    All worlds use the same structural dimensions and coordinate layout. Dimensions:
    E = worlds, S = segments, Q = quadrature points, D = coordinates, A = actuator
    paths.

    Shared across worlds: ``link_local_to_global``, ``link_global_to_local``,
    ``link_basis``, ``reference_strain``, ``physical_points``,
    ``integration_weights``, ``routing_intercepts``, ``routing_slopes``,
    ``path_start_segments``, ``path_end_segments``, ``coordinate_scales``,
    ``epsilons``.

    State, computed operator, workspace and output arrays carry the world axis,
    either explicitly or flattened as documented in Args. Their values may differ by
    world.

    The launcher derives its work grid from these common dimensions and enqueues the
    homogeneous kernels on the current Warp stream.

    Args:
        q_internal: Batched internal configurations with shape ``(E, D)``.
        link_local_to_global: Padded link-local to active-coordinate map.
        link_global_to_local: Active-coordinate to link-local map.
        link_basis: Length-scaled link basis ``(S, Q, 6, L)``.
        reference_strain: Reference strain ``(S, Q, 6)``.
        physical_points: Global backbone coordinates ``(S, Q)``.
        integration_weights: Physical quadrature weights ``(S, Q)``.
        routing_intercepts: Linear-routing intercept vectors ``(A, 3)``.
        routing_slopes: Linear-routing slope vectors ``(A, 3)``.
        path_start_segments: Inclusive first segment for every path.
        path_end_segments: Inclusive last segment for every path.
        coordinate_scales: Signed or physical scale for every path.
        epsilons: One-entry array containing the normalization threshold.
        strain_workspace: Caller-owned workspace ``(E, S, Q, 6)``.
        output: Caller-owned actuation matrix ``(E, D, A)``.

    Returns:
        result (None): Both launches run on the current Warp stream.

    Notes:
        The launcher allocates no arrays and performs no JAX call or data
        transfer, so callers may capture the fixed sequence in a CUDA graph.
    """
    _launch_strain_preparation(
        q_internal,
        link_local_to_global,
        link_basis,
        reference_strain,
        strain_workspace,
    )
    data = GVSThreadlikeMatrixData()
    data.strain_workspace = strain_workspace
    data.link_global_to_local = link_global_to_local
    data.link_basis = link_basis
    data.physical_points = physical_points
    data.integration_weights = integration_weights
    data.routing_intercepts = routing_intercepts
    data.routing_slopes = routing_slopes
    data.path_start_segments = path_start_segments
    data.path_end_segments = path_end_segments
    data.coordinate_scales = coordinate_scales
    data.epsilons = epsilons
    data.output = output
    wp.launch(
        homogeneous_gvs_threadlike_matrix_kernel,
        dim=q_internal.shape[0] * output.shape[1] * output.shape[2],
        inputs=[data],
        block_dim=128,
    )


def launch_homogeneous_gvs_threadlike_actuation_force(
    q_internal: wp.array2d[wp.float64],
    controls: wp.array2d[wp.float64],
    link_local_to_global: wp.array2d[wp.int32],
    link_global_to_local: wp.array2d[wp.int32],
    link_basis: wp.array4d[wp.float64],
    reference_strain: wp.array3d[wp.float64],
    physical_points: wp.array2d[wp.float64],
    integration_weights: wp.array2d[wp.float64],
    routing_intercepts: wp.array2d[wp.float64],
    routing_slopes: wp.array2d[wp.float64],
    path_start_segments: wp.array[wp.int32],
    path_end_segments: wp.array[wp.int32],
    coordinate_scales: wp.array[wp.float64],
    epsilons: wp.array[wp.float64],
    strain_workspace: wp.array4d[wp.float64],
    output: wp.array2d[wp.float64],
):
    """Prepare strains and fill a caller-owned fused GVS force in a homogeneous batch.

    All worlds use the same structural dimensions and coordinate layout. Dimensions:
    E = worlds, S = segments, Q = quadrature points, D = coordinates, A = actuator
    paths.

    Shared across worlds: ``link_local_to_global``, ``link_global_to_local``,
    ``link_basis``, ``reference_strain``, ``physical_points``,
    ``integration_weights``, ``routing_intercepts``, ``routing_slopes``,
    ``path_start_segments``, ``path_end_segments``, ``coordinate_scales``,
    ``epsilons``.

    State, computed operator, workspace and output arrays carry the world axis,
    either explicitly or flattened as documented in Args. Their values may differ by
    world.

    The launcher derives its work grid from these common dimensions and enqueues the
    homogeneous kernels on the current Warp stream.

    Args:
        q_internal: Batched internal configurations with shape ``(E, D)``.
        controls: Batched direct-effort controls ``(E, A)``.
        link_local_to_global: Padded link-local to active-coordinate map.
        link_global_to_local: Active-coordinate to link-local map.
        link_basis: Length-scaled link basis ``(S, Q, 6, L)``.
        reference_strain: Reference strain ``(S, Q, 6)``.
        physical_points: Global backbone coordinates ``(S, Q)``.
        integration_weights: Physical quadrature weights ``(S, Q)``.
        routing_intercepts: Linear-routing intercept vectors ``(A, 3)``.
        routing_slopes: Linear-routing slope vectors ``(A, 3)``.
        path_start_segments: Inclusive first segment for every path.
        path_end_segments: Inclusive last segment for every path.
        coordinate_scales: Signed or physical scale for every path.
        epsilons: One-entry array containing the normalization threshold.
        strain_workspace: Caller-owned workspace ``(E, S, Q, 6)``.
        output: Caller-owned generalized force ``(E, D)``.

    Returns:
        result (None): Both launches run on the current Warp stream.

    Notes:
        CUDA execution reduces path-point contributions cooperatively. The CPU
        kernel processes each coordinate separately. Neither path allocates arrays,
        invokes JAX, synchronizes, or transfers data.
    """
    _launch_strain_preparation(
        q_internal,
        link_local_to_global,
        link_basis,
        reference_strain,
        strain_workspace,
    )
    if q_internal.device.is_cuda:
        data = GVSThreadlikeForceBlockData()
        data.strain_workspace = strain_workspace
        data.controls = controls
        data.link_local_to_global = link_local_to_global
        data.link_global_to_local = link_global_to_local
        data.link_basis = link_basis
        data.physical_points = physical_points
        data.integration_weights = integration_weights
        data.routing_intercepts = routing_intercepts
        data.routing_slopes = routing_slopes
        data.path_start_segments = path_start_segments
        data.path_end_segments = path_end_segments
        data.coordinate_scales = coordinate_scales
        data.epsilons = epsilons
        data.output = output
        wp.launch_tiled(
            homogeneous_gvs_threadlike_force_block_kernel,
            dim=q_internal.shape[0] * link_local_to_global.shape[0],
            inputs=[data],
            block_dim=GVS_THREADLIKE_FORCE_BLOCK_DIM,
        )
    else:
        data = GVSThreadlikeForceData()
        data.strain_workspace = strain_workspace
        data.controls = controls
        data.link_global_to_local = link_global_to_local
        data.link_basis = link_basis
        data.physical_points = physical_points
        data.integration_weights = integration_weights
        data.routing_intercepts = routing_intercepts
        data.routing_slopes = routing_slopes
        data.path_start_segments = path_start_segments
        data.path_end_segments = path_end_segments
        data.coordinate_scales = coordinate_scales
        data.epsilons = epsilons
        data.output = output
        wp.launch(
            homogeneous_gvs_threadlike_force_kernel,
            dim=q_internal.shape[0] * output.shape[1],
            inputs=[data],
            block_dim=128,
        )


gvs_threadlike_actuation_matrix = wp.jax_callable(
    launch_homogeneous_gvs_threadlike_actuation_matrix, num_outputs=2
)
gvs_threadlike_actuation_force = wp.jax_callable(
    launch_homogeneous_gvs_threadlike_actuation_force, num_outputs=2
)


__all__ = [
    "GVS_THREADLIKE_FORCE_BLOCK_DIM",
    "homogeneous_gvs_threadlike_force_block_kernel",
    "homogeneous_gvs_threadlike_force_kernel",
    "homogeneous_gvs_threadlike_matrix_kernel",
    "launch_homogeneous_gvs_threadlike_actuation_force",
    "launch_homogeneous_gvs_threadlike_actuation_matrix",
    "homogeneous_gvs_threadlike_strain_kernel",
]


__all__ += [
    "GVSThreadlikeStrainData",
    "packed_prepare_gvs_threadlike_strain_kernel",
    "GVSThreadlikeMatrixData",
    "packed_gvs_threadlike_matrix_kernel",
    "GVSThreadlikeForceData",
    "packed_gvs_threadlike_force_kernel",
    "GVSThreadlikeForceBlockData",
    "packed_gvs_threadlike_force_block_kernel",
]


@wp.struct
class GVSParameterizedThreadlikeData:
    field: RodStrainData
    q_internal: wp.array2d[wp.float64]
    points: wp.array2d[wp.float64]
    lengths: wp.array[wp.float64]
    reference: wp.array3d[wp.float64]
    strain: wp.array4d[wp.float64]
    matrix: GVSThreadlikeMatrixData


@wp.func
def parameterized_threadlike_entry(
    data: GVSParameterizedThreadlikeData, environment: int, coordinate: int, path: int
) -> wp.float64:
    """One quadrature-integrated generalized force-to-path entry.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.
        environment: Zero-based simulation instance in the batch.
        coordinate: Row index of the local state buffer.
        path: Zero-based routed threadlike path index.

    Returns:
        One quadrature-integrated generalized force-to-path entry.
    """
    frame = data.matrix
    location = _find_link_coordinate(coordinate, frame.link_global_to_local)
    segment, local = location[0], location[1]
    result = wp.float64(0.0)
    if (
        local >= 0
        and segment >= frame.path_start_segments[path]
        and segment <= frame.path_end_segments[path]
    ):
        for point in range(data.points.shape[1]):
            moment = _gvs_local_moment(
                data.strain,
                environment,
                segment,
                point,
                path,
                frame.physical_points,
                frame.routing_intercepts,
                frame.routing_slopes,
                frame.epsilons,
            )
            gradient = strain_column(
                data.field,
                segment,
                data.points[segment, point],
                data.q_internal,
                environment,
                local,
                data.lengths[segment],
            )
            result += frame.integration_weights[segment, point] * wp.dot(
                gradient, moment
            )
        result *= frame.coordinate_scales[path]
    return result


@wp.kernel(enable_backward=False)
def parameterized_threadlike_strain(data: GVSParameterizedThreadlikeData):
    """Evaluate parameterized threadlike strain into caller-owned buffers.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.

    Returns:
        None. Writes the results into the caller-owned native output arrays.
    """
    environment, segment, point = wp.tid()
    value = strain_value(
        data.field,
        segment,
        data.points[segment, point],
        data.q_internal,
        environment,
        data.lengths[segment],
    )
    for row in range(6):
        data.strain[environment, segment, point, row] = (
            value[row] + data.reference[segment, point, row]
        )


@wp.kernel(enable_backward=False)
def parameterized_threadlike_matrix_kernel(data: GVSParameterizedThreadlikeData):
    """Evaluate parameterized threadlike matrix kernel into caller-owned buffers.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.

    Returns:
        None. Writes the results into the caller-owned native output arrays.
    """
    environment, coordinate, path = wp.tid()
    data.matrix.output[environment, coordinate, path] = parameterized_threadlike_entry(
        data, environment, coordinate, path
    )


@wp.kernel(enable_backward=False)
def parameterized_threadlike_force_kernel(
    data: GVSParameterizedThreadlikeData,
    controls: wp.array2d[wp.float64],
    output: wp.array2d[wp.float64],
):
    """Evaluate parameterized threadlike force kernel into caller-owned buffers.

    Args:
        data: Native operand structure containing inputs, workspace, and output
            references.
        controls: Actuator input values with the same leading batch dimension as
            configuration.
        output: Caller-owned output array, overwritten by the launched operation.

    Returns:
        None. Writes the results into the caller-owned native output arrays.
    """
    environment, coordinate = wp.tid()
    value = wp.float64(0.0)
    for path in range(controls.shape[1]):
        value += (
            parameterized_threadlike_entry(data, environment, coordinate, path)
            * controls[environment, path]
        )
    output[environment, coordinate] = value


def launch_parameterized_threadlike_matrix(
    q_internal: wp.array2d[wp.float64],
    link_local_to_global: wp.array2d[wp.int32],
    link_global_to_local: wp.array2d[wp.int32],
    link_basis: wp.array4d[wp.float64],
    reference_strain: wp.array3d[wp.float64],
    physical_points: wp.array2d[wp.float64],
    integration_weights: wp.array2d[wp.float64],
    routing_intercepts: wp.array2d[wp.float64],
    routing_slopes: wp.array2d[wp.float64],
    path_start_segments: wp.array[wp.int32],
    path_end_segments: wp.array[wp.int32],
    coordinate_scales: wp.array[wp.float64],
    epsilons: wp.array[wp.float64],
    kinds: wp.array2d[wp.int32],
    coordinates: wp.array3d[wp.int32],
    term_basis: wp.array3d[wp.int32],
    term_weights: wp.array3d[wp.float64],
    points: wp.array2d[wp.float64],
    lengths: wp.array[wp.float64],
    angular_scaling: int,
    strain_workspace: wp.array4d[wp.float64],
    output: wp.array3d[wp.float64],
):
    """Bind dense strain sampling to the shared threadlike virtual-work projection.

    Args:
        q_internal: Internal configuration in the model’s coordinate order.
        link_local_to_global: Padded link-local to active generalized-coordinate map.
        link_global_to_local: Active generalized-coordinate to padded link-local map.
        link_basis: Prepared fixed-basis samples for the shared routing contract.
        reference_strain: Physical reference strain in the system component order.
        physical_points: Physical backbone abscissae of material or routing quadrature
            nodes.
        integration_weights: Physical quadrature weights used to integrate along each
            link.
        routing_intercepts: Threadlike path offsets at each segment base.
        routing_slopes: Threadlike offset derivatives along each reference link.
        path_start_segments: First active segment index for each routed path.
        path_end_segments: Last active segment index for each routed path.
        coordinate_scales: Per-path force-to-control scaling factors.
        epsilons: Numerical tolerances for stable native norm and Lie-group evaluations.
        kinds: Native strain term tags: padding, fixed basis, sigmoid, or Gaussian
            pulse.
        coordinates: Native term-to-local-coordinate index table.
        term_basis: Fixed-family/order/slot descriptors for native strain terms.
        term_weights: Six-component strain weights for each native term.
        points: Normalized reference-link sampling abscissae.
        lengths: Physical length of each segment, in metres.
        angular_scaling: Whether angular strain rows use inverse-link-length scaling.
        strain_workspace: Caller-owned nodal strain and Jacobian workspace for routing
            integration.
        output: Caller-owned output array, overwritten by the launched operation.

    Returns:
        None. Writes the results into the caller-owned native output arrays.
    """
    data = GVSParameterizedThreadlikeData()
    data.field.kinds, data.field.coordinates = kinds, coordinates
    data.field.basis, data.field.weights = term_basis, term_weights
    data.field.mapping, data.field.global_coordinates = link_local_to_global, 1
    data.field.angular_scaling = angular_scaling
    data.q_internal, data.points, data.lengths = q_internal, points, lengths
    data.reference, data.strain = reference_strain, strain_workspace
    data.matrix.link_global_to_local = link_global_to_local
    data.matrix.physical_points, data.matrix.integration_weights = (
        physical_points,
        integration_weights,
    )
    data.matrix.routing_intercepts, data.matrix.routing_slopes = (
        routing_intercepts,
        routing_slopes,
    )
    data.matrix.path_start_segments, data.matrix.path_end_segments = (
        path_start_segments,
        path_end_segments,
    )
    data.matrix.coordinate_scales, data.matrix.epsilons = coordinate_scales, epsilons
    wp.launch(
        parameterized_threadlike_strain,
        dim=strain_workspace.shape[:3],
        inputs=[data],
        device=q_internal.device,
    )
    data.matrix.output = output
    wp.launch(
        parameterized_threadlike_matrix_kernel,
        dim=output.shape,
        inputs=[data],
        device=q_internal.device,
    )


parameterized_threadlike_matrix = wp.jax_callable(
    launch_parameterized_threadlike_matrix, num_outputs=2
)


def launch_parameterized_threadlike_force(
    q_internal: wp.array2d[wp.float64],
    controls: wp.array2d[wp.float64],
    link_local_to_global: wp.array2d[wp.int32],
    link_global_to_local: wp.array2d[wp.int32],
    link_basis: wp.array4d[wp.float64],
    reference_strain: wp.array3d[wp.float64],
    physical_points: wp.array2d[wp.float64],
    integration_weights: wp.array2d[wp.float64],
    routing_intercepts: wp.array2d[wp.float64],
    routing_slopes: wp.array2d[wp.float64],
    path_start_segments: wp.array[wp.int32],
    path_end_segments: wp.array[wp.int32],
    coordinate_scales: wp.array[wp.float64],
    epsilons: wp.array[wp.float64],
    kinds: wp.array2d[wp.int32],
    coordinates: wp.array3d[wp.int32],
    term_basis: wp.array3d[wp.int32],
    term_weights: wp.array3d[wp.float64],
    points: wp.array2d[wp.float64],
    lengths: wp.array[wp.float64],
    angular_scaling: int,
    strain_workspace: wp.array4d[wp.float64],
    output: wp.array2d[wp.float64],
):
    """Bind dense strain sampling to the shared threadlike virtual-work projection.

    Args:
        q_internal: Internal configuration in the model’s coordinate order.
        controls: Actuator input values with the same leading batch dimension as
            configuration.
        link_local_to_global: Padded link-local to active generalized-coordinate map.
        link_global_to_local: Active generalized-coordinate to padded link-local map.
        link_basis: Prepared fixed-basis samples for the shared routing contract.
        reference_strain: Physical reference strain in the system component order.
        physical_points: Physical backbone abscissae of material or routing quadrature
            nodes.
        integration_weights: Physical quadrature weights used to integrate along each
            link.
        routing_intercepts: Threadlike path offsets at each segment base.
        routing_slopes: Threadlike offset derivatives along each reference link.
        path_start_segments: First active segment index for each routed path.
        path_end_segments: Last active segment index for each routed path.
        coordinate_scales: Per-path force-to-control scaling factors.
        epsilons: Numerical tolerances for stable native norm and Lie-group evaluations.
        kinds: Native strain term tags: padding, fixed basis, sigmoid, or Gaussian
            pulse.
        coordinates: Native term-to-local-coordinate index table.
        term_basis: Fixed-family/order/slot descriptors for native strain terms.
        term_weights: Six-component strain weights for each native term.
        points: Normalized reference-link sampling abscissae.
        lengths: Physical length of each segment, in metres.
        angular_scaling: Whether angular strain rows use inverse-link-length scaling.
        strain_workspace: Caller-owned nodal strain and Jacobian workspace for routing
            integration.
        output: Caller-owned output array, overwritten by the launched operation.

    Returns:
        None. Writes the results into the caller-owned native output arrays.
    """
    data = GVSParameterizedThreadlikeData()
    data.field.kinds, data.field.coordinates = kinds, coordinates
    data.field.basis, data.field.weights = term_basis, term_weights
    data.field.mapping, data.field.global_coordinates = link_local_to_global, 1
    data.field.angular_scaling = angular_scaling
    data.q_internal, data.points, data.lengths = q_internal, points, lengths
    data.reference, data.strain = reference_strain, strain_workspace
    data.matrix.link_global_to_local = link_global_to_local
    data.matrix.physical_points, data.matrix.integration_weights = (
        physical_points,
        integration_weights,
    )
    data.matrix.routing_intercepts, data.matrix.routing_slopes = (
        routing_intercepts,
        routing_slopes,
    )
    data.matrix.path_start_segments, data.matrix.path_end_segments = (
        path_start_segments,
        path_end_segments,
    )
    data.matrix.coordinate_scales, data.matrix.epsilons = coordinate_scales, epsilons
    wp.launch(
        parameterized_threadlike_strain,
        dim=strain_workspace.shape[:3],
        inputs=[data],
        device=q_internal.device,
    )
    wp.launch(
        parameterized_threadlike_force_kernel,
        dim=output.shape,
        inputs=[data, controls, output],
        device=q_internal.device,
    )


parameterized_threadlike_force = wp.jax_callable(
    launch_parameterized_threadlike_force, num_outputs=2
)

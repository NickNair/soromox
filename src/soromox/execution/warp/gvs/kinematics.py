# ruff: noqa: SIM109, UP018
"""Fused, runtime-shaped GVS pose and inertial-Jacobian Warp kernels."""

from __future__ import annotations

from typing import Any

import warp as wp

from soromox.execution.warp.rod.samples.spatial_cells import (
    SPATIAL_DIM,
    SpatialCellSamplesData,
    _relative_pose_from_inverse_adjoint,
    _store_node_pose,
    material_sample_at,
    rod_samples_at,
    segment_start_at,
)
from soromox.execution.warp.rod.strain import RodStrainData

wp.set_module_options({"enable_backward": False})


@wp.func
def gvs_node_poses_at(
    environment: int,
    joint_adjoint: wp.array2d[wp.float64],
    cell_adjoint: wp.array2d[wp.float64],
    base_transform: wp.array2d[wp.float64],
    segment_lengths: wp.array[wp.float64],
    num_cells_array: wp.array[wp.int32],
    node_pose: wp.array2d[wp.float64],
):
    """Build GVS cell-boundary poses without Jacobian propagation.

    Explicit indices address the supplied array views. Homogeneous wrappers pass the
    full batch; packed wrappers pass one world's views and local indices.

    Args:
        environment: Batch row in the supplied arrays; use zero for a single-world view.
        joint_adjoint: Flattened inverse adjoints for every joint.
        cell_adjoint: Flattened inverse adjoints for every full link cell.
        base_transform: Absolute robot base transform.
        segment_lengths: Physical link lengths used for the segment count.
        num_cells_array: One-entry array containing the padded cell count.
        node_pose: Caller-owned flattened node-pose workspace.

    Returns:
        None. Cell-boundary poses are written in place.
    """
    num_segments = segment_lengths.shape[0]
    num_cells = num_cells_array[0]
    current_pose = wp.mat44d()
    row = int(0)
    while row < 4:
        column = int(0)
        while column < 4:
            current_pose[row, column] = base_transform[row, column]
            column += 1
        row += 1
    segment = int(0)
    while segment < num_segments:
        joint_base = (environment * num_segments + segment) * SPATIAL_DIM
        current_pose = current_pose * _relative_pose_from_inverse_adjoint(
            joint_adjoint, joint_base
        )
        node_item = (environment * num_segments + segment) * (num_cells + 1)
        _store_node_pose(node_pose, node_item, current_pose)
        cell = int(0)
        while cell < num_cells:
            cell_base = (
                (environment * num_segments + segment) * num_cells + cell
            ) * SPATIAL_DIM
            current_pose = current_pose * _relative_pose_from_inverse_adjoint(
                cell_adjoint, cell_base
            )
            _store_node_pose(node_pose, node_item + cell + 1, current_pose)
            cell += 1
        segment += 1


@wp.struct
class GVSNodePosesData:
    """Buffers for GVS node poses.

    Array fields are non-owning views; the caller must retain their allocations
    for every launch and captured graph. Homogeneous kernels receive this struct
    directly with batched fields spanning E worlds and shared structural fields.
    Packed kernels select it from a device array with E = 1 per descriptor; each
    descriptor may have its own structural dimensions and parameter values.

    Attributes:
        joint_adjoint: Flattened inverse adjoints for every joint.
        cell_adjoint: Flattened inverse adjoints for every full link cell.
        base_transform: Absolute robot base transform.
        segment_lengths: Physical link lengths used for the segment count.
        num_cells_array: One-entry array containing the padded cell count.
        node_pose: Caller-owned flattened node-pose workspace.
    """

    joint_adjoint: wp.array2d[wp.float64]
    cell_adjoint: wp.array2d[wp.float64]
    base_transform: wp.array2d[wp.float64]
    segment_lengths: wp.array[wp.float64]
    num_cells_array: wp.array[wp.int32]
    node_pose: wp.array2d[wp.float64]


@wp.kernel(enable_backward=False)
def homogeneous_gvs_node_poses_kernel(data: GVSNodePosesData):
    """Propagate boundary poses for a homogeneous batch.

    All worlds use the same structural dimensions and coordinate layout. Dimensions:
    E = worlds.

    Shared across worlds: ``base_transform``, ``segment_lengths``,
    ``num_cells_array``.

    State, computed operator, workspace and output arrays carry the world axis,
    either explicitly or flattened as documented by the struct. Values may differ by
    world.

    Launch with ``dim=E``: one thread traverses each world.

    Args:
        data: Shared GVSNodePosesData layout referencing the complete homogeneous
            batch (E worlds). See the struct for field shapes and ownership.

    Returns:
        None. Cell-boundary poses are written in place.
    """
    environment = wp.tid()
    gvs_node_poses_at(
        environment,
        data.joint_adjoint,
        data.cell_adjoint,
        data.base_transform,
        data.segment_lengths,
        data.num_cells_array,
        data.node_pose,
    )


@wp.kernel(enable_backward=False)
def packed_gvs_node_poses_kernel(
    world_data: wp.array[GVSNodePosesData], work_items: wp.array[wp.vec3i]
):
    """Build GVS cell-boundary poses without Jacobian propagation using packed world data.

    Each selected descriptor contains one world (E = 1). Structure and numerical
    model parameters may differ between worlds. Descriptors may share allocations
    when their values match.

    Launch with ``dim=len(work_items)``; each thread handles one work item.

    Args:
        world_data: Device array of per-world data views, including caller-owned
            outputs and workspaces. Keep every referenced allocation alive.
        work_items: INT32 triples ``(world_index, local_index, 0)``. The local
            index is zero (one work item per world). The third component is reserved.

    Returns:
        None. Cell-boundary poses are written in place.
    """
    item = wp.tid()
    entry = work_items[item]
    data = world_data[entry[0]]
    gvs_node_poses_at(
        0,
        data.joint_adjoint,
        data.cell_adjoint,
        data.base_transform,
        data.segment_lengths,
        data.num_cells_array,
        data.node_pose,
    )


@wp.func
def gvs_node_states_at(
    environment: int,
    joint_adjoint: wp.array2d[wp.float64],
    joint_tangent: wp.array2d[wp.float64],
    cell_adjoint: wp.array2d[wp.float64],
    cell_tangent_local: wp.array2d[wp.float64],
    link_global_to_local: wp.array2d[wp.int32],
    base_transform: wp.array2d[wp.float64],
    num_cells_array: wp.array[wp.int32],
    node_pose: wp.array2d[wp.float64],
    node_jacobian: wp.array2d[wp.float64],
):
    """Build reusable GVS cell-boundary pose and body-Jacobian states.

    Explicit indices address the supplied array views. Homogeneous wrappers pass the
    full batch; packed wrappers pass one world's views and local indices.

    Args:
        environment: Batch row in the supplied arrays; use zero for a single-world view.
        joint_adjoint: Flattened inverse adjoints for every joint.
        joint_tangent: Joint tangents in active coordinates.
        cell_adjoint: Flattened inverse adjoints for every full link cell.
        cell_tangent_local: Full-cell tangents in padded local coordinates.
        link_global_to_local: Active-to-local link-coordinate map.
        base_transform: Absolute robot base transform.
        num_cells_array: One-entry array containing the padded cell count.
        node_pose: Caller-owned flattened node-pose workspace.
        node_jacobian: Caller-owned flattened body-Jacobian workspace.

    Returns:
        None. Boundary states are written in place.
    """
    num_dofs = link_global_to_local.shape[1]
    num_segments = link_global_to_local.shape[0]
    num_cells = num_cells_array[0]
    current_pose = wp.mat44d()
    row = int(0)
    while row < 4:
        column = int(0)
        while column < 4:
            current_pose[row, column] = base_transform[row, column]
            column += 1
        row += 1
    segment = int(0)
    while segment < num_segments:
        joint_base = (environment * num_segments + segment) * SPATIAL_DIM
        relative = _relative_pose_from_inverse_adjoint(joint_adjoint, joint_base)
        current_pose = current_pose * relative
        node_item = (environment * num_segments + segment) * (num_cells + 1)
        _store_node_pose(node_pose, node_item, current_pose)
        row = int(0)
        while row < SPATIAL_DIM:
            column = int(0)
            while column < num_dofs:
                value = wp.float64(0.0)
                k = int(0)
                while k < SPATIAL_DIM:
                    previous = wp.float64(0.0)
                    if segment > 0:
                        previous = node_jacobian[
                            (
                                (environment * num_segments + segment - 1)
                                * (num_cells + 1)
                                + num_cells
                            )
                            * SPATIAL_DIM
                            + k,
                            column,
                        ]
                    value += joint_adjoint[joint_base + row, k] * (
                        previous + joint_tangent[joint_base + k, column]
                    )
                    k += 1
                node_jacobian[node_item * SPATIAL_DIM + row, column] = value
                column += 1
            row += 1
        cell = int(0)
        while cell < num_cells:
            cell_base = (
                (environment * num_segments + segment) * num_cells + cell
            ) * SPATIAL_DIM
            relative = _relative_pose_from_inverse_adjoint(cell_adjoint, cell_base)
            current_pose = current_pose * relative
            previous_item = node_item + cell
            next_item = previous_item + 1
            _store_node_pose(node_pose, next_item, current_pose)
            row = int(0)
            while row < SPATIAL_DIM:
                column = int(0)
                while column < num_dofs:
                    local = link_global_to_local[segment, column]
                    value = wp.float64(0.0)
                    k = int(0)
                    while k < SPATIAL_DIM:
                        tangent = wp.float64(0.0)
                        if local >= 0:
                            tangent = cell_tangent_local[cell_base + k, local]
                        value += cell_adjoint[cell_base + row, k] * (
                            node_jacobian[previous_item * SPATIAL_DIM + k, column]
                            + tangent
                        )
                        k += 1
                    node_jacobian[next_item * SPATIAL_DIM + row, column] = value
                    column += 1
                row += 1
            cell += 1
        segment += 1


@wp.struct
class GVSNodeStatesData:
    """Buffers for GVS node states.

    Array fields are non-owning views; the caller must retain their allocations
    for every launch and captured graph. Homogeneous kernels receive this struct
    directly with batched fields spanning E worlds and shared structural fields.
    Packed kernels select it from a device array with E = 1 per descriptor; each
    descriptor may have its own structural dimensions and parameter values.

    Attributes:
        joint_adjoint: Flattened inverse adjoints for every joint.
        joint_tangent: Joint tangents in active coordinates.
        cell_adjoint: Flattened inverse adjoints for every full link cell.
        cell_tangent_local: Full-cell tangents in padded local coordinates.
        link_global_to_local: Active-to-local link-coordinate map.
        base_transform: Absolute robot base transform.
        num_cells_array: One-entry array containing the padded cell count.
        node_pose: Caller-owned flattened node-pose workspace.
        node_jacobian: Caller-owned flattened body-Jacobian workspace.
    """

    joint_adjoint: wp.array2d[wp.float64]
    joint_tangent: wp.array2d[wp.float64]
    cell_adjoint: wp.array2d[wp.float64]
    cell_tangent_local: wp.array2d[wp.float64]
    link_global_to_local: wp.array2d[wp.int32]
    base_transform: wp.array2d[wp.float64]
    num_cells_array: wp.array[wp.int32]
    node_pose: wp.array2d[wp.float64]
    node_jacobian: wp.array2d[wp.float64]


@wp.kernel(enable_backward=False)
def homogeneous_gvs_node_states_kernel(data: GVSNodeStatesData):
    """Propagate boundary poses and Jacobians for a homogeneous batch.

    All worlds use the same structural dimensions and coordinate layout. Dimensions:
    E = worlds.

    Shared across worlds: ``link_global_to_local``, ``base_transform``,
    ``num_cells_array``.

    State, computed operator, workspace and output arrays carry the world axis,
    either explicitly or flattened as documented by the struct. Values may differ by
    world.

    Launch with ``dim=E``: one thread traverses each world.

    Args:
        data: Shared GVSNodeStatesData layout referencing the complete homogeneous
            batch (E worlds). See the struct for field shapes and ownership.

    Returns:
        None. Boundary states are written in place.
    """
    environment = wp.tid()
    gvs_node_states_at(
        environment,
        data.joint_adjoint,
        data.joint_tangent,
        data.cell_adjoint,
        data.cell_tangent_local,
        data.link_global_to_local,
        data.base_transform,
        data.num_cells_array,
        data.node_pose,
        data.node_jacobian,
    )


@wp.kernel(enable_backward=False)
def packed_gvs_node_states_kernel(
    world_data: wp.array[GVSNodeStatesData], work_items: wp.array[wp.vec3i]
):
    """Build reusable GVS cell-boundary pose and body-Jacobian states using packed world data.

    Each selected descriptor contains one world (E = 1). Structure and numerical
    model parameters may differ between worlds. Descriptors may share allocations
    when their values match.

    Launch with ``dim=len(work_items)``; each thread handles one work item.

    Args:
        world_data: Device array of per-world data views, including caller-owned
            outputs and workspaces. Keep every referenced allocation alive.
        work_items: INT32 triples ``(world_index, local_index, 0)``. The local
            index is zero (one work item per world). The third component is reserved.

    Returns:
        None. Boundary states are written in place.
    """
    item = wp.tid()
    entry = work_items[item]
    data = world_data[entry[0]]
    gvs_node_states_at(
        0,
        data.joint_adjoint,
        data.joint_tangent,
        data.cell_adjoint,
        data.cell_tangent_local,
        data.link_global_to_local,
        data.base_transform,
        data.num_cells_array,
        data.node_pose,
        data.node_jacobian,
    )


@wp.func
def gvs_cooperative_node_states_at(
    environment: int,
    lane: int,
    joint_adjoint: wp.array2d[wp.float64],
    joint_tangent: wp.array2d[wp.float64],
    cell_adjoint: wp.array2d[wp.float64],
    cell_tangent_local: wp.array2d[wp.float64],
    link_global_to_local: wp.array2d[wp.int32],
    base_transform: wp.array2d[wp.float64],
    num_cells_array: wp.array[wp.int32],
    node_pose: wp.array2d[wp.float64],
    node_jacobian: wp.array2d[wp.float64],
):
    """Build GVS boundary states cooperatively on CUDA.

    Explicit indices address the supplied array views. Homogeneous wrappers pass the
    full batch; packed wrappers pass one world's views and local indices.

    One persistent block owns an environment. Joint and cell traversal remains
    serial, while the six-by-DOF Jacobian propagation is distributed across
    lanes. This is the CUDA schedule for the same recurrence implemented by
    :func:`homogeneous_gvs_node_states_kernel`.

    Args:
        environment: Batch row in the supplied arrays; use zero for a single-world view.
        lane: Thread index within the cooperative work item.
        joint_adjoint: Flattened inverse adjoints for every joint.
        joint_tangent: Joint tangents in active coordinates.
        cell_adjoint: Flattened inverse adjoints for every full link cell.
        cell_tangent_local: Full-cell tangents in padded local coordinates.
        link_global_to_local: Active-to-local link-coordinate map.
        base_transform: Absolute robot base transform.
        num_cells_array: One-entry array containing the padded cell count.
        node_pose: Caller-owned flattened node-pose workspace.
        node_jacobian: Caller-owned flattened body-Jacobian workspace.

    Returns:
        None. Boundary states are written in place.
    """
    num_dofs = link_global_to_local.shape[1]
    num_segments = link_global_to_local.shape[0]
    num_cells = num_cells_array[0]
    barrier = wp.tile_zeros(shape=(1,), dtype=wp.int32, storage="shared")
    current_pose = wp.mat44d()
    if lane == 0:
        row = int(0)
        while row < 4:
            column = int(0)
            while column < 4:
                current_pose[row, column] = base_transform[row, column]
                column += 1
            row += 1
    wp.tile_scatter_masked(barrier, 0, int(0), lane == 0)
    segment = int(0)
    while segment < num_segments:
        joint_base = (environment * num_segments + segment) * SPATIAL_DIM
        node_item = (environment * num_segments + segment) * (num_cells + 1)
        if lane == 0:
            current_pose = current_pose * _relative_pose_from_inverse_adjoint(
                joint_adjoint, joint_base
            )
            _store_node_pose(node_pose, node_item, current_pose)
        entry = lane
        while entry < SPATIAL_DIM * num_dofs:
            row = entry // num_dofs
            column = entry - row * num_dofs
            value = wp.float64(0.0)
            k = int(0)
            while k < SPATIAL_DIM:
                previous = wp.float64(0.0)
                if segment > 0:
                    previous = node_jacobian[
                        (
                            (environment * num_segments + segment - 1) * (num_cells + 1)
                            + num_cells
                        )
                        * SPATIAL_DIM
                        + k,
                        column,
                    ]
                value += joint_adjoint[joint_base + row, k] * (
                    previous + joint_tangent[joint_base + k, column]
                )
                k += 1
            node_jacobian[node_item * SPATIAL_DIM + row, column] = value
            entry += wp.block_dim()
        wp.tile_scatter_masked(barrier, 0, int(0), lane == 0)
        cell = int(0)
        while cell < num_cells:
            cell_base = (
                (environment * num_segments + segment) * num_cells + cell
            ) * SPATIAL_DIM
            previous_item = node_item + cell
            next_item = previous_item + 1
            if lane == 0:
                current_pose = current_pose * _relative_pose_from_inverse_adjoint(
                    cell_adjoint, cell_base
                )
                _store_node_pose(node_pose, next_item, current_pose)
            entry = lane
            while entry < SPATIAL_DIM * num_dofs:
                row = entry // num_dofs
                column = entry - row * num_dofs
                local = link_global_to_local[segment, column]
                value = wp.float64(0.0)
                k = int(0)
                while k < SPATIAL_DIM:
                    tangent = wp.float64(0.0)
                    if local >= 0:
                        tangent = cell_tangent_local[cell_base + k, local]
                    value += cell_adjoint[cell_base + row, k] * (
                        node_jacobian[previous_item * SPATIAL_DIM + k, column] + tangent
                    )
                    k += 1
                node_jacobian[next_item * SPATIAL_DIM + row, column] = value
                entry += wp.block_dim()
            wp.tile_scatter_masked(barrier, 0, int(0), lane == 0)
            cell += 1
        segment += 1


@wp.kernel(enable_backward=False)
def homogeneous_gvs_cooperative_node_states_kernel(data: GVSNodeStatesData):
    """Propagate homogeneous boundary poses and Jacobians cooperatively.

    All worlds use the same structural dimensions and coordinate layout. Dimensions:
    E = worlds, B = threads per block.

    Shared across worlds: ``link_global_to_local``, ``base_transform``,
    ``num_cells_array``.

    State, computed operator, workspace and output arrays carry the world axis,
    either explicitly or flattened as documented by the struct. Values may differ by
    world.

    Launch with ``wp.launch_tiled(..., dim=E, block_dim=B)`` with at least 32 CUDA
    threads per block; all lanes cooperate on one world.

    One persistent block owns an environment. Joint and cell traversal remains
    serial, while the six-by-DOF Jacobian propagation is distributed across
    lanes. This is the CUDA schedule for the same recurrence implemented by
    :func:`homogeneous_gvs_node_states_kernel`.

    Args:
        data: Shared GVSNodeStatesData layout referencing the complete homogeneous
            batch (E worlds). See the struct for field shapes and ownership.

    Returns:
        None. Boundary states are written in place.
    """
    environment, lane = wp.tid()
    gvs_cooperative_node_states_at(
        environment,
        lane,
        data.joint_adjoint,
        data.joint_tangent,
        data.cell_adjoint,
        data.cell_tangent_local,
        data.link_global_to_local,
        data.base_transform,
        data.num_cells_array,
        data.node_pose,
        data.node_jacobian,
    )


@wp.kernel(enable_backward=False)
def packed_gvs_cooperative_node_states_kernel(
    world_data: wp.array[GVSNodeStatesData],
    work_items: wp.array[wp.vec3i],
):
    """Build GVS boundary states cooperatively on CUDA using packed world data.

    Each selected descriptor contains one world (E = 1). Structure and numerical
    model parameters may differ between worlds. Descriptors may share allocations
    when their values match.

    Launch with ``wp.launch_tiled(..., dim=len(work_items), block_dim=B)``.
    Each block cooperates on one work item; all lanes must participate.
    Use at least 32 threads per CUDA block.

    Args:
        world_data: Device array of per-world data views, including caller-owned
            outputs and workspaces. Keep every referenced allocation alive.
        work_items: INT32 triples ``(world_index, local_index, 0)``. The local
            index is zero (one work item per world). The third component is reserved.

    Returns:
        None. Boundary states are written in place.
    """
    item, lane = wp.tid()
    entry = work_items[item]
    data = world_data[entry[0]]
    gvs_cooperative_node_states_at(
        0,
        lane,
        data.joint_adjoint,
        data.joint_tangent,
        data.cell_adjoint,
        data.cell_tangent_local,
        data.link_global_to_local,
        data.base_transform,
        data.num_cells_array,
        data.node_pose,
        data.node_jacobian,
    )


@wp.func
def _sample_inputs(data: Any) -> SpatialCellSamplesData:
    """Bind the inputs shared by the pose and Jacobian sample kernels.

    Args:
        data: Pose or Jacobian descriptor for one world or homogeneous batch.

    Returns:
        Spatial sampler with the common inputs bound. The caller supplies
        the requested output and any Jacobian inputs.
    """
    samples = SpatialCellSamplesData()
    samples.strain = data.strain
    samples.q_internal = data.q_internal
    samples.s = data.s
    samples.link_local_to_global = data.link_local_to_global
    samples.link_basis_rows = data.link_basis_rows
    samples.link_constant_strain = data.link_constant_strain
    samples.link_reference_z1 = data.link_reference_z1
    samples.link_reference_z2 = data.link_reference_z2
    samples.segment_lengths = data.segment_lengths
    samples.segment_starts = data.segment_starts
    samples.integration_points = data.integration_points
    samples.basis_type_index = data.basis_type_index
    samples.basis_active_params = data.basis_active_params
    samples.basis_order_params = data.basis_order_params
    samples.magnus_points = data.magnus_points
    samples.scale_rotations_array = data.scale_rotations_array
    samples.epsilons = data.epsilons
    samples.num_cells_array = data.num_cells_array
    samples.node_pose = data.node_pose
    return samples


@wp.struct
class GVSPoseSamplesData:
    """Buffers for GVS pose samples.

    Array fields are non-owning views; the caller must retain their allocations
    for every launch and captured graph. Homogeneous kernels receive this struct
    directly with batched fields spanning E worlds and shared structural fields.
    Packed kernels select it from a device array with E = 1 per descriptor; each
    descriptor may have its own structural dimensions and parameter values.

    Attributes:
        q_internal: Batched internal configurations ``(E, D)``.
        s: Per-environment abscissae with shape ``(E, N)``.
        link_local_to_global: Padded local-to-active link-coordinate map.
        link_basis_rows: Spatial row occupied by every local basis column.
        link_constant_strain: INT32 flags for constant strain, one per segment.
        link_reference_z1: Reference strain at first Magnus nodes.
        link_reference_z2: Reference strain at second Magnus nodes.
        segment_lengths: Physical link lengths.
        segment_starts: Cumulative link-start positions.
        integration_points: Normalized cell-boundary coordinates.
        basis_type_index: Basis-family index for every segment.
        basis_active_params: Per-row basis activation parameters.
        basis_order_params: Per-row basis-order parameters.
        magnus_points: Two normalized Gauss points within a partial cell.
        scale_rotations_array: One-entry rotational-basis scaling flag.
        epsilons: Exponential and tangent thresholds.
        num_cells_array: One-entry array containing the padded cell count.
        node_pose: Precomputed flattened node poses.
        poses: Caller-owned SE(3) pose output.
    """

    strain: RodStrainData
    q_internal: wp.array2d[wp.float64]
    s: wp.array2d[wp.float64]
    link_local_to_global: wp.array2d[wp.int32]
    link_basis_rows: wp.array2d[wp.int32]
    link_constant_strain: wp.array[wp.int32]
    link_reference_z1: wp.array2d[wp.float64]
    link_reference_z2: wp.array2d[wp.float64]
    segment_lengths: wp.array[wp.float64]
    segment_starts: wp.array[wp.float64]
    integration_points: wp.array2d[wp.float64]
    basis_type_index: wp.array[wp.int32]
    basis_active_params: wp.array2d[wp.float64]
    basis_order_params: wp.array2d[wp.float64]
    magnus_points: wp.array[wp.float64]
    scale_rotations_array: wp.array[wp.int32]
    epsilons: wp.array[wp.float64]
    num_cells_array: wp.array[wp.int32]
    node_pose: wp.array2d[wp.float64]
    poses: wp.array4d[wp.float64]


@wp.kernel(enable_backward=False)
def homogeneous_gvs_pose_samples_kernel(data: GVSPoseSamplesData):
    """Evaluate sampled poses for a homogeneous batch.

    All worlds use the same structural dimensions and coordinate layout. Dimensions:
    E = worlds, N = samples, D = coordinates.

    Shared across worlds: ``link_local_to_global``, ``link_basis_rows``,
    ``link_constant_strain``, ``link_reference_z1``, ``link_reference_z2``,
    ``segment_lengths``, ``segment_starts``, ``integration_points``,
    ``basis_type_index``, ``basis_active_params``, ``basis_order_params``,
    ``magnus_points``, ``scale_rotations_array``, ``epsilons``, ``num_cells_array``.

    State, computed operator, workspace and output arrays carry the world axis,
    either explicitly or flattened as documented by the struct. Values may differ by
    world.

    Launch with ``dim=(E, N)``: one thread per world/sample pair.

    Args:
        data: Shared GVSPoseSamplesData layout referencing the complete homogeneous
            batch (E worlds). See the struct for field shapes and ownership.

    Returns:
        None. Pose outputs are written in place.
    """
    environment, sample = wp.tid()
    samples = _sample_inputs(data)
    samples.poses = data.poses
    rod_samples_at(samples, environment, sample)


@wp.kernel(enable_backward=False)
def packed_gvs_pose_samples_kernel(
    world_data: wp.array[GVSPoseSamplesData], work_items: wp.array[wp.vec3i]
):
    """Evaluate GVS poses without Jacobian recurrence or output work using packed world data.

    Each selected descriptor contains one world (E = 1). Structure and numerical
    model parameters may differ between worlds. Descriptors may share allocations
    when their values match.

    Launch with ``dim=len(work_items)``; each thread handles one work item.

    Args:
        world_data: Device array of per-world data views, including caller-owned
            outputs and workspaces. Keep every referenced allocation alive.
        work_items: INT32 triples ``(world_index, local_index, 0)``. The local
            index is local sample. The third component is reserved.

    Returns:
        None. Pose outputs are written in place.
    """
    item = wp.tid()
    entry = work_items[item]
    data = world_data[entry[0]]
    samples = _sample_inputs(data)
    samples.poses = data.poses
    rod_samples_at(samples, 0, entry[1])


@wp.struct
class GVSJacobianSamplesData:
    """Buffers for GVS jacobian samples.

    Array fields are non-owning views; the caller must retain their allocations
    for every launch and captured graph. Homogeneous kernels receive this struct
    directly with batched fields spanning E worlds and shared structural fields.
    Packed kernels select it from a device array with E = 1 per descriptor; each
    descriptor may have its own structural dimensions and parameter values.

    Attributes:
        q_internal: Batched internal configurations ``(E, D)``.
        s: Per-environment abscissae with shape ``(E, N)``.
        link_local_to_global: Padded local-to-active link-coordinate map.
        link_global_to_local: Active-to-local link-coordinate map.
        link_basis_rows: Spatial row occupied by every local basis column.
        link_constant_strain: INT32 flags for constant strain, one per segment.
        link_reference_z1: Reference strain at first Magnus nodes.
        link_reference_z2: Reference strain at second Magnus nodes.
        segment_lengths: Physical link lengths.
        segment_starts: Cumulative link-start positions.
        integration_points: Normalized cell-boundary coordinates.
        basis_type_index: Basis-family index for every segment.
        basis_active_params: Per-row basis activation parameters.
        basis_order_params: Per-row basis-order parameters.
        magnus_points: Two normalized Gauss points within a partial cell.
        scale_rotations_array: One-entry rotational-basis scaling flag.
        epsilons: Exponential and tangent thresholds.
        num_cells_array: One-entry array containing the padded cell count.
        node_pose: Precomputed flattened node poses.
        node_jacobian: Precomputed flattened boundary body Jacobians.
        jacobians: Caller-owned inertial-Jacobian output.
    """

    strain: RodStrainData
    q_internal: wp.array2d[wp.float64]
    s: wp.array2d[wp.float64]
    link_local_to_global: wp.array2d[wp.int32]
    link_global_to_local: wp.array2d[wp.int32]
    link_basis_rows: wp.array2d[wp.int32]
    link_constant_strain: wp.array[wp.int32]
    link_reference_z1: wp.array2d[wp.float64]
    link_reference_z2: wp.array2d[wp.float64]
    segment_lengths: wp.array[wp.float64]
    segment_starts: wp.array[wp.float64]
    integration_points: wp.array2d[wp.float64]
    basis_type_index: wp.array[wp.int32]
    basis_active_params: wp.array2d[wp.float64]
    basis_order_params: wp.array2d[wp.float64]
    magnus_points: wp.array[wp.float64]
    scale_rotations_array: wp.array[wp.int32]
    epsilons: wp.array[wp.float64]
    num_cells_array: wp.array[wp.int32]
    node_pose: wp.array2d[wp.float64]
    node_jacobian: wp.array2d[wp.float64]
    jacobians: wp.array4d[wp.float64]


@wp.kernel(enable_backward=False)
def homogeneous_gvs_jacobian_samples_kernel(data: GVSJacobianSamplesData):
    """Evaluate sampled Jacobians for a homogeneous batch.

    All worlds use the same structural dimensions and coordinate layout. Dimensions:
    E = worlds, N = samples, D = coordinates.

    Shared across worlds: ``link_local_to_global``, ``link_global_to_local``,
    ``link_basis_rows``, ``link_constant_strain``, ``link_reference_z1``,
    ``link_reference_z2``, ``segment_lengths``, ``segment_starts``,
    ``integration_points``, ``basis_type_index``, ``basis_active_params``,
    ``basis_order_params``, ``magnus_points``, ``scale_rotations_array``,
    ``epsilons``, ``num_cells_array``.

    State, computed operator, workspace and output arrays carry the world axis,
    either explicitly or flattened as documented by the struct. Values may differ by
    world.

    Launch with ``dim=(E, N)``: one thread per world/sample pair.

    Args:
        data: Shared GVSJacobianSamplesData layout referencing the complete homogeneous
            batch (E worlds). See the struct for field shapes and ownership.

    Returns:
        None. Jacobian outputs are written in place.
    """
    environment, sample = wp.tid()
    samples = _sample_inputs(data)
    samples.link_global_to_local = data.link_global_to_local
    samples.node_jacobian = data.node_jacobian
    samples.jacobians = data.jacobians
    rod_samples_at(samples, environment, sample)


@wp.kernel(enable_backward=False)
def packed_gvs_jacobian_samples_kernel(
    world_data: wp.array[GVSJacobianSamplesData],
    work_items: wp.array[wp.vec3i],
):
    """Evaluate GVS inertial Jacobians without pose output writes using packed world data.

    Each selected descriptor contains one world (E = 1). Structure and numerical
    model parameters may differ between worlds. Descriptors may share allocations
    when their values match.

    Launch with ``dim=len(work_items)``; each thread handles one work item.

    Args:
        world_data: Device array of per-world data views, including caller-owned
            outputs and workspaces. Keep every referenced allocation alive.
        work_items: INT32 triples ``(world_index, local_index, 0)``. The local
            index is local sample. The third component is reserved.

    Returns:
        None. Jacobian outputs are written in place.
    """
    item = wp.tid()
    entry = work_items[item]
    data = world_data[entry[0]]
    samples = _sample_inputs(data)
    samples.link_global_to_local = data.link_global_to_local
    samples.node_jacobian = data.node_jacobian
    samples.jacobians = data.jacobians
    rod_samples_at(samples, 0, entry[1])


@wp.kernel(enable_backward=False)
def homogeneous_gvs_samples_kernel(data: SpatialCellSamplesData):
    """Evaluate sampled poses and Jacobians for a homogeneous batch.

    All worlds use the same structural dimensions and coordinate layout. Dimensions:
    E = worlds, N = samples, D = coordinates.

    Shared across worlds: ``link_local_to_global``, ``link_global_to_local``,
    ``link_basis_rows``, ``link_constant_strain``, ``link_reference_z1``,
    ``link_reference_z2``, ``segment_lengths``, ``segment_starts``,
    ``integration_points``, ``basis_type_index``, ``basis_active_params``,
    ``basis_order_params``, ``magnus_points``, ``scale_rotations_array``,
    ``epsilons``, ``num_cells_array``.

    State, computed operator, workspace and output arrays carry the world axis,
    either explicitly or flattened as documented by the struct. Values may differ by
    world.

    Launch with ``dim=(E, N)``: one thread per world/sample pair.

    Args:
        data: Shared SpatialCellSamplesData layout referencing the complete homogeneous
            batch (E worlds). See the struct for field shapes and ownership.

    Returns:
        None. Fused outputs are written in place.
    """
    environment, sample = wp.tid()
    rod_samples_at(data, environment, sample)


@wp.kernel(enable_backward=False)
def packed_gvs_samples_kernel(
    world_data: wp.array[SpatialCellSamplesData], work_items: wp.array[wp.vec3i]
):
    """Evaluate fused GVS poses and inertial Jacobians at runtime samples using packed world data.

    Each selected descriptor contains one world (E = 1). Structure and numerical
    model parameters may differ between worlds. Descriptors may share allocations
    when their values match.

    Launch with ``dim=len(work_items)``; each thread handles one work item.

    Args:
        world_data: Device array of per-world data views, including caller-owned
            outputs and workspaces. Keep every referenced allocation alive.
        work_items: INT32 triples ``(world_index, local_index, 0)``. The local
            index is local sample. The third component is reserved.

    Returns:
        None. Fused outputs are written in place.
    """
    item = wp.tid()
    entry = work_items[item]
    data = world_data[entry[0]]
    rod_samples_at(data, 0, entry[1])


def launch_homogeneous_gvs_forward_kinematics(
    q_internal: wp.array2d[wp.float64],
    s: wp.array2d[wp.float64],
    joint_adjoint: wp.array2d[wp.float64],
    cell_adjoint: wp.array2d[wp.float64],
    base_transform: wp.array2d[wp.float64],
    link_local_to_global: wp.array2d[wp.int32],
    link_basis_rows: wp.array2d[wp.int32],
    link_reference_z1: wp.array2d[wp.float64],
    link_reference_z2: wp.array2d[wp.float64],
    segment_lengths: wp.array[wp.float64],
    segment_starts: wp.array[wp.float64],
    integration_points: wp.array2d[wp.float64],
    basis_type_index: wp.array[wp.int32],
    basis_active_params: wp.array2d[wp.float64],
    basis_order_params: wp.array2d[wp.float64],
    magnus_points: wp.array[wp.float64],
    scale_rotations: wp.array[wp.int32],
    epsilons: wp.array[wp.float64],
    num_cells: wp.array[wp.int32],
    link_constant_strain: wp.array[wp.int32],
    node_pose: wp.array2d[wp.float64],
    poses: wp.array4d[wp.float64],
):
    """Launch the GVS pose pipeline in a homogeneous batch.

    All worlds use the same structural dimensions and coordinate layout. Dimensions:
    E = worlds, N = samples, D = coordinates.

    Shared across worlds: ``base_transform``, ``link_local_to_global``,
    ``link_basis_rows``, ``link_reference_z1``, ``link_reference_z2``,
    ``segment_lengths``, ``segment_starts``, ``integration_points``,
    ``basis_type_index``, ``basis_active_params``, ``basis_order_params``,
    ``magnus_points``, ``scale_rotations``, ``epsilons``, ``num_cells``,
    ``link_constant_strain``.

    State, computed operator, workspace and output arrays carry the world axis,
    either explicitly or flattened as documented in Args. Their values may differ by
    world.

    The launcher derives its work grid from these common dimensions and enqueues the
    homogeneous kernels on the current Warp stream.

    Args:
        q_internal: Batched internal configurations ``(E, D)``.
        s: Per-environment abscissae with shape ``(E, N)``.
        joint_adjoint: Flattened inverse adjoints for every joint.
        cell_adjoint: Flattened inverse adjoints for every full link cell.
        base_transform: Absolute robot base transform.
        link_local_to_global: Padded local-to-active link-coordinate map.
        link_basis_rows: Spatial row occupied by every local basis column.
        link_reference_z1: Reference strain at first full-cell Magnus nodes.
        link_reference_z2: Reference strain at second full-cell Magnus nodes.
        segment_lengths: Physical link lengths.
        segment_starts: Cumulative link-start positions.
        integration_points: Normalized cell-boundary coordinates.
        basis_type_index: Basis-family index for every segment.
        basis_active_params: Per-row basis activation parameters.
        basis_order_params: Per-row basis-order parameters.
        magnus_points: Two normalized Gauss points within a partial cell.
        scale_rotations: One-entry flag for rotational basis scaling.
        epsilons: Exponential and tangent thresholds.
        num_cells: One-entry array containing the padded cell count.
        link_constant_strain: INT32 flags for constant strain, one per segment.
        node_pose: Caller-owned flattened node-pose workspace.
        poses: Caller-owned SE(3) pose output.

    Returns:
        None. Pose-only kernels are enqueued on the current Warp stream.
    """

    data = GVSNodePosesData()
    data.joint_adjoint = joint_adjoint
    data.cell_adjoint = cell_adjoint
    data.base_transform = base_transform
    data.segment_lengths = segment_lengths
    data.num_cells_array = num_cells
    data.node_pose = node_pose
    wp.launch(
        homogeneous_gvs_node_poses_kernel,
        dim=q_internal.shape[0],
        inputs=[data],
    )
    data = GVSPoseSamplesData()
    data.q_internal = q_internal
    data.s = s
    data.link_local_to_global = link_local_to_global
    data.link_basis_rows = link_basis_rows
    data.link_constant_strain = link_constant_strain
    data.link_reference_z1 = link_reference_z1
    data.link_reference_z2 = link_reference_z2
    data.segment_lengths = segment_lengths
    data.segment_starts = segment_starts
    data.integration_points = integration_points
    data.basis_type_index = basis_type_index
    data.basis_active_params = basis_active_params
    data.basis_order_params = basis_order_params
    data.magnus_points = magnus_points
    data.scale_rotations_array = scale_rotations
    data.epsilons = epsilons
    data.num_cells_array = num_cells
    data.node_pose = node_pose
    data.poses = poses
    wp.launch(
        homogeneous_gvs_pose_samples_kernel,
        dim=(q_internal.shape[0], s.shape[1]),
        inputs=[data],
        block_dim=128,
    )


def _launch_gvs_node_states(
    q_internal: wp.array2d[wp.float64],
    joint_adjoint: wp.array2d[wp.float64],
    joint_tangent: wp.array2d[wp.float64],
    cell_adjoint: wp.array2d[wp.float64],
    cell_tangent_local: wp.array2d[wp.float64],
    link_global_to_local: wp.array2d[wp.int32],
    base_transform: wp.array2d[wp.float64],
    num_cells: wp.array[wp.int32],
    block_dim: int,
    node_pose: wp.array2d[wp.float64],
    node_jacobian: wp.array2d[wp.float64],
) -> None:
    """Launch the device-appropriate schedule for the GVS state recurrence.

    Args:
        q_internal: Batched internal configurations, used for batch size and device.
        joint_adjoint: Flattened inverse adjoints for every joint.
        joint_tangent: Joint tangents in active coordinates.
        cell_adjoint: Flattened inverse adjoints for every full link cell.
        cell_tangent_local: Full-cell tangents in padded local coordinates.
        link_global_to_local: Active-to-local link-coordinate map.
        base_transform: Absolute robot base transform.
        num_cells: One-entry array containing the padded cell count.
        block_dim: CUDA threads in each cooperative environment block.
        node_pose: Caller-owned flattened node-pose workspace.
        node_jacobian: Caller-owned flattened body-Jacobian workspace.

    Returns:
        None. The recurrence kernel is enqueued on the current Warp stream.
    """

    data = GVSNodeStatesData()
    data.joint_adjoint = joint_adjoint
    data.joint_tangent = joint_tangent
    data.cell_adjoint = cell_adjoint
    data.cell_tangent_local = cell_tangent_local
    data.link_global_to_local = link_global_to_local
    data.base_transform = base_transform
    data.num_cells_array = num_cells
    data.node_pose = node_pose
    data.node_jacobian = node_jacobian
    if q_internal.device.is_cuda:
        wp.launch_tiled(
            homogeneous_gvs_cooperative_node_states_kernel,
            dim=q_internal.shape[0],
            inputs=[data],
            block_dim=block_dim,
        )
    else:
        wp.launch(
            homogeneous_gvs_node_states_kernel,
            dim=q_internal.shape[0],
            inputs=[data],
        )


def launch_homogeneous_gvs_inertial_jacobians(
    q_internal: wp.array2d[wp.float64],
    s: wp.array2d[wp.float64],
    joint_adjoint: wp.array2d[wp.float64],
    joint_tangent: wp.array2d[wp.float64],
    cell_adjoint: wp.array2d[wp.float64],
    cell_tangent_local: wp.array2d[wp.float64],
    base_transform: wp.array2d[wp.float64],
    link_local_to_global: wp.array2d[wp.int32],
    link_global_to_local: wp.array2d[wp.int32],
    link_basis_rows: wp.array2d[wp.int32],
    link_reference_z1: wp.array2d[wp.float64],
    link_reference_z2: wp.array2d[wp.float64],
    segment_lengths: wp.array[wp.float64],
    segment_starts: wp.array[wp.float64],
    integration_points: wp.array2d[wp.float64],
    basis_type_index: wp.array[wp.int32],
    basis_active_params: wp.array2d[wp.float64],
    basis_order_params: wp.array2d[wp.float64],
    magnus_points: wp.array[wp.float64],
    scale_rotations: wp.array[wp.int32],
    epsilons: wp.array[wp.float64],
    num_cells: wp.array[wp.int32],
    link_constant_strain: wp.array[wp.int32],
    block_dim: int,
    node_pose: wp.array2d[wp.float64],
    node_jacobian: wp.array2d[wp.float64],
    jacobians: wp.array4d[wp.float64],
):
    """Launch GVS inertial Jacobians without pose output writes in a homogeneous batch.

    All worlds use the same structural dimensions and coordinate layout. Dimensions:
    E = worlds, N = samples, D = coordinates.

    Shared across worlds: ``base_transform``, ``link_local_to_global``,
    ``link_global_to_local``, ``link_basis_rows``, ``link_reference_z1``,
    ``link_reference_z2``, ``segment_lengths``, ``segment_starts``,
    ``integration_points``, ``basis_type_index``, ``basis_active_params``,
    ``basis_order_params``, ``magnus_points``, ``scale_rotations``, ``epsilons``,
    ``num_cells``, ``link_constant_strain``, ``block_dim``.

    State, computed operator, workspace and output arrays carry the world axis,
    either explicitly or flattened as documented in Args. Their values may differ by
    world.

    The launcher derives its work grid from these common dimensions and enqueues the
    homogeneous kernels on the current Warp stream.

    Args:
        q_internal: Batched internal configurations ``(E, D)``.
        s: Per-environment abscissae with shape ``(E, N)``.
        joint_adjoint: Flattened inverse adjoints for every joint.
        joint_tangent: Joint tangents in active coordinates.
        cell_adjoint: Flattened inverse adjoints for every full link cell.
        cell_tangent_local: Full-cell tangents in padded local coordinates.
        base_transform: Absolute robot base transform.
        link_local_to_global: Padded local-to-active link-coordinate map.
        link_global_to_local: Active-to-local link-coordinate map.
        link_basis_rows: Spatial row occupied by every local basis column.
        link_reference_z1: Reference strain at first full-cell Magnus nodes.
        link_reference_z2: Reference strain at second full-cell Magnus nodes.
        segment_lengths: Physical link lengths.
        segment_starts: Cumulative link-start positions.
        integration_points: Normalized cell-boundary coordinates.
        basis_type_index: Basis-family index for every segment.
        basis_active_params: Per-row basis activation parameters.
        basis_order_params: Per-row basis-order parameters.
        magnus_points: Two normalized Gauss points within a partial cell.
        scale_rotations: One-entry flag for rotational basis scaling.
        epsilons: Exponential and tangent thresholds.
        num_cells: One-entry array containing the padded cell count.
        link_constant_strain: INT32 flags for constant strain, one per segment.
        block_dim: CUDA threads in each cooperative environment block.
        node_pose: Caller-owned flattened node-pose workspace.
        node_jacobian: Caller-owned flattened body-Jacobian workspace.
        jacobians: Caller-owned inertial-Jacobian output.

    Returns:
        None. Jacobian kernels are enqueued on the current Warp stream.
    """

    _launch_gvs_node_states(
        q_internal,
        joint_adjoint,
        joint_tangent,
        cell_adjoint,
        cell_tangent_local,
        link_global_to_local,
        base_transform,
        num_cells,
        block_dim,
        node_pose,
        node_jacobian,
    )
    data = GVSJacobianSamplesData()
    data.q_internal = q_internal
    data.s = s
    data.link_local_to_global = link_local_to_global
    data.link_global_to_local = link_global_to_local
    data.link_basis_rows = link_basis_rows
    data.link_constant_strain = link_constant_strain
    data.link_reference_z1 = link_reference_z1
    data.link_reference_z2 = link_reference_z2
    data.segment_lengths = segment_lengths
    data.segment_starts = segment_starts
    data.integration_points = integration_points
    data.basis_type_index = basis_type_index
    data.basis_active_params = basis_active_params
    data.basis_order_params = basis_order_params
    data.magnus_points = magnus_points
    data.scale_rotations_array = scale_rotations
    data.epsilons = epsilons
    data.num_cells_array = num_cells
    data.node_pose = node_pose
    data.node_jacobian = node_jacobian
    data.jacobians = jacobians
    wp.launch(
        homogeneous_gvs_jacobian_samples_kernel,
        dim=(q_internal.shape[0], s.shape[1]),
        inputs=[data],
        block_dim=128,
    )


def launch_homogeneous_gvs_kinematics(
    q_internal: wp.array2d[wp.float64],
    s: wp.array2d[wp.float64],
    joint_adjoint: wp.array2d[wp.float64],
    joint_tangent: wp.array2d[wp.float64],
    cell_adjoint: wp.array2d[wp.float64],
    cell_tangent_local: wp.array2d[wp.float64],
    base_transform: wp.array2d[wp.float64],
    link_local_to_global: wp.array2d[wp.int32],
    link_global_to_local: wp.array2d[wp.int32],
    link_basis_rows: wp.array2d[wp.int32],
    link_reference_z1: wp.array2d[wp.float64],
    link_reference_z2: wp.array2d[wp.float64],
    segment_lengths: wp.array[wp.float64],
    segment_starts: wp.array[wp.float64],
    integration_points: wp.array2d[wp.float64],
    basis_type_index: wp.array[wp.int32],
    basis_active_params: wp.array2d[wp.float64],
    basis_order_params: wp.array2d[wp.float64],
    magnus_points: wp.array[wp.float64],
    scale_rotations: wp.array[wp.int32],
    epsilons: wp.array[wp.float64],
    num_cells: wp.array[wp.int32],
    link_constant_strain: wp.array[wp.int32],
    block_dim: int,
    node_pose: wp.array2d[wp.float64],
    node_jacobian: wp.array2d[wp.float64],
    poses: wp.array4d[wp.float64],
    jacobians: wp.array4d[wp.float64],
):
    """Launch the GVS node recurrence and sample stage in a homogeneous batch.

    All worlds use the same structural dimensions and coordinate layout. Dimensions:
    E = worlds, N = samples, D = coordinates.

    Shared across worlds: ``base_transform``, ``link_local_to_global``,
    ``link_global_to_local``, ``link_basis_rows``, ``link_reference_z1``,
    ``link_reference_z2``, ``segment_lengths``, ``segment_starts``,
    ``integration_points``, ``basis_type_index``, ``basis_active_params``,
    ``basis_order_params``, ``magnus_points``, ``scale_rotations``, ``epsilons``,
    ``num_cells``, ``link_constant_strain``, ``block_dim``.

    State, computed operator, workspace and output arrays carry the world axis,
    either explicitly or flattened as documented in Args. Their values may differ by
    world.

    The launcher derives its work grid from these common dimensions and enqueues the
    homogeneous kernels on the current Warp stream.

    Args:
        q_internal: Batched internal configurations ``(E, D)``.
        s: Per-environment abscissae with shape ``(E, N)``.
        joint_adjoint: Flattened inverse adjoints for every joint.
        joint_tangent: Joint tangents in active coordinates.
        cell_adjoint: Flattened inverse adjoints for every full link cell.
        cell_tangent_local: Full-cell tangents in padded local coordinates.
        base_transform: Absolute robot base transform.
        link_local_to_global: Padded local-to-active link-coordinate map.
        link_global_to_local: Active-to-local link-coordinate map.
        link_basis_rows: Spatial row occupied by every local basis column.
        link_reference_z1: Reference strain at first full-cell Magnus nodes.
        link_reference_z2: Reference strain at second full-cell Magnus nodes.
        segment_lengths: Physical link lengths.
        segment_starts: Cumulative link-start positions.
        integration_points: Normalized cell-boundary coordinates.
        basis_type_index: Basis-family index for every segment.
        basis_active_params: Per-row basis activation parameters.
        basis_order_params: Per-row basis-order parameters.
        magnus_points: Two normalized Gauss points within a partial cell.
        scale_rotations: One-entry flag for rotational basis scaling.
        epsilons: Exponential and tangent thresholds.
        num_cells: One-entry array containing the padded cell count.
        link_constant_strain: INT32 flags for constant strain, one per segment.
        block_dim: CUDA threads in each cooperative environment block.
        node_pose: Caller-owned flattened node-pose workspace.
        node_jacobian: Caller-owned flattened body-Jacobian workspace.
        poses: Caller-owned SE(3) pose output.
        jacobians: Caller-owned inertial-Jacobian output.

    Returns:
        None. The two kernels are enqueued on the current Warp stream.
    """

    _launch_gvs_node_states(
        q_internal,
        joint_adjoint,
        joint_tangent,
        cell_adjoint,
        cell_tangent_local,
        link_global_to_local,
        base_transform,
        num_cells,
        block_dim,
        node_pose,
        node_jacobian,
    )
    data = SpatialCellSamplesData()
    data.q_internal = q_internal
    data.s = s
    data.link_local_to_global = link_local_to_global
    data.link_global_to_local = link_global_to_local
    data.link_basis_rows = link_basis_rows
    data.link_constant_strain = link_constant_strain
    data.link_reference_z1 = link_reference_z1
    data.link_reference_z2 = link_reference_z2
    data.segment_lengths = segment_lengths
    data.segment_starts = segment_starts
    data.integration_points = integration_points
    data.basis_type_index = basis_type_index
    data.basis_active_params = basis_active_params
    data.basis_order_params = basis_order_params
    data.magnus_points = magnus_points
    data.scale_rotations_array = scale_rotations
    data.epsilons = epsilons
    data.num_cells_array = num_cells
    data.node_pose = node_pose
    data.node_jacobian = node_jacobian
    data.poses = poses
    data.jacobians = jacobians
    wp.launch(
        homogeneous_gvs_samples_kernel,
        dim=(q_internal.shape[0], s.shape[1]),
        inputs=[data],
        block_dim=128,
    )


gvs_forward_kinematics = wp.jax_callable(
    launch_homogeneous_gvs_forward_kinematics, num_outputs=2
)
gvs_inertial_jacobians = wp.jax_callable(
    launch_homogeneous_gvs_inertial_jacobians, num_outputs=3
)
gvs_kinematics = wp.jax_callable(launch_homogeneous_gvs_kinematics, num_outputs=4)


__all__ = [
    "homogeneous_gvs_cooperative_node_states_kernel",
    "homogeneous_gvs_jacobian_samples_kernel",
    "homogeneous_gvs_node_poses_kernel",
    "homogeneous_gvs_node_states_kernel",
    "homogeneous_gvs_pose_samples_kernel",
    "homogeneous_gvs_samples_kernel",
    "launch_homogeneous_gvs_kinematics",
    "launch_homogeneous_gvs_forward_kinematics",
    "launch_homogeneous_gvs_inertial_jacobians",
]


__all__ += [
    "GVSNodePosesData",
    "packed_gvs_node_poses_kernel",
    "GVSNodeStatesData",
    "packed_gvs_node_states_kernel",
    "packed_gvs_cooperative_node_states_kernel",
    "GVSPoseSamplesData",
    "packed_gvs_pose_samples_kernel",
    "GVSJacobianSamplesData",
    "packed_gvs_jacobian_samples_kernel",
    "segment_start_at",
    "material_sample_at",
    "packed_gvs_samples_kernel",
]


@wp.kernel(enable_backward=False)
def packed_gvs_pose_samples_warp_kernel(
    world_data: wp.array[GVSPoseSamplesData], work_items: wp.array[wp.vec3i]
):
    """Evaluate GVS poses without Jacobian recurrence or output work using packed world data.

    Each selected descriptor contains one world (E = 1). Structure and numerical
    model parameters may differ between worlds. Descriptors may share allocations
    when their values match.

    Launch with ``dim=(len(work_items), 32)`` and ``block_dim=128``.
    Each entry starts a group of 32 independent samples; a bounds check
    skips samples beyond the end of that world.

    Args:
        world_data: Device array of per-world data views, including caller-owned
            outputs and workspaces. Keep every referenced allocation alive.
        work_items: INT32 triples ``(world_index, local_index, 0)``. The local
            index is first sample in a group of 32. The third component is reserved.

    Returns:
        None. Pose outputs are written in place.
    """
    item, lane = wp.tid()
    entry = work_items[item]
    data = world_data[entry[0]]
    sample = entry[1] + lane
    if sample < data.s.shape[1]:
        samples = _sample_inputs(data)
        samples.poses = data.poses
        rod_samples_at(samples, 0, sample)


@wp.kernel(enable_backward=False)
def packed_gvs_samples_warp_kernel(
    world_data: wp.array[SpatialCellSamplesData], work_items: wp.array[wp.vec3i]
):
    """Evaluate fused GVS poses and inertial Jacobians at runtime samples using packed world data.

    Each selected descriptor contains one world (E = 1). Structure and numerical
    model parameters may differ between worlds. Descriptors may share allocations
    when their values match.

    Launch with ``dim=(len(work_items), 32)`` and ``block_dim=128``.
    Each entry starts a group of 32 independent samples; a bounds check
    skips samples beyond the end of that world.

    Args:
        world_data: Device array of per-world data views, including caller-owned
            outputs and workspaces. Keep every referenced allocation alive.
        work_items: INT32 triples ``(world_index, local_index, 0)``. The local
            index is first sample in a group of 32. The third component is reserved.

    Returns:
        None. Fused outputs are written in place.
    """
    item, lane = wp.tid()
    entry = work_items[item]
    data = world_data[entry[0]]
    sample = entry[1] + lane
    if sample < data.s.shape[1]:
        rod_samples_at(data, 0, sample)


__all__ += ["packed_gvs_pose_samples_warp_kernel", "packed_gvs_samples_warp_kernel"]


def launch_parameterized_gvs_kinematics(
    q_internal: wp.array2d[wp.float64],
    s: wp.array2d[wp.float64],
    joint_adjoint: wp.array2d[wp.float64],
    joint_tangent: wp.array2d[wp.float64],
    cell_adjoint: wp.array2d[wp.float64],
    cell_tangent_local: wp.array2d[wp.float64],
    base_transform: wp.array2d[wp.float64],
    link_local_to_global: wp.array2d[wp.int32],
    link_global_to_local: wp.array2d[wp.int32],
    link_basis_rows: wp.array2d[wp.int32],
    link_reference_z1: wp.array2d[wp.float64],
    link_reference_z2: wp.array2d[wp.float64],
    segment_lengths: wp.array[wp.float64],
    segment_starts: wp.array[wp.float64],
    integration_points: wp.array2d[wp.float64],
    basis_type_index: wp.array[wp.int32],
    basis_active_params: wp.array2d[wp.float64],
    basis_order_params: wp.array2d[wp.float64],
    magnus_points: wp.array[wp.float64],
    scale_rotations: wp.array[wp.int32],
    epsilons: wp.array[wp.float64],
    num_cells: wp.array[wp.int32],
    link_constant_strain: wp.array[wp.int32],
    block_dim: int,
    angular_scaling: int,
    kinds: wp.array2d[wp.int32],
    coordinates: wp.array3d[wp.int32],
    basis: wp.array3d[wp.int32],
    weights: wp.array3d[wp.float64],
    node_pose: wp.array2d[wp.float64],
    node_jacobian: wp.array2d[wp.float64],
    poses: wp.array4d[wp.float64],
    jacobians: wp.array4d[wp.float64],
):
    """Evaluate general fields using the shared boundary traversal and sample kernels.

    Args:
        q_internal: Internal configuration in the model’s coordinate order.
        s: Backbone abscissa at which to evaluate the requested quantity.
        joint_adjoint: Prepared inverse joint transforms in adjoint representation.
        joint_tangent: Prepared joint body motion subspaces.
        cell_adjoint: Prepared inverse cell transforms in adjoint representation.
        cell_tangent_local: Prepared local cell body motion subspaces.
        base_transform: Base homogeneous transform for each simulation instance.
        link_local_to_global: Padded link-local to active generalized-coordinate map.
        link_global_to_local: Active generalized-coordinate to padded link-local map.
        link_basis_rows: Active strain row for each compact fixed-basis column.
        link_reference_z1: Physical reference strain at first Magnus nodes.
        link_reference_z2: Physical reference strain at second Magnus nodes.
        segment_lengths: Physical length of each segment, in metres.
        segment_starts: Global physical abscissa of each segment base.
        integration_points: Normalized quadrature nodes, including padded endpoints.
        basis_type_index: Per-segment fixed-family integer tags.
        basis_active_params: Static active-component descriptors for fixed families.
        basis_order_params: Static per-component orders for fixed families.
        magnus_points: Two normalized quadrature fractions within each cell.
        scale_rotations: Whether rotational coordinates are normalized by link length.
        epsilons: Numerical tolerances for stable native norm and Lie-group evaluations.
        num_cells: Padded number of cells per segment.
        link_constant_strain: INT32 flags for constant strain, one per segment.
        block_dim: CUDA threads per launch block.
        angular_scaling: Whether angular strain rows use inverse-link-length scaling.
        kinds: Native strain term tags: padding, fixed basis, sigmoid, or Gaussian
            pulse.
        coordinates: Native term-to-local-coordinate index table.
        basis: Fixed-basis specification or native basis descriptors used by the
            operation.
        weights: Quadrature weights or strain-component weights as specified by the
            native operand layout.
        node_pose: Caller-owned workspace for quadrature-node poses.
        node_jacobian: Caller-owned workspace for quadrature-node body Jacobians.
        poses: Caller-owned sampled homogeneous-transform output.
        jacobians: Caller-owned sampled geometric-Jacobian output.

    Returns:
        None. Writes the results into the caller-owned native output arrays.
    """
    _launch_gvs_node_states(
        q_internal,
        joint_adjoint,
        joint_tangent,
        cell_adjoint,
        cell_tangent_local,
        link_global_to_local,
        base_transform,
        num_cells,
        block_dim,
        node_pose,
        node_jacobian,
    )
    data = SpatialCellSamplesData()
    data.strain.kinds, data.strain.coordinates = kinds, coordinates
    data.strain.basis, data.strain.weights = basis, weights
    data.strain.angular_scaling = angular_scaling
    data.strain.mapping = link_local_to_global
    data.strain.global_coordinates = 1
    data.q_internal = q_internal
    data.s = s
    data.link_local_to_global = link_local_to_global
    data.link_global_to_local = link_global_to_local
    data.link_basis_rows = link_basis_rows
    data.link_constant_strain = link_constant_strain
    data.link_reference_z1 = link_reference_z1
    data.link_reference_z2 = link_reference_z2
    data.segment_lengths = segment_lengths
    data.segment_starts = segment_starts
    data.integration_points = integration_points
    data.basis_type_index = basis_type_index
    data.basis_active_params = basis_active_params
    data.basis_order_params = basis_order_params
    data.magnus_points = magnus_points
    data.scale_rotations_array = scale_rotations
    data.epsilons = epsilons
    data.num_cells_array = num_cells
    data.node_pose = node_pose
    data.node_jacobian = node_jacobian
    data.poses = poses
    data.jacobians = jacobians
    wp.launch(
        homogeneous_gvs_samples_kernel,
        dim=(q_internal.shape[0], s.shape[1]),
        inputs=[data],
        block_dim=128,
    )


parameterized_gvs_kinematics = wp.jax_callable(
    launch_parameterized_gvs_kinematics, num_outputs=4
)

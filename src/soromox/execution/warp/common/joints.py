# ruff: noqa: I001, UP018
"""Spatial joint operators for forward and recorded dynamics.

The joint basis already encodes the concrete joint type. This module
therefore evaluates every supported joint through the same runtime-sized
SE(3) path.
"""

from __future__ import annotations

import warp as wp

from soromox.execution.warp.common.lie_algebra.jacobian_coefficients import (
    spatial_left_jacobian_coefficients,
    spatial_left_jacobian_derivatives,
)
from soromox.execution.warp.common.se3 import (
    _ad_action,
    _adjoint_inverse_action,
    _adjoint_inverse_entry,
    _forward_coefficients,
    _left_action,
    _left_total_derivative_action,
    _translation,
)

wp.set_module_options({"enable_backward": False})


SPATIAL_DIM = 6


@wp.func
def _joint_strain(
    basis: wp.array2d[wp.float64],
    reference: wp.array2d[wp.float64],
    q_internal: wp.array2d[wp.float64],
    local_to_global: wp.array2d[wp.int32],
    environment: int,
    segment: int,
) -> wp.spatial_vectord:
    """Assemble one joint exponential coordinate from active coordinates.

    Args:
        basis: Flattened padded joint bases.
        reference: Reference joint strains for every segment.
        q_internal: Batched internal coordinates.
        local_to_global: Padded local-to-active coordinate map.
        environment: Environment row in ``q_internal``.
        segment: Segment whose joint is evaluated.

    Returns:
        Six-dimensional joint exponential coordinate.
    """
    value = wp.spatial_vectord(
        reference[segment, 0],
        reference[segment, 1],
        reference[segment, 2],
        reference[segment, 3],
        reference[segment, 4],
        reference[segment, 5],
    )
    base_row = segment * SPATIAL_DIM
    # Keep the six component updates static: dynamic indexed updates lose replay values.
    for local_column in range(local_to_global.shape[1]):
        global_column = local_to_global[segment, local_column]
        if global_column >= 0:
            q_joint = q_internal[environment, global_column]
            for row in range(SPATIAL_DIM):
                value[row] += basis[base_row + row, local_column] * q_joint
    return value


@wp.func
def _joint_strain_rate(
    basis: wp.array2d[wp.float64],
    v_internal: wp.array2d[wp.float64],
    local_to_global: wp.array2d[wp.int32],
    environment: int,
    segment: int,
) -> wp.spatial_vectord:
    """Assemble one joint exponential-coordinate rate.

    Args:
        basis: Flattened padded joint bases.
        v_internal: Batched internal velocities.
        local_to_global: Padded local-to-active coordinate map.
        environment: Environment row in ``v_internal``.
        segment: Segment whose joint is evaluated.

    Returns:
        Six-dimensional joint exponential-coordinate rate.
    """
    value = wp.spatial_vectord()
    base_row = segment * SPATIAL_DIM
    # Keep the six component updates static: dynamic indexed updates lose replay values.
    for local_column in range(local_to_global.shape[1]):
        global_column = local_to_global[segment, local_column]
        if global_column >= 0:
            v_joint = v_internal[environment, global_column]
            for row in range(SPATIAL_DIM):
                value[row] += basis[base_row + row, local_column] * v_joint
    return value


@wp.func
def _joint_basis_column(
    basis: wp.array2d[wp.float64], segment: int, column: int
) -> wp.spatial_vectord:
    """Load one six-dimensional local joint-basis column.

    Args:
        basis: Flattened joint bases with six rows per segment.
        segment: Segment whose basis is read.
        column: Padded local basis-column index.

    Returns:
        Selected spatial basis column.
    """
    base_row = segment * SPATIAL_DIM
    return wp.spatial_vectord(
        basis[base_row + 0, column],
        basis[base_row + 1, column],
        basis[base_row + 2, column],
        basis[base_row + 3, column],
        basis[base_row + 4, column],
        basis[base_row + 5, column],
    )


@wp.struct
class JointTermsData:
    """Joint state, bases and Lie-operator buffers for a compatible batch.

    Array fields are non-owning views; the caller must retain their allocations
    for every launch and captured graph. Homogeneous kernels receive this struct
    directly with batched fields spanning E worlds and shared structural fields.
    Packed kernels select it from a device array with E = 1 per descriptor; each
    descriptor may have its own structural dimensions and parameter values.

    Attributes:
        q_internal: Batched internal coordinates.
        v_internal: Batched internal velocities.
        basis: Flattened padded joint bases.
        reference: Reference joint strains.
        local_to_global: Padded local-to-active coordinate map.
        adjoint: Caller-owned inverse-adjoint output.
        adjoint_dot: Caller-owned inverse-adjoint derivative output.
        tangent_local: Caller-owned local-tangent output.
        tangent_dot_v: Caller-owned tangent-derivative action output.
        joint_velocity: Caller-owned joint-velocity output.
    """

    q_internal: wp.array2d[wp.float64]
    v_internal: wp.array2d[wp.float64]
    basis: wp.array2d[wp.float64]
    reference: wp.array2d[wp.float64]
    local_to_global: wp.array2d[wp.int32]
    adjoint: wp.array2d[wp.float64]
    adjoint_dot: wp.array2d[wp.float64]
    tangent_local: wp.array2d[wp.float64]
    tangent_dot_v: wp.array2d[wp.float64]
    joint_velocity: wp.array2d[wp.float64]


@wp.func
def joint_terms_at(data: JointTermsData, work_item: int):
    """Write joint operators for one segment in the supplied batch.

    Args:
        data: Joint state, basis, coordinate map and output arrays.
        work_item: Flattened environment and segment index.

    Returns:
        None. Fills the inverse adjoint, joint tangent and motion buffers.
    """
    # Warp reserves 'adjoint' in generated reverse code.
    adjoint_array = data.adjoint
    num_segments = data.reference.shape[0]
    environment = work_item // num_segments
    segment = work_item - environment * num_segments
    output_base_row = work_item * SPATIAL_DIM
    xi = _joint_strain(
        data.basis,
        data.reference,
        data.q_internal,
        data.local_to_global,
        environment,
        segment,
    )
    xid = _joint_strain_rate(
        data.basis, data.v_internal, data.local_to_global, environment, segment
    )
    angle_sq = xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2]
    coefficients = spatial_left_jacobian_coefficients(angle_sq)
    coefficient_derivatives = spatial_left_jacobian_derivatives(angle_sq)
    angle_sq_dot = wp.float64(2.0) * (xi[0] * xid[0] + xi[1] * xid[1] + xi[2] * xid[2])
    omega = wp.vec3d(xi[0], xi[1], xi[2])
    linear = wp.vec3d(xi[3], xi[4], xi[5])
    exponential_coefficients = _forward_coefficients(angle_sq)
    translation = _translation(omega, linear, exponential_coefficients)
    velocity = _left_action(xi, xid, coefficients)
    eta = _adjoint_inverse_action(
        omega, translation, angle_sq, exponential_coefficients, velocity
    )
    derivative_velocity = _left_total_derivative_action(
        xi,
        xid,
        xid,
        wp.spatial_vectord(),
        coefficients,
        coefficient_derivatives * angle_sq_dot,
    )
    for row in range(SPATIAL_DIM):
        data.tangent_dot_v[output_base_row + row, 0] = derivative_velocity[row]
        data.joint_velocity[output_base_row + row, 0] = velocity[row]
        for column in range(SPATIAL_DIM):
            adjoint_value = _adjoint_inverse_entry(
                omega, translation, angle_sq, exponential_coefficients, row, column
            )
            adjoint_array[output_base_row + row, column] = adjoint_value
    for column in range(SPATIAL_DIM):
        adjoint_column = wp.spatial_vectord()
        for row in range(SPATIAL_DIM):
            adjoint_column[row] = adjoint_array[output_base_row + row, column]
        derivative_column = -_ad_action(eta, adjoint_column)
        for row in range(SPATIAL_DIM):
            data.adjoint_dot[output_base_row + row, column] = derivative_column[row]
    for local_column in range(data.local_to_global.shape[1]):
        tangent = _left_action(
            xi, _joint_basis_column(data.basis, segment, local_column), coefficients
        )
        for row in range(SPATIAL_DIM):
            data.tangent_local[output_base_row + row, local_column] = tangent[row]


@wp.kernel(enable_backward=False)
def homogeneous_joint_terms_kernel(data: JointTermsData):
    """Evaluate joint operators for a homogeneous batch.

    All worlds use the same structural dimensions and coordinate layout. Dimensions:
    E = worlds, S = segments.

    Shared across worlds: ``basis``, ``reference``, ``local_to_global``.

    State, computed operator, workspace and output arrays carry the world axis,
    either explicitly or flattened as documented by the struct. Values may differ by
    world.

    Launch with ``dim=E*S``: one thread per flattened world/segment index.

    Args:
        data: Shared JointTermsData layout referencing the complete homogeneous
            batch (E worlds). See the struct for field shapes and ownership.

    Returns:
        None. All results are written to the caller-owned output arrays.
    """
    work_item = wp.tid()
    joint_terms_at(data, work_item)


@wp.kernel(enable_backward=False)
def packed_joint_terms_kernel(
    world_data: wp.array[JointTermsData], work_items: wp.array[wp.vec3i]
):
    """Evaluate one joint per ``(environment, segment)`` work item using packed world data.

    Each selected descriptor contains one world (E = 1). Structure and numerical
    model parameters may differ between worlds. Descriptors may share allocations
    when their values match.

    Launch with ``dim=len(work_items)``; each thread handles one work item.

    Args:
        world_data: Device array of per-world data views, including caller-owned
            outputs and workspaces. Keep every referenced allocation alive.
        work_items: INT32 triples ``(world_index, local_index, 0)``. The local
            index is local segment. The third component is reserved.

    Returns:
        None. All results are written to the caller-owned output arrays.
    """
    item = wp.tid()
    entry = work_items[item]
    data = world_data[entry[0]]
    joint_terms_at(data, entry[1])


def launch_homogeneous_joint_terms(
    q_internal: wp.array2d[wp.float64],
    v_internal: wp.array2d[wp.float64],
    basis: wp.array2d[wp.float64],
    reference: wp.array2d[wp.float64],
    local_to_global: wp.array2d[wp.int32],
    adjoint: wp.array2d[wp.float64],
    adjoint_dot: wp.array2d[wp.float64],
    tangent_local: wp.array2d[wp.float64],
    tangent_dot_v: wp.array2d[wp.float64],
    joint_velocity: wp.array2d[wp.float64],
):
    """Launch joint terms for a homogeneous batch.

    All worlds use the same structural dimensions and coordinate layout.

    Shared across worlds: ``basis``, ``reference``, ``local_to_global``.

    State, computed operator, workspace and output arrays carry the world axis,
    either explicitly or flattened as documented in Args. Their values may differ by
    world.

    The launcher derives its work grid from these common dimensions and enqueues the
    homogeneous kernels on the current Warp stream.

    This direct Warp entry point is intended for CPU execution and diagnostic
    use. GPU integrations should normally use
    :func:`launch_homogeneous_cooperative_joint_terms`, which distributes the local basis
    columns across a CUDA block.

    Args:
        q_internal: FP64 internal coordinates with shape ``(batch_size, num_dofs)``.
        v_internal: FP64 internal velocities with the same shape as ``q_internal``.
        basis: Flattened joint bases with shape
            ``(num_segments * 6, max_dof)``.
        reference: Reference joint strains with shape ``(num_segments, 6)``.
        local_to_global: Padded local-to-active coordinate map with shape
            ``(num_segments, max_dof)``; negative entries denote padding.
        adjoint: Preallocated output with shape
            ``(batch_size * num_segments * 6, 6)``.
        adjoint_dot: Preallocated output matching ``adjoint``.
        tangent_local: Preallocated output with shape
            ``(batch_size * num_segments * 6, max_dof)``.
        tangent_dot_v: Preallocated column output with
            ``batch_size * num_segments * 6`` rows.
        joint_velocity: Preallocated column output matching
            ``tangent_dot_v``.

    Returns:
        None. Outputs are written in place.
    """

    data = JointTermsData()
    data.q_internal = q_internal
    data.v_internal = v_internal
    data.basis = basis
    data.reference = reference
    data.local_to_global = local_to_global
    data.adjoint = adjoint
    data.adjoint_dot = adjoint_dot
    data.tangent_local = tangent_local
    data.tangent_dot_v = tangent_dot_v
    data.joint_velocity = joint_velocity
    wp.launch(
        homogeneous_joint_terms_kernel,
        dim=q_internal.shape[0] * reference.shape[0],
        inputs=[data],
        block_dim=128,
    )


scalable_joint_terms = wp.jax_callable(launch_homogeneous_joint_terms, num_outputs=5)


__all__ = ["homogeneous_joint_terms_kernel", "launch_homogeneous_joint_terms"]


__all__ += ["JointTermsData", "packed_joint_terms_kernel"]

"""Family executor for persistent batched GVS dynamics in Warp."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array, lax

from soromox.execution.warp.common.joint_terms import _evaluate_joint_terms
from soromox.execution.warp.gvs.cell import (
    parameterized_cell_terms,
    scalable_cell_terms,
)
from soromox.execution.warp.gvs.chain import scalable_persistent_chain
from soromox.execution.warp.gvs.floating_chain import (
    scalable_floating_persistent_chain,
)
from soromox.execution.warp.gvs.operands import (
    GVSKinematicsOperands,
    GVSOperands,
    GVSPipelineShapes,
    cell_output_shapes,
)

SPATIAL_DIM = 6


def _gather_local(values: Array, local_to_global: Array) -> Array:
    """Gather padded segment-local coordinates from batched active states.

    Args:
        values: Active coordinates with shape ``(batch_size, num_dofs)``.
        local_to_global: Per-segment map from padded local columns to active
            global columns. Negative entries denote padding.

    Returns:
        Padded local values with shape
        ``(batch_size, num_segments, max_dof)``. Padding entries are zero.
    """

    safe_indices = jnp.maximum(local_to_global, 0)
    gathered = jnp.take(values, safe_indices, axis=1)
    return gathered * (local_to_global >= 0)[None, :, :]


def _cell_terms(
    operands: GVSOperands | GVSKinematicsOperands,
    q_link: Array,
    v_link: Array,
) -> tuple[Array, Array, Array, Array, Array]:
    """Evaluate spatially varying link-cell Lie terms in local coordinates.

    Args:
        operands: GVS runtime operand bundle.
        q_link: Batched padded link coordinates with shape
            ``(batch_size, num_segments, max_dof)``.
        v_link: Link velocities with the same shape as ``q_link``.

    Returns:
        Cell adjoints, local tangents, link velocities, step velocities, and
        tangent-velocity derivatives for every environment, segment, and cell.
    """

    batch_size = q_link.shape[0]
    num_segments = operands.num_segments
    num_cells = operands.num_cells
    max_dof = operands.max_dof
    output_dims = cell_output_shapes(batch_size, num_segments, num_cells, max_dof)
    field = operands.strain_parameterization
    if field is not None:

        def evaluate(cache_cells):
            """Evaluate evaluate.

            Args:
                cache_cells: Whether to reuse native cell preparation across coordinate
                    columns.

            Returns:
                Native inverse cell adjoints, local tangents, link/step velocities, and
                acceleration biases.
            """
            return parameterized_cell_terms(
                q_link.reshape(batch_size * num_segments, max_dof),
                v_link.reshape(batch_size * num_segments, max_dof),
                field.kinds,
                field.coordinates,
                field.basis,
                field.weights,
                field.starts,
                int(field.angular_scaling),
                operands.link_reference_z1.reshape(-1, 6),
                operands.link_reference_z2.reshape(-1, 6),
                operands.segment_lengths,
                operands.cell_widths.reshape(-1),
                output_dims={
                    **output_dims,
                    "projection_cache": (cache_cells,),
                    "derivative_cache": (
                        batch_size * num_segments * num_cells,
                        field.kinds.shape[1],
                        6,
                    ),
                },
            )[:5]

        # Both devices rebuild term derivatives on every call. CPU needs only
        # that workspace; CUDA also shares projection data across two launches.
        outputs = lax.platform_dependent(
            cpu=lambda: evaluate(0),
            default=lambda: evaluate(batch_size * num_segments * num_cells),
        )
    else:
        outputs = scalable_cell_terms(
            q_link.reshape(batch_size * num_segments, max_dof),
            v_link.reshape(batch_size * num_segments, max_dof),
            operands.link_basis_z1_values.reshape(num_segments * num_cells, max_dof),
            operands.link_basis_z2_values.reshape(num_segments * num_cells, max_dof),
            operands.link_basis_rows,
            operands.link_reference_z1.reshape(num_segments * num_cells, SPATIAL_DIM),
            operands.link_reference_z2.reshape(num_segments * num_cells, SPATIAL_DIM),
            operands.segment_lengths,
            operands.cell_widths.reshape(num_segments * num_cells),
            jnp.asarray([num_cells], dtype=jnp.int32),
            operands.link_constant_strain,
            output_dims=output_dims,
        )
    leading = (batch_size, num_segments, num_cells, SPATIAL_DIM)
    return (
        outputs[0].reshape(*leading, SPATIAL_DIM),
        outputs[1].reshape(*leading, max_dof),
        outputs[2].reshape(*leading),
        outputs[3].reshape(*leading),
        outputs[4].reshape(*leading),
    )


def _local_dynamics_terms(
    operands: GVSOperands,
    q_internal: Array,
    v_internal: Array,
) -> tuple[Array, ...]:
    """Evaluate the shared joint and link-cell operators once.

    Args:
        operands: Fixed or floating GVS runtime operands.
        q_internal: Batched internal generalized coordinates.
        v_internal: Batched internal generalized velocities.

    Returns:
        Joint operators followed by cell operators in chain-kernel order.
    """
    joint_terms = _evaluate_joint_terms(
        q_internal,
        v_internal,
        operands.joint_basis,
        operands.joint_reference,
        operands.joint_local_to_global,
        operands.joint_global_to_local,
        cooperative=operands.block_dim > 1,
    )
    q_link = _gather_local(q_internal, operands.link_local_to_global)
    v_link = _gather_local(v_internal, operands.link_local_to_global)
    return (*joint_terms, *_cell_terms(operands, q_link, v_link))


def execute_dynamics_terms(
    operands: GVSOperands, q: Array, v: Array
) -> tuple[Array, Array, Array]:
    """Assemble batched fixed or floating GVS dynamics in Warp.

    General-joint and spatially varying cell operators are evaluated once in
    their internal coordinates. A statically selected persistent entry kernel
    then walks the same serial chain with fixed or augmented root state.

    Args:
        operands: Fixed or floating shape-generic GVS runtime operands.
        q: FP64 generalized coordinates in the model's storage layout.
        v: FP64 generalized velocities in the model's velocity layout.

    Returns:
        Batched inertia, convective-force, and gravity-force terms.
    """
    floating = operands.floating
    q_internal = q[:, 7:] if floating else q
    v_internal = v[:, 6:] if floating else v
    (
        joint_adjoint,
        joint_adjoint_dot,
        joint_tangent,
        joint_tangent_dot_v,
        joint_velocity,
        cell_adjoint,
        cell_tangent_local,
        cell_link_velocity,
        cell_step_velocity,
        cell_tangent_velocity_dot,
    ) = _local_dynamics_terms(operands, q_internal, v_internal)

    batch_size = q.shape[0]
    num_segments = operands.num_segments
    num_cells = operands.num_cells
    num_internal_dofs = q_internal.shape[1]
    max_dof = operands.max_dof
    joint_rows = batch_size * num_segments * SPATIAL_DIM
    cell_rows = batch_size * num_segments * num_cells * SPATIAL_DIM
    output_dims = GVSPipelineShapes.from_operands(
        operands, batch_size=batch_size
    ).chain_outputs()
    common = (
        operands.link_global_to_local,
        operands.active_dofs_per_segment,
        operands.weighted_inertias.reshape(-1, operands.weighted_inertias.shape[-1]),
        operands.gravity,
        joint_adjoint.reshape(joint_rows, SPATIAL_DIM),
        joint_adjoint_dot.reshape(joint_rows, SPATIAL_DIM),
        joint_tangent.reshape(joint_rows, num_internal_dofs),
        joint_tangent_dot_v.reshape(joint_rows, 1),
        joint_velocity.reshape(joint_rows, 1),
        cell_adjoint.reshape(cell_rows, SPATIAL_DIM),
        cell_tangent_local.reshape(cell_rows, max_dof),
        cell_link_velocity.reshape(cell_rows, 1),
        cell_step_velocity.reshape(cell_rows, 1),
        cell_tangent_velocity_dot.reshape(cell_rows, 1),
        jnp.asarray([num_cells], dtype=jnp.int32),
        jnp.asarray([operands.block_dim], dtype=jnp.int32),
        operands.block_dim,
    )
    if floating:
        outputs = scalable_floating_persistent_chain(
            q[:, :7], v, *common, output_dims=output_dims
        )
    else:
        outputs = scalable_persistent_chain(v, *common, output_dims=output_dims)
    return outputs[-3], outputs[-2], outputs[-1]


__all__ = ["execute_dynamics_terms"]

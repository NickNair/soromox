"""JAX-facing fused GVS dynamics and threadlike-force executor."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from soromox.execution.types import DynamicsActuationTerms
from soromox.execution.warp.common.joint_terms import _evaluate_joint_terms
from soromox.execution.warp.gvs.actuation.executor import execute_actuation_force
from soromox.execution.warp.gvs.actuation.operands import (
    GVSThreadlikeOperands,
    GVSThreadlikeShapes,
)
from soromox.execution.warp.gvs.executor import (
    _cell_terms,
    _gather_local,
    execute_dynamics_terms,
)
from soromox.execution.warp.gvs.floating_fused import (
    gvs_floating_dynamics_and_threadlike_actuation_force,
)
from soromox.execution.warp.gvs.fused import (
    gvs_dynamics_and_threadlike_actuation_force,
)
from soromox.execution.warp.gvs.operands import (
    GVSOperands,
    GVSPipelineShapes,
)

SPATIAL_DIM = 6


def execute_dynamics_and_threadlike_actuation_force(
    dynamics: GVSOperands,
    actuation: GVSThreadlikeOperands,
    q: Array,
    v: Array,
    controls: Array,
) -> DynamicsActuationTerms:
    """Assemble batched dynamics and threadlike actuator efforts.

    Args:
        dynamics: Fixed- or floating-base GVS dynamics operands.
        actuation: Threadlike routing and quadrature operands.
        q: Batched configurations, shape ``(E, num_coordinates)``.
        v: Batched generalized velocities, shape ``(E, num_velocities)``.
        controls: Actuator inputs, shape ``(E, num_actuators)``.

    Returns:
        Batched inertia, convective force, gravity force and actuator effort.
    """

    floating = dynamics.floating
    q_internal = q[:, 7:] if floating else q
    v_internal = v[:, 6:] if floating else v
    if dynamics.strain_parameterization is not None:
        inertia, coriolis, gravity = execute_dynamics_terms(dynamics, q, v)
        force = execute_actuation_force(actuation, q_internal, controls)
        if floating:
            force = jnp.pad(force, ((0, 0), (6, 0)))
        return inertia, coriolis, gravity, force
    joint = _evaluate_joint_terms(
        q_internal,
        v_internal,
        dynamics.joint_basis,
        dynamics.joint_reference,
        dynamics.joint_local_to_global,
        dynamics.joint_global_to_local,
        cooperative=dynamics.block_dim > 1,
    )
    q_link = _gather_local(q_internal, dynamics.link_local_to_global)
    v_link = _gather_local(v_internal, dynamics.link_local_to_global)
    cell = _cell_terms(dynamics, q_link, v_link)

    batch_size = q.shape[0]
    num_segments = dynamics.num_segments
    joint_rows = batch_size * num_segments * SPATIAL_DIM
    cell_rows = batch_size * num_segments * dynamics.num_cells * SPATIAL_DIM
    dynamics_shapes = GVSPipelineShapes.from_operands(dynamics, batch_size=batch_size)
    actuation_shapes = GVSThreadlikeShapes.from_operands(
        actuation, batch_size=batch_size
    )
    output_dims = {
        **dynamics_shapes.chain_outputs(),
        "strain_workspace": actuation_shapes.strain_workspace(),
    }
    if floating:
        output_dims.update(
            {
                "actuation_internal": actuation_shapes.force_output(),
                "actuation_force": (batch_size, dynamics.num_velocities),
            }
        )
    else:
        output_dims["actuation_force"] = actuation_shapes.force_output()
    routing = actuation.routing
    common = (
        q_internal,
        v,
        controls,
        dynamics.link_global_to_local,
        dynamics.active_dofs_per_segment,
        dynamics.weighted_inertias.reshape(-1, dynamics.weighted_inertias.shape[-1]),
        dynamics.gravity,
        joint[0].reshape(joint_rows, SPATIAL_DIM),
        joint[1].reshape(joint_rows, SPATIAL_DIM),
        joint[2].reshape(joint_rows, q_internal.shape[1]),
        joint[3].reshape(joint_rows, 1),
        joint[4].reshape(joint_rows, 1),
        cell[0].reshape(cell_rows, SPATIAL_DIM),
        cell[1].reshape(cell_rows, dynamics.max_dof),
        cell[2].reshape(cell_rows, 1),
        cell[3].reshape(cell_rows, 1),
        cell[4].reshape(cell_rows, 1),
        actuation.link_local_to_global,
        actuation.link_basis,
        actuation.reference_strain,
        actuation.physical_points,
        actuation.integration_weights,
        routing.intercepts,
        routing.slopes,
        routing.start_segments,
        routing.end_segments,
        routing.coordinate_scales,
        jnp.asarray([actuation.global_eps], dtype=jnp.float64),
        jnp.asarray([dynamics.num_cells], dtype=jnp.int32),
        jnp.asarray([dynamics.block_dim], dtype=jnp.int32),
        dynamics.block_dim,
    )
    if floating:
        outputs = gvs_floating_dynamics_and_threadlike_actuation_force(
            q[:, :7], *common, output_dims=output_dims
        )
    else:
        outputs = gvs_dynamics_and_threadlike_actuation_force(
            *common, output_dims=output_dims
        )
    return outputs[3], outputs[4], outputs[5], outputs[-1]


__all__ = ["execute_dynamics_and_threadlike_actuation_force"]

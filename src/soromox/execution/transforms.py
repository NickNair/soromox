"""JAX transformation rules shared by optional execution backends."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array

from soromox.autodiff import custom_jvp_enabled
from soromox.execution.inertia_solvers import (
    dispatch_inertia_solver,
    select_inertia_solver,
)
from soromox.execution.types import (
    AbscissaBatchedKinematicsEvaluator,
    ActuationForceEvaluator,
    ActuationMatrixEvaluator,
    ActuationModel,
    ActuationOperation,
    DynamicsActuationEvaluator,
    DynamicsActuationTerms,
    DynamicsCapabilities,
    DynamicsEvaluator,
    DynamicsModel,
    DynamicsTerms,
    ExecutionBackend,
    ForwardDynamicsModel,
    KinematicsEvaluator,
    KinematicsModel,
    KinematicsOperation,
    KinematicsResult,
)
from soromox.systems import _configuration, _dynamics, _energy

BatchExecutor = Callable[[DynamicsModel, Array, Array], DynamicsTerms]
DynamicsActuationBatchExecutor = Callable[
    [ForwardDynamicsModel, Array, Array, Array], DynamicsActuationTerms
]
KinematicsBatchExecutor = Callable[
    [KinematicsModel, Array, Array, KinematicsOperation], KinematicsResult
]
ActuationMatrixBatchExecutor = Callable[[ActuationModel, Array], Array]
ActuationForceBatchExecutor = Callable[[ActuationModel, Array, Array], Array]


@eqx.filter_custom_jvp
def evaluate_configuration_rate(q: Array, v: Array, spatial_floating: bool) -> Array:
    """Evaluate the shared coordinate-rate map through its derivative boundary.

    Args:
        q: Configuration, trailing shape ``(nq,)``.
        v: Velocity, trailing shape ``(nv,)``, broadcast with ``q``.
        spatial_floating: Whether the map includes a spatial base quaternion.

    Returns:
        Coordinate rate with trailing shape ``(nq,)``.
    """
    return _configuration.rate(q, v, spatial_floating)


@evaluate_configuration_rate.def_jvp
def _configuration_rate_jvp(primals, tangents):
    """Apply the standard rate derivative according to the selected mode.

    Args:
        primals: Configuration, velocity, and static spatial-base flag.
        tangents: Corresponding directions, with ``None`` for inactive inputs.

    Returns:
        Coordinate rate and its direction, each with trailing shape ``(nq,)``.
    """
    if not custom_jvp_enabled():
        return eqx.filter_jvp(_configuration.rate, primals, tangents)
    q, v, spatial_floating = primals
    dq, dv, _ = tangents
    return (
        _configuration.rate(q, v, spatial_floating),
        _configuration.direction(q, v, dq, dv, spatial_floating),
    )


def make_actuation_evaluator(
    execute_batch: ActuationMatrixBatchExecutor | ActuationForceBatchExecutor,
    *,
    family_name: str,
    operation: ActuationOperation,
) -> ActuationMatrixEvaluator | ActuationForceEvaluator:
    """Adapt a canonical actuation batch to scalar and autodiff semantics."""

    if operation == "matrix":

        @jax.custom_batching.custom_vmap
        def matrix_primal(model: ActuationModel, q: Array) -> Array:
            return execute_batch(model, q[None, :])[0]

        @matrix_primal.def_vmap
        def matrix_vmap(
            axis_size: int,
            in_batched: tuple[Any, bool],
            model: ActuationModel,
            q: Array,
        ) -> tuple[Array, bool]:
            model_batched, q_batched = in_batched
            if any(jax.tree.leaves(model_batched)):
                raise ValueError(
                    f"Batching over {family_name} model parameters is unsupported."
                )
            if not q_batched:
                q = jnp.broadcast_to(q, (axis_size, *q.shape))
            return execute_batch(model, q), True

        @eqx.filter_custom_jvp
        def matrix_evaluator(model: ActuationModel, q: Array) -> Array:
            return matrix_primal(model, q)

        @matrix_evaluator.def_jvp
        def matrix_jvp(
            primals: tuple[ActuationModel, Array],
            tangents: tuple[Any, Array | None],
        ) -> tuple[Array, Array]:
            return eqx.filter_jvp(
                lambda model_, q_: model_._actuation_matrix(q_), primals, tangents
            )

        return matrix_evaluator

    @jax.custom_batching.custom_vmap
    def force_primal(model: ActuationModel, q: Array, u: Array, v: Array) -> Array:
        del v
        return execute_batch(model, q[None, :], u[None, :])[0]

    @force_primal.def_vmap
    def force_vmap(
        axis_size: int,
        in_batched: tuple[Any, bool, bool, bool],
        model: ActuationModel,
        q: Array,
        u: Array,
        v: Array,
    ) -> tuple[Array, bool]:
        model_batched, q_batched, u_batched, _v_batched = in_batched
        if any(jax.tree.leaves(model_batched)):
            raise ValueError(
                f"Batching over {family_name} model parameters is unsupported."
            )
        if not q_batched:
            q = jnp.broadcast_to(q, (axis_size, *q.shape))
        if not u_batched:
            u = jnp.broadcast_to(u, (axis_size, *u.shape))
        del v
        return execute_batch(model, q, u), True

    @eqx.filter_custom_jvp
    def force_evaluator(model: ActuationModel, q: Array, u: Array, v: Array) -> Array:
        return force_primal(model, q, u, v)

    @force_evaluator.def_jvp
    def force_jvp(
        primals: tuple[ActuationModel, Array, Array, Array],
        tangents: tuple[Any, Array | None, Array | None, Array | None],
    ) -> tuple[Array, Array]:
        return _actuation_force_jvp(primals, tangents)

    return force_evaluator


@jax.custom_batching.custom_vmap
def _evaluate_forward_kinematics_primal(
    model: KinematicsModel, q: Array, s: Array
) -> Array:
    """Evaluate the scalar protected pose implementation."""

    return model._absolute_forward_kinematics(q, s)


@_evaluate_forward_kinematics_primal.def_vmap
def _evaluate_forward_kinematics_vmap(
    axis_size: int,
    in_batched: tuple[Any, bool, bool],
    model: KinematicsModel,
    q: Array,
    s: Array,
) -> tuple[Array, bool]:
    """Use the model's specialized traversal for spatial vectorization."""

    model_batched, q_batched, s_batched = in_batched
    if any(jax.tree.leaves(model_batched)):
        raise ValueError("Batching over kinematics model parameters is unsupported.")
    if not q_batched and not s_batched:
        result = model._absolute_forward_kinematics(q, s)
    elif not q_batched and s_batched:
        result = model._absolute_forward_kinematics_abscissa_batched(q, s)
    elif q_batched and not s_batched:
        result = jax.vmap(model._absolute_forward_kinematics, in_axes=(0, None))(q, s)
    else:
        result = jax.vmap(model._absolute_forward_kinematics)(q, s)
    return result, q_batched or s_batched


@eqx.filter_custom_jvp
def evaluate_forward_kinematics(model: KinematicsModel, q: Array, s: Array) -> Array:
    """Evaluate one forward-kinematics request with its established JVP.

    Args:
        model: System implementing the neutral kinematics contract.
        q: Generalized coordinates for one environment.
        s: One backbone coordinate.

    Returns:
        The model-specific pose at ``s``.
    """

    return _evaluate_forward_kinematics_primal(model, q, s)


@evaluate_forward_kinematics.def_jvp
def _evaluate_forward_kinematics_jvp(
    primals: tuple[KinematicsModel, Array, Array],
    tangents: tuple[Any, Array | None, Array | None],
) -> tuple[Array, Array]:
    """Select the configured pose derivative action.

    Args:
        primals: Model, configuration, and scalar backbone coordinate.
        tangents: Corresponding directions; inactive leaves are ``None``.

    Returns:
        Pose and its directional derivative.
    """

    return _pose_jvp(primals, tangents)


@eqx.filter_custom_jvp
def evaluate_pose(model, q, s):
    """Evaluate the model pose for the supplied configuration.

    Args:
        model: Model implementing the kinematics interface.
        q: Configuration, shape ``(num_coordinates,)``.
        s: Scalar backbone coordinate.

    Returns:
        Pose in the model's stored representation.
    """
    return model._absolute_forward_kinematics(q, s)


@evaluate_pose.def_jvp
def _evaluate_pose_jvp(primals, tangents):
    """Select the configured pose derivative action.

    Args:
        primals: Model, configuration, and scalar backbone coordinate.
        tangents: Corresponding directions; inactive leaves are ``None``.

    Returns:
        Pose and its directional derivative.
    """
    return _pose_jvp(primals, tangents)


def _pose_jvp(primals, tangents):
    """Select the configured pose derivative action.

    Args:
        primals: Model, configuration, and scalar backbone coordinate.
        tangents: Corresponding directions; inactive leaves are ``None``.

    Returns:
        Pose and its directional derivative.
    """
    hook = getattr(primals[0], "_analytical_forward_kinematics_jvp", None)
    if custom_jvp_enabled() and hook is not None:
        result = hook(primals, tangents)
        if result is not None:
            return result
    return eqx.filter_jvp(
        lambda model, q, s: model._absolute_forward_kinematics(q, s),
        primals,
        tangents,
    )


@jax.custom_batching.custom_vmap
def _evaluate_inertial_jacobian_primal(
    model: KinematicsModel, q: Array, s: Array
) -> Array:
    """Evaluate one inertial Jacobian with specialized spatial batching.

    Args:
        model: System implementing the neutral kinematics contract.
        q: Generalized coordinates for one environment.
        s: One backbone coordinate.

    Returns:
        The inertial-frame Jacobian at ``s``.
    """

    return model._absolute_inertial_jacobian(q, s)


@_evaluate_inertial_jacobian_primal.def_vmap
def _evaluate_inertial_jacobian_vmap(
    axis_size: int,
    in_batched: tuple[Any, bool, bool],
    model: KinematicsModel,
    q: Array,
    s: Array,
) -> tuple[Array, bool]:
    """Use the model's specialized traversal for spatial vectorization."""

    model_batched, q_batched, s_batched = in_batched
    if any(jax.tree.leaves(model_batched)):
        raise ValueError("Batching over kinematics model parameters is unsupported.")
    if not q_batched and not s_batched:
        result = model._absolute_inertial_jacobian(q, s)
    elif not q_batched and s_batched:
        result = model._absolute_inertial_jacobian_abscissa_batched(q, s)
    elif q_batched and not s_batched:
        result = jax.vmap(model._absolute_inertial_jacobian, in_axes=(0, None))(q, s)
    else:
        result = jax.vmap(model._absolute_inertial_jacobian)(q, s)
    return result, q_batched or s_batched


@eqx.filter_custom_jvp
def evaluate_inertial_jacobian(model: KinematicsModel, q: Array, s: Array) -> Array:
    """Evaluate one inertial Jacobian through the differentiable JAX path."""

    return _evaluate_inertial_jacobian_primal(model, q, s)


@evaluate_inertial_jacobian.def_jvp
def _evaluate_inertial_jacobian_jvp(
    primals: tuple[KinematicsModel, Array, Array],
    tangents: tuple[Any, Array | None, Array | None],
) -> tuple[Array, Array]:
    """Select the configured geometric-Jacobian derivative action.

    Args:
        primals: Model, configuration, and scalar backbone coordinate.
        tangents: Corresponding directions; inactive leaves are ``None``.

    Returns:
        Geometric Jacobian and its directional derivative.
    """

    return _inertial_jacobian_jvp(primals, tangents)


def _inertial_jacobian_jvp(primals, tangents):
    """Select the configured geometric-Jacobian derivative action.

    Args:
        primals: Model, configuration, and scalar backbone coordinate.
        tangents: Corresponding directions; inactive leaves are ``None``.

    Returns:
        Geometric Jacobian and its directional derivative.
    """
    return _jacobian_jvp(
        primals,
        tangents,
        lambda model, q, s: model._absolute_inertial_jacobian(q, s),
    )


def make_kinematics_evaluators(
    execute_batch: KinematicsBatchExecutor,
    *,
    family_name: str,
    operation: KinematicsOperation,
) -> tuple[KinematicsEvaluator, AbscissaBatchedKinematicsEvaluator]:
    """Adapt an accelerated executor to scalar and spatial-batch transformations.

    Args:
        execute_batch: Executor accepting environment-by-coordinate and environment-by-sample arrays.
        family_name: Model family used in error messages.
        operation: Requested output: pose, jacobian, or both.

    Returns:
        Scalar and abscissa-batched evaluators with shared derivative routing.
    """

    def slice_environment_sample(result: KinematicsResult) -> KinematicsResult:
        return jax.tree.map(lambda value: value[0, 0], result)

    def slice_environment(result: KinematicsResult) -> KinematicsResult:
        return jax.tree.map(lambda value: value[0], result)

    @jax.custom_batching.custom_vmap
    def scalar_primal(model: KinematicsModel, q: Array, s: Array) -> KinematicsResult:
        result = execute_batch(model, q[None, :], s.reshape(1, 1), operation)
        return slice_environment_sample(result)

    @scalar_primal.def_vmap
    def scalar_vmap_rule(
        axis_size: int,
        in_batched: tuple[Any, bool, bool],
        model: KinematicsModel,
        q: Array,
        s: Array,
    ) -> tuple[KinematicsResult, Any]:
        model_batched, q_batched, s_batched = in_batched
        if any(jax.tree.leaves(model_batched)):
            raise ValueError(
                f"Batching over {family_name} model parameters is not supported."
            )
        if q_batched:
            if not s_batched:
                s = jnp.broadcast_to(s, (axis_size,))
            result = execute_batch(model, q, s[:, None], operation)
            result = jax.tree.map(lambda value: value[:, 0], result)
        else:
            # Keep the spatial batch behind its own custom batching boundary.
            # An enclosing environment vmap can then merge q's mapped axis
            # into the same canonical ``(E,D)``/``(E,N)`` executor call.
            result = abscissa_batched_primal(model, q, s)
        return result, jax.tree.map(lambda _: True, result)

    @eqx.filter_custom_jvp
    def scalar_evaluator(
        model: KinematicsModel, q: Array, s: Array
    ) -> KinematicsResult:
        return scalar_primal(model, q, s)

    @scalar_evaluator.def_jvp
    def scalar_jvp(
        primals: tuple[KinematicsModel, Array, Array],
        tangents: tuple[Any, Array | None, Array | None],
    ) -> tuple[KinematicsResult, KinematicsResult]:
        if operation == "jacobian":
            return _inertial_jacobian_jvp(primals, tangents)
        pose, pose_tangent = _pose_jvp(primals, tangents)
        if operation == "pose":
            return pose, pose_tangent
        jacobian, jacobian_tangent = _inertial_jacobian_jvp(primals, tangents)
        return (pose, jacobian), (pose_tangent, jacobian_tangent)

    @jax.custom_batching.custom_vmap
    def abscissa_batched_primal(
        model: KinematicsModel, q: Array, s: Array
    ) -> KinematicsResult:
        return slice_environment(
            execute_batch(model, q[None, :], s[None, :], operation)
        )

    @abscissa_batched_primal.def_vmap
    def abscissa_batched_vmap_rule(
        axis_size: int,
        in_batched: tuple[Any, bool, bool],
        model: KinematicsModel,
        q: Array,
        s: Array,
    ) -> tuple[KinematicsResult, Any]:
        model_batched, q_batched, s_batched = in_batched
        if any(jax.tree.leaves(model_batched)):
            raise ValueError(
                f"Batching over {family_name} model parameters is not supported."
            )
        if not q_batched:
            q = jnp.broadcast_to(q, (axis_size, *q.shape))
        if not s_batched:
            s = jnp.broadcast_to(s, (axis_size, *s.shape))
        result = execute_batch(model, q, s, operation)
        return result, jax.tree.map(lambda _: True, result)

    @eqx.filter_custom_jvp
    def abscissa_batched_evaluator(
        model: KinematicsModel, q: Array, s: Array
    ) -> KinematicsResult:
        return abscissa_batched_primal(model, q, s)

    @abscissa_batched_evaluator.def_jvp
    def abscissa_batched_jvp(
        primals: tuple[KinematicsModel, Array, Array],
        tangents: tuple[Any, Array | None, Array | None],
    ) -> tuple[KinematicsResult, KinematicsResult]:
        def jax_abscissa_batched(
            model_: KinematicsModel, q_: Array, s_: Array
        ) -> KinematicsResult:
            if operation == "pose":
                return model_._absolute_forward_kinematics_abscissa_batched(q_, s_)
            if operation == "jacobian":
                return model_._absolute_inertial_jacobian_abscissa_batched(q_, s_)
            return (
                model_._absolute_forward_kinematics_abscissa_batched(q_, s_),
                model_._absolute_inertial_jacobian_abscissa_batched(q_, s_),
            )

        return eqx.filter_jvp(jax_abscissa_batched, primals, tangents)

    return scalar_evaluator, abscissa_batched_evaluator


def _dynamics_terms_jvp(primals, tangents):
    """Select an optional dynamics-term action or joint autodiff.

    Args:
        primals: Model, configuration, and generalized velocity.
        tangents: Corresponding directions; inactive leaves are ``None``.

    Returns:
        Primal ``(M, Cv, G)`` and their directional derivatives.
    """
    model, _, _ = primals
    hook = getattr(model, "_analytical_dynamics_terms_jvp", None)
    if custom_jvp_enabled() and hook is not None:
        result = hook(primals, tangents)
        if result is not None:
            return result
    return eqx.filter_jvp(
        lambda model, q, v: model._assemble_dynamics_terms(q, v),
        primals,
        tangents,
    )


@eqx.filter_custom_jvp
def evaluate_dynamics_terms(model, q, v):
    """Evaluate differentiable dynamics terms through the shared boundary.

    Args:
        model: Model implementing protected term assembly.
        q: Configuration, shape ``(num_coordinates,)``.
        v: Generalized velocity, shape ``(num_velocities,)``.

    Returns:
        Inertia, convective force, and gravitational effort.
    """
    return model._assemble_dynamics_terms(q, v)


evaluate_dynamics_terms.def_jvp(_dynamics_terms_jvp)


def _supports_component_rules(model):
    """Check whether the host supplies shared force and standard state contracts.

    Args:
        model: Host whose analytical support is queried.

    Returns:
        Whether custom mode is enabled and the host supports component assembly.
    """
    support = getattr(model, "_supports_analytical_dynamics_derivatives", None)
    return custom_jvp_enabled() and support is not None and support()


@eqx.filter_custom_jvp
def evaluate_actuation_force(model, q, u, v):
    """Evaluate the protected actuator force through a shared derivative boundary.

    Args:
        model: Actuation host.
        q: Configuration, shape ``(nq,)``.
        u: Controls, shape ``(nu,)``.
        v: Velocity, shape ``(nv,)``.

    Returns:
        Actuator force, shape ``(nv,)``.
    """
    return model._actuation_force(q, u, v)


def _actuation_force_jvp(primals, tangents):
    """Use component directions for supported hosts, retaining joint AD otherwise.

    Args:
        primals: Model, configuration, controls, and velocity.
        tangents: Corresponding directions, with ``None`` for inactive inputs.

    Returns:
        Generalized force and its direction, each shape ``(num_velocities,)``.
    """
    model, q, u, v = primals
    dmodel, dq, du, dv = tangents
    if _supports_component_rules(model):
        return _dynamics.actuation_force_jvp((model, q, v, u), (dmodel, dq, dv, du))
    return eqx.filter_jvp(
        lambda model, q, u, v: model._actuation_force(q, u, v), primals, tangents
    )


evaluate_actuation_force.def_jvp(_actuation_force_jvp)


@eqx.filter_custom_jvp
def evaluate_passive_force(model, q, v):
    """Evaluate required passive effort through the shared component boundary.

    Args:
        model: Passive-force host.
        q: Configuration, shape ``(nq,)``.
        v: Velocity, shape ``(nv,)``.

    Returns:
        Required passive effort, shape ``(nv,)``.
    """
    return model._passive_force(q, v)


@evaluate_passive_force.def_jvp
def _passive_force_jvp(primals, tangents):
    """Share passive component directions with forward and inverse dynamics.

    Args:
        primals: Model, configuration, and velocity.
        tangents: Corresponding directions, with ``None`` for inactive inputs.

    Returns:
        Generalized force and its direction, each shape ``(num_velocities,)``.
    """
    if _supports_component_rules(primals[0]):
        return _dynamics.passive_force_jvp(primals, tangents)
    return eqx.filter_jvp(
        lambda model, q, v: model._passive_force(q, v), primals, tangents
    )


@eqx.filter_custom_jvp
def evaluate_elastic_force(model, q):
    """Evaluate the protected elastic force with shared passive derivatives.

    Args:
        model: Elastic-force host.
        q: Configuration, shape ``(nq,)``.

    Returns:
        Required elastic effort, shape ``(nv,)``.
    """
    return model._elastic_force(q)


@evaluate_elastic_force.def_jvp
def _elastic_force_jvp(primals, tangents):
    """Obtain elastic state derivatives from passive blocks at zero velocity.

    Args:
        primals: Model and configuration.
        tangents: Corresponding directions, with ``None`` for inactive inputs.

    Returns:
        Generalized force and its direction, each shape ``(num_velocities,)``.
    """
    model, q = primals
    dmodel, dq = tangents
    if _supports_component_rules(model) and not _dynamics.has_tangent(dmodel):
        velocity = jnp.zeros(model.num_velocities, dtype=q.dtype)
        _, direction = _dynamics.passive_force_jvp(
            (model, q, velocity), (dmodel, dq, None)
        )
        return model._elastic_force(q), direction
    return eqx.filter_jvp(lambda model, q: model._elastic_force(q), primals, tangents)


@eqx.filter_custom_jvp
def evaluate_gravitational_force(model, q):
    """Evaluate gravity while sharing the analytical dynamics-term recurrence.

    Args:
        model: Dynamics host.
        q: Configuration, shape ``(nq,)``.

    Returns:
        Gravity effort, shape ``(nv,)``. The protected gravity primal is preserved.
    """
    return model._gravitational_force(q)


@evaluate_gravitational_force.def_jvp
def _gravitational_force_jvp(primals, tangents):
    """Select the gravity direction from the existing dynamics-term rule.

    Args:
        primals: Model and configuration.
        tangents: Corresponding directions, with ``None`` for inactive inputs.

    Returns:
        Generalized force and its direction, each shape ``(num_velocities,)``.
    """
    model, q = primals
    dmodel, dq = tangents
    hook = getattr(model, "_analytical_dynamics_terms_jvp", None)
    if custom_jvp_enabled() and hook is not None and not _dynamics.has_tangent(dmodel):
        velocity = jnp.zeros(model.num_velocities, dtype=q.dtype)
        result = hook((model, q, velocity), (dmodel, dq, None))
        if result is not None:
            return model._gravitational_force(q), result[1][2]
    return eqx.filter_jvp(
        lambda model, q: model._gravitational_force(q), primals, tangents
    )


def make_dynamics_evaluator(
    execute_batch: BatchExecutor, *, family_name: str
) -> DynamicsEvaluator:
    """Adapt a batch-shaped executor to JAX scalar transformation semantics.

    The returned callable accepts one environment. Applying :func:`jax.vmap`
    does not replicate batch-one executor launches: the custom batching rule
    moves the mapped axis into a single call to ``execute_batch``. Applying
    forward- or reverse-mode differentiation replaces the forward-only executor
    with the model's optional analytical term action, or autodiff through
    ``model._assemble_dynamics_terms`` when no action is supplied. Both routes
    avoid differentiating a forward-only executor.

    Args:
        execute_batch: Family implementation accepting ``q`` and ``v`` with
            shape ``(batch_size, num_dofs)`` and returning batched terms.
        family_name: Human-readable family name used in batching errors.

    Returns:
        A scalar-semantics dynamics evaluator with custom ``vmap`` and JVP
        behavior.
    """

    @jax.custom_batching.custom_vmap
    def execute_primal(model: DynamicsModel, q: Array, v: Array) -> DynamicsTerms:
        """Execute a scalar request through a temporary one-item batch.

        Args:
            model: System model supplied to the family executor.
            q: Generalized coordinates for one environment.
            v: Generalized velocities for the same environment.

        Returns:
            Scalar inertia, Coriolis/centrifugal, and gravity terms.
        """

        batched = execute_batch(model, q[None, :], v[None, :])
        return jax.tree.map(lambda value: value[0], batched)

    @execute_primal.def_vmap
    def vmap_rule(
        axis_size: int,
        in_batched: tuple[Any, bool, bool],
        model: DynamicsModel,
        q: Array,
        v: Array,
    ) -> tuple[DynamicsTerms, tuple[bool, bool, bool]]:
        """Combine mapped environments into one family executor call.

        Args:
            axis_size: Size of the mapped axis.
            in_batched: Boolean PyTree indicating which inputs carry that axis.
            model: Unbatched system model.
            q: Scalar or mapped generalized coordinates.
            v: Scalar or mapped generalized velocities.

        Returns:
            Batched dynamics terms and flags marking every output as batched.

        Raises:
            ValueError: If a caller attempts to batch model parameters.
        """

        model_batched, q_batched, v_batched = in_batched
        if any(jax.tree.leaves(model_batched)):
            raise ValueError(
                f"Batching over {family_name} model parameters is not supported."
            )
        if not q_batched:
            q = jnp.broadcast_to(q, (axis_size, *q.shape))
        if not v_batched:
            v = jnp.broadcast_to(v, (axis_size, *v.shape))
        return execute_batch(model, q, v), (True, True, True)

    @eqx.filter_custom_jvp
    def evaluate_terms(model: DynamicsModel, q: Array, v: Array) -> DynamicsTerms:
        """Evaluate scalar forward-only dynamics terms.

        Args:
            model: System model supplied to the family executor.
            q: Generalized coordinates for one environment.
            v: Generalized velocities for the same environment.

        Returns:
            Scalar inertia, Coriolis/centrifugal, and gravity terms.
        """

        return execute_primal(model, q, v)

    @evaluate_terms.def_jvp
    def jvp_rule(
        primals: tuple[DynamicsModel, Array, Array],
        tangents: tuple[Any, Array | None, Array | None],
    ) -> tuple[DynamicsTerms, DynamicsTerms]:
        """Differentiate the model's JAX dynamics assembly.

        Args:
            primals: Model, generalized coordinates, and velocities.
            tangents: Equinox-filtered tangents corresponding to ``primals``.

        Returns:
            JAX-backed primal terms and their directional derivatives.
        """

        return _dynamics_terms_jvp(primals, tangents)

    return evaluate_terms


def make_dynamics_actuation_evaluator(
    execute_batch: DynamicsActuationBatchExecutor,
    *,
    family_name: str,
) -> DynamicsActuationEvaluator:
    """Adapt fused batch execution to scalar and transformation semantics.

    Args:
        execute_batch: Family executor accepting canonical ``(E, D)`` states
            and ``(E, A)`` controls.
        family_name: Human-readable name used in batching diagnostics.

    Returns:
        Scalar evaluator whose mapped primal uses one batch invocation and
        whose derivatives use the protected JAX implementations.
    """

    def reference(
        model: ForwardDynamicsModel,
        q: Array,
        v: Array,
        u: Array,
    ) -> DynamicsActuationTerms:
        inertia, coriolis_v, gravity = model._assemble_dynamics_terms(q, v)
        return inertia, coriolis_v, gravity, model._actuation_force(q, u, v)

    @jax.custom_batching.custom_vmap
    def execute_primal(
        model: ForwardDynamicsModel,
        q: Array,
        v: Array,
        u: Array,
    ) -> DynamicsActuationTerms:
        batched = execute_batch(model, q[None, :], v[None, :], u[None, :])
        return jax.tree.map(lambda value: value[0], batched)

    @execute_primal.def_vmap
    def vmap_rule(
        axis_size: int,
        in_batched: tuple[Any, bool, bool, bool],
        model: ForwardDynamicsModel,
        q: Array,
        v: Array,
        u: Array,
    ) -> tuple[DynamicsActuationTerms, tuple[bool, bool, bool, bool]]:
        model_batched, q_batched, v_batched, u_batched = in_batched
        if any(jax.tree.leaves(model_batched)):
            raise ValueError(
                f"Batching over {family_name} model parameters is not supported."
            )
        if not q_batched:
            q = jnp.broadcast_to(q, (axis_size, *q.shape))
        if not v_batched:
            v = jnp.broadcast_to(v, (axis_size, *v.shape))
        if not u_batched:
            u = jnp.broadcast_to(u, (axis_size, *u.shape))
        return execute_batch(model, q, v, u), (True, True, True, True)

    @eqx.filter_custom_jvp
    def evaluate_terms(
        model: ForwardDynamicsModel,
        q: Array,
        v: Array,
        u: Array,
    ) -> DynamicsActuationTerms:
        return execute_primal(model, q, v, u)

    @evaluate_terms.def_jvp
    def jvp_rule(
        primals: tuple[ForwardDynamicsModel, Array, Array, Array],
        tangents: tuple[Any, Array | None, Array | None, Array | None],
    ) -> tuple[DynamicsActuationTerms, DynamicsActuationTerms]:
        return eqx.filter_jvp(reference, primals, tangents)

    return evaluate_terms


def _jacobian_primal(model, q, s):
    """Evaluate the geometric velocity Jacobian for the supplied configuration.

    Args:
        model: Model implementing the kinematics interface.
        q: Configuration, shape ``(num_coordinates,)``.
        s: Scalar backbone coordinate.

    Returns:
        Geometric velocity Jacobian, shape ``(twist_dim, num_velocities)``.
    """
    return (
        model._floating_jacobian(q, s) if model.floating_base else model._jacobian(q, s)
    )


@eqx.filter_custom_jvp
def evaluate_jacobian(model, q, s):
    """Evaluate the geometric velocity Jacobian for the supplied configuration.

    Args:
        model: Model implementing the kinematics interface.
        q: Configuration, shape ``(num_coordinates,)``.
        s: Scalar backbone coordinate.

    Returns:
        Geometric velocity Jacobian, shape ``(twist_dim, num_velocities)``.
    """
    return _jacobian_primal(model, q, s)


@evaluate_jacobian.def_jvp
def _evaluate_jacobian_jvp(primals, tangents):
    """Select the configured geometric-Jacobian derivative action.

    Args:
        primals: Model, configuration, and scalar backbone coordinate.
        tangents: Corresponding directions; inactive leaves are ``None``.

    Returns:
        Geometric Jacobian and its directional derivative.
    """
    return _jacobian_jvp(primals, tangents, _jacobian_primal)


def _jacobian_jvp(primals, tangents, primal):
    """Select the configured geometric-Jacobian derivative.

    Args:
        primals: Model, configuration, and scalar backbone coordinate.
        tangents: Corresponding directions; inactive leaves are ``None``.
        primal: Protected geometric-Jacobian evaluator used by autodiff.

    Returns:
        Geometric Jacobian and its directional derivative.
    """
    model, q, s = primals
    hook = getattr(model, "_analytical_jacobian_jvp", None)
    if custom_jvp_enabled() and not model.floating_base and hook is not None:
        result = hook(primals, tangents)
        if result is not None:
            return result
    return eqx.filter_jvp(primal, primals, tangents)


def _energy_primal(model, q, velocity, kind):
    """Evaluate the requested energy with the model's configuration layout.

    Args:
        model: Soft-robot model supplying energy equations.
        q: Configuration, shape ``(num_coordinates,)``.
        velocity: Velocity for kinetic/total energy, otherwise ``None``.
        kind: Static energy kind: gravitational, elastic, kinetic, potential, or total.

    Returns:
        Scalar energy.
    """
    return _energy.evaluate(model, q, velocity, kind)


@eqx.filter_custom_jvp
def evaluate_energy(model, q, velocity, kind):
    """Evaluate the requested energy with the model's configuration layout.

    Args:
        model: Soft-robot model supplying energy equations.
        q: Configuration, shape ``(num_coordinates,)``.
        velocity: Velocity for kinetic/total energy, otherwise ``None``.
        kind: Static energy kind: gravitational, elastic, kinetic, potential, or total.

    Returns:
        Scalar energy.
    """
    return _energy_primal(model, q, velocity, kind)


@evaluate_energy.def_jvp
def _evaluate_energy_jvp(primals, tangents):
    """Select the configured energy derivative action.

    Args:
        primals: Model, configuration, optional velocity, and energy kind.
        tangents: Corresponding directions; inactive leaves are ``None``.

    Returns:
        Scalar energy and its directional derivative.
    """
    if custom_jvp_enabled():
        result = primals[0]._analytical_energy_jvp(primals, tangents)
        if result is not None:
            return result
    return eqx.filter_jvp(_energy_primal, primals, tangents)


@eqx.filter_custom_jvp
def evaluate_inverse_dynamics(model, q, v, a):
    """Evaluate required generalized effort through the shared boundary.

    Args:
        model: Soft-robot model supplying required-effort equations.
        q: Configuration, shape ``(num_coordinates,)``.
        v: Generalized velocity, shape ``(num_velocities,)``.
        a: Generalized acceleration, shape ``(num_velocities,)``.

    Returns:
        Required generalized effort, shape ``(num_velocities,)``.
    """
    return model._inverse_dynamics(q, v, a)


@evaluate_inverse_dynamics.def_jvp
def _evaluate_inverse_dynamics_jvp(primals, tangents):
    """Select the configured inverse-dynamics derivative action.

    Args:
        primals: Model, configuration, velocity, and acceleration.
        tangents: Corresponding directions; inactive leaves are ``None``.

    Returns:
        Required effort and its directional derivative.
    """
    hook = getattr(primals[0], "_analytical_inverse_dynamics_jvp", None)
    if custom_jvp_enabled() and hook is not None:
        result = hook(primals, tangents)
        if result is not None:
            return result
    return eqx.filter_jvp(
        lambda model, q, v, a: model._inverse_dynamics(q, v, a),
        primals,
        tangents,
    )


@eqx.filter_custom_jvp
def evaluate_forward_dynamics(
    model: ForwardDynamicsModel,
    t: Array,
    y: Array,
    actuation_args: tuple | None,
    backend: ExecutionBackend | None,
    capabilities: DynamicsCapabilities | None = None,
) -> Array:
    """Evaluate compiled forward dynamics with transform-aware backend routing.

    Primal calls use the configured backend. During differentiation an
    explicitly enabled model hook supplies an analytical JVP for supported physics;
    returning None selects autodiff through the current JAX equations.
    Both derivative routes avoid staging forward-only Warp callbacks.

    Args:
        model: System implementing the forward-dynamics execution contract.
        t: Current integration time.
        y: State vector accepted by the system's forward dynamics.
        actuation_args: Optional actuation and external-force arguments forwarded
            unchanged to the system.
        backend: Optional per-call backend override. ``None`` uses the model's
            configured backend.
        capabilities: Optional family capabilities enabling a benchmark-gated
            fused dynamics-and-threadlike-actuation primal path.

    Returns:
        The state derivative produced by the model's compiled forward-dynamics
        implementation.
    """

    return _assemble_forward_dynamics(
        model,
        t,
        y,
        actuation_args,
        backend=backend,
        capabilities=capabilities,
    )


@evaluate_forward_dynamics.def_jvp
def _evaluate_forward_dynamics_jvp(
    primals: tuple[Any, ...],
    tangents: tuple[Any, ...],
) -> tuple[Array, Array]:
    """Select a model's analytical JVP or differentiate its JAX assembly.

    Args:
        primals: Model, time, state, optional actuation arguments, and backend
            supplied to :func:`evaluate_forward_dynamics`.
        tangents: Tangents corresponding to ``primals`` as filtered by Equinox.

    Returns:
        A pair containing the JAX-backed primal state derivative and its
        directional derivative.
    """

    if len(primals) == 5:
        model, t, y, actuation_args, _backend = primals
        model_tangent, t_tangent, y_tangent, actuation_tangent, _backend_tangent = (
            tangents
        )
        capabilities = None
        capabilities_tangent = None
    else:
        model, t, y, actuation_args, _backend, capabilities = primals
        (
            model_tangent,
            t_tangent,
            y_tangent,
            actuation_tangent,
            _backend_tangent,
            capabilities_tangent,
        ) = tangents
    select_inertia_solver(model, backend=_backend)
    analytical_jvp = getattr(model, "_analytical_forward_dynamics_jvp", None)
    if custom_jvp_enabled() and analytical_jvp is not None:
        result = analytical_jvp(
            (model, t, y, actuation_args),
            (model_tangent, t_tangent, y_tangent, actuation_tangent),
        )
        if result is not None:
            return result
    return eqx.filter_jvp(
        lambda model_, t_, y_, actuation_args_, capabilities_: (
            _assemble_forward_dynamics(
                model_,
                t_,
                y_,
                actuation_args_,
                backend="jax",
                capabilities=capabilities_,
            )
        ),
        (model, t, y, actuation_args, capabilities),
        (
            model_tangent,
            t_tangent,
            y_tangent,
            actuation_tangent,
            capabilities_tangent,
        ),
    )


@eqx.filter_jit
def _assemble_forward_dynamics(model, t, y, actuation_args, *, backend, capabilities):
    """Select the configured spatial solve or shared dense execution path.

    Args:
        model: System implementing the forward-dynamics execution contract.
        t: Integration time accepted by the model.
        y: Packed configuration, velocity, and auxiliary state.
        actuation_args: Optional control and external-force tuple.
        backend: Requested execution backend, or None for the model setting.
        capabilities: Optional family capabilities for fused primal execution.

    Returns:
        Packed state derivative with the same shape as y.
    """
    return dispatch_inertia_solver(
        model,
        lambda state: _assemble_dense_forward_dynamics(
            model, t, state, actuation_args, backend=backend, capabilities=capabilities
        ),
        lambda state: model._forward_dynamics_with_spatial_inertia_solver(
            t, state, actuation_args
        ),
        y,
        backend=backend,
    )


@eqx.filter_jit
def _assemble_dense_forward_dynamics(
    model: ForwardDynamicsModel,
    t: Array,
    y: Array,
    actuation_args: tuple | None,
    *,
    backend: ExecutionBackend | None,
    capabilities: DynamicsCapabilities | None,
) -> Array:
    """Assemble generalized forces and solve one forward-dynamics request.

    This shared implementation keeps the public system methods small and makes
    the force convention identical for GVS, PCS, and PlanarPCS. Passive forces,
    damping, and the inertia solve remain JAX operations. Actuation follows the
    same backend request but independently falls back to JAX unless its fused
    high-level Warp path is enabled.

    Args:
        model: System implementing the forward-dynamics execution contract.
        t: Current integration time. The supported autonomous systems accept it
            for solver compatibility and do not otherwise use it.
        y: State vector ``[q, v, auxiliary]`` for one environment.
        actuation_args: Optional tuple ``(u,)`` or ``(u, tau_ext)``. Missing
            actuation and external force values default to zero.
        backend: Backend used to assemble dynamics terms. ``None`` uses the
            model's configured backend.
        capabilities: Optional family support for fused primal execution.

    Returns:
        State time derivative ``[qdot, a, auxiliary_dot]`` with the same shape as ``y``.

    Raises:
        ValueError: If ``actuation_args`` has a length other than one or two.
    """

    del t
    q, v, auxiliary_state = model.split_state(y)
    if actuation_args is None:
        u, tau_ext = None, None
    elif len(actuation_args) == 1:
        u = actuation_args[0]
        tau_ext = None
    elif len(actuation_args) == 2:
        u, tau_ext = actuation_args
    else:
        raise ValueError("actuation_args must be a tuple of length 1 or 2.")

    if u is None:
        u = jnp.zeros((model.num_actuators,), dtype=y.dtype)
    if tau_ext is None:
        tau_ext = jnp.zeros((model.num_velocities,), dtype=y.dtype)

    fused = None
    if capabilities is not None:
        from soromox.execution.dispatch import (
            dispatch_fused_dynamics_actuation_force,
        )

        fused = dispatch_fused_dynamics_actuation_force(
            model,
            q,
            v,
            u,
            backend=backend,
            capabilities=capabilities,
        )
    if fused is None:
        inertia, coriolis_v, gravity = model.dynamics_terms(q, v, backend=backend)
        requested = model.backend if backend is None else backend
        actuation_backend: ExecutionBackend | None = (
            "auto" if requested == "warp" else backend
        )
        actuation = model.actuation_force(q, u, v=v, backend=actuation_backend)
    else:
        inertia, coriolis_v, gravity, actuation = fused
    rhs = actuation + tau_ext - coriolis_v - gravity - model.passive_force(q, v)
    a = model._solve_inertia(inertia, rhs)
    qdot = model.configuration_derivative(q, v)
    if model.num_auxiliary_states == 0:
        return jnp.concatenate([qdot, a])
    auxiliary_dot = jnp.zeros_like(auxiliary_state)
    return jnp.concatenate([qdot, a, auxiliary_dot])


__all__ = [
    "ActuationForceBatchExecutor",
    "ActuationMatrixBatchExecutor",
    "BatchExecutor",
    "DynamicsActuationBatchExecutor",
    "KinematicsBatchExecutor",
    "evaluate_actuation_force",
    "evaluate_configuration_rate",
    "evaluate_dynamics_terms",
    "evaluate_elastic_force",
    "evaluate_gravitational_force",
    "evaluate_passive_force",
    "evaluate_forward_dynamics",
    "evaluate_inverse_dynamics",
    "evaluate_energy",
    "evaluate_pose",
    "evaluate_jacobian",
    "make_actuation_evaluator",
    "make_dynamics_evaluator",
    "make_dynamics_actuation_evaluator",
    "make_kinematics_evaluators",
]

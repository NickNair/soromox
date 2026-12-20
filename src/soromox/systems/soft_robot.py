__all__ = [
    "SoftRobot",
]

import copy
from abc import abstractmethod
from typing import Any, Self

import equinox as eqx
import jax
import numpy as np
from jax import Array, grad, jacfwd, jvp, lax, vmap
from jax import numpy as jnp
from jax.scipy.linalg import cho_solve

from soromox.actuation.core import (
    Actuator,
    ActuatorMetadata,
    IdentityActuator,
    PassiveElement,
)
from soromox.autodiff import custom_jvp_enabled
from soromox.execution.inertia_solvers import (
    dispatch_inertia_solver,
    select_inertia_solver,
    validate_inertia_solver,
)
from soromox.execution.transforms import (
    evaluate_actuation_force,
    evaluate_configuration_rate,
    evaluate_elastic_force,
    evaluate_energy,
    evaluate_gravitational_force,
    evaluate_inverse_dynamics,
    evaluate_jacobian,
    evaluate_passive_force,
    evaluate_pose,
)
from soromox.execution.types import InertiaSolver
from soromox.systems import _configuration, _dynamics, _energy, _kinematics
from soromox.systems.dynamical_system import DynamicalSystem
from soromox.systems.params import (
    validate_planar_base_pose,
    validate_quaternion_base_pose,
)
from soromox.utils.array_math import broadcast_leading_axes
from soromox.utils.geometry import poses
from soromox.utils.geometry.rotations import quaternion_multiply
from soromox.utils.lie_algebra import se2, se3, so3


class SoftRobot(DynamicalSystem):
    """
    Abstract base class for soft robot systems.

    This class extends DynamicalSystem with interfaces specific to soft robots,
    including methods for forward kinematics and Jacobians parameterized by
    arc-length or position along the robot backbone.

    All soft robot implementations (PCS, PlanarPCS, Pendulum, etc.) should
    inherit from this class and implement the abstract methods.

    The key distinction from DynamicalSystem is that soft robots support:
    - Continuous parameterization along their structure (via parameter `s`)
    - Forward kinematics and Jacobians at arbitrary points along the backbone
    - Dynamical matrices (inertia, Coriolis, damping, etc.) in configuration space
    - Energy computation methods

    Concrete parameterized models expose ``params`` and implement
    ``with_params(...)`` and ``update_params(...)``. A complete parameter
    replacement must return a new model, refresh every parameter-dependent
    runtime array and cache, and preserve the model's static structure. It must
    not mutate the original model or rely on the constructor-time
    :meth:`precompute` hook.

    Attributes:
        num_actuators (int): Number of actuators.
        global_eps (float): Global epsilon for numerical computations.
        floating_base: Whether configuration and velocity contain runtime base
            state.
        inertia_solver: Static choice for the inertia equation within forward
            dynamics: auto, dense, or spatial. See ``with_inertia_solver``.
        fixed_base_pose: Fixed mounting pose, or ``None`` for floating models.
        num_gauss_points (int | Array | None): Requested nonzero
            Gauss-Legendre quadrature point count. May be scalar for systems
            with a uniform grid or an array for systems with per-segment grids.
        num_integration_points (int | Array | None): Stored integration point
            count, including any zero-weight boundary nodes used internally.
            May be scalar or per-segment.
        integration_points (Array | None): Quadrature nodes used for numerical
            integration, typically on the normalized interval [0, 1].
        integration_weights (Array | None): Quadrature weights corresponding
            to `integration_points`.
    """

    inertia_solver: InertiaSolver = eqx.field(static=True, default="auto", kw_only=True)

    # global epsilon for numerical computations
    global_eps: float  # Global epsilon for numerical computations
    floating_base: bool = eqx.field(static=True)
    num_internal_dofs: int = eqx.field(static=True)
    fixed_base_pose: Array | None
    num_gauss_points: int | Array | None
    num_integration_points: int | Array | None
    integration_points: Array | None
    integration_weights: Array | None
    actuators: tuple[Actuator, ...]
    passive_elements: tuple[PassiveElement, ...]

    def __check_init__(self):
        """Reject unsupported explicit solver settings after model construction."""
        select_inertia_solver(self)

    def with_inertia_solver(self, inertia_solver: InertiaSolver) -> Self:
        """Select how forward dynamics solves the inertia equation ``M(q) a = rhs``.

        The selection applies to forward evaluation, ordinary AD, custom derivative
        rules, and explicit dynamics Jacobian APIs. Differentiation mode is set
        separately by ``custom_jvp_enabled``; model-parameter directions retain AD
        through the selected implementation.

        Args:
            inertia_solver: Static implementation choice:

                - ``"auto"`` uses spatial block elimination for the concrete PCS
                  and GVS classes on CPU with JAX/auto. Subclasses, other
                  layouts, accelerators and explicit Warp execution use dense
                  factorization. There is no segment-count threshold.
                - ``"dense"`` assembles and factorizes the generalized inertia
                  matrix on either device, using the configured execution backend
                  for supported term assembly.
                - ``"spatial"`` uses JAX spatial block elimination on CPU or GPU
                  for PCS, GVS and GVS subclasses that inherit the standard
                  inertia and forward dynamics equations. Explicit Warp
                  execution is unsupported.

        JAX array placement and runtime configuration select the device. The model's
        ``backend`` selects JAX/auto/Warp execution; derivative transformations use
        JAX. This option controls the inertia equation within forward dynamics,
        independently of the time integrator, inverse dynamics, and standalone
        dynamics-term evaluation. Changing the static choice creates a separate
        compilation. Physical-parameter updates preserve it.

        Returns:
            A shallow model copy sharing unchanged physical parameter arrays.

        Raises:
            ValueError: The solver name or explicit model/backend combination
                is unsupported.
        """
        model = copy.copy(self)
        object.__setattr__(
            model, "inertia_solver", validate_inertia_solver(inertia_solver)
        )
        select_inertia_solver(model)
        return model

    def _supports_spatial_inertia_solver(self) -> bool:
        """Return whether the model has a supported spatial inertia layout."""
        return False

    def _forward_dynamics_with_spatial_inertia_solver(self, t, y, actuation_args=None):
        """Evaluate forward dynamics using a spatial inertia solver."""
        raise ValueError(
            f"Spatial inertia solver is unsupported for {type(self).__name__}."
        )

    def _prepare_spatial_inertia_solver(self, q):
        """Prepare spatial factors in supporting model families."""
        raise ValueError(
            f"Spatial inertia solver is unsupported for {type(self).__name__}."
        )

    def strain_and_basis(
        self, configuration: Array, segment_indices: Array, points: Array
    ) -> tuple[Array, Array]:
        """Evaluate material strains and their analytical configuration basis.

        Args:
            configuration: Generalized configuration, shape ``(num_coordinates,)``.
            segment_indices: Segment for each sample, shape ``(num_points,)``.
            points: Global reference backbone coordinates in metres, shape
                ``(num_points,)``. Indices select the side at segment boundaries.

        Returns:
            Spatial strains in angular/linear order, shape ``(num_points, 6)``,
            and their configuration derivatives, shape
            ``(num_points, 6, num_coordinates)``. Floating base columns are zero
            because a rigid motion does not change material strain.

        Raises:
            NotImplementedError: The host does not implement material strain sampling.
        """
        raise NotImplementedError("The host must implement strain_and_basis.")

    def relative_segment_kinematics(self, configuration):
        """Evaluate relative segment transforms and body Jacobians.

        Args:
            configuration (Array): Configuration, shape ``(num_coordinates,)``.

        Returns:
            result (tuple[Array, Array, Array]): Link entry-to-exit transforms,
                link body Jacobians, and preceding joint transforms, with shapes
                ``(num_segments, 4, 4)``,
                ``(num_segments, 6, num_coordinates)``, and
                ``(num_segments, 4, 4)``. Base and joint columns in link Jacobians
                are zero. Each link is evaluated independently of upstream motion.

        Raises:
            NotImplementedError: The host has no relative segment kinematics implementation.
        """
        raise NotImplementedError(
            "The host must implement relative_segment_kinematics."
        )

    @property
    def moving_joint_indices(self) -> tuple[int, ...]:
        """Indices of segments preceded by a moving joint.

        Returns:
            Static segment indices; empty for continuous backbones.
        """
        return ()

    def joint_kinematics(
        self, configuration: Array, segment: int
    ) -> tuple[Array, Array, Array]:
        """Evaluate a joint relative to the preceding segment's exit frame.

        Args:
            configuration: Configuration, shape ``(num_coordinates,)``.
            segment: Static segment index identifying its preceding joint.

        Returns:
            result (tuple[Array, Array, Array]): Transform, shape ``(4, 4)``;
                spatial twist Jacobian in the upstream frame, shape
                ``(6, num_coordinates)``; and constant motion generators in
                angular/linear order, shape ``(6, num_generators)``. The generators
                span every possible joint twist, including any reference twist.
                A point annihilated by every generator stays fixed for every joint
                state. Base and link columns in the Jacobian are zero.
                Continuous backbones return identity transforms and zero columns.
        """
        del segment
        return (
            jnp.eye(4, dtype=configuration.dtype),
            jnp.zeros((6, self.num_coordinates), dtype=configuration.dtype),
            jnp.zeros((6, 0), dtype=configuration.dtype),
        )

    @property
    def tangent_eps(self) -> Array:
        """Epsilon value for Lie algebra tangent computations.

        Returns:
            Array: Epsilon value for Lie algebra tangent computations.
        """
        return jnp.sqrt(self.global_eps)

    def __init__(
        self,
        eps: float | None = None,
        base_pose: Array | None = None,
        floating_base: bool = False,
        inertia_solver: InertiaSolver = "auto",
        **kwargs: Any,
    ):
        """Initialize the SoftRobot.

        Args:
            eps (float): Optional global epsilon value for numerical computations.
                If not provided, defaults to 10x machine epsilon for float64.
            base_pose: Optional base frame pose coordinates. Planar robots
                expect shape ``(3,)`` with ``[theta, x, y]``. Spatial robots
                expect shape ``(7,)`` with ``[qx, qy, qz, qw, x, y, z]``.
                Spatial quaternions are scalar-last Hamilton quaternions,
                normalized before use, and must have nonzero finite norm. If
                omitted, the upright pose is used: the backbone points along
                world +y for planar robots and world +z for spatial robots.
            floating_base: Whether the base pose and velocity are runtime state.
                Floating robots reject ``base_pose`` because their initial pose
                must be supplied to :meth:`pack_configuration`.
            inertia_solver: Static implementation of the inertia equation within
                forward dynamics: ``"auto"``, ``"dense"``, or ``"spatial"``.
                See ``with_inertia_solver`` for device/backend routing and
                derivative behavior.
            **kwargs: Additional keyword arguments (unused, kept for API compatibility).

        Returns:
            None. Initializes the instance and validates its static layout.
        """
        # Note: We don't call super().__init__() here because Equinox modules
        # work like dataclasses - fields are set directly rather than through
        # parent __init__ calls. Child classes must set the dimensions and
        # number of actuators before installing actuator models.
        self.inertia_solver = validate_inertia_solver(inertia_solver)
        if not isinstance(floating_base, bool):
            raise TypeError("floating_base must be a bool.")
        if floating_base and base_pose is not None:
            raise ValueError(
                "base_pose configures a fixed mounting and cannot be supplied "
                "when floating_base=True; pass the initial pose to "
                "pack_configuration instead."
            )
        self.floating_base = floating_base
        if floating_base:
            self.fixed_base_pose = None
        else:
            resolved_pose = (
                (
                    poses.planar_mounting_pose("upright")
                    if self.is_planar
                    else poses.spatial_mounting_pose("upright")
                )
                if base_pose is None
                else jnp.asarray(base_pose)
            )
            if self.is_planar:
                validate_planar_base_pose("base_pose", resolved_pose)
            else:
                validate_quaternion_base_pose("base_pose", resolved_pose, (7,))
            self.fixed_base_pose = jnp.asarray(resolved_pose, dtype=jnp.float64)
        self.num_gauss_points = None
        self.num_integration_points = None
        self.integration_points = None
        self.integration_weights = None
        self.actuators = ()
        self.passive_elements = ()
        if eps is not None:
            self.global_eps = eps
        else:
            self.global_eps = 1e1 * float(jnp.finfo(jnp.float64).eps)

    @property
    def num_base_coordinates(self) -> int:
        """Return the configuration-storage dimension of the base.

        Returns:
            Zero for fixed robots, three for planar floating robots, and seven
            for spatial floating robots.
        """
        return (3 if self.is_planar else 7) if self.floating_base else 0

    @property
    def num_base_velocities(self) -> int:
        """Return the generalized-velocity dimension of the base.

        Returns:
            Zero for fixed robots, three for planar floating robots, and six
            for spatial floating robots.
        """
        return (3 if self.is_planar else 6) if self.floating_base else 0

    @property
    def num_coordinates(self) -> int:
        """Return the total configuration dimension.

        Returns:
            ``nq``, including runtime base coordinates when enabled.
        """
        return self.num_base_coordinates + self.num_internal_dofs

    @property
    def num_velocities(self) -> int:
        """Return the total generalized-velocity dimension.

        Returns:
            ``nv``, including runtime base velocities when enabled.
        """
        return self.num_base_velocities + self.num_internal_dofs

    @property
    def num_auxiliary_states(self) -> int:
        """Return the number of trailing first-order auxiliary states.

        Returns:
            The hysteresis-state dimension, or zero for systems without
            auxiliary dynamics.
        """
        return int(getattr(self, "num_hysteresis", 0))

    @property
    def state_size(self) -> int:
        """Return the flattened first-order state dimension.

        Returns:
            ``num_coordinates + num_velocities + num_auxiliary_states``.
        """
        return self.num_coordinates + self.num_velocities + self.num_auxiliary_states

    @property
    def _identity_base_pose(self) -> Array:
        """Return the identity pose for mounting-independent recurrences.

        Returns:
            Planar ``[theta, x, y]`` or spatial scalar-last quaternion and
            position coordinates.
        """
        if self.is_planar:
            return jnp.zeros((3,), dtype=jnp.float64)
        return jnp.asarray([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])

    @property
    def _kinematic_base_pose(self) -> Array:
        """Return the pose consumed by internal model recurrences.

        Returns:
            The fixed mounting for fixed robots and identity for floating
            robots, whose runtime base is composed by an outer adapter.
        """
        if self.floating_base:
            return self._identity_base_pose
        assert self.fixed_base_pose is not None
        return self.fixed_base_pose

    def _check_trailing_dimension(self, name: str, value: Array, size: int) -> Array:
        """Convert an input to an array and validate its trailing dimension.

        Args:
            name: User-facing input name for validation errors.
            value: Scalar or batched input to validate.
            size: Required trailing-axis size.

        Returns:
            The input converted to a JAX array.

        Raises:
            ValueError: If the input is scalar or has the wrong trailing size.
        """
        array = jnp.asarray(value)
        if array.ndim == 0 or array.shape[-1] != size:
            raise ValueError(
                f"{name} must have trailing dimension {size}, got {array.shape}."
            )
        return array

    def pack_configuration(
        self, q_internal: Array, *, base_pose: Array | None = None
    ) -> Array:
        """Pack internal coordinates and a runtime base pose.

        Args:
            q_internal: Internal coordinates with trailing dimension
                ``num_internal_dofs``.
            base_pose: Required runtime pose for floating robots. Fixed robots
                reject this argument.

        Returns:
            Total configuration with trailing dimension ``num_coordinates``.

        Raises:
            ValueError: If a required base pose is missing, a fixed robot is
                given a runtime pose, or a trailing dimension is invalid.
        """
        q_internal = self._check_trailing_dimension(
            "q_internal", q_internal, self.num_internal_dofs
        )
        if not self.floating_base:
            if base_pose is not None:
                raise ValueError("base_pose is only valid for a floating-base robot.")
            return q_internal
        if base_pose is None:
            raise ValueError("base_pose is required for a floating-base robot.")
        base_pose = self._check_trailing_dimension(
            "base_pose", base_pose, self.num_base_coordinates
        )
        base_pose, q_internal = broadcast_leading_axes(base_pose, q_internal)
        return self.normalize_configuration(
            jnp.concatenate([base_pose, q_internal], -1)
        )

    def split_configuration(self, q: Array) -> tuple[Array | None, Array]:
        """Split total configuration into base and internal coordinates.

        Args:
            q: Configuration with trailing dimension ``num_coordinates``.

        Returns:
            ``(q_base, q_internal)``. ``q_base`` is ``None`` for fixed robots.
        """
        q = self._check_trailing_dimension("q", q, self.num_coordinates)
        if not self.floating_base:
            return None, q
        return q[..., : self.num_base_coordinates], q[..., self.num_base_coordinates :]

    def pack_velocity(
        self, v_internal: Array, *, base_velocity: Array | None = None
    ) -> Array:
        """Pack internal and floating-base generalized velocities.

        Args:
            v_internal: Internal generalized velocity with trailing dimension
                ``num_internal_dofs``.
            base_velocity: Optional world-frame base velocity. Omission uses
                zero for floating robots; fixed robots reject this argument.

        Returns:
            Total generalized velocity with trailing dimension
            ``num_velocities``.

        Raises:
            ValueError: If a fixed robot is given a base velocity or a trailing
                dimension is invalid.
        """
        v_internal = self._check_trailing_dimension(
            "v_internal", v_internal, self.num_internal_dofs
        )
        if not self.floating_base:
            if base_velocity is not None:
                raise ValueError(
                    "base_velocity is only valid for a floating-base robot."
                )
            return v_internal
        if base_velocity is None:
            base_velocity = jnp.zeros(
                (*v_internal.shape[:-1], self.num_base_velocities),
                dtype=v_internal.dtype,
            )
        base_velocity = self._check_trailing_dimension(
            "base_velocity", base_velocity, self.num_base_velocities
        )
        base_velocity, v_internal = broadcast_leading_axes(base_velocity, v_internal)
        return jnp.concatenate([base_velocity, v_internal], -1)

    def split_velocity(self, v: Array) -> tuple[Array | None, Array]:
        """Split total velocity into base and internal components.

        Args:
            v: Generalized velocity with trailing dimension ``num_velocities``.

        Returns:
            ``(v_base, v_internal)``. ``v_base`` is ``None`` for fixed robots.
        """
        v = self._check_trailing_dimension("v", v, self.num_velocities)
        if not self.floating_base:
            return None, v
        return v[..., : self.num_base_velocities], v[..., self.num_base_velocities :]

    def pack_state(
        self, q: Array, v: Array, auxiliary_state: Array | None = None
    ) -> Array:
        """Pack configuration, velocity, and optional auxiliary state.

        Args:
            q: Configuration with trailing dimension ``num_coordinates``.
            v: Velocity with trailing dimension ``num_velocities``.
            auxiliary_state: Optional state with trailing dimension
                ``num_auxiliary_states``. Omission uses zeros.

        Returns:
            State ``[q, v, auxiliary]`` with broadcast leading axes and trailing
            dimension ``state_size``.
        """
        q = self._check_trailing_dimension("q", q, self.num_coordinates)
        v = self._check_trailing_dimension("v", v, self.num_velocities)
        if auxiliary_state is None:
            auxiliary_state = jnp.zeros(
                (*q.shape[:-1], self.num_auxiliary_states), dtype=q.dtype
            )
        auxiliary_state = self._check_trailing_dimension(
            "auxiliary_state", auxiliary_state, self.num_auxiliary_states
        )
        q, v, auxiliary_state = broadcast_leading_axes(q, v, auxiliary_state)
        return jnp.concatenate([q, v, auxiliary_state], axis=-1)

    def split_state(self, y: Array) -> tuple[Array, Array, Array]:
        """Split a state with unequal configuration and velocity dimensions.

        Args:
            y: State with trailing dimension ``state_size``.

        Returns:
            ``(q, v, auxiliary_state)`` with preserved leading axes.
        """
        y = self._check_trailing_dimension("y", y, self.state_size)
        q_end = self.num_coordinates
        v_end = q_end + self.num_velocities
        return y[..., :q_end], y[..., q_end:v_end], y[..., v_end:]

    def normalize_configuration(self, q: Array) -> Array:
        """Normalize a floating spatial quaternion without changing hemisphere.

        Args:
            q: Configuration with trailing dimension ``num_coordinates``.

        Returns:
            The unchanged input for fixed or planar robots, or a configuration
            whose leading scalar-last quaternion has unit norm.

        Raises:
            ValueError: If a concrete spatial quaternion is zero or non-finite.
        """
        q = self._check_trailing_dimension("q", q, self.num_coordinates)
        if not self.floating_base or self.is_planar:
            return q
        quaternion = q[..., :4]
        norm_sq = jnp.sum(quaternion * quaternion, axis=-1, keepdims=True)
        if not isinstance(norm_sq, jax.core.Tracer):
            concrete_norm_sq = np.asarray(norm_sq)
            if not np.all(np.isfinite(concrete_norm_sq)):
                raise ValueError("The floating-base quaternion must be finite.")
            if np.any(concrete_norm_sq == 0.0):
                raise ValueError("The floating-base quaternion must have nonzero norm.")
        regular = jnp.isfinite(norm_sq) & (norm_sq > 0.0)
        safe_norm_sq = jnp.where(regular, norm_sq, jnp.ones_like(norm_sq))
        normalized = quaternion / jnp.sqrt(safe_norm_sq)
        identity = jnp.zeros_like(quaternion).at[..., 3].set(1.0)
        normalized = jnp.where(regular, normalized, identity)
        return jnp.concatenate([normalized, q[..., 4:]], axis=-1)

    def project_state(self, y: Array) -> Array:
        """Project a state onto the robot's configuration manifold.

        Fixed and planar systems return the original state without additional
        array operations. Spatial floating systems normalize the leading
        scalar-last quaternion while preserving velocity and auxiliary state.

        Args:
            y: State with trailing dimension ``state_size``.

        Returns:
            State with a unit floating-base quaternion when applicable.
        """
        if not self.floating_base or self.is_planar:
            return y
        q, v, auxiliary_state = self.split_state(y)
        return self.pack_state(self.normalize_configuration(q), v, auxiliary_state)

    def configuration_derivative(self, q: Array, v: Array) -> Array:
        """Map generalized velocity to the derivative of stored coordinates.

        Args:
            q: Configuration with trailing dimension ``num_coordinates``.
            v: Velocity with trailing dimension ``num_velocities``.

        Returns:
            ``qdot`` with trailing dimension ``num_coordinates``. Spatial base
            angular velocity is world-frame and left-multiplies the quaternion.
            Custom mode uses the shared analytical derivative of this map;
            overrides are differentiated through their own implementations.
        """
        q = self._check_trailing_dimension("q", q, self.num_coordinates)
        v = self._check_trailing_dimension("v", v, self.num_velocities)
        q, v = broadcast_leading_axes(q, v)
        return evaluate_configuration_rate(
            q, v, self.floating_base and not self.is_planar
        )

    def _configuration_rate_jacobians(self, q: Array, v: Array) -> tuple[Array, Array]:
        """Select shared coordinate-rate blocks or AD for an overridden law.

        Args:
            q: Configuration, shape ``(num_coordinates,)``.
            v: Generalized velocity, shape ``(num_velocities,)``.

        Returns:
            Configuration and velocity Jacobians of the coordinate rate, shapes
            ``(num_coordinates, num_coordinates)`` and
            ``(num_coordinates, num_velocities)``.
        """
        if (
            custom_jvp_enabled()
            and type(self).configuration_derivative
            is SoftRobot.configuration_derivative
        ):
            return _configuration.jacobians(
                q, v, self.floating_base and not self.is_planar
            )
        return jacfwd(self.configuration_derivative, argnums=(0, 1))(q, v)

    def retract_configuration(self, q: Array, delta_v: Array) -> Array:
        """Retract a velocity-space increment onto configuration space.

        Args:
            q: Configuration with trailing dimension ``num_coordinates``.
            delta_v: Tangent increment with trailing dimension
                ``num_velocities``.

        Returns:
            Updated configuration. Spatial rotation increments left-multiply
            the scalar-last quaternion and the result is normalized.
        """
        q = self._check_trailing_dimension("q", q, self.num_coordinates)
        delta_v = self._check_trailing_dimension(
            "delta_v", delta_v, self.num_velocities
        )
        q, delta_v = broadcast_leading_axes(q, delta_v)
        if not self.floating_base:
            return q + delta_v
        delta_base, delta_internal = self.split_velocity(delta_v)
        assert delta_base is not None
        if self.is_planar:
            return q + jnp.concatenate([delta_base, delta_internal], axis=-1)
        rotation = delta_base[..., :3]
        angle = jnp.linalg.norm(rotation, axis=-1, keepdims=True)
        half = 0.5 * angle
        safe_angle = jnp.where(angle > 0.0, angle, jnp.ones_like(angle))
        scale = jnp.where(
            angle > 1e-8,
            jnp.sin(half) / safe_angle,
            0.5 - angle * angle / 48.0,
        )
        increment = jnp.concatenate([scale * rotation, jnp.cos(half)], axis=-1)
        quaternion = quaternion_multiply(increment, q[..., :4])
        result = jnp.concatenate(
            [
                quaternion,
                q[..., 4:7] + delta_base[..., 3:6],
                q[..., 7:] + delta_internal,
            ],
            axis=-1,
        )
        return self.normalize_configuration(result)

    def base_transform_from_configuration(self, q: Array) -> Array:
        """Convert the runtime or fixed base pose to homogeneous transforms.

        Args:
            q: Total configuration for floating robots or internal
                configuration for fixed robots.

        Returns:
            A planar ``(..., 3, 3)`` or spatial ``(..., 4, 4)`` transform.
        """
        if self.floating_base:
            base_pose, _ = self.split_configuration(q)
            assert base_pose is not None
        else:
            self._check_trailing_dimension("q", q, self.num_coordinates)
            assert self.fixed_base_pose is not None
            base_pose = self.fixed_base_pose
        converter = (
            poses.planar_pose_to_transform
            if self.is_planar
            else poses.quaternion_pose_to_transform
        )
        if base_pose.ndim == 1:
            return converter(base_pose)
        flat = base_pose.reshape((-1, base_pose.shape[-1]))
        transforms = vmap(converter)(flat)
        return transforms.reshape((*base_pose.shape[:-1], *transforms.shape[-2:]))

    def with_fixed_base_pose(self, pose: Array) -> Self:
        """Return a fixed robot with a different mounting pose.

        Args:
            pose: Planar pose with shape ``(3,)`` or spatial scalar-last
                quaternion pose with shape ``(7,)``.

        Returns:
            A functionally updated robot with mounting-dependent caches refreshed.

        Raises:
            ValueError: If the robot is floating or the pose is invalid.
        """
        if self.floating_base:
            raise ValueError("A floating-base robot has no fixed base pose.")
        pose = jnp.asarray(pose, dtype=jnp.float64)
        expected_shape = (3,) if self.is_planar else (7,)
        if pose.shape != expected_shape:
            raise ValueError(
                f"pose must have shape {expected_shape}, got {pose.shape}."
            )
        if not isinstance(pose, jax.core.Tracer):
            if self.is_planar:
                validate_planar_base_pose("pose", pose)
            else:
                validate_quaternion_base_pose("pose", pose, (7,))
        updated = eqx.tree_at(lambda robot: robot.fixed_base_pose, self, pose)
        transform = (
            poses.planar_pose_to_transform(pose)
            if self.is_planar
            else poses.quaternion_pose_to_transform(pose)
        )
        if hasattr(updated, "g0"):
            updated = eqx.tree_at(lambda robot: robot.g0, updated, transform)
        if hasattr(updated, "gravity_base") and updated.gravity_base is not None:
            adjoint_inverse = (
                se2.adjoint_inverse if self.is_planar else se3.adjoint_inverse
            )
            gravity_base = adjoint_inverse(transform) @ updated.g
            updated = eqx.tree_at(
                lambda robot: robot.gravity_base, updated, gravity_base
            )
        return updated

    def precompute(self) -> None:
        """Optionally initialize state-independent cached quantities.

        Subclasses with cached mass, stiffness, damping, basis, or quadrature
        data can override this method and call it during construction. Models
        without such caches can inherit this no-op implementation. Immutable
        parameter updates must instead refresh dependent caches functionally on
        the model returned by ``with_params(...)``; they must not call this
        potentially mutating constructor hook.
        """
        return None

    def _fixed_base_robot_at_pose(self, base_pose: Array | None = None) -> Self:
        """
        Return a fixed-base copy mounted at the requested pose.

        Floating systems store their base pose in the runtime configuration,
        while existing internal-coordinate algorithms expect a statically
        mounted robot. This method creates the latter without reconstructing
        physical parameters or caches. The result deliberately excludes base
        motion and floating/internal dynamic coupling, and is intended only for
        coordinate transformations and controllers operating on internal
        coordinates.

        Args:
            base_pose: Mounting for the returned robot. Floating robots use
                identity when omitted. Fixed robots return themselves when it
                is omitted.

        Returns:
            The original fixed robot when no change is required, or a shallow
            fixed-base copy whose mounting-dependent transforms are refreshed.
        """
        if not self.floating_base:
            if base_pose is None:
                return self
            return self.with_fixed_base_pose(base_pose)
        pose = self._identity_base_pose if base_pose is None else jnp.asarray(base_pose)
        fixed_robot = copy.copy(self)
        object.__setattr__(fixed_robot, "floating_base", False)
        object.__setattr__(fixed_robot, "fixed_base_pose", pose)
        transform = (
            poses.planar_pose_to_transform(pose)
            if self.is_planar
            else poses.quaternion_pose_to_transform(pose)
        )
        if hasattr(fixed_robot, "g0"):
            object.__setattr__(fixed_robot, "g0", transform)
        if (
            hasattr(fixed_robot, "gravity_base")
            and fixed_robot.gravity_base is not None
        ):
            adjoint_inverse = (
                se2.adjoint_inverse if self.is_planar else se3.adjoint_inverse
            )
            object.__setattr__(
                fixed_robot,
                "gravity_base",
                adjoint_inverse(transform) @ fixed_robot.g,
            )
        return fixed_robot

    def _configure_actuation(
        self,
        actuators: Actuator | tuple[Actuator, ...] | None,
        passive_elements: PassiveElement | tuple[PassiveElement, ...] | None = (),
    ) -> None:
        """Install immutable actuator/passive components after DOFs are known."""
        if actuators is None:
            normalized_actuators = (IdentityActuator(self.num_internal_dofs),)
        elif isinstance(actuators, Actuator):
            normalized_actuators = (actuators,)
        else:
            normalized_actuators = tuple(actuators)
        if any(not isinstance(actuator, Actuator) for actuator in normalized_actuators):
            raise TypeError("actuators must contain only Actuator instances.")

        if passive_elements is None:
            normalized_passive = ()
        elif isinstance(passive_elements, PassiveElement):
            normalized_passive = (passive_elements,)
        else:
            normalized_passive = tuple(passive_elements)
        if any(
            not isinstance(element, PassiveElement) for element in normalized_passive
        ):
            raise TypeError(
                "passive_elements must contain only PassiveElement instances."
            )

        for component in (*normalized_actuators, *normalized_passive):
            component.validate_for_robot(self)

        self.actuators = normalized_actuators
        self.passive_elements = normalized_passive
        self.num_actuators = sum(actuator.num_channels for actuator in self.actuators)

    @property
    def actuator_input_metadata(self) -> tuple[ActuatorMetadata, ...]:
        """Metadata groups in the same order used to concatenate controls."""
        return tuple(actuator.metadata for actuator in self.actuators)

    def with_actuator_params(self, index: int, params) -> Self:
        """Return a robot with one actuator's complete parameter object replaced."""
        if not 0 <= index < len(self.actuators):
            raise IndexError(f"actuator index {index} is out of range.")
        actuators = list(self.actuators)
        actuators[index] = actuators[index].with_params(params)
        actuators[index].validate_for_robot(self)
        return eqx.tree_at(lambda robot: robot.actuators, self, tuple(actuators))

    def update_actuator_params(self, index: int, **updates: Any) -> Self:
        """Return a robot with selected fields of one actuator's params replaced."""
        if not 0 <= index < len(self.actuators):
            raise IndexError(f"actuator index {index} is out of range.")
        return self.with_actuator_params(
            index, self.actuators[index].params.replace(**updates)
        )

    def with_passive_element_params(self, index: int, params) -> Self:
        """Return a robot with one passive element's complete params replaced."""
        if not 0 <= index < len(self.passive_elements):
            raise IndexError(f"passive element index {index} is out of range.")
        elements = list(self.passive_elements)
        elements[index] = elements[index].with_params(params)
        elements[index].validate_for_robot(self)
        return eqx.tree_at(lambda robot: robot.passive_elements, self, tuple(elements))

    def update_passive_element_params(self, index: int, **updates: Any) -> Self:
        """Return a robot with selected passive-element parameter fields replaced."""
        if not 0 <= index < len(self.passive_elements):
            raise IndexError(f"passive element index {index} is out of range.")
        return self.with_passive_element_params(
            index, self.passive_elements[index].params.replace(**updates)
        )

    @property
    def length(self) -> Array:
        """Total backbone length of the robot (scalar)."""
        return jnp.sum(jnp.atleast_1d(jnp.asarray(self.segment_length)))

    @property
    @abstractmethod
    def segment_length(self) -> Array:
        """Per-segment backbone lengths (1D array)."""
        ...

    @property
    @abstractmethod
    def is_planar(self) -> bool:
        """Return True for planar (SE(2)) robots, False for spatial (SE(3))."""
        ...

    @property
    def supports_articulated_tendon_routing(self) -> bool:
        """Whether joint indices describe a serial articulated routing topology."""
        return False

    @property
    def base_transform(self) -> Array:
        """Return the homogeneous transform of the fixed/internal base pose.

        Planar robots consume ``[theta, x, y]`` and return an SE(2) matrix with
        shape ``(3, 3)``. Spatial robots consume
        ``[qx, qy, qz, qw, x, y, z]`` and return an SE(3) matrix with shape
        ``(4, 4)``. Spatial quaternions are scalar-last Hamilton quaternions.
        """
        pose = self._kinematic_base_pose
        if self.is_planar:
            return poses.planar_pose_to_transform(jnp.asarray(pose))
        return poses.quaternion_pose_to_transform(jnp.asarray(pose))

    @abstractmethod
    def cross_section_geometry(
        self, q: Array, s: Array
    ) -> tuple[Array, Array, Array | None]:
        """Return the section family and both boundaries at position ``s``.

        Args:
            q: Generalized coordinates.
            s: Global backbone coordinate.

        Returns:
            Tuple ``(geometry, outer_dimensions, inner_dimensions)``. Geometry
            is an integer :class:`CrossSectionGeometry` tag. Dimensions use
            ``[radius]`` for circles, ``[height, width]`` for rectangles and
            ``[semi_major, semi_minor]`` for ellipses, in metres. Height and
            semi-major radius span local y; width and semi-minor radius span z.

            Inner dimensions describe a centred cavity of the same family,
            with positive dimensions smaller than the outer boundary. Return
            ``None`` for an entirely solid model. Models mixing solid and hollow
            sections return an array for every station, using all zeros for
            solid sections. Array shapes and the return structure must stay
            fixed across stations for JAX vectorization; pad dimensions when
            mixing geometry families.
        """
        ...

    # -----------------------------------------
    # Arc-length parameterized kinematics
    # -----------------------------------------

    def forward_kinematics(self, q: Array, s: Array) -> Array:
        """
        Compute the forward kinematics at a point s along the robot.

        Args:
            q: Generalized coordinates of shape (num_coordinates,).
            s: Position parameter along the robot structure. The meaning depends
                on the specific robot type:
                - For continuum robots (PCS, PlanarPCS): arc-length in [0, L_total]
                - For articulated robots (Pendulum): can be link index or fraction

        Returns:
            chi: Pose at point s. The shape and meaning depend on the robot type:
                - For 3D robots (PCS): SE(3) transformation matrix, shape (4, 4)
                - For planar robots (PlanarPCS, Pendulum): [theta, x, y], shape (3,)
        """
        return evaluate_pose(self, q, s)

    def _floating_forward_kinematics(self, q: Array, s: Array) -> Array:
        """Compose relative model kinematics with the runtime base pose.

        Args:
            q: Total floating configuration with shape ``(num_coordinates,)``.
            s: Scalar evaluation abscissa.

        Returns:
            Absolute planar pose or spatial homogeneous transform at ``s``.
        """
        base_pose, q_internal = self.split_configuration(q)
        assert base_pose is not None
        relative_robot = self._fixed_base_robot_at_pose()
        relative_pose = relative_robot._forward_kinematics(q_internal, s)
        base_transform = self.base_transform_from_configuration(q)
        if self.is_planar:
            relative_transform = self._homogeneous_pose(relative_pose)
            return poses.planar_pose_from_transform(
                base_transform @ relative_transform, self.global_eps
            )
        return base_transform @ relative_pose

    def _absolute_forward_kinematics(self, q: Array, s: Array) -> Array:
        """
        Evaluate absolute forward kinematics.

        System methods use JAX by convention. This semantic helper differs from
        :meth:`_forward_kinematics` only by composing the runtime base when the
        robot is floating. Accelerated backends also use it for derivative
        substitution.

        Args:
            q: Fixed internal or floating total configuration.
            s: Scalar evaluation abscissa.

        Returns:
            The absolute model pose at ``s``.
        """
        if self.floating_base:
            return self._floating_forward_kinematics(q, s)
        return self._forward_kinematics(q, s)

    def _absolute_inertial_jacobian(self, q: Array, s: Array) -> Array:
        """
        Evaluate an absolute inertial-frame Jacobian.

        Fixed models return their internal-coordinate Jacobian. Floating models
        rotate those columns into the world frame and prepend the runtime base
        columns. Accelerated backends also use this method for derivative
        substitution.

        Args:
            q: Fixed internal or floating total configuration.
            s: Scalar evaluation abscissa.

        Returns:
            The fixed or augmented inertial-frame Jacobian at ``s``.
        """
        if not self.floating_base:
            return self._jacobian_inertialframe(q, s)
        _, q_internal = self.split_configuration(q)
        relative_robot = self._fixed_base_robot_at_pose()
        relative_pose = relative_robot._forward_kinematics(q_internal, s)
        relative_transform = self._homogeneous_pose(relative_pose)
        jacobian_internal = relative_robot._jacobian_inertialframe(q_internal, s)
        return self._floating_jacobians_from_relative_inertial(
            q, relative_transform, jacobian_internal
        )

    def _absolute_forward_kinematics_abscissa_batched(
        self, q: Array, s: Array
    ) -> Array:
        """
        Evaluate absolute forward kinematics at multiple abscissae.

        Args:
            q: Fixed internal or floating total configuration.
            s: One-dimensional batch of evaluation abscissae.

        Returns:
            Absolute poses with a leading abscissa axis.
        """
        if not self.floating_base:
            return self._forward_kinematics_abscissa_batched(q, s)
        _, q_internal = self.split_configuration(q)
        relative_robot = self._fixed_base_robot_at_pose()
        relative_poses = relative_robot._forward_kinematics_abscissa_batched(
            q_internal, s
        )
        return self._compose_runtime_base_poses(q, relative_poses)

    def _absolute_inertial_jacobian_abscissa_batched(self, q: Array, s: Array) -> Array:
        """
        Evaluate absolute inertial-frame Jacobians at multiple abscissae.

        Args:
            q: Fixed internal or floating total configuration.
            s: One-dimensional batch of evaluation abscissae.

        Returns:
            Fixed or augmented Jacobians with a leading abscissa axis.
        """
        if not self.floating_base:
            return self._jacobian_inertialframe_abscissa_batched(q, s)
        _, q_internal = self.split_configuration(q)
        relative_robot = self._fixed_base_robot_at_pose()
        relative_poses = relative_robot._forward_kinematics_abscissa_batched(
            q_internal, s
        )
        relative_transforms = vmap(self._homogeneous_pose)(relative_poses)
        jacobians_internal = relative_robot._jacobian_inertialframe_abscissa_batched(
            q_internal, s
        )
        return self._floating_jacobians_from_relative_inertial(
            q, relative_transforms, jacobians_internal
        )

    def _compose_runtime_base_poses(self, q: Array, relative_poses: Array) -> Array:
        """Left-compose the runtime base with batched relative poses.

        Args:
            q: Total floating configuration with shape ``(num_coordinates,)``.
            relative_poses: Relative planar poses or spatial transforms with one
                leading sample axis.

        Returns:
            Absolute poses with the same sample axis and pose representation.
        """
        base_transform = self.base_transform_from_configuration(q)
        if self.is_planar:
            relative_transforms = vmap(poses.planar_pose_to_transform)(relative_poses)
            absolute = jnp.einsum("ab,nbc->nac", base_transform, relative_transforms)
            return vmap(
                lambda transform: poses.planar_pose_from_transform(
                    transform, self.global_eps
                )
            )(absolute)
        return jnp.einsum("ab,nbc->nac", base_transform, relative_poses)

    def _forward_kinematics(self, q: Array, s: Array) -> Array:
        """Evaluate model-relative forward kinematics at one abscissa.

        Concrete systems override this protected hook with their specialized
        internal-coordinate recurrence. Public methods compose a runtime base
        separately when floating-base state is enabled.

        Args:
            q: Internal generalized coordinates with shape
                ``(num_internal_dofs,)``.
            s: Scalar backbone abscissa.

        Returns:
            A planar pose vector or spatial homogeneous transform relative to
            the model's kinematic base.

        Raises:
            NotImplementedError: If a concrete system does not implement the
                kinematic recurrence.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement _forward_kinematics."
        )

    def _analytical_forward_kinematics_jvp(self, primals, tangents):
        """Select an optional pose derivative action.

        Args:
            primals: Model, configuration, and scalar backbone coordinate.
            tangents: Corresponding directions; inactive leaves are ``None``.

        Returns:
            Pose and directional derivative, or ``None`` to select autodiff.
        """
        return _kinematics.pose_jvp(primals, tangents)

    def _forward_kinematics_arc_length_jvp(
        self, q: Array, s: Array, sd: Array
    ) -> tuple[Array, Array]:
        """Apply the selected arc-length derivative of the pose.

        Args:
            q: Configuration, shape ``(num_coordinates,)``.
            s: Scalar backbone coordinate.
            sd: Scalar backbone direction.

        Returns:
            Pose and its directional derivative in the stored pose representation.
        """
        pose, pose_s = self.forward_kinematics_and_arc_length_derivative(q, s)
        return pose, pose_s * sd

    def forward_kinematics_tips(self, q: Array) -> Array:
        """
        Compute the forward kinematics at all segment or link tips.

        Args:
            q: Generalized coordinates of shape (num_coordinates,).

        Returns:
            chi_tips: Poses at the robot tips. The shape and meaning depend on
                the robot type:
                - For 3D robots (PCS, GVS): shape (num_segments, 4, 4)
                - For planar robots (PlanarPCS, Pendulum): shape (num_segments, 3)
        """
        s_tips = jnp.cumsum(jnp.atleast_1d(jnp.asarray(self.segment_length)))
        return vmap(lambda s: self.forward_kinematics(q, s))(s_tips)

    def forward_kinematics_abscissa_batched(self, q: Array, s_ps: Array) -> Array:
        """
        Compute the forward kinematics at multiple points along the robot.

        Default implementation uses vmap over forward_kinematics.
        Subclasses may override this for more efficient batch computation.

        Args:
            q: Generalized coordinates of shape (num_coordinates,).
            s_ps: Array of position parameters, shape (N,).

        Returns:
            chi_ps: Poses at all points, shape depends on robot type.
        """
        return vmap(lambda s: self.forward_kinematics(q, s))(s_ps)

    def forward_kinematics_arc_length_derivative(self, q: Array, s: Array) -> Array:
        """
        Compute the arc-length derivative of the forward kinematics at ``s``.

        The returned tangent has the same shape and representation as
        ``forward_kinematics(q, s)``.
        """
        return self._forward_kinematics_arc_length_derivative(q, s)

    def _forward_kinematics_arc_length_derivative(self, q: Array, s: Array) -> Array:
        """
        Protected arc-length derivative hook for forward kinematics.

        Subclasses can override this with an analytical expression. The default
        implementation differentiates the protected primal hook with respect to
        the scalar arc-length parameter ``s``.
        """
        _, pose_s = jvp(
            lambda s_: self._forward_kinematics(q, s_),
            (s,),
            (jnp.ones_like(jnp.asarray(s)),),
        )
        return pose_s

    def forward_kinematics_and_arc_length_derivative(
        self, q: Array, s: Array
    ) -> tuple[Array, Array]:
        """
        Compute forward kinematics and its arc-length derivative at ``s``.

        Subclasses can override the protected hook to share intermediate
        kinematic quantities between the primal pose and ``d pose / ds``.
        """
        return self._forward_kinematics_and_arc_length_derivative(q, s)

    def _forward_kinematics_and_arc_length_derivative(
        self, q: Array, s: Array
    ) -> tuple[Array, Array]:
        """Protected hook for fused FK and arc-length derivative evaluation."""
        pose = self._forward_kinematics(q, s)
        poses = self._forward_kinematics_arc_length_derivative(q, s)
        return pose, poses

    def jacobian(self, q: Array, s: Array) -> Array:
        """
        Compute the Jacobian of the forward kinematics at a point s along the robot.

        The Jacobian maps configuration space velocities to operational space
        (Cartesian/task space) velocities at point s.

        Args:
            q: Generalized coordinates of shape (num_coordinates,).
            s: Position parameter along the robot structure.

        Returns:
            J: Jacobian matrix of shape (n_pose_dim, num_velocities), where n_pose_dim
                depends on the robot type:
                - For 3D robots (PCS): 6 (angular velocity + linear velocity)
                - For planar robots (PlanarPCS, Pendulum): 3 (omega_z, v_x, v_y)
        """
        return evaluate_jacobian(self, q, s)

    def _floating_jacobian(self, q: Array, s: Array) -> Array:
        """Assemble a world-frame Jacobian for total velocity.

        Args:
            q: Total floating configuration with shape ``(num_coordinates,)``.
            s: Scalar evaluation abscissa.

        Returns:
            Jacobian with shape ``(spatial_dimension, num_velocities)`` and
            world-frame angular-first velocity convention.
        """
        base_pose, q_internal = self.split_configuration(q)
        assert base_pose is not None
        relative_pose = self._forward_kinematics(q_internal, s)
        J_internal_relative = self._jacobian(q_internal, s)
        base_transform = self.base_transform_from_configuration(q)
        if self.is_planar:
            relative_transform = self._homogeneous_pose(relative_pose)
            world_transform = base_transform @ relative_transform
            R_base = base_transform[:2, :2]
            J_internal = jnp.concatenate(
                [J_internal_relative[:1], R_base @ J_internal_relative[1:]], axis=0
            )
            r = world_transform[:2, 2] - base_pose[1:3]
            J_base = jnp.array(
                [[1.0, 0.0, 0.0], [-r[1], 1.0, 0.0], [r[0], 0.0, 1.0]],
                dtype=q.dtype,
            )
        else:
            world_transform = base_transform @ relative_pose
            R_base = base_transform[:3, :3]
            J_internal = jnp.concatenate(
                [R_base @ J_internal_relative[:3], R_base @ J_internal_relative[3:]],
                axis=0,
            )
            r = world_transform[:3, 3] - base_pose[4:7]
            J_base = jnp.block(
                [
                    [jnp.eye(3, dtype=q.dtype), jnp.zeros((3, 3), dtype=q.dtype)],
                    [-so3.skew(r), jnp.eye(3, dtype=q.dtype)],
                ]
            )
        return jnp.concatenate([J_base, J_internal], axis=1)

    def _jacobian(self, q: Array, s: Array) -> Array:
        """
        Protected primal Jacobian hook.

        Default implementation differentiates the protected forward-kinematics
        hook. Subclasses with analytical Jacobians should override this hook.
        """
        pose = self._forward_kinematics(q, s)
        dpose_dq = jacfwd(lambda q_: self._forward_kinematics(q_, s))(q)

        if self.is_planar:
            return self._planar_pose_jacobian(pose, dpose_dq)

        return self._spatial_pose_jacobian(pose, dpose_dq)

    def _analytical_jacobian_jvp(self, primals, tangents):
        """Select an optional geometric-Jacobian derivative action.

        Args:
            primals: Model, configuration, and scalar backbone coordinate.
            tangents: Corresponding directions; inactive leaves are ``None``.

        Returns:
            Jacobian and directional derivative, or ``None`` to select autodiff.
        """
        return _kinematics.jacobian_jvp(primals, tangents)

    def jacobian_tips(self, q: Array) -> Array:
        """
        Compute inertial-frame Jacobians at all segment or link tips.

        Args:
            q: Generalized coordinates of shape (num_coordinates,).

        Returns:
            J_tips: Inertial-frame Jacobians at the robot tips, with shape
                (num_tips, n_pose_dim, num_velocities).
        """
        s_tips = jnp.cumsum(jnp.atleast_1d(jnp.asarray(self.segment_length)))
        return vmap(lambda s: self.jacobian(q, s))(s_tips)

    def jacobian_abscissa_batched(self, q: Array, s_ps: Array) -> Array:
        """
        Compute the Jacobian at multiple points along the robot.

        Default implementation uses vmap over jacobian.
        Subclasses may override this for more efficient batch computation.

        Args:
            q: Generalized coordinates of shape (num_coordinates,).
            s_ps: Array of position parameters, shape (N,).

        Returns:
            J_ps: Jacobians at all points, shape (N, n_pose_dim, num_velocities).
        """
        return vmap(lambda s: self.jacobian(q, s))(s_ps)

    def jacobian_arc_length_derivative(self, q: Array, s: Array) -> Array:
        """
        Compute the arc-length derivative of the Jacobian at ``s``.

        The returned derivative has the same shape and frame convention as
        ``jacobian(q, s)``.
        """
        return self._jacobian_arc_length_derivative(q, s)

    def _jacobian_arc_length_derivative(self, q: Array, s: Array) -> Array:
        """
        Protected arc-length derivative hook for the Jacobian.

        Subclasses can override this with an analytical expression. The default
        implementation differentiates the protected Jacobian hook with respect
        to the scalar arc-length parameter ``s``.
        """
        _, Js = jvp(
            lambda s_: self._jacobian(q, s_),
            (s,),
            (jnp.ones_like(jnp.asarray(s)),),
        )
        return Js

    def jacobian_and_arc_length_derivative(
        self, q: Array, s: Array
    ) -> tuple[Array, Array]:
        """
        Compute the Jacobian and its arc-length derivative at ``s``.

        Returns:
            J: Jacobian matrix of shape (n_pose_dim, num_velocities).
            Js: Arc-length derivative of the Jacobian with the same shape as ``J``.
        """
        return self._jacobian_and_arc_length_derivative(q, s)

    def _jacobian_and_arc_length_derivative(
        self, q: Array, s: Array
    ) -> tuple[Array, Array]:
        """Protected hook for fused Jacobian and arc-length derivative evaluation."""
        J = self._jacobian(q, s)
        Js = self._jacobian_arc_length_derivative(q, s)
        return J, Js

    def jacobian_and_time_derivative(
        self, q: Array, v: Array, s: Array
    ) -> tuple[Array, Array]:
        """
        Compute the Jacobian and its time derivative at a point s along the robot.

        Args:
            q: Generalized coordinates of shape (num_coordinates,).
            v: Generalized velocities of shape (num_velocities,).
            s: Position parameter along the robot structure.

        Returns:
            J: Jacobian matrix of shape (n_pose_dim, num_velocities).
            Jd: Time derivative of the Jacobian, shape (n_pose_dim, num_velocities).
        """
        if self.floating_base:
            qdot = self.configuration_derivative(q, v)
            return jvp(lambda q_: self._floating_jacobian(q_, s), (q,), (qdot,))
        return self._jacobian_and_time_derivative(q, v, s)

    def _jacobian_and_time_derivative(
        self, q: Array, v: Array, s: Array
    ) -> tuple[Array, Array]:
        """
        Protected primal Jacobian-derivative hook.

        Default implementation differentiates the protected Jacobian hook to
        avoid recursively invoking the public custom-JVP Jacobian wrapper.
        """
        J, Jd = jvp(lambda q_: self._jacobian(q_, s), (q,), (v,))
        return J, Jd

    def jacobian_and_time_derivative_abscissa_batched(
        self, q: Array, v: Array, s_ps: Array
    ) -> tuple[Array, Array]:
        """
        Compute the Jacobian and its derivative at multiple points along the robot.

        Default implementation uses vmap over jacobian_and_time_derivative.
        Subclasses may override this for more efficient batch computation.

        Args:
            q: Generalized coordinates of shape (num_coordinates,).
            v: Generalized velocities of shape (num_velocities,).
            s_ps: Array of position parameters, shape (N,).

        Returns:
            J_ps: Jacobians at all points, shape (N, n_pose_dim, num_velocities).
            Jd_ps: Jacobian time derivatives at all points, shape (N, n_pose_dim, num_velocities).
        """
        return vmap(lambda s: self.jacobian_and_time_derivative(q, v, s))(s_ps)

    def jacobian_bodyframe(self, q: Array, s: Array) -> Array:
        """
        Compute the body-frame Jacobian at a point ``s`` along the robot.

        The default implementation converts the public inertial-frame Jacobian
        to the local pose frame using the rotation-only convention used by the
        dynamics integrands.
        """
        pose = self.forward_kinematics(q, s)
        J = self.jacobian(q, s)
        return self._inertial_jacobian_to_bodyframe(pose, J)

    def jacobian_bodyframe_abscissa_batched(self, q: Array, s_ps: Array) -> Array:
        """
        Compute body-frame Jacobians at multiple points along the robot.
        """
        return vmap(lambda s: self.jacobian_bodyframe(q, s))(s_ps)

    def jacobian_and_time_derivative_bodyframe(
        self, q: Array, v: Array, s: Array
    ) -> tuple[Array, Array]:
        """
        Compute a body-frame Jacobian and its time derivative at ``s``.

        The default differentiates ``jacobian_bodyframe`` with respect to the
        generalized coordinates.
        """
        J, Jd = jvp(lambda q_: self.jacobian_bodyframe(q_, s), (q,), (v,))
        return J, Jd

    def jacobian_and_time_derivative_bodyframe_abscissa_batched(
        self, q: Array, v: Array, s_ps: Array
    ) -> tuple[Array, Array]:
        """
        Compute body-frame Jacobians and time derivatives at many points.
        """
        return vmap(lambda s: self.jacobian_and_time_derivative_bodyframe(q, v, s))(
            s_ps
        )

    def integration_kinematics(self, q: Array, v: Array) -> tuple[Array, Array, Array]:
        """
        Evaluate poses, body-frame Jacobians, and Jacobian derivatives at
        interior integration nodes.

        The default implementation is intentionally unfused. It samples
        ``integration_points[..., 1:-1]`` for every segment, maps normalized
        nodes to arclength, and calls the public kinematics/Jacobian APIs.
        Subclasses can override this method with a fused implementation.

        Returns:
            Tuple ``(g_ps, J_ps, Jd_ps)`` with leading axes
            ``(num_segments, num_inner_points)``.
        """
        if self.integration_points is None:
            raise NotImplementedError(
                f"{type(self).__name__} must define integration_points or override "
                "integration_kinematics."
            )

        segment_lengths = jnp.atleast_1d(jnp.asarray(self.segment_length))
        segment_starts = jnp.concatenate(
            [
                jnp.zeros((1,), dtype=segment_lengths.dtype),
                jnp.cumsum(segment_lengths)[:-1],
            ]
        )
        points = jnp.asarray(self.integration_points)

        if points.ndim == 1:
            inner_points = points[1:-1]
            s_ps = (
                segment_starts[:, None]
                + segment_lengths[:, None] * inner_points[None, :]
            )
        elif points.ndim == 2:
            inner_points = points[:, 1:-1]
            s_ps = segment_starts[:, None] + segment_lengths[:, None] * inner_points
        else:
            raise ValueError(
                "integration_points must have shape (num_points,) or "
                "(num_segments, num_points)."
            )

        s_flat = s_ps.reshape(-1)
        g_flat = vmap(lambda s: self._homogeneous_forward_kinematics(q, s))(s_flat)
        J_flat, Jd_flat = self.jacobian_and_time_derivative_bodyframe_abscissa_batched(
            q, v, s_flat
        )

        leading_shape = s_ps.shape
        g_ps = g_flat.reshape(*leading_shape, *g_flat.shape[1:])
        J_ps = J_flat.reshape(*leading_shape, *J_flat.shape[1:])
        Jd_ps = Jd_flat.reshape(*leading_shape, *Jd_flat.shape[1:])
        return g_ps, J_ps, Jd_ps

    def _floating_base_body_kinematics(
        self, q: Array, v: Array
    ) -> tuple[Array, Array, Array, Array]:
        """
        Initialize a floating-base body-frame recurrence.

        The returned Jacobian maps the world-frame velocity at the base origin
        into the base frame. The convective vector is the exact contraction of
        its configuration derivative with the current base velocity. Concrete
        systems propagate these four values through their existing local
        recurrences and accumulate inertial terms immediately.

        Args:
            q: Total floating-base configuration with shape
                ``(num_coordinates,)``.
            v: Total floating-base generalized velocity with shape
                ``(num_velocities,)``.

        Returns:
            Tuple ``(J_base, Jd_v_base, velocity_base, gravity_base)`` expressed
            in the runtime base frame.
        """
        base_velocity, _ = self.split_velocity(v)
        assert base_velocity is not None
        transform = self.base_transform_from_configuration(q)
        jacobian = self._floating_base_body_jacobian(q)
        if self.is_planar:
            rotation_transpose = transform[:2, :2].T
            velocity = jacobian @ base_velocity
            rotation_generator = jnp.array([[0.0, -1.0], [1.0, 0.0]], dtype=q.dtype)
            jacobian_dot_velocity = jnp.concatenate(
                [
                    jnp.zeros((1,), dtype=q.dtype),
                    -velocity[0] * rotation_generator @ velocity[1:],
                ]
            )
            gravity = jnp.concatenate(
                [
                    jnp.zeros((1,), dtype=q.dtype),
                    rotation_transpose @ jnp.asarray(self.g[-2:], dtype=q.dtype),
                ]
            )
        else:
            rotation_transpose = transform[:3, :3].T
            velocity = jacobian @ base_velocity
            jacobian_dot_velocity = jnp.concatenate(
                [
                    jnp.zeros((3,), dtype=q.dtype),
                    -jnp.cross(velocity[:3], velocity[3:]),
                ]
            )
            gravity = jnp.concatenate(
                [
                    jnp.zeros((3,), dtype=q.dtype),
                    rotation_transpose @ jnp.asarray(self.g[-3:], dtype=q.dtype),
                ]
            )
        return jacobian, jacobian_dot_velocity, velocity, gravity

    def _floating_base_body_jacobian(self, q: Array) -> Array:
        """
        Return the root body Jacobian for world-frame base velocity.

        Args:
            q: Total floating-base configuration with shape
                ``(num_coordinates,)``.

        Returns:
            Root body Jacobian with shape ``(3, 3)`` for planar systems or
            ``(6, 6)`` for spatial systems.
        """
        transform = self.base_transform_from_configuration(q)
        if self.is_planar:
            jacobian = jnp.zeros((3, 3), dtype=q.dtype)
            jacobian = jacobian.at[0, 0].set(1.0)
            return jacobian.at[1:, 1:].set(transform[:2, :2].T)

        rotation_transpose = transform[:3, :3].T
        jacobian = jnp.zeros((6, 6), dtype=q.dtype)
        jacobian = jacobian.at[:3, :3].set(rotation_transpose)
        return jacobian.at[3:, 3:].set(rotation_transpose)

    def _floating_inertial_jacobians(
        self,
        q: Array,
        relative_transforms: Array,
        jacobians_internal: Array,
    ) -> Array:
        """
        Add base columns and rotate body Jacobians into the inertial frame.

        The relative transforms and internal body Jacobians are intended to be
        outputs of a system's existing fused batched recurrence. No kinematic
        quantity is recomputed by this adapter.

        Args:
            q: Total floating-base configuration with shape
                ``(num_coordinates,)``.
            relative_transforms: Base-relative transforms with arbitrary
                leading dimensions.
            jacobians_internal: Internal body Jacobians with matching leading
                dimensions.

        Returns:
            Inertial-frame total Jacobians with matching leading dimensions and
            ``num_velocities`` columns.
        """
        spatial_dimension = 3 if self.is_planar else 6
        transform_dimension = 3 if self.is_planar else 4
        leading_shape = relative_transforms.shape[:-2]
        transforms_flat = relative_transforms.reshape(
            -1, transform_dimension, transform_dimension
        )
        jacobians_internal_flat = jacobians_internal.reshape(
            -1, spatial_dimension, self.num_internal_dofs
        )
        adjoint_inverse = se2.adjoint_inverse if self.is_planar else se3.adjoint_inverse
        relative_adjoint_inverses = vmap(adjoint_inverse)(transforms_flat)
        jacobian_base = self._floating_base_body_jacobian(q)
        jacobians_base = jnp.einsum(
            "nij,jk->nik", relative_adjoint_inverses, jacobian_base
        )
        jacobians_body = jnp.concatenate(
            [jacobians_base, jacobians_internal_flat], axis=-1
        )

        base_transform = self.base_transform_from_configuration(q)
        world_transforms = jnp.einsum("ij,njk->nik", base_transform, transforms_flat)
        if self.is_planar:
            rotations = world_transforms[:, :2, :2]
            rotation_actions = jnp.zeros(
                (world_transforms.shape[0], 3, 3), dtype=q.dtype
            )
            rotation_actions = rotation_actions.at[:, 0, 0].set(1.0)
            rotation_actions = rotation_actions.at[:, 1:, 1:].set(rotations)
        else:
            rotations = world_transforms[:, :3, :3]
            rotation_actions = jnp.zeros(
                (world_transforms.shape[0], 6, 6), dtype=q.dtype
            )
            rotation_actions = rotation_actions.at[:, :3, :3].set(rotations)
            rotation_actions = rotation_actions.at[:, 3:, 3:].set(rotations)
        jacobians_world = jnp.einsum("nij,njk->nik", rotation_actions, jacobians_body)
        return jacobians_world.reshape(
            *leading_shape, spatial_dimension, self.num_velocities
        )

    def _floating_jacobians_from_relative_inertial(
        self,
        q: Array,
        relative_transforms: Array,
        jacobians_internal: Array,
    ) -> Array:
        """
        Augment base-relative inertial Jacobians with floating-base columns.

        This adapter is used after a fixed-base JAX or Warp recurrence has
        already rotated the internal Jacobian columns into the base coordinate
        frame. It rotates those columns into the world frame and constructs the
        base columns without repeating the relative kinematic recurrence.

        Args:
            q: Total floating-base configuration with shape
                ``(num_coordinates,)``.
            relative_transforms: Base-relative transforms with arbitrary
                leading dimensions.
            jacobians_internal: Base-frame inertial Jacobians with matching
                leading dimensions and ``num_internal_dofs`` columns.

        Returns:
            World-frame Jacobians with matching leading dimensions and
            ``num_velocities`` columns.
        """
        leading_shape = relative_transforms.shape[:-2]
        base_transform = self.base_transform_from_configuration(q)
        linear_dimension = 2 if self.is_planar else 3
        base_rotation = base_transform[:linear_dimension, :linear_dimension]
        relative_positions = relative_transforms[
            ..., :linear_dimension, linear_dimension
        ]
        world_offsets = jnp.einsum("ij,...j->...i", base_rotation, relative_positions)

        if self.is_planar:
            jacobians_base = jnp.zeros(
                (*leading_shape, 3, 3), dtype=jacobians_internal.dtype
            )
            jacobians_base = jacobians_base.at[..., 0, 0].set(1.0)
            jacobians_base = jacobians_base.at[..., 1, 0].set(-world_offsets[..., 1])
            jacobians_base = jacobians_base.at[..., 2, 0].set(world_offsets[..., 0])
            jacobians_base = jacobians_base.at[..., 1, 1].set(1.0)
            jacobians_base = jacobians_base.at[..., 2, 2].set(1.0)
            jacobians_internal_world = jnp.concatenate(
                [
                    jacobians_internal[..., :1, :],
                    jnp.einsum(
                        "ij,...jk->...ik",
                        base_rotation,
                        jacobians_internal[..., 1:, :],
                    ),
                ],
                axis=-2,
            )
        else:
            jacobians_base = jnp.broadcast_to(
                jnp.eye(6, dtype=jacobians_internal.dtype), (*leading_shape, 6, 6)
            )
            offset_x, offset_y, offset_z = (
                world_offsets[..., 0],
                world_offsets[..., 1],
                world_offsets[..., 2],
            )
            jacobians_base = jacobians_base.at[..., 3, 1].set(offset_z)
            jacobians_base = jacobians_base.at[..., 3, 2].set(-offset_y)
            jacobians_base = jacobians_base.at[..., 4, 0].set(-offset_z)
            jacobians_base = jacobians_base.at[..., 4, 2].set(offset_x)
            jacobians_base = jacobians_base.at[..., 5, 0].set(offset_y)
            jacobians_base = jacobians_base.at[..., 5, 1].set(-offset_x)
            jacobians_internal_world = jnp.concatenate(
                [
                    jnp.einsum(
                        "ij,...jk->...ik",
                        base_rotation,
                        jacobians_internal[..., :3, :],
                    ),
                    jnp.einsum(
                        "ij,...jk->...ik",
                        base_rotation,
                        jacobians_internal[..., 3:, :],
                    ),
                ],
                axis=-2,
            )
        return jnp.concatenate([jacobians_base, jacobians_internal_world], axis=-1)

    def _world_positions_from_base_relative(
        self, q: Array, relative_positions: Array
    ) -> Array:
        """
        Transform base-relative points into the inertial frame.

        This helper deliberately accepts positions rather than poses or spatial
        inertias so gravitational energy does not construct unused Jacobians or
        matrices.

        Args:
            q: Fixed-base internal coordinates or total floating-base
                configuration, with shape ``(num_coordinates,)``.
            relative_positions: Base-relative points with trailing dimension two
                for planar systems or three for spatial systems.

        Returns:
            Inertial-frame points with the same leading dimensions as
            ``relative_positions``.
        """
        transform = self.base_transform_from_configuration(q)
        linear_dimension = 2 if self.is_planar else 3
        rotation = transform[:linear_dimension, :linear_dimension]
        translation = transform[:linear_dimension, linear_dimension]
        return jnp.einsum("ij,...j->...i", rotation, relative_positions) + translation

    def _gravitational_energy_from_base_relative_points(
        self, q: Array, relative_positions: Array, masses: Array
    ) -> Array:
        """
        Compute gravitational energy from base-relative point masses.

        Quadrature weights must already be folded into ``masses``. This direct
        contraction is intended for system-specific energy paths and never
        constructs Jacobians or spatial inertia matrices.

        Args:
            q: Fixed-base internal coordinates or total floating-base
                configuration, with shape ``(num_coordinates,)``.
            relative_positions: Base-relative mass locations with trailing
                dimension two or three.
            masses: Scalar masses broadcastable to the leading point axes.

        Returns:
            Absolute gravitational potential energy as a scalar.
        """
        positions = self._world_positions_from_base_relative(q, relative_positions)
        linear_dimension = positions.shape[-1]
        gravity = jnp.asarray(self.g[-linear_dimension:], dtype=q.dtype)
        return -jnp.sum(masses * (positions @ gravity))

    def _gravitational_force_from_base_relative_points(
        self,
        q: Array,
        relative_positions: Array,
        masses: Array,
        linear_jacobians_internal: Array,
    ) -> Array:
        """Project point-mass gravity through analytical linear Jacobians.

        The point locations and internal Jacobians are expressed in the robot
        base frame. For fixed models, only the internal Jacobians are rotated
        into the world frame. For floating models, the rigid-base rotational
        and translational columns are prepended analytically.

        Args:
            q: Fixed-base internal coordinates or total floating-base
                configuration.
            relative_positions: Base-relative mass locations with trailing
                dimension two or three.
            masses: Scalar masses broadcastable to the leading point axes.
            linear_jacobians_internal: Base-frame linear Jacobians with the
                same leading point axes and trailing shape
                ``(linear_dimension, num_internal_dofs)``.

        Returns:
            Gravitational generalized force in generalized-velocity
            coordinates.
        """
        transform = self.base_transform_from_configuration(q)
        linear_dimension = 2 if self.is_planar else 3
        rotation = transform[:linear_dimension, :linear_dimension]
        jacobians_internal_world = jnp.einsum(
            "ij,...jk->...ik", rotation, linear_jacobians_internal
        )

        if self.floating_base:
            world_offsets = jnp.einsum("ij,...j->...i", rotation, relative_positions)
            if self.is_planar:
                jacobians_base = jnp.zeros(
                    (*relative_positions.shape[:-1], 2, 3),
                    dtype=linear_jacobians_internal.dtype,
                )
                jacobians_base = jacobians_base.at[..., 0, 0].set(
                    -world_offsets[..., 1]
                )
                jacobians_base = jacobians_base.at[..., 1, 0].set(world_offsets[..., 0])
                jacobians_base = jacobians_base.at[..., 0, 1].set(1.0)
                jacobians_base = jacobians_base.at[..., 1, 2].set(1.0)
            else:
                offset_x = world_offsets[..., 0]
                offset_y = world_offsets[..., 1]
                offset_z = world_offsets[..., 2]
                jacobians_base = jnp.zeros(
                    (*relative_positions.shape[:-1], 3, 6),
                    dtype=linear_jacobians_internal.dtype,
                )
                jacobians_base = jacobians_base.at[..., 0, 1].set(offset_z)
                jacobians_base = jacobians_base.at[..., 0, 2].set(-offset_y)
                jacobians_base = jacobians_base.at[..., 1, 0].set(-offset_z)
                jacobians_base = jacobians_base.at[..., 1, 2].set(offset_x)
                jacobians_base = jacobians_base.at[..., 2, 0].set(offset_y)
                jacobians_base = jacobians_base.at[..., 2, 1].set(-offset_x)
                jacobians_base = jacobians_base.at[..., 0, 3].set(1.0)
                jacobians_base = jacobians_base.at[..., 1, 4].set(1.0)
                jacobians_base = jacobians_base.at[..., 2, 5].set(1.0)
            jacobians_world = jnp.concatenate(
                [jacobians_base, jacobians_internal_world], axis=-1
            )
        else:
            jacobians_world = jacobians_internal_world

        gravity = jnp.asarray(self.g[-linear_dimension:], dtype=q.dtype)
        return -jnp.einsum("...,...ij,i->j", masses, jacobians_world, gravity)

    def _augment_floating_body_kinematics(
        self,
        q: Array,
        v: Array,
        relative_transforms: Array,
        jacobians_internal: Array,
        jacobian_dot_velocity_internal: Array,
    ) -> tuple[Array, Array, Array, Array]:
        """
        Add floating-base columns to existing body-frame kinematics.

        This helper consumes quantities already produced by a system's fused
        recurrence. It performs no kinematic propagation and is therefore
        suitable for discrete mass terms such as HSA platforms and payloads.

        Args:
            q: Total floating-base configuration with shape
                ``(num_coordinates,)``.
            v: Total generalized velocity with shape ``(num_velocities,)``.
            relative_transforms: Base-relative body transforms with arbitrary
                leading dimensions.
            jacobians_internal: Body Jacobians with the same leading dimensions
                and trailing shape
                ``(spatial_dimension, num_internal_dofs)``.
            jacobian_dot_velocity_internal: Internal convective contractions
                with trailing shape ``(spatial_dimension,)``.

        Returns:
            Tuple ``(J, Jd_v, velocity, gravity)`` with the original leading
            dimensions and total generalized-velocity columns.
        """
        _, v_internal = self.split_velocity(v)
        spatial_dimension = 3 if self.is_planar else 6
        transform_dimension = 3 if self.is_planar else 4
        leading_shape = relative_transforms.shape[:-2]
        transforms_flat = relative_transforms.reshape(
            -1, transform_dimension, transform_dimension
        )
        jacobians_internal_flat = jacobians_internal.reshape(
            -1, spatial_dimension, self.num_internal_dofs
        )
        jacobian_dot_velocity_internal_flat = jacobian_dot_velocity_internal.reshape(
            -1, spatial_dimension
        )
        (
            jacobian_base,
            jacobian_dot_velocity_base,
            velocity_base,
            gravity_base,
        ) = self._floating_base_body_kinematics(q, v)
        adjoint_inverse_function = (
            se2.adjoint_inverse if self.is_planar else se3.adjoint_inverse
        )
        if self.is_planar:

            def small_adjoint_action(left: Array, right: Array) -> Array:
                return se2.small_adjoint(left) @ right
        else:
            small_adjoint_action = se3.small_adjoint_action
        adjoint_inverses = vmap(adjoint_inverse_function)(transforms_flat)
        jacobians_base = jnp.einsum("nij,jk->nik", adjoint_inverses, jacobian_base)
        velocities_base = jnp.einsum("nij,j->ni", adjoint_inverses, velocity_base)
        velocities_internal = jnp.einsum(
            "nij,j->ni", jacobians_internal_flat, v_internal
        )
        jacobian_dot_velocity_base_samples = jnp.einsum(
            "nij,j->ni", adjoint_inverses, jacobian_dot_velocity_base
        ) - vmap(small_adjoint_action)(velocities_internal, velocities_base)
        jacobians = jnp.concatenate([jacobians_base, jacobians_internal_flat], axis=-1)
        jacobian_dot_velocity = (
            jacobian_dot_velocity_base_samples + jacobian_dot_velocity_internal_flat
        )
        velocities = velocities_base + velocities_internal
        gravity = jnp.einsum("nij,j->ni", adjoint_inverses, gravity_base)
        return (
            jacobians.reshape(*leading_shape, spatial_dimension, self.num_velocities),
            jacobian_dot_velocity.reshape(*leading_shape, spatial_dimension),
            velocities.reshape(*leading_shape, spatial_dimension),
            gravity.reshape(*leading_shape, spatial_dimension),
        )

    def _assemble_floating_dynamics_terms(
        self, q: Array, v: Array
    ) -> tuple[Array, Array, Array]:
        """
        Assemble statically specialized floating-base dynamics terms.

        Concrete systems must reuse their fused local recurrence and accumulate
        the augmented system without invoking a generic sample/JVP pipeline.

        Args:
            q: Total floating-base configuration with shape
                ``(num_coordinates,)``.
            v: Total generalized velocity with shape ``(num_velocities,)``.

        Returns:
            Tuple ``(M, Cv, G)`` in total generalized velocities.

        Raises:
            NotImplementedError: If floating-base dynamics have not been
                implemented by the concrete system.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement fused floating-base dynamics."
        )

    def _floating_internal_inertia_addition(self, q_internal: Array) -> Array:
        """
        Return non-body inertia attached directly to internal coordinates.

        Args:
            q_internal: Internal generalized coordinates with shape
                ``(num_internal_dofs,)``.

        Returns:
            Internal inertia addition with shape
            ``(num_internal_dofs, num_internal_dofs)``.
        """
        return jnp.zeros(
            (self.num_internal_dofs, self.num_internal_dofs), dtype=q_internal.dtype
        )

    def _floating_coriolis_matrix(self, q: Array, v: Array) -> Array:
        """
        Return a matrix realization satisfying ``C(q, v) @ v == Cv``.

        Args:
            q: Total floating-base configuration with shape
                ``(num_coordinates,)``.
            v: Total generalized velocity with shape ``(num_velocities,)``.

        Returns:
            Coriolis matrix with shape ``(num_velocities, num_velocities)``.
        """
        return 0.5 * jacfwd(
            lambda velocity: self._assemble_floating_dynamics_terms(q, velocity)[1]
        )(v)

    # -----------------------------------------
    # Kinematics implementation helpers
    # -----------------------------------------

    def _homogeneous_forward_kinematics(self, q: Array, s: Array) -> Array:
        """Return the forward-kinematics pose as an SE(2) or SE(3) matrix."""
        return self._homogeneous_pose(self.forward_kinematics(q, s))

    def _homogeneous_pose(self, pose: Array) -> Array:
        """Convert the public pose representation to a homogeneous matrix."""
        if self.is_planar:
            if pose.ndim == 1 and pose.shape[0] == 3:
                return poses.planar_pose_to_transform(pose)
            if pose.shape == (3, 3):
                return pose
            raise ValueError(
                "Planar forward_kinematics must return [theta, x, y] with shape (3,) "
                "or an SE(2) matrix with shape (3, 3)."
            )

        if pose.shape != (4, 4):
            raise ValueError(
                "Spatial forward_kinematics must return an SE(3) matrix with "
                "shape (4, 4)."
            )
        return pose

    def _inertial_jacobian_to_bodyframe(self, pose: Array, J: Array) -> Array:
        """
        Rotate an inertial-frame Jacobian into the local body frame.

        The convention matches the PCS/GVS dynamics code: angular and linear
        velocity components are rotated, with no translational adjoint coupling.
        """
        if self.is_planar:
            if pose.ndim == 1 and pose.shape[0] == 3:
                theta = pose[0]
                R = jnp.array(
                    [
                        [jnp.cos(theta), -jnp.sin(theta)],
                        [jnp.sin(theta), jnp.cos(theta)],
                    ],
                    dtype=pose.dtype,
                )
            elif pose.shape == (3, 3):
                R = pose[:2, :2]
            else:
                raise ValueError(
                    "Planar forward_kinematics must return [theta, x, y] with "
                    "shape (3,) or an SE(2) matrix with shape (3, 3)."
                )
            return jnp.concatenate([J[:1], R.T @ J[1:]], axis=0)

        if pose.shape != (4, 4):
            raise ValueError(
                "Spatial forward_kinematics must return an SE(3) matrix with "
                "shape (4, 4)."
            )
        R = pose[:3, :3]
        return jnp.concatenate([R.T @ J[:3], R.T @ J[3:]], axis=0)

    def _planar_pose_jacobian(self, pose: Array, dpose_dq: Array) -> Array:
        """
        Convert an autodiff pose derivative to a planar inertial-frame Jacobian.

        The standard planar pose representation in soromox is ``[theta, x, y]``.
        A homogeneous SE(2) matrix is also accepted for subclasses that expose one.
        """
        if pose.ndim == 1 and pose.shape[0] == 3:
            return dpose_dq

        if pose.shape == (3, 3):
            R = pose[:2, :2]
            dR_dq = dpose_dq[:2, :2, :]
            omega_hat = jnp.einsum("abn,cb->acn", dR_dq, R)
            omega_z = 0.5 * (omega_hat[1, 0, :] - omega_hat[0, 1, :])
            v = dpose_dq[:2, 2, :]
            return jnp.concatenate([omega_z[None, :], v], axis=0)

        raise ValueError(
            "Planar forward_kinematics must return [theta, x, y] with shape (3,) "
            "or an SE(2) matrix with shape (3, 3)."
        )

    def _spatial_pose_jacobian(self, pose: Array, dpose_dq: Array) -> Array:
        """
        Convert an autodiff SE(3) pose derivative to an inertial-frame Jacobian.

        For ``g = [R, p]``, each column is ``[omega, v]`` with
        ``omega = vee(dR_dq @ R.T)`` and ``v = dp_dq``.
        """
        if pose.shape != (4, 4):
            raise ValueError(
                "Spatial forward_kinematics must return an SE(3) matrix with "
                "shape (4, 4)."
            )

        R = pose[:3, :3]
        dR_dq = dpose_dq[:3, :3, :]
        omega_hat = jnp.einsum("abn,cb->acn", dR_dq, R)
        omega = 0.5 * jnp.stack(
            [
                omega_hat[2, 1, :] - omega_hat[1, 2, :],
                omega_hat[0, 2, :] - omega_hat[2, 0, :],
                omega_hat[1, 0, :] - omega_hat[0, 1, :],
            ],
            axis=0,
        )
        v = dpose_dq[:3, 3, :]
        return jnp.concatenate([omega, v], axis=0)

    def _pose_tangent_from_inertial_velocity(self, pose: Array, eta: Array) -> Array:
        """Convert an inertial velocity vector to a tangent of the pose representation."""
        if self.is_planar:
            return self._planar_pose_tangent_from_inertial_velocity(pose, eta)

        return self._spatial_pose_tangent_from_inertial_velocity(pose, eta)

    def _planar_pose_tangent_from_inertial_velocity(
        self, pose: Array, eta: Array
    ) -> Array:
        """Convert ``[omega_z, v_x, v_y]`` to a tangent for planar pose output."""
        if pose.ndim == 1 and pose.shape[0] == 3:
            return eta

        if pose.shape == (3, 3):
            omega = eta[0]
            v = eta[1:]
            R = pose[:2, :2]
            omega_hat = jnp.array(
                [[0.0, -omega], [omega, 0.0]],
                dtype=pose.dtype,
            )
            tangent = jnp.zeros_like(pose)
            tangent = tangent.at[:2, :2].set(omega_hat @ R)
            tangent = tangent.at[:2, 2].set(v)
            return tangent

        raise ValueError(
            "Planar forward_kinematics must return [theta, x, y] with shape (3,) "
            "or an SE(2) matrix with shape (3, 3)."
        )

    def _spatial_pose_tangent_from_inertial_velocity(
        self, pose: Array, eta: Array
    ) -> Array:
        """Convert ``[omega, v]`` to a tangent for SE(3) pose output."""
        if pose.shape != (4, 4):
            raise ValueError(
                "Spatial forward_kinematics must return an SE(3) matrix with "
                "shape (4, 4)."
            )

        omega = eta[:3]
        v = eta[3:]
        omega_hat = jnp.array(
            [
                [0.0, -omega[2], omega[1]],
                [omega[2], 0.0, -omega[0]],
                [-omega[1], omega[0], 0.0],
            ],
            dtype=pose.dtype,
        )
        tangent = jnp.zeros_like(pose)
        tangent = tangent.at[:3, :3].set(omega_hat @ pose[:3, :3])
        tangent = tangent.at[:3, 3].set(v)
        return tangent

    # -----------------------------------------
    # Dynamical matrices
    # -----------------------------------------

    @abstractmethod
    def inertia_matrix(self, q: Array) -> Array:
        """
        Compute the generalized inertia (mass) matrix.

        Args:
            q: Generalized coordinates of shape (num_coordinates,).

        Returns:
            M: Inertia matrix of shape (num_velocities, num_velocities).
        """
        ...

    @abstractmethod
    def coriolis_matrix(self, q: Array, v: Array) -> Array:
        """
        Compute the Coriolis/centrifugal matrix.

        Implementations are expected to use the Christoffel/energy-consistent
        convention associated with ``inertia_matrix(q)``: ``C(q, v) @ v`` is
        the convective force and ``M_dot(q, v) - 2 * C(q, v)`` is
        skew-symmetric. This structure is important for energy balance,
        passivity, model-based control, and derivative-based APIs. Optimized
        ``dynamics_terms`` overrides should return a ``Cv`` vector consistent
        with the same inertia matrix.

        Args:
            q: Configuration, shape ``(num_coordinates,)``.
            v: Generalized velocity, shape ``(num_velocities,)``.

        Returns:
            Coriolis matrix, shape ``(num_velocities, num_velocities)``.
        """
        ...

    @abstractmethod
    def damping_matrix(self, q: Array) -> Array:
        """
        Compute the damping matrix.

        Args:
            q: Generalized coordinates of shape (num_coordinates,).

        Returns:
            D: Damping matrix of shape (num_velocities, num_velocities).
        """
        ...

    def stiffness_matrix(self) -> Array:
        """
        Compute the stiffness matrix of the robot.

        Returns:
            K: Stiffness matrix of shape (num_velocities, num_velocities).
        """
        ...

    def elastic_force(self, q: Array) -> Array:
        """
        Compute the elastic (stiffness) force.

        Args:
            q: Generalized coordinates of shape (num_coordinates,).

        Returns:
            tau_el: Elastic force of shape (num_velocities,).
        """
        return evaluate_elastic_force(self, q)

    def _elastic_force(self, q: Array) -> Array:
        """Evaluate the protected elastic-force law.

        Args:
            q: Configuration, shape ``(num_coordinates,)``.

        Returns:
            Elastic generalized effort, shape ``(num_velocities,)``.
        """
        raise NotImplementedError("Provide elastic_force or its protected primal hook.")

    def gravitational_force(self, q: Array) -> Array:
        """
        Compute the gravitational force.

        Args:
            q: Generalized coordinates of shape (num_coordinates,).

        Returns:
            G: Gravitational force of shape (num_velocities,).
        """
        return evaluate_gravitational_force(self, q)

    def potential_force(self, q: Array) -> Array:
        """
        Compute the total conservative generalized force.

        This is the sum of gravitational and elastic forces.

        Args:
            q: Generalized coordinates of shape (num_coordinates,).

        Returns:
            tau_pot: Potential force of shape (num_velocities,).
        """
        return self.gravitational_force(q) + self.elastic_force(q)

    def passive_force(self, q: Array, v: Array) -> Array:
        """Return elastic and damping effort, including installed passive elements.

        Args:
            q: Configuration, shape ``(num_coordinates,)``.
            v: Generalized velocity, shape ``(num_velocities,)``.

        Returns:
            Required passive effort, shape ``(num_velocities,)``, in
            ``M @ a + Cv + G + passive_force = applied effort``.
        """
        return evaluate_passive_force(self, q, v)

    def _passive_force(self, q: Array, v: Array) -> Array:
        """Evaluate elastic and damping effort without the passive custom rule.

        Args:
            q: Configuration, shape ``(num_coordinates,)``.
            v: Velocity, shape ``(num_velocities,)``.

        Returns:
            Required passive effort, shape ``(num_velocities,)``. Supported
            hosts use the protected elastic primal; other hosts retain their
            public constitutive overrides.
        """
        elastic = (
            self._elastic_force(q)
            if self._supports_analytical_dynamics_derivatives()
            else self.elastic_force(q)
        )
        return elastic + self.damping_matrix(q) @ v

    @eqx.filter_jit
    def passive_force_jacobians(self, q: Array, v: Array) -> tuple[Array, Array]:
        """Return configuration and velocity derivatives of required passive effort.

        Args:
            q: Configuration, shape ``(num_coordinates,)``.
            v: Generalized velocity, shape ``(num_velocities,)``.

        Returns:
            Jacobians of ``passive_force(q, v)``, with shapes ``(nv, nq)``
            and ``(nv, nv)``, including intrinsic and installed passive laws.
        """
        return self._passive_force_jacobians(q, v, damping_only=False)

    def _passive_force_jacobians(self, q, v, *, damping_only):
        """Assemble total passive or damping blocks with common floating projection.

        Args:
            q: Configuration, shape ``(nq,)``.
            v: Velocity, shape ``(nv,)``.
            damping_only: Exclude elastic terms before forming derivatives.

        Returns:
            Configuration and velocity Jacobians, shapes ``(nv, nq)`` and
            ``(nv, nv)``, with component AD fallbacks for unsupported laws.
        """
        if custom_jvp_enabled():
            if self.floating_base:
                fixed = self._fixed_base_robot_at_pose()
                if fixed._intrinsic_stiffness_and_damping() is not None:
                    _, internal = self.split_configuration(q)
                    nbq, nbv = self.num_base_coordinates, self.num_base_velocities
                    dq, dv = fixed._passive_force_jacobians(
                        internal, v[nbv:], damping_only=damping_only
                    )
                    return jnp.pad(dq, ((nbv, 0), (nbq, 0))), jnp.pad(
                        dv, ((nbv, 0), (nbv, 0))
                    )
            material = self._intrinsic_stiffness_and_damping()
            if material is not None:
                dq, dv = material
                if damping_only:
                    dq = jnp.zeros_like(dq)
                for element in self.passive_elements:
                    derivative = (
                        element.damping_force_jacobians
                        if damping_only
                        else element.force_jacobians
                    )
                    eq, ev = derivative(self, q, v)
                    dq, dv = dq + eq, dv + ev
                return dq, dv
        force = (
            (lambda q, v: self.damping_matrix(q) @ v)
            if damping_only
            else self.passive_force
        )
        return jacfwd(force, argnums=(0, 1))(q, v)

    def _intrinsic_stiffness_and_damping(self):
        """Provide constant intrinsic passive-force matrices.

        Returns:
            Stiffness and damping matrices for a linear constitutive law,
            excluding installed passive elements, or ``None`` for a general law.
        """
        return None

    @eqx.filter_jit
    def elastic_force_derivative_q(self, q: Array) -> Array:
        """
        Return the elastic-force derivative, including installed passive elements.

        Args:
            q (Array): Generalized coordinates. Shape is
                ``(self.num_coordinates,)``.

        Returns:
            Array: Derivative ``d(tau_el) / d(q)`` with shape
            ``(self.num_velocities, self.num_coordinates)``.
        """
        return jacfwd(self.elastic_force)(q)

    @eqx.filter_jit
    def damping_force_derivatives(
        self,
        q: Array,
        v: Array,
    ) -> tuple[Array, Array]:
        """
        Return damping-force derivatives, including installed passive elements.

        Args:
            q (Array): Generalized coordinates. Shape is
                ``(self.num_coordinates,)``.
            v (Array): Active generalized velocities. Shape is
                ``(self.num_velocities,)``.

        Returns:
            tuple[Array, Array]: Derivatives of ``damping_matrix(q) @ v``
            with respect to ``q`` and ``v``. Their shapes are
            ``(self.num_velocities, self.num_coordinates)`` and
            ``(self.num_velocities, self.num_velocities)``, respectively.
        """
        return self._passive_force_jacobians(q, v, damping_only=True)

    def _gravitational_force(self, q: Array) -> Array:
        """
        Protected gravitational-force hook.

        The default implementation differentiates the unified protected
        :meth:`_gravitational_energy` hook. For a spatial floating base, its
        quaternion coordinate gradient is pulled back to the six-dimensional
        generalized-velocity space through :meth:`configuration_derivative`.
        This position-only path does not assemble inertia or Coriolis terms.

        This generic fallback uses runtime autodiff. Performance-sensitive
        subclasses should override it with an analytical implementation for
        both fixed- and floating-base configurations.

        Args:
            q: Generalized coordinates of shape ``(num_coordinates,)``.

        Returns:
            G: Gravitational generalized force of shape ``(num_velocities,)``.
        """
        if not self.floating_base:
            return grad(lambda q_: self._gravitational_energy(q_))(q)

        q = self.normalize_configuration(q)
        coordinate_gradient = grad(lambda q_: self._gravitational_energy(q_))(q)
        zero_velocity = jnp.zeros((self.num_velocities,), dtype=q.dtype)
        _, pullback = jax.vjp(
            lambda velocity: self.configuration_derivative(q, velocity),
            zero_velocity,
        )
        return pullback(coordinate_gradient)[0]

    def actuator_coordinates(self, q: Array) -> Array:
        """
        Return the installed transmissions' work-conjugate coordinates.

        Coordinates are concatenated in actuator and channel order, matching
        the columns of :meth:`actuation_matrix` and the entries returned by
        :meth:`actuator_efforts`. Their physical units may differ between
        actuator families, such as length for tendons or volume for pressure
        actuation.

        Args:
            q: Generalized coordinates of shape ``(num_coordinates,)``.

        Returns:
            y_a: Actuator coordinates of shape ``(num_actuators,)``. An
                unactuated robot returns an empty array.
        """
        if self.floating_base:
            _, q_internal = self.split_configuration(q)
            return self._fixed_base_robot_at_pose().actuator_coordinates(q_internal)
        if not self.actuators:
            return jnp.zeros((0,), dtype=q.dtype)
        return jnp.concatenate(
            tuple(actuator.coordinates(self, q) for actuator in self.actuators)
        )

    def actuator_velocities(self, q: Array, v: Array) -> Array:
        """
        Return the installed transmissions' coordinate velocities.

        Velocities are concatenated in actuator and channel order and satisfy
        ``yd_a = J_a(q) @ v``, where ``J_a(q)`` is
        :meth:`actuator_coordinate_jacobian`.

        Args:
            q: Generalized coordinates of shape ``(num_coordinates,)``.
            v: Generalized velocities of shape ``(num_velocities,)``.

        Returns:
            yd_a: Actuator-coordinate velocities of shape
                ``(num_actuators,)``. An unactuated robot returns an empty
                array.
        """
        return self.actuator_coordinate_jacobian(q) @ v

    def actuator_coordinate_jacobian(self, q: Array) -> Array:
        """Return the Jacobian of all installed actuator coordinates.

        Rows are concatenated in actuator and channel order. The Jacobian maps
        generalized velocities to actuator-coordinate velocities according to
        ``actuator_velocities(q, v) = J_a(q) @ v``.

        Args:
            q: Generalized coordinates of shape ``(num_coordinates,)``.

        Returns:
            Coordinate Jacobian ``J_a`` with shape
            ``(num_actuators, num_velocities)``.
        """
        if self.floating_base:
            _, q_internal = self.split_configuration(q)
            internal = self._fixed_base_robot_at_pose().actuator_coordinate_jacobian(
                q_internal
            )
            return jnp.pad(internal, ((0, 0), (self.num_base_velocities, 0)))
        if not self.actuators:
            return jnp.zeros((0, self.num_velocities), dtype=q.dtype)
        return jnp.concatenate(
            tuple(
                actuator.transmission.coordinate_jacobian(self, q)
                for actuator in self.actuators
            ),
            axis=0,
        )

    def _actuation_matrix(self, q: Array) -> Array:
        """Return the protected differentiable JAX actuation matrix."""

        if self.floating_base:
            _, q_internal = self.split_configuration(q)
            internal = self._fixed_base_robot_at_pose()._actuation_matrix(q_internal)
            return jnp.pad(internal, ((self.num_base_velocities, 0), (0, 0)))

        if not self.actuators:
            return jnp.zeros((self.num_velocities, 0), dtype=q.dtype)
        return jnp.concatenate(
            tuple(
                actuator.transmission.actuation_matrix(self, q)
                for actuator in self.actuators
            ),
            axis=1,
        )

    def actuation_matrix(self, q: Array, *, backend: str | None = None) -> Array:
        """
        Return the actuation matrix ``A(q)``.

        ``A(q)`` is the concatenated effort-to-generalized-force map of the
        installed transmissions:

        ``tau_u = A(q) @ e``.

        For ideal lossless transmissions, ``A(q)`` equals
        ``actuator_coordinate_jacobian(q).T``. A lossy transmission can break
        that equality while preserving the kinematic coordinate Jacobian.

        Args:
            q: Generalized coordinates of shape (num_coordinates,).
            backend: Optional execution-backend override. The base
                implementation supports JAX execution.

        Returns:
            A: Actuation matrix of shape
                (num_velocities, num_actuators).
        """
        if backend not in (None, "auto", "jax"):
            raise NotImplementedError(
                "This system exposes only the JAX actuation_matrix implementation."
            )
        return self._actuation_matrix(q)

    def actuator_efforts(
        self,
        q: Array,
        u: Array,
        v: Array | None = None,
        *,
        coordinate_jacobian: Array | None = None,
    ) -> Array:
        """
        Map user controls to work-conjugate actuator efforts.

        Controls and returned efforts follow the order of the installed
        actuators. Effort models evaluate the actuator coordinates or
        velocities only when those quantities are required. If an effort model
        requires velocity and ``v`` is omitted, zero generalized velocity is
        used.

        Args:
            q: Generalized coordinates of shape (num_coordinates,).
            u: Actuator controls of shape (num_actuators,).
            v: Optional generalized velocities of shape (num_velocities,).
            coordinate_jacobian: Optional precomputed actuator-coordinate
                Jacobian with shape ``(num_actuators, num_velocities)``. It is
                reused for velocity-dependent effort laws.

        Returns:
            e: Work-conjugate actuator efforts of shape (num_actuators,).

        Raises:
            ValueError: If ``u`` or ``coordinate_jacobian`` has an incompatible
                shape.
        """
        if self.floating_base:
            _, q_internal = self.split_configuration(q)
            v_internal = None
            if v is not None:
                _, v_internal = self.split_velocity(v)
            internal_jacobian = (
                None
                if coordinate_jacobian is None
                else coordinate_jacobian[:, self.num_base_velocities :]
            )
            return self._fixed_base_robot_at_pose().actuator_efforts(
                q_internal,
                u,
                v=v_internal,
                coordinate_jacobian=internal_jacobian,
            )
        u = jnp.asarray(u)
        if u.shape != (self.num_actuators,):
            raise ValueError(
                f"u must have shape ({self.num_actuators},), got {u.shape}."
            )
        if coordinate_jacobian is not None and coordinate_jacobian.shape != (
            self.num_actuators,
            self.num_velocities,
        ):
            raise ValueError(
                "coordinate_jacobian must have shape "
                f"({self.num_actuators}, {self.num_velocities}), got "
                f"{coordinate_jacobian.shape}."
            )
        if not self.actuators:
            return jnp.zeros((0,), dtype=u.dtype)
        efforts = []
        start = 0
        for actuator in self.actuators:
            stop = start + actuator.num_channels
            actuator_coordinate_jacobian = (
                None if coordinate_jacobian is None else coordinate_jacobian[start:stop]
            )
            efforts.append(
                actuator.efforts(
                    self,
                    q,
                    u[start:stop],
                    v=v,
                    coordinate_jacobian=actuator_coordinate_jacobian,
                )
            )
            start = stop
        return jnp.concatenate(tuple(efforts))

    def _actuation_force(self, q: Array, u: Array, v: Array | None = None) -> Array:
        """Return the protected differentiable JAX generalized actuator force."""

        actuation_matrix = self._actuation_matrix(q)
        coordinate_jacobian = (
            self.actuator_coordinate_jacobian(q)
            if any(
                actuator.effort_model.requires_velocity for actuator in self.actuators
            )
            else None
        )
        effort = self.actuator_efforts(
            q,
            u,
            v=v,
            coordinate_jacobian=coordinate_jacobian,
        )
        return actuation_matrix @ effort

    def actuation_force(
        self,
        q: Array,
        u: Array,
        v: Array | None = None,
        *,
        backend: str | None = None,
    ) -> Array:
        """
        Compute the generalized actuation force.

        The installed effort models first map the ordered controls ``u`` to
        work-conjugate actuator efforts ``e``. The actuation matrix
        then maps those efforts to generalized forces as

        ``tau_u = A(q) @ e``.

        Args:
            q: Generalized coordinates of shape (num_coordinates,).
            u: Actuator controls of shape (num_actuators,).
            v: Optional generalized velocities of shape (num_velocities,).
            backend: Optional execution-backend override. The base
                implementation supports JAX execution.

        Returns:
            tau_u: Generalized actuation force of shape (num_velocities,).

        Raises:
            ValueError: If ``u`` does not have shape (num_actuators,).
        """
        if backend not in (None, "auto", "jax"):
            raise NotImplementedError(
                "This system exposes only the JAX actuation_force implementation."
            )
        v = jnp.zeros(self.num_velocities, dtype=q.dtype) if v is None else v
        return evaluate_actuation_force(self, q, u, v)

    @eqx.filter_jit
    def actuation_force_jacobians(self, q: Array, v: Array, u: Array):
        """Return actuator-force Jacobians at a state and control input.

        Args:
            q: Configuration, shape ``(nq,)``.
            v: Generalized velocity, shape ``(nv,)``.
            u: Ordered controls, shape ``(num_actuators,)``.

        Returns:
            Configuration, velocity, and control Jacobians of actuator force,
            with shapes ``(nv, nq)``, ``(nv, nv)``, and ``(nv, num_actuators)``.

        """
        if not custom_jvp_enabled() or any(
            getattr(type(self), name) is not getattr(SoftRobot, name)
            for name in (
                "_actuation_force",
                "_actuation_matrix",
                "actuator_efforts",
                "actuator_coordinate_jacobian",
            )
        ):
            return jacfwd(
                lambda q, v, u: self._actuation_force(q, u, v), argnums=(0, 1, 2)
            )(q, v, u)
        if self.floating_base:
            fixed = self._fixed_base_robot_at_pose()
            _, internal = self.split_configuration(q)
            nbq, nbv = self.num_base_coordinates, self.num_base_velocities
            dq, dv, du = fixed.actuation_force_jacobians(internal, v[nbv:], u)
            return (
                jnp.pad(dq, ((nbv, 0), (nbq, 0))),
                jnp.pad(dv, ((nbv, 0), (nbv, 0))),
                jnp.pad(du, ((nbv, 0), (0, 0))),
            )
        force_q = jnp.zeros((v.size, q.size), dtype=q.dtype)
        force_v = jnp.zeros((v.size, v.size), dtype=q.dtype)
        inputs = []
        start = 0
        for actuator in self.actuators:
            stop = start + actuator.num_channels
            dq, dv, du = actuator.force_jacobians(self, q, v, u[start:stop])
            force_q = force_q + dq
            force_v = force_v + dv
            inputs.append(du)
            start = stop
        force_u = (
            jnp.concatenate(inputs, axis=1)
            if inputs
            else jnp.zeros((v.size, 0), dtype=q.dtype)
        )
        return force_q, force_v, force_u

    @eqx.filter_jit
    def actuation_force_derivative_q(
        self,
        q: Array,
        u: Array,
        v: Array | None = None,
    ) -> Array:
        """
        Return the actuation-force configuration derivative at fixed control and velocity.

        Args:
            q (Array): Generalized coordinates. Shape is
                ``(self.num_coordinates,)``.
            u (Array): Actuation inputs. Shape is ``(self.num_actuators,)``.
            v (Array, optional): Generalized velocities. Defaults to zero.

        Returns:
            Array: Derivative ``d(tau_u) / d(q)`` with shape
            ``(self.num_velocities, self.num_coordinates)``.
        """
        v = jnp.zeros((self.num_velocities,), dtype=q.dtype) if v is None else v
        return self.actuation_force_jacobians(q, v, u)[0]

    @eqx.filter_jit
    def actuation_force_derivative_u(
        self,
        q: Array,
        u: Array | None = None,
        v: Array | None = None,
    ) -> Array:
        """
        Return the actuation-force input derivative at the supplied operating point.

        Omitted controls and velocities default to zero.

        Args:
            q (Array): Generalized coordinates. Shape is
                ``(self.num_coordinates,)``.
            u (Array, optional): Controls at the operating point. Defaults to zero.
            v (Array, optional): Generalized velocities. Defaults to zero.

        Returns:
            Array: Derivative ``d(tau_u) / d(u)`` with shape
            ``(self.num_velocities, self.num_actuators)``.
        """
        if u is None:
            u = jnp.zeros((self.num_actuators,), dtype=q.dtype)
        v = jnp.zeros((self.num_velocities,), dtype=q.dtype) if v is None else v
        return self.actuation_force_jacobians(q, v, u)[2]

    def passive_elastic_force(self, q: Array) -> Array:
        """
        Return the installed passive elements' elastic generalized force.

        This method sums only composable passive-element contributions. System
        implementations add the result to their intrinsic body elasticity when
        evaluating :meth:`elastic_force`.

        Args:
            q: Generalized coordinates of shape ``(num_coordinates,)``.

        Returns:
            tau_passive: Passive elastic generalized force of shape
                ``(num_velocities,)``. A robot without passive elements returns
                zeros.
        """
        if self.floating_base:
            # Internal callers may already have extracted the material coordinates.
            total_input = q.shape[-1] == self.num_coordinates
            q_internal = (
                self.split_configuration(q)[1]
                if total_input
                else self._check_trailing_dimension(
                    "q_internal", q, self.num_internal_dofs
                )
            )
            internal = self._fixed_base_robot_at_pose().passive_elastic_force(
                q_internal
            )
            return (
                jnp.pad(internal, (self.num_base_velocities, 0))
                if total_input
                else internal
            )
        force = jnp.zeros((self.num_velocities,), dtype=q.dtype)
        for element in self.passive_elements:
            force = force + element.elastic_force(self, q)
        return force

    def passive_damping_matrix(self, q: Array) -> Array:
        """
        Return the installed passive elements' generalized damping matrix.

        This method sums only composable passive-element contributions. System
        implementations add the result to their intrinsic body damping when
        evaluating :meth:`damping_matrix`.

        Args:
            q: Generalized coordinates of shape ``(num_coordinates,)``.

        Returns:
            D_passive: Passive damping matrix of shape
                ``(num_velocities, num_velocities)``. A robot without passive elements
                returns zeros.
        """
        if self.floating_base:
            total_input = q.shape[-1] == self.num_coordinates
            q_internal = (
                self.split_configuration(q)[1]
                if total_input
                else self._check_trailing_dimension(
                    "q_internal", q, self.num_internal_dofs
                )
            )
            internal = self._fixed_base_robot_at_pose().passive_damping_matrix(
                q_internal
            )
            return (
                jnp.pad(
                    internal,
                    ((self.num_base_velocities, 0), (self.num_base_velocities, 0)),
                )
                if total_input
                else internal
            )
        matrix = jnp.zeros((self.num_velocities, self.num_velocities), dtype=q.dtype)
        for element in self.passive_elements:
            matrix = matrix + element.damping_matrix(self, q)
        return matrix

    def passive_elastic_energy(self, q: Array) -> Array:
        """
        Return the installed passive elements' stored elastic energy.

        This method sums only composable passive-element contributions. System
        implementations add the result to their intrinsic body strain energy
        when evaluating elastic or potential energy.

        Args:
            q: Generalized coordinates of shape ``(num_coordinates,)``.

        Returns:
            U_passive: Scalar passive elastic energy. A robot without passive
                elements returns zero.
        """
        if self.floating_base:
            total_input = q.shape[-1] == self.num_coordinates
            q_internal = (
                self.split_configuration(q)[1]
                if total_input
                else self._check_trailing_dimension(
                    "q_internal", q, self.num_internal_dofs
                )
            )
            return self._fixed_base_robot_at_pose().passive_elastic_energy(q_internal)
        energy = jnp.zeros((), dtype=q.dtype)
        for element in self.passive_elements:
            energy = energy + element.elastic_energy(self, q)
        return energy

    # -----------------------------------------
    # Energy methods
    # -----------------------------------------

    def kinetic_energy(self, q: Array, v: Array) -> Array:
        """
        Compute the kinetic energy of the system.

        Default implementation: T = 0.5 * v^T * M(q) * v

        Args:
            q: Generalized coordinates of shape (num_coordinates,).
            v: Generalized velocities of shape (num_velocities,).

        Returns:
            T: Kinetic energy (scalar).
        """
        return evaluate_energy(self, q, v, "kinetic")

    def _analytical_energy_jvp(self, primals, tangents):
        """Supply energy identities to the shared derivative boundary.

        Args:
            primals: Model, configuration, optional velocity, and energy kind.
            tangents: Corresponding directions; inactive leaves are ``None``.

        Returns:
            Energy and its direction, or ``None`` to select autodiff.
        """
        return _energy.energy_jvp(primals, tangents)

    def _kinetic_energy(self, q: Array, v: Array) -> Array:
        """Evaluate kinetic energy from generalized velocity and inertia.

        Args:
            q: Configuration, shape ``(num_coordinates,)``.
            v: Generalized velocity, shape ``(num_velocities,)``.

        Returns:
            Scalar kinetic energy ``0.5 * v @ inertia_matrix(q) @ v``.
        """
        M = self.inertia_matrix(q)
        T = 0.5 * v @ M @ v
        return T

    def _kinetic_energy_q_jvp_tangent(
        self, q: Array, v: Array, q_tangent: Array
    ) -> Array:
        """Compute the kinetic-energy configuration direction.

        Args:
            q: Configuration, shape ``(num_coordinates,)``.
            v: Generalized velocity, shape ``(num_velocities,)``.
            q_tangent: Configuration direction with the shape of ``q``.

        Returns:
            Scalar directional derivative of kinetic energy.
        """
        coriolis_cross = self._kinetic_energy_coriolis_cross_force(q, v, q_tangent)
        return v @ coriolis_cross

    def _kinetic_energy_v_jvp_tangent(self, q: Array, v: Array, dv: Array) -> Array:
        """Compute the kinetic-energy velocity direction.

        Args:
            q: Configuration, shape ``(num_coordinates,)``.
            v: Generalized velocity, shape ``(num_velocities,)``.
            dv: Velocity direction with the shape of ``v``.

        Returns:
            Scalar directional derivative of kinetic energy.
        """
        M = self.inertia_matrix(q)
        return v @ M @ dv

    def _kinetic_energy_coriolis_cross_force(
        self, q: Array, v: Array, v_tangent: Array
    ) -> Array:
        """Compute ``C(q, v_tangent) @ v`` from the convective-force derivative.

        Args:
            q: Configuration, shape ``(num_coordinates,)``.
            v: Generalized velocity, shape ``(num_velocities,)``.
            v_tangent: Velocity direction, shape ``(num_velocities,)``.

        Returns:
            Half the velocity JVP of ``C(q, v) @ v``, using the energy-consistent
            Christoffel convention.
        """
        _, coriolis_cross = jvp(
            lambda velocity: self._assemble_dynamics_terms(q, velocity)[1],
            (v,),
            (v_tangent,),
        )
        return 0.5 * coriolis_cross

    def _gravitational_energy_q_jvp_tangent(self, q: Array, dq: Array) -> Array:
        """Apply the gravitational-energy configuration derivative.

        Args:
            q: Configuration, shape ``(num_coordinates,)``.
            dq: Configuration direction with the shape of ``q``.

        Returns:
            Scalar gravitational-energy direction.
        """
        return self.gravitational_force(q) @ dq

    def gravitational_energy(self, q: Array) -> Array:
        """
        Compute the gravitational potential energy of the system.

        Args:
            q: Generalized coordinates of shape (num_coordinates,).

        Returns:
            U_g: Gravitational potential energy (scalar).
        """
        return evaluate_energy(self, q, None, "gravitational")

    def _gravitational_energy(self, q: Array) -> Array:
        """
        Protected primal gravitational-energy hook for custom autodiff wrappers.

        Subclasses that inherit the public SoftRobot gravitational_energy method
        should override this hook for both fixed- and floating-base
        configurations. Since ``floating_base`` is static, implementations may
        branch without tracing or evaluating the inactive path.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement _gravitational_energy."
        )

    def elastic_energy(self, q: Array) -> Array:
        """
        Compute the elastic potential energy stored in the system.

        Default implementation: U_el = 0.5 * q^T * K * q

        Args:
            q: Generalized coordinates of shape (num_coordinates,).

        Returns:
            U_el: Elastic potential energy (scalar).
        """
        return evaluate_energy(self, q, None, "elastic")

    def _elastic_energy(self, q: Array) -> Array:
        """
        Protected primal elastic-energy hook for custom autodiff wrappers.

        Default implementation: U_el = 0.5 * q^T * K * q.
        """
        S = self.stiffness_matrix()
        U_el = 0.5 * q @ S @ q
        return U_el

    def potential_energy(self, q: Array) -> Array:
        """
        Compute the total potential energy of the system.

        This is the sum of gravitational and elastic energy.

        Args:
            q: Generalized coordinates of shape (num_coordinates,).

        Returns:
            U: Total potential energy (scalar).
        """
        return evaluate_energy(self, q, None, "potential")

    def _potential_energy(self, q: Array) -> Array:
        """Protected primal potential-energy hook for custom autodiff wrappers."""
        U_g = self._gravitational_energy(q)
        U_el = self._elastic_energy(q)
        U = U_g + U_el
        return U

    def _potential_energy_gradient(self, q: Array) -> Array:
        """Gradient of total potential energy with respect to q."""
        return self.potential_force(q)

    def total_energy(self, q: Array, v: Array) -> Array:
        """
        Compute the total energy of the system.

        This is the sum of kinetic and potential energy.

        Args:
            q: Generalized coordinates of shape (num_coordinates,).
            v: Generalized velocities of shape (num_velocities,).

        Returns:
            E: Total energy (scalar).
        """
        return evaluate_energy(self, q, v, "total")

    def _total_energy(self, q: Array, v: Array) -> Array:
        """Protected primal total-energy hook for custom autodiff wrappers."""
        T = self._kinetic_energy(q, v)
        U = self._potential_energy(q)
        E = T + U
        return E

    # -----------------------------------------
    # Dynamics
    # -----------------------------------------

    def dynamics_terms(self, q: Array, v: Array) -> tuple[Array, Array, Array]:
        """Return inertia, convective force, and gravitational effort.

        Args:
            q: Configuration, shape ``(num_coordinates,)``.
            v: Generalized velocity, shape ``(num_velocities,)``.

        Returns:
            Tuple ``(M, Cv, G)`` with shapes ``(nv, nv)``, ``(nv,)``, and
            ``(nv,)``. The terms share the model's energy-consistent inertia.
        """
        return self._assemble_dynamics_terms(q, v)

    def _analytical_dynamics_terms_jvp(self, primals, tangents):
        """Select an optional dynamics-term action.

        Args:
            primals: Tuple containing the model, configuration, and velocity.
            tangents: Corresponding directions; inactive leaves are ``None``.

        Returns:
            ``None`` for autodiff. Overrides may return term values and directional derivatives.
        """
        return None

    def _analytical_forward_dynamics_jvp(self, primals, tangents):
        """Select an optional forward-dynamics action.

        Args:
            primals: Tuple containing the model, time, state, and actuation arguments.
            tangents: Corresponding directions; inactive leaves are ``None``.

        Returns:
            ``None`` for autodiff. Overrides may return state derivative and its directional derivative.
        """
        return None

    def _analytical_inverse_dynamics_jvp(self, primals, tangents):
        """Select an optional inverse-dynamics action.

        Args:
            primals: Tuple containing the model, configuration, velocity, and acceleration.
            tangents: Corresponding directions; inactive leaves are ``None``.

        Returns:
            ``None`` for autodiff. Overrides may return required effort and its directional derivative.
        """
        return None

    def _assemble_dynamics_terms(
        self, q: Array, v: Array
    ) -> tuple[Array, Array, Array]:
        """Assemble the differentiable dynamics equations.

        Args:
            q: Configuration, shape ``(num_coordinates,)``.
            v: Generalized velocity, shape ``(num_velocities,)``.

        Returns:
            Tuple ``(M, Cv, G)`` for the current fixed or floating configuration.
        """
        if self.floating_base:
            return self._assemble_floating_dynamics_terms(q, v)
        M = self.inertia_matrix(q)
        Cv = self.coriolis_matrix(q, v) @ v
        G = self.gravitational_force(q)
        return M, Cv, G

    def _prepare_inertia_solver(self, q: Array, inertia: Array):
        """Prepare reusable inertia solves for explicit dynamics derivatives.

        Args:
            q: Configuration, accepted so model families can provide spatial solvers.
            inertia: Positive-definite inertia matrix, shape (num_velocities,
                num_velocities).

        Returns:
            Callable mapping force vectors or columns to accelerations using shared
            factors.
        """
        choice = select_inertia_solver(self, backend="jax")
        if choice == "spatial":
            return self._prepare_spatial_inertia_solver(q)
        factors = _dynamics.factor_inertia(inertia)

        def dense(rhs):
            """Apply the shared dense factorization to force vectors or columns."""
            return _dynamics.solve_factored(factors, rhs)

        if choice == "dense":
            return dense
        spatial = self._prepare_spatial_inertia_solver(q)
        return lambda rhs: dispatch_inertia_solver(
            self, dense, spatial, rhs, backend="jax"
        )

    def _solve_inertia(self, inertia: Array, rhs: Array) -> Array:
        """
        Solve an active-coordinate inertia system for an acceleration vector.

        Soft-robot inertia matrices are symmetric positive definite. The CPU
        path uses a Cholesky factorization for lower latency on the small dense
        systems common in this package. Accelerators use a diagonally equilibrated
        Cholesky solve with implicit differentiation. This default implementation
        dispatches by platform without model-size heuristics.

        Args:
            inertia: Active-coordinate inertia matrix with shape
                ``(self.num_velocities, self.num_velocities)``.
            rhs: Generalized right-hand side with shape
                ``(self.num_velocities,)``.

        Returns:
            Acceleration vector satisfying ``inertia @ acceleration == rhs``,
            with shape ``(self.num_velocities,)``.
        """

        def generic(matrix: Array, vector: Array) -> Array:
            return _dynamics.solve_equilibrated_inertia(matrix, vector)

        def cholesky(matrix: Array, vector: Array) -> Array:
            symmetric = 0.5 * (matrix + matrix.T)
            factor = jnp.linalg.cholesky(symmetric)
            return cho_solve((factor, True), vector)

        return lax.platform_dependent(
            inertia,
            rhs,
            cpu=cholesky,
            cuda=generic,
            rocm=generic,
            default=generic,
        )

    def forward_dynamics(
        self, t: Array, y: Array, actuation_args: tuple | None = None
    ) -> Array:
        """
        Compute the forward dynamics of the system.

        Given the current state and actuation inputs, compute the state derivative.

        Args:
            t: Current time (scalar).
            y: State ``[q, v, auxiliary]`` with shape ``(state_size,)``.
            actuation_args: Optional tuple containing actuation inputs:
                - (u,): Control input u
                - (u, tau_ext): Control input u and external forces tau_ext

        Returns:
            State derivative ``[qdot, a, auxiliary_dot]`` with shape
            ``(state_size,)``.
        """
        del t

        q, v, auxiliary_state = self.split_state(y)

        u, tau_ext = self._actuation_inputs(actuation_args, q.dtype)

        M, Cv, G = self.dynamics_terms(q, v)
        tau_u = self.actuation_force(q, u, v=v)
        rhs = tau_u + tau_ext - Cv - G - self.passive_force(q, v)
        a = self._solve_inertia(M, rhs)

        qdot = self.configuration_derivative(q, v)
        if self.num_auxiliary_states == 0:
            return jnp.concatenate([qdot, a])
        auxiliary_dot = jnp.zeros_like(auxiliary_state)
        return jnp.concatenate([qdot, a, auxiliary_dot])

    @eqx.filter_jit
    def forward_dynamics_derivatives(
        self,
        q: Array,
        v: Array,
        a: Array,
        u: Array | None = None,
    ) -> tuple[Array, Array]:
        """
        Return acceleration Jacobians ``da/dq`` and ``da/dv``.

        The derivatives follow from the unconstrained dynamics solve:

        ``da_dq = M \\ (dtau_dq - dID_dq)``
        ``da_dv = M \\ (dtau_dv - dID_dv)``

        For a fixed-base model with identity actuation and no installed passive
        elements, ``dtau_dq = -K`` and ``dtau_dv = -D``. Other component
        laws contribute their configuration and velocity derivatives.

        Args:
            q (Array): Generalized coordinates. Shape is
                ``(self.num_coordinates,)``.
            v (Array): Active generalized velocities. Shape is
                ``(self.num_velocities,)``.
            a (Array): Active generalized accelerations. Shape is
                ``(self.num_velocities,)``.
            u (Array, optional): Actuation inputs. Shape is
                ``(self.num_actuators,)``. Defaults to a zero input.

        Returns:
            tuple[Array, Array]: Derivatives ``(da_dq, da_dv)`` with shapes
            ``(self.num_velocities, self.num_coordinates)`` and
            ``(self.num_velocities, self.num_velocities)``, respectively.
        """
        if u is None:
            u = jnp.zeros((self.num_actuators,), dtype=q.dtype)

        mass_matrix = self.inertia_matrix(q)
        return self._forward_dynamics_derivatives_with_inertia(
            q,
            v,
            a,
            u,
            mass_matrix,
        )

    @eqx.filter_jit
    def forward_dynamics_input_derivatives(
        self,
        q: Array,
        u: Array | None = None,
        v: Array | None = None,
    ) -> tuple[Array, Array]:
        """
        Return ``da/du`` and ``da/dtau_ext`` at the supplied operating point.

        Omitted controls and velocities default to zero.

        ``tau_ext`` is the direct generalized-force input used by
        ``forward_dynamics``. Its derivative is therefore ``M(q)^{-1}``.

        Args:
            q (Array): Generalized coordinates. Shape is
                ``(self.num_coordinates,)``.
            u (Array, optional): Controls at the operating point. Defaults to zero.
            v (Array, optional): Generalized velocities. Defaults to zero.

        Returns:
            tuple[Array, Array]: Derivatives ``(da_du, da_dtau_ext)``.
            Their shapes are ``(self.num_velocities, self.num_actuators)`` and
            ``(self.num_velocities, self.num_velocities)``, respectively.
        """
        mass_matrix = self.inertia_matrix(q)
        return self._forward_dynamics_input_derivatives_with_inertia(
            q, mass_matrix, u, v
        )

    @eqx.filter_jit
    def forward_dynamics_state_jacobian(
        self,
        t: Array,
        y: Array,
        actuation_args: tuple | None = None,
    ) -> Array:
        """
        Return the state Jacobian of unconstrained forward dynamics.

        The configured derivative mode selects analytical component assembly
        or differentiation of the complete dynamics. Analytical mode composes
        supported inertial and force blocks with local autodiff fallbacks.

        Args:
            t (Array): Current time. Shape is ``()``.
            y (Array): Packed state with shape ``(self.state_size,)``.
            actuation_args (tuple, optional): Tuple containing ``u`` with
                shape ``(self.num_actuators,)`` and optionally ``tau_ext``
                with shape ``(self.num_velocities,)``. Defaults to zero inputs.

        Returns:
            Array: State Jacobian with shape ``(self.state_size, self.state_size)``.
        """
        if (
            not custom_jvp_enabled()
            or not self._supports_analytical_dynamics_derivatives()
        ):
            return jacfwd(
                lambda state: self._forward_dynamics(t, state, actuation_args)
            )(y)
        q, v, _ = self.split_state(y)

        u, tau_ext = self._actuation_inputs(actuation_args, y.dtype)

        yd, mass_matrix, solve = self._forward_dynamics_with_solver(
            t,
            y,
            (u, tau_ext),
        )
        _, a, _ = self.split_state(yd)
        da_dq, da_dv = self._forward_dynamics_derivatives_with_inertia(
            q,
            v,
            a,
            u,
            mass_matrix,
            solve,
        )

        kq, kv = self._configuration_rate_jacobians(q, v)
        return jnp.block([[kq, kv], [da_dq, da_dv]])

    @eqx.filter_jit
    def forward_dynamics_jacobians(
        self,
        t: Array,
        y: Array,
        actuation_args: tuple | None = None,
    ) -> tuple[Array, Array, Array]:
        """
        Return state, actuation-input, and external-force Jacobians.

        The configured derivative mode selects analytical component assembly
        or differentiation of the complete dynamics. Analytical mode composes
        supported inertial and force blocks with local autodiff fallbacks.

        Args:
            t (Array): Current time. Shape is ``()``.
            y (Array): Packed state with shape ``(self.state_size,)``.
            actuation_args (tuple, optional): Tuple containing ``u`` with
                shape ``(self.num_actuators,)`` and optionally ``tau_ext``
                with shape ``(self.num_velocities,)``. Defaults to zero inputs.

        Returns:
            tuple[Array, Array, Array]: State, actuation-input, and external
            generalized-force Jacobians ``(dyd_dy, dyd_du, dyd_dtau_ext)``.
            Their shapes are ``(self.state_size, self.state_size)``,
            ``(self.state_size, self.num_actuators)``, and
            ``(self.state_size, self.num_velocities)``, respectively.
        """
        if (
            not custom_jvp_enabled()
            or not self._supports_analytical_dynamics_derivatives()
        ):
            u, tau_ext = self._actuation_inputs(actuation_args, y.dtype)
            return jacfwd(
                lambda state, control, force: self._forward_dynamics(
                    t, state, (control, force)
                ),
                argnums=(0, 1, 2),
            )(y, u, tau_ext)
        q, v, _ = self.split_state(y)

        u, tau_ext = self._actuation_inputs(actuation_args, y.dtype)

        yd, mass_matrix, solve = self._forward_dynamics_with_solver(
            t,
            y,
            (u, tau_ext),
        )
        _, a, _ = self.split_state(yd)
        force_q, force_v, force_u = self._applied_force_jacobians(q, v, u)
        da_dq, da_dv = self._forward_dynamics_derivatives_with_inertia(
            q,
            v,
            a,
            u,
            mass_matrix,
            solve,
            force_jacobians=(force_q, force_v),
        )
        da_du, da_dtau_ext = self._forward_dynamics_input_derivatives_with_inertia(
            q, mass_matrix, u, v, solve, force_input_jacobian=force_u
        )

        kq, kv = self._configuration_rate_jacobians(q, v)
        state = jnp.block([[kq, kv], [da_dq, da_dv]])
        return (
            state,
            jnp.concatenate((jnp.zeros((q.size, u.size), dtype=q.dtype), da_du)),
            jnp.concatenate((jnp.zeros((q.size, v.size), dtype=q.dtype), da_dtau_ext)),
        )

    def _supports_analytical_dynamics_derivatives(self) -> bool:
        """Check whether inertia and force Jacobians can be combined for dynamics.

        Returns:
            Whether this model supplies inertia derivative and state-layout hooks.
        """
        return False

    def _forward_dynamics_with_solver(self, t, y, actuation_args=None):
        """Evaluate forward dynamics and retain a solver for explicit Jacobians.

        Args:
            t: Integration time.
            y: Packed configuration and generalized velocity.
            actuation_args: Optional control and external-effort tuple.

        Returns:
            State derivative, inertia matrix, and a reusable inertia solver.
        """
        del t

        # Split the state vector into configuration and velocity
        q, v, auxiliary = self.split_state(y)

        u, tau_ext = self._actuation_inputs(actuation_args, y.dtype)

        B, Cv, G = self._assemble_dynamics_terms(q, v)
        tau_u = self._actuation_force(q, u, v)

        rhs = tau_u + tau_ext - Cv - G - self.passive_force(q, v)

        solve = self._prepare_inertia_solver(q, B)
        a = solve(rhs)

        yd = self.pack_state(
            self.configuration_derivative(q, v), a, jnp.zeros_like(auxiliary)
        )

        return yd, B, solve

    def _actuation_inputs(self, args: tuple | None, dtype) -> tuple[Array, Array]:
        """Normalize optional controls and external generalized effort.

        Args:
            args: ``None``, ``(u,)``, or ``(u, external)``; each input may be ``None``.
            dtype: Array dtype for omitted inputs.

        Returns:
            Control and external-effort arrays, with omitted inputs replaced by zeros.
        """
        if args is not None and len(args) not in (1, 2):
            raise ValueError("actuation_args must be a tuple of length 1 or 2.")
        u = None if args is None else args[0]
        external = args[1] if args is not None and len(args) == 2 else None
        return (
            jnp.zeros((self.num_actuators,), dtype=dtype) if u is None else u,
            jnp.zeros((self.num_velocities,), dtype=dtype)
            if external is None
            else external,
        )

    def _inertial_force_jacobians(self, q: Array, v: Array, acceleration: Array):
        """Return state derivatives of inertial effort at fixed acceleration.

        Args:
            q: Configuration, shape ``(nq,)``.
            v: Generalized velocity, shape ``(nv,)``.
            acceleration: Fixed generalized acceleration, shape ``(nv,)``.

        Returns:
            Configuration and velocity Jacobians of ``M @ acceleration + Cv + G``,
            with shapes ``(nv, nq)`` and ``(nv, nv)``.
        """

        def effort(q, v):
            mass, bias, gravity = self._assemble_dynamics_terms(q, v)
            return mass @ acceleration + bias + gravity

        return jacfwd(effort, argnums=(0, 1))(q, v)

    def _forward_dynamics_derivatives_with_inertia(
        self,
        q: Array,
        v: Array,
        a: Array,
        u: Array,
        mass_matrix: Array,
        solve=None,
        force_jacobians=None,
    ) -> tuple[Array, Array]:
        """Compute acceleration state derivatives using a shared inertia solver.

        Args:
            q: Configuration, shape ``(num_coordinates,)``.
            v: Generalized velocity, shape ``(num_velocities,)``.
            a: Generalized acceleration, shape ``(num_velocities,)``.
            u: Actuator controls, shape ``(num_actuators,)``.
            mass_matrix: Inertia matrix, shape ``(nv, nv)``.
            solve: Optional previously prepared inertia solver.
            force_jacobians: Optional precomputed net-force configuration and
                velocity Jacobians, each with ``nv`` rows.

        Returns:
            Configuration and velocity Jacobians of acceleration, with shapes
            ``(nv, nq)`` and ``(nv, nv)``.
        """
        if custom_jvp_enabled():
            dID_dq, dID_dv = self._inertial_force_jacobians(q, v, a)
        else:
            dID_dq, dID_dv = SoftRobot._inertial_force_jacobians(self, q, v, a)

        if force_jacobians is None:
            force_jacobians = self._applied_force_jacobians(q, v, u)[:2]
        dtau_dq, dtau_dv = force_jacobians

        solve = self._prepare_inertia_solver(q, mass_matrix) if solve is None else solve
        derivatives = solve(
            jnp.concatenate((dtau_dq - dID_dq, dtau_dv - dID_dv), axis=1)
        )
        return derivatives[:, : q.size], derivatives[:, q.size :]

    def _forward_dynamics_input_derivatives_with_inertia(
        self,
        q: Array,
        mass_matrix: Array,
        u: Array | None = None,
        v: Array | None = None,
        solve=None,
        force_input_jacobian=None,
    ) -> tuple[Array, Array]:
        """Compute acceleration input derivatives using a shared inertia solver.

        Args:
            q: Configuration, shape ``(num_coordinates,)``.
            mass_matrix: Inertia matrix, shape ``(nv, nv)``.
            u: Optional controls; defaults to zero.
            v: Optional velocity; defaults to zero.
            solve: Optional previously prepared inertia solver.
            force_input_jacobian: Optional actuator input Jacobian with shape
                ``(nv, num_actuators)``.

        Returns:
            Acceleration Jacobians with respect to controls and external generalized effort.
        """
        if force_input_jacobian is None:
            u = jnp.zeros((self.num_actuators,), dtype=q.dtype) if u is None else u
            v = jnp.zeros((self.num_velocities,), dtype=q.dtype) if v is None else v
            force_input_jacobian = self.actuation_force_jacobians(q, v, u)[2]
        solve = self._prepare_inertia_solver(q, mass_matrix) if solve is None else solve
        derivatives = solve(
            jnp.concatenate(
                (
                    force_input_jacobian,
                    jnp.eye(self.num_velocities, dtype=q.dtype),
                ),
                axis=1,
            ),
        )
        return derivatives[:, : self.num_actuators], derivatives[
            :, self.num_actuators :
        ]

    def _applied_force_jacobians(self, q: Array, v: Array, u: Array):
        """Assemble net force Jacobians with analytical component dispatch.

        Args:
            q: Configuration, shape ``(nq,)``.
            v: Generalized velocity, shape ``(nv,)``.
            u: Ordered controls, shape ``(num_actuators,)``.

        Returns:
            Configuration, velocity, and input Jacobians of actuation minus
            required passive effort. Their shapes are ``(nv, nq)``,
            ``(nv, nv)``, and ``(nv, num_actuators)``. The configured derivative mode applies to every component.
        """
        aq, av, au = self.actuation_force_jacobians(q, v, u)
        pq, pv = self.passive_force_jacobians(q, v)
        return aq - pq, av - pv, au

    def _applied_force(self, q: Array, v: Array, u: Array, external: Array) -> Array:
        """Assemble the net applied generalized force.

        Args:
            q: Configuration, shape ``(num_coordinates,)``.
            v: Generalized velocity, shape ``(num_velocities,)``.
            u: Actuator controls, shape ``(num_actuators,)``.
            external: External generalized effort, shape ``(num_velocities,)``.

        Returns:
            Actuation plus external effort minus passive effort, shape ``(nv,)``.
        """
        return self._actuation_force(q, u, v) + external - self.passive_force(q, v)

    def _forward_dynamics(self, t: Array, y: Array, actuation_args=None) -> Array:
        """Evaluate the selected JAX solver for derivatives and internal calls.

        Args:
            t: Integration time.
            y: Packed state.
            actuation_args: Optional control and external-effort tuple.

        Returns:
            Packed state derivative from the configured solver.
        """
        return dispatch_inertia_solver(
            self,
            lambda state: self._dense_forward_dynamics(t, state, actuation_args),
            lambda state: self._forward_dynamics_with_spatial_inertia_solver(
                t, state, actuation_args
            ),
            y,
            backend="jax",
        )

    def _dense_forward_dynamics(
        self, t: Array, y: Array, actuation_args: tuple | None = None
    ) -> Array:
        """Assemble the differentiable dense forward-dynamics equations.

        Args:
            t: Current time, accepted for integration compatibility.
            y: Packed configuration, velocity, and auxiliary state.
            actuation_args: Optional ``(u,)`` or ``(u, external)`` tuple.

        Returns:
            Packed state derivative with zero auxiliary-state derivatives.
        """
        del t
        q, v, auxiliary = self.split_state(y)
        u, external = self._actuation_inputs(actuation_args, y.dtype)
        mass, convective, gravity = self._assemble_dynamics_terms(q, v)
        acceleration = self._solve_inertia(
            mass, self._applied_force(q, v, u, external) - convective - gravity
        )
        return self.pack_state(
            self.configuration_derivative(q, v),
            acceleration,
            jnp.zeros_like(auxiliary),
        )

    def inverse_dynamics(self, q: Array, v: Array, a: Array) -> Array:
        """Return generalized effort required for the requested acceleration.

        Args:
            q: Configuration, shape ``(num_coordinates,)``.
            v: Generalized velocity, shape ``(num_velocities,)``.
            a: Generalized acceleration, shape ``(num_velocities,)``.

        Returns:
            Effort ``M @ a + Cv + G + passive_force(q, v)``, shape
            ``(num_velocities,)``. Subtract external applied effort before allocating
            actuator controls. State, acceleration, and model parameters are differentiable.
        """
        return evaluate_inverse_dynamics(self, q, v, a)

    def _inverse_dynamics(self, q: Array, v: Array, a: Array) -> Array:
        """Assemble the effort required for the requested acceleration.

        Args:
            q: Configuration, shape ``(num_coordinates,)``.
            v: Generalized velocity, shape ``(num_velocities,)``.
            a: Generalized acceleration, shape ``(num_velocities,)``.

        Returns:
            Generalized effort ``M @ a + Cv + G + passive_force(q, v)``,
            shape ``(num_velocities,)``.
        """
        mass, convective, gravity = self._assemble_dynamics_terms(q, v)
        return mass @ a + convective + gravity + self.passive_force(q, v)

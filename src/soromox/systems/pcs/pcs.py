__all__ = ["PCS"]


from typing import Any, Self

import equinox as eqx
from jax import Array, jvp, lax, tree_util, vmap
from jax import numpy as jnp

from soromox.actuation.core import Actuator, PassiveElement
from soromox.actuation.friction import (
    ThreadlikeFriction,
    integrate_accumulated_turn,
    threadlike_constant_strain_turn_rate,
    threadlike_tangent,
    threadlike_turning_angle,
)
from soromox.actuation.threadlike import (
    BaseThreadlikeRoutingParams,
    ThreadlikeRouting,
)
from soromox.execution import (
    DEFAULT_PCS_BLOCK_DIM,
    PCS_ACTUATION,
    PCS_DYNAMICS,
    PCS_KINEMATICS,
    ExecutionBackend,
    InertiaSolver,
    PCSBackendParams,
    dispatch_actuation_force,
    dispatch_actuation_matrix,
    dispatch_dynamics_terms,
    dispatch_kinematics,
    dispatch_kinematics_abscissa_batched,
    evaluate_forward_dynamics,
)
from soromox.execution.transforms import evaluate_dynamics_terms
from soromox.systems import _inertia_derivatives
from soromox.systems.components import (
    ContinuumLinkParams,
    CrossSectionGeometry,
    CrossSectionParams,
    IsotropicMaterialParams,
    LinkSpec,
    RodConstitutiveLaw,
)
from soromox.systems.components.inertia import (
    has_custom_inertia,
    mass_first_moment,
    spatial_mass_action,
    weighted_inertias,
)
from soromox.systems.components.materials import sectional_material_operators
from soromox.systems.pcs import _derivatives, _spatial
from soromox.systems.pcs.kinematics import constant_strain_segment_kinematics
from soromox.systems.pcs.params import PCSParams
from soromox.systems.pcs.structures import PCSStructure, strain_mask
from soromox.systems.soft_robot import SoftRobot
from soromox.utils.array_math import blk_diag
from soromox.utils.dof import build_active_dof_basis
from soromox.utils.geometry import poses
from soromox.utils.integration import (
    gauss_quadrature,
    scale_gaussian_quadrature,
    scale_interior_gaussian_quadrature,
)
from soromox.utils.lie_algebra import se3, so3
from soromox.utils.lie_algebra.constant_strain import se3 as constant_strain_se3
from soromox.utils.motion_subspace import (
    motion_subspace_with_derivatives,
    motion_subspace_wrench_jacobian,
)
from soromox.utils.numerics import safe_divide, safe_norm, safe_normalize


class PCS(SoftRobot):
    """
    Piecewise Constant Strain (PCS) model for 3D soft continuum robots.

    This class implements the geometric and dynamic modeling of a 3D soft robot
    using the Cosserat rod theory and piecewise constant strain assumption.
    It supports computation of forward kinematics, Jacobians, dynamical matrices.

    Attributes:
        num_segments: Number of segments (constant strain sections) along the robot.
        num_actuators: Number of actuators (control inputs) for the robot.
        g0: Initial pose of the robot base as an SE(3) transformation matrix.
        g: Gravitational acceleration vector (embedded in a 6D vector).
            [0, 0, 0, g_x, g_y, g_z]
        L, r, E, G, rho: Physical properties of each segment. ``r`` is the
            radius of the assumed solid circular cross-section.
        num_active_strains: Number of active strain components.
        num_strains: Total number of strain components (6 * num_segments).
        B_xi: Basis matrix for projecting active strains (6 * num_segments, num_active_strains).
        scale_rotational_basis_by_length: If True, rotational strain-basis rows
            are divided by their segment length.
        xi_ref: Reference strain (reference configuration) of the robot.
        num_gauss_points: Requested nonzero Gauss-Legendre quadrature nodes.
        num_integration_points: Stored integration nodes, including zero-weight endpoints.
        integration_points, integration_weights: Quadrature nodes and weights.
        backend_params: Optional tuning parameters for the PCS execution
            backend. The default uses 192 threads per spatial Warp block.

    Notes:
    -----
    - The material-frame local x-axis is the rod's longitudinal axis (the
      undeformed backbone tangent). This convention is independent of the base
      pose, which may orient the local x-axis arbitrarily in the inertial frame.
    - The strain vector is composed of 6 components per segment:
      [kappa_x, kappa_y, kappa_z, sigma_x, sigma_y, sigma_z]. The default
      straight, unstretched reference strain is [0, 0, 0, 1, 0, 0]. Thus,
      kappa_x is torsion about the longitudinal axis, kappa_y and kappa_z are
      bending strains, sigma_x is axial stretch, and sigma_y and sigma_z are
      transverse shear strains.
    - Every segment is assumed to have a solid circular cross-section. Its
      radius determines the area and second moments used by the mass, material
      damping, and stiffness matrices.
    - ``material_damping_coefficient`` is a viscosity-like modulus in Pa*s
      (N*s/m^2). The assembled damping matrix also contains section geometry
      and segment-length factors, so its entries do not share one blanket unit.

    References:
        Renda, F., Boyer, F., Dias, J., & Seneviratne, L. (2018). Discrete Cosserat
        Approach for Multisection Soft Manipulator Dynamics. IEEE Transactions on
        Robotics, 34(6), 1518-1533.

    """

    params: PCSParams

    # Robot parameters
    g0: Array  # Initial position and orientation of the rod
    g: Array  # Gravitational acceleration vector

    L: Array  # Length of the segments
    L_cum: Array  # Cumulative length of the segments
    r: Array  # Radius of the segments
    rho: Array

    num_segments: int = eqx.field(static=True)
    num_gauss_points: int = eqx.field(static=True)
    num_integration_points: int = eqx.field(static=True)
    num_strains: int = eqx.field(static=True)  # Number of strains (6 * num_segments)
    _segment_dof_ends: tuple[int, ...] = eqx.field(static=True)
    scale_rotational_basis_by_length: bool = eqx.field(static=True)
    backend: ExecutionBackend = eqx.field(static=True)
    backend_params: PCSBackendParams = eqx.field(static=True)

    xi_ref: Array  # Reference configuration strain
    B_xi_unscaled: Array  # Unscaled strain basis matrix
    B_xi: Array  # Strain basis matrix
    num_active_strains: Array  # Number of selected strains

    integration_points: Array
    integration_weights: Array
    M_segments: Array  # Cached per-segment mass matrices
    K_full: Array  # Cached full stiffness matrix
    K_active: Array  # Cached active-coordinate stiffness matrix
    D_full: Array  # Cached full damping matrix
    D_active: Array  # Cached active-coordinate damping matrix
    young_stiffness_operator: Array
    shear_stiffness_operator: Array
    material_damping_operator: Array
    active_strain_indices: Array
    active_strain_scales: Array
    active_dof_ends: Array
    dynamics_local_points: Array
    weighted_inertias: Array
    weighted_mass_diagonals: Array
    inertia_upper_rows: Array
    inertia_upper_columns: Array
    gravity_base: Array

    @staticmethod
    def params_from_links(
        links: list[LinkSpec] | tuple[LinkSpec, ...],
        *,
        gravity: Array | None = None,
    ) -> PCSParams:
        """Build spatial PCS parameters from shared link specifications.

        Args:
            links: Non-empty sequence of constant, circular link
                specifications. Physical ``material`` laws are projected once into
                constant matrices. Each reference strain must have shape ``(6,)``.
            gravity: Optional world-frame gravity vector with shape ``(3,)``.

        Returns:
            Validated :class:`PCSParams` with canonical per-link stiffness and
            damping arrays of shape ``(num_links, 6, 6)``.

        Raises:
            ValueError: If no links are supplied; a link is not constant and
                circular; a reference strain has the wrong shape; a material
                source is incomplete; or an explicit matrix is not ``(6, 6)``.
        """
        if not links:
            raise ValueError("PCS requires at least one link.")
        specs = tuple(links)
        for index, spec in enumerate(specs):
            if spec.hollow:
                raise ValueError("Hollow LinkSpec sections require GVS.")
            if spec.material is None and spec.constitutive_law != RodConstitutiveLaw():
                raise ValueError(
                    "Non-default rod constitutive laws currently require GVS."
                )
            if spec.cross_section_geometry != CrossSectionGeometry.CIRCULAR:
                raise ValueError(f"PCS link {index} must have a circular section.")
            if spec.cross_section_profile_types != ("constant",):
                raise ValueError(f"PCS link {index} must have a constant radius.")
            if jnp.asarray(spec.reference_strain).shape != (6,):
                raise ValueError(
                    f"PCS link {index} reference_strain must have shape (6,)."
                )

        length = jnp.asarray([spec.length for spec in specs])
        density = jnp.asarray([spec.density for spec in specs])
        radius = jnp.asarray([spec.cross_section_coefficients[0] for spec in specs])
        reference_strain = jnp.asarray(
            [spec.reference_strain for spec in specs], dtype=float
        )
        area = jnp.pi * radius**2
        transverse = jnp.pi * radius**4 / 4.0
        polar = 2.0 * transverse
        young_operator = length[:, None, None] * vmap(jnp.diag)(
            jnp.stack(
                [
                    jnp.zeros_like(length),
                    transverse,
                    transverse,
                    area,
                    jnp.zeros_like(length),
                    jnp.zeros_like(length),
                ],
                axis=1,
            )
        )
        shear_operator = length[:, None, None] * vmap(jnp.diag)(
            jnp.stack(
                [
                    polar,
                    jnp.zeros_like(length),
                    jnp.zeros_like(length),
                    jnp.zeros_like(length),
                    area,
                    area,
                ],
                axis=1,
            )
        )
        damping_operator = length[:, None, None] * vmap(jnp.diag)(
            jnp.stack(
                [polar, 3.0 * transverse, 3.0 * transverse, 3.0 * area, area, area],
                axis=1,
            )
        )

        stiffness_items = []
        damping_items = []
        for index, spec in enumerate(specs):
            if spec.material is not None:
                elastic, viscous = sectional_material_operators(
                    spec.material,
                    spec.cross_section_geometry,
                    jnp.asarray(spec.cross_section_coefficients),
                    None,
                    spec.constitutive_law,
                )
                stiffness_items.append(spec.length * elastic)
                damping_items.append(spec.length * viscous)
                continue
            if spec.stiffness is not None:
                stiffness = jnp.asarray(spec.stiffness)
                if stiffness.shape != (6, 6):
                    raise ValueError(
                        f"PCS link {index} stiffness must have shape (6, 6)."
                    )
            else:
                stiffness = (
                    spec.young_modulus * young_operator[index]
                    + spec._resolved_shear_modulus() * shear_operator[index]
                )
            if spec.damping is not None:
                damping = jnp.asarray(spec.damping)
                if damping.shape != (6, 6):
                    raise ValueError(
                        f"PCS link {index} damping must have shape (6, 6)."
                    )
            elif spec.material_damping_coefficient is not None:
                damping = spec.material_damping_coefficient * damping_operator[index]
            else:
                damping = jnp.zeros_like(damping_operator[index])
            stiffness_items.append(stiffness)
            damping_items.append(damping)

        return PCSParams(
            gravity=gravity,
            link=ContinuumLinkParams(
                length=length,
                density=density,
                reference_strain=reference_strain,
                cross_section=CrossSectionParams(coefficients=radius[:, None]),
                stiffness=jnp.stack(stiffness_items),
                damping=jnp.stack(damping_items),
            ),
        )

    @classmethod
    def from_links(
        cls,
        links: list[LinkSpec] | tuple[LinkSpec, ...],
        *,
        structure: PCSStructure | None = None,
        gravity: Array | None = None,
        base_pose: Array | None = None,
        **kwargs: Any,
    ) -> "PCS":
        """Construct a spatial PCS model from shared link specifications.

        Args:
            links: Non-empty sequence of constant, circular link
                specifications.
            structure: Optional static PCS quadrature, strain-selection, and
                rotational-scaling configuration. Defaults to
                :class:`PCSStructure`.
            gravity: Optional world-frame gravity vector with shape ``(3,)``.
            base_pose: Optional base translation and unit quaternion with shape
                ``(7,)``.
            **kwargs: Additional keyword arguments forwarded to the PCS
                constructor, including ``inertia_solver``, ``backend``, actuators,
                or passive elements. See ``with_inertia_solver``
                for solver choices and device routing.

        Returns:
            A fully initialized spatial PCS model.

        Raises:
            TypeError: If a structure or constructor argument has an invalid
                type.
            ValueError: If a link specification, static structure, parameter
                array, or attached component is invalid.
        """
        return cls(
            params=cls.params_from_links(links, gravity=gravity),
            structure=structure,
            base_pose=base_pose,
            **kwargs,
        )

    def __init__(
        self,
        params: PCSParams,
        structure: PCSStructure | None = None,
        actuators: Actuator | tuple[Actuator, ...] | None = None,
        passive_elements: PassiveElement | tuple[PassiveElement, ...] | None = (),
        backend: ExecutionBackend = "auto",
        backend_params: PCSBackendParams | None = None,
        base_pose: Array | None = None,
        floating_base: bool = False,
        inertia_solver: InertiaSolver = "auto",
        **kwargs: Any,
    ):
        """Initialize a spatial PCS model from typed parameters.

        Args:
            params: Canonical dynamic link, gravity, and base-pose parameters.
            structure: Optional static quadrature, active-strain, and
                rotational-scaling configuration.
            actuators: Optional actuator or tuple of actuators attached to the
                model.
            passive_elements: Optional passive element or tuple of passive
                elements. Pass ``None`` or an empty tuple to disable them.
            backend: Preferred execution backend for accelerated methods.
                ``"auto"`` uses Warp for supported GPU operations and JAX
                otherwise; ``"jax"`` selects JAX; ``"warp"`` requires supported
                Warp execution. JAX array placement selects the device, and
                derivative transformations use JAX.
            backend_params: Optional tuning parameters for accelerated PCS
                execution. Defaults to a 192-thread persistent Warp block.
            base_pose: Fixed base pose as translation and orientation; omitted for a floating base.
            floating_base: Whether base pose and velocity are included in the runtime state.
            inertia_solver: Static implementation of the inertia equation within
                forward dynamics. ``"auto"`` uses spatial block elimination on
                CPU with JAX/auto and dense factorization on accelerators or with
                explicit Warp. ``"dense"`` forces the dense inertia solve;
                ``"spatial"`` forces JAX spatial elimination on CPU or GPU.
                Applies to forward evaluation and its derivatives. See
                ``with_inertia_solver`` for supported combinations.
            **kwargs: Additional keyword arguments forwarded to
                :class:`BaseContinuumSoftRobot`.

        Raises:
            TypeError: If ``params``, a structure field, or an attached
                component has an invalid type.
            ValueError: If parameter shapes or values, the structure, or an
                attached component are invalid.

        Returns:
            None. Initializes the instance and validates its static layout.
        """
        if not isinstance(params, PCSParams):
            raise TypeError("params must be a PCSParams instance.")
        params.validate()
        if backend not in ("auto", "jax", "warp"):
            raise ValueError(
                f"backend must be one of 'auto', 'jax', or 'warp', got {backend!r}."
            )
        resolved_base_pose = None if floating_base else base_pose
        super().__init__(
            base_pose=resolved_base_pose,
            floating_base=floating_base,
            inertia_solver=inertia_solver,
            **kwargs,
        )
        if structure is None:
            structure = PCSStructure()
        self.params = params
        self.backend = backend
        if backend_params is None:
            backend_params = PCSBackendParams(warp_block_dim=DEFAULT_PCS_BLOCK_DIM)
        if not isinstance(backend_params, PCSBackendParams):
            raise TypeError("backend_params must be a PCSBackendParams instance.")
        self.backend_params = backend_params
        self.scale_rotational_basis_by_length = bool(
            structure.scale_rotational_basis_by_length
        )

        # Number of segments
        num_segments = int(params.link.length.shape[0])
        if num_segments < 1:
            raise ValueError(f"num_segments must be at least 1, got {num_segments}")
        self.num_segments = num_segments

        num_strains = 6 * num_segments
        self.num_strains = num_strains

        # ================================================================
        # Robot parameters
        self._set_params(params)

        # ================================================================
        # Integration grid
        num_gauss_points = structure.num_gauss_points
        if not isinstance(num_gauss_points, int):
            raise TypeError(
                f"num_gauss_points must be an integer, got {type(num_gauss_points).__name__}"
            )
        if num_gauss_points < 1:
            raise ValueError(
                f"num_gauss_points must be at least 1, got {num_gauss_points}"
            )
        integration_points, integration_weights, num_integration_points = (
            gauss_quadrature(num_gauss_points, a=jnp.array(0.0), b=jnp.array(1.0))
        )
        self.integration_points = integration_points
        self.integration_weights = integration_weights
        self.num_gauss_points = num_gauss_points
        self.num_integration_points = num_integration_points

        # ================================================================
        # Strain basis matrix
        selector = strain_mask(
            structure.strain_components, self.num_segments, planar=False
        )
        self.B_xi_unscaled = build_active_dof_basis(selector)
        self.B_xi = self._scaled_strain_basis(self.B_xi_unscaled)

        self.num_active_strains = jnp.sum(selector)
        self.num_internal_dofs = int(self.num_active_strains.item())
        active_dofs_per_segment = jnp.sum(
            selector.reshape(self.num_segments, 6), axis=1
        )
        self._segment_dof_ends = tuple(
            int(value) for value in jnp.cumsum(active_dofs_per_segment).tolist()
        )

        reference_strain = jnp.asarray(params.link.reference_strain, dtype=jnp.float64)
        if reference_strain.size != num_strains:
            raise ValueError(
                "reference_strain must have "
                f"{num_strains} elements, got {reference_strain.size}."
            )
        self.xi_ref = reference_strain.reshape(num_strains)

        self._configure_actuation(actuators, passive_elements)

        self.precompute()

    @property
    def is_planar(self) -> bool:
        """Return whether the system is planar.

        Returns:
            Always ``False`` because spatial PCS uses SE(3) kinematics.
        """
        return False

    @property
    def segment_length(self) -> Array:
        """Return the per-segment backbone lengths.

        Returns:
            Array with shape ``(num_segments,)``.
        """
        return jnp.asarray(self.L)

    def _strain_basis_scaling_vector(self) -> Array:
        """Return per-strain coordinate scaling for the constant strain basis."""
        return jnp.stack(
            [
                1.0 / self.L,
                1.0 / self.L,
                1.0 / self.L,
                jnp.ones_like(self.L),
                jnp.ones_like(self.L),
                jnp.ones_like(self.L),
            ],
            axis=1,
        ).reshape(self.num_strains)

    def _scaled_strain_basis(self, B_xi: Array) -> Array:
        """Apply optional length normalization to rotational strain coordinates."""
        if self.scale_rotational_basis_by_length:
            return self._strain_basis_scaling_vector()[:, None] * B_xi
        return B_xi

    def cross_section_geometry(
        self, q: Array, s: Array
    ) -> tuple[Array, Array, Array | None]:
        """Evaluate the circular cross-section at a backbone coordinate.

        Args:
            q: Generalized coordinates. PCS cross-section geometry is
                configuration-independent, but ``q`` is accepted for the common
                continuum-robot interface.
            s: Scalar global backbone coordinate.

        Returns:
            Tuple containing the circular :class:`CrossSectionGeometry` tag,
            a one-element array with the segment radius, and ``None`` for the
            solid section's inner dimensions.

        Raises:
            ValueError: If ``s`` cannot be assigned to a segment.
        """
        segment_idx, _ = self.classify_segment(s)
        radius = jnp.asarray(self.r)[segment_idx]
        tag = jnp.asarray(CrossSectionGeometry.CIRCULAR, dtype=jnp.int32)
        return (tag, jnp.array([radius]), None)

    def _set_params(self, params: PCSParams) -> None:
        """Set cached runtime arrays from typed parameters."""
        # Initial position and orientation angle
        p0 = self._kinematic_base_pose
        p0 = jnp.asarray(p0, dtype=jnp.float64)
        if p0.size != 7:
            raise ValueError(f"base_pose must have shape (7,), got {p0.size}")
        self.g0 = poses.quaternion_pose_to_transform(p0)

        # Gravitational acceleration vector
        g = params.gravity
        g = jnp.asarray(g, dtype=jnp.float64)
        if g.size != 3:
            raise ValueError(f"gravity must be a vector of shape (3,), got {g.size}")
        self.g = jnp.concatenate(
            [jnp.zeros(3), g]
        )  # Add zeros for the orientation angles

        # Lengths of the segments
        L = params.link.length
        L = jnp.asarray(L, dtype=jnp.float64)
        if L.shape != (self.num_segments,):
            raise ValueError(
                f"length must have shape ({self.num_segments},), got {L.shape}"
            )
        self.L = L

        L_cum = jnp.cumsum(jnp.concatenate([jnp.zeros(1), self.L]))
        self.L_cum = L_cum

        # Radius of the segments
        r = jnp.asarray(params.link.cross_section.coefficients[:, 0], dtype=jnp.float64)
        self.r = r

        # Densities of the segments
        rho = params.link.density
        rho = jnp.asarray(rho, dtype=jnp.float64)
        if rho.shape != (self.num_segments,):
            raise ValueError(
                f"density must have shape ({self.num_segments},), got {rho.shape}"
            )
        self.rho = rho

    def _compute_damping_full_matrix(self) -> Array:
        """Assemble canonical per-link generalized damping blocks."""
        return blk_diag(self._current_body_params().link.damping)

    def _current_body_params(self) -> PCSParams:
        """Return the PCS body params, including for typed actuated wrappers."""
        if isinstance(self.params, PCSParams):
            return self.params
        body = getattr(self.params, "body", None)
        if isinstance(body, PCSParams):
            return body
        raise TypeError("model params do not contain PCSParams body fields.")

    def _with_pcs_params(
        self, params: PCSParams, stored_params: Any | None = None
    ) -> "PCS":
        """Return a copy with PCS body caches refreshed from typed parameters."""
        current_params = self._current_body_params()
        if not isinstance(params, PCSParams):
            raise TypeError("params must be a PCSParams instance.")
        params.validate_for_update()
        if params.link.length.shape != current_params.link.length.shape:
            raise ValueError(
                "length shape changes the model structure; construct a new PCS."
            )
        if (
            params.link.reference_strain.shape
            != current_params.link.reference_strain.shape
        ):
            raise ValueError(
                "reference_strain shape changes the model structure; construct a new PCS."
            )

        gravity = jnp.asarray(params.gravity, dtype=jnp.float64)
        segment_lengths = jnp.asarray(params.link.length, dtype=jnp.float64)
        radius = jnp.asarray(
            params.link.cross_section.coefficients[:, 0], dtype=jnp.float64
        )
        density = jnp.asarray(params.link.density, dtype=jnp.float64)
        reference_strain = jnp.asarray(params.link.reference_strain, dtype=jnp.float64)

        updated_self = eqx.tree_at(
            lambda m: (
                m.params,
                m.g0,
                m.g,
                m.L,
                m.L_cum,
                m.r,
                m.rho,
                m.xi_ref,
            ),
            self,
            (
                params if stored_params is None else stored_params,
                poses.quaternion_pose_to_transform(self._kinematic_base_pose),
                jnp.concatenate([jnp.zeros(3, dtype=gravity.dtype), gravity]),
                segment_lengths,
                jnp.cumsum(
                    jnp.concatenate(
                        [jnp.zeros(1, dtype=segment_lengths.dtype), segment_lengths]
                    )
                ),
                radius,
                density,
                reference_strain.reshape(self.num_strains),
            ),
        )
        return updated_self._with_refreshed_precomputed_matrices()

    def with_params(self, params: PCSParams) -> "PCS":
        """Return a model copy using a complete parameter PyTree.

        Args:
            params: Complete replacement parameters with the same number of
                segments and reference-strain layout as this model.

        Returns:
            A new PCS model with refreshed geometry, mass, material-response,
            stiffness, and damping caches. The original model is unchanged.

        Raises:
            TypeError: If ``params`` is not a :class:`PCSParams`.
            ValueError: If the replacement is invalid or changes the static
                segment or strain layout.
        """
        return self._with_pcs_params(params)

    def update_params(self, **updates: Any) -> "PCS":
        """Return a copy with selected top-level parameter fields replaced.

        Args:
            **updates: Fields of :class:`PCSParams` to replace, typically
                ``link`` or ``gravity``.

        Returns:
            A new validated PCS model containing the replacements.

        Raises:
            TypeError: If an unknown field is supplied or a replacement has an
                invalid type.
            ValueError: If the result is invalid or changes the static segment
                or strain layout.
        """
        if (
            "link" in updates
            and jnp.asarray(updates["link"].length).shape
            != self.params.link.length.shape
        ):
            raise ValueError(
                "length shape changes the model structure; construct a new PCS."
            )
        if (
            "link" in updates
            and jnp.asarray(updates["link"].reference_strain).shape
            != self.params.link.reference_strain.shape
        ):
            raise ValueError(
                "reference_strain shape changes the model structure; construct a new PCS."
            )
        return self.with_params(self.params.replace(**updates))

    def update_link_params(self, **updates: Any) -> "PCS":
        """Return a copy with selected continuum-link fields replaced.

        Args:
            **updates: Fields of :class:`ContinuumLinkParams` to replace, such
                as ``length``, ``density``, ``reference_strain``,
                ``cross_section``, ``stiffness``, or ``damping``.

        Returns:
            A new validated PCS model with refreshed dependent caches.

        Raises:
            TypeError: If an unknown link field is supplied.
            ValueError: If a replacement is invalid or changes the static
                segment or strain layout.
        """
        return self.with_params(
            self.params.replace(link=self.params.link.replace(**updates))
        )

    def link_matrices_from_material(
        self, material: IsotropicMaterialParams
    ) -> tuple[Array, Array]:
        """Map isotropic material variables to canonical PCS link matrices.

        Args:
            material: Scalar or per-segment Young's modulus, either shear
                modulus or Poisson's ratio, and optional material damping
                coefficient. Scalars are broadcast over all segments.

        Returns:
            A tuple ``(stiffness, damping)`` whose arrays both have shape
            ``(num_segments, 6, 6)``.

        Raises:
            ValueError: If a material field is not scalar or does not have
                shape ``(num_segments,)``.
        """
        material = material.broadcast(self.num_segments)
        shear_modulus = material._resolved_shear_modulus()
        stiffness = (
            material.young_modulus[:, None, None] * self.young_stiffness_operator
            + shear_modulus[:, None, None] * self.shear_stiffness_operator
        )
        if material.material_damping_coefficient is None:
            damping = jnp.zeros_like(self.material_damping_operator)
        else:
            damping = (
                material.material_damping_coefficient[:, None, None]
                * self.material_damping_operator
            )
        return stiffness, damping

    def with_isotropic_material(self, material: IsotropicMaterialParams) -> Self:
        """Return a copy whose link matrices are built from isotropic material.

        The supplied material PyTree remains caller-owned and is not stored on
        the model.

        Args:
            material: Scalar or per-segment isotropic material variables.

        Returns:
            A new PCS model containing the generated canonical link stiffness
            and damping matrices.

        Raises:
            ValueError: If a material field cannot be broadcast to one value
                per segment.
        """
        stiffness, damping = self.link_matrices_from_material(material)
        return self.update_link_params(stiffness=stiffness, damping=damping)

    def _precomputed_matrices(self) -> tuple[Array, Array, Array, Array, Array]:
        """Compute state-independent matrices cached by the model."""
        M_segments = vmap(self._compute_local_mass_matrix)(
            jnp.arange(self.num_segments)
        )
        K_full = self._compute_stiffness_full_matrix()
        K_active = self.B_xi.T @ K_full @ self.B_xi
        D_full = self._compute_damping_full_matrix()
        D_active = self.B_xi.T @ D_full @ self.B_xi
        return M_segments, K_full, K_active, D_full, D_active

    @property
    def _has_custom_inertia(self) -> bool:
        return has_custom_inertia(self._current_body_params().link)

    def _dynamics_runtime_arrays(
        self, M_segments: Array
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array]:
        """Build compact state-independent spatial dynamics operands.

        The arrays encode the active strain selection, quadrature grid,
        diagonal or full mass action, packed inertia layout, and base-frame gravity.
        They are cached on the model and shared by the JAX and Warp dynamics
        implementations, so backend execution does not repeat this structural
        preprocessing.

        Args:
            M_segments: Local spatial-inertia matrices with shape
                ``(num_segments, 6, 6)``.

        Returns:
            A tuple containing, in order:

            - active strain indices, shape ``(num_segments, 6)``;
            - active strain scales, shape ``(num_segments, 6)``;
            - cumulative active-DOF ends, shape ``(num_segments,)``;
            - segment-local operator points, shape
              ``(num_segments, num_gauss_points + 1)``;
            - quadrature-weighted mass diagonals, shape
              ``(num_segments, num_gauss_points, 6)``;
            - packed upper-inertia row indices;
            - matching packed upper-inertia column indices;
            - gravity expressed in the base frame, shape ``(6,)``; and
            - packed weighted inertias, with a tip slot for full matrices.
        """

        if self.num_internal_dofs == 0:
            active_indices = -jnp.ones((self.num_segments, 6), dtype=jnp.int32)
            active_scales = jnp.zeros((self.num_segments, 6), dtype=self.B_xi.dtype)
        else:
            basis = self.B_xi.reshape(self.num_segments, 6, self.num_internal_dofs)
            active_mask = jnp.any(basis != 0.0, axis=-1)
            active_indices = jnp.argmax(jnp.abs(basis), axis=-1).astype(jnp.int32)
            active_indices = jnp.where(active_mask, active_indices, -1)
            safe_indices = jnp.maximum(active_indices, 0)[..., None]
            active_scales = jnp.take_along_axis(basis, safe_indices, axis=-1)[..., 0]
            active_scales = jnp.where(active_mask, active_scales, 0.0)

        points, weights = vmap(
            scale_interior_gaussian_quadrature, in_axes=(None, None, 0, 0)
        )(
            self.integration_points,
            self.integration_weights,
            self.L_cum[:-1],
            self.L_cum[1:],
        )
        local_points = points - self.L_cum[:-1, None]
        operator_points = jnp.concatenate([local_points, self.L[:, None]], axis=1)
        weighted_masses = (
            weights[..., None]
            * jnp.diagonal(M_segments, axis1=-2, axis2=-1)[:, None, :]
        )
        assembly_dimension = (
            self.num_velocities if self.floating_base else self.num_internal_dofs
        )
        upper_rows = jnp.asarray(
            [row for column in range(assembly_dimension) for row in range(column + 1)],
            dtype=jnp.int32,
        )
        upper_columns = jnp.asarray(
            [column for column in range(assembly_dimension) for _ in range(column + 1)],
            dtype=jnp.int32,
        )
        gravity_base = se3.adjoint_inverse(self.g0) @ self.g
        return (
            active_indices,
            active_scales,
            jnp.asarray(self._segment_dof_ends, dtype=jnp.int32),
            operator_points,
            weighted_masses,
            upper_rows,
            upper_columns,
            gravity_base,
            weighted_inertias(
                self._current_body_params().link,
                jnp.broadcast_to(M_segments[:, None], (*weights.shape, 6, 6)),
                weights,
            ),
        )

    def precompute(self) -> None:
        """Refresh state-independent matrices cached by the model.

        Returns:
            ``None``. Material unit-response operators and the segment, full,
            and active-coordinate matrices are replaced in place.
        """
        object.__setattr__(self, "B_xi", self._scaled_strain_basis(self.B_xi_unscaled))
        young_operator, shear_operator, damping_operator = self._material_operators()
        object.__setattr__(self, "young_stiffness_operator", young_operator)
        object.__setattr__(self, "shear_stiffness_operator", shear_operator)
        object.__setattr__(self, "material_damping_operator", damping_operator)
        (
            M_segments,
            K_full,
            K_active,
            D_full,
            D_active,
        ) = self._precomputed_matrices()
        object.__setattr__(self, "M_segments", M_segments)
        object.__setattr__(self, "K_full", K_full)
        object.__setattr__(self, "K_active", K_active)
        object.__setattr__(self, "D_full", D_full)
        object.__setattr__(self, "D_active", D_active)
        runtime_arrays = self._dynamics_runtime_arrays(M_segments)
        for name, value in zip(
            (
                "active_strain_indices",
                "active_strain_scales",
                "active_dof_ends",
                "dynamics_local_points",
                "weighted_mass_diagonals",
                "inertia_upper_rows",
                "inertia_upper_columns",
                "gravity_base",
                "weighted_inertias",
            ),
            runtime_arrays,
            strict=True,
        ):
            object.__setattr__(self, name, value)

    def _with_refreshed_precomputed_matrices(self) -> "PCS":
        """Return a copy with cached state-independent matrices refreshed."""
        B_xi = self._scaled_strain_basis(self.B_xi_unscaled)
        updated_self = eqx.tree_at(lambda m: m.B_xi, self, B_xi)
        young_operator, shear_operator, damping_operator = (
            updated_self._material_operators()
        )
        updated_self = eqx.tree_at(
            lambda m: (
                m.young_stiffness_operator,
                m.shear_stiffness_operator,
                m.material_damping_operator,
            ),
            updated_self,
            (young_operator, shear_operator, damping_operator),
        )
        (
            M_segments,
            K_full,
            K_active,
            D_full,
            D_active,
        ) = updated_self._precomputed_matrices()
        updated_self = eqx.tree_at(
            lambda m: (m.M_segments, m.K_full, m.K_active, m.D_full, m.D_active),
            updated_self,
            (M_segments, K_full, K_active, D_full, D_active),
        )
        runtime_arrays = updated_self._dynamics_runtime_arrays(M_segments)
        return eqx.tree_at(
            lambda m: (
                m.active_strain_indices,
                m.active_strain_scales,
                m.active_dof_ends,
                m.dynamics_local_points,
                m.weighted_mass_diagonals,
                m.inertia_upper_rows,
                m.inertia_upper_columns,
                m.gravity_base,
                m.weighted_inertias,
            ),
            updated_self,
            runtime_arrays,
        )

    @eqx.filter_jit
    def classify_segment(self, s: Array) -> tuple[Array, Array]:
        """
        Classify the point along the robot to the corresponding segment.

        Args:
            s (Array): point coordinate along the robot in the interval [0, L].

        Returns:
            segment_idx (Array): index of the segment where the point is located
            s_segment (Array): point coordinate along the segment in the interval [0, l_segment]
        """

        # Classify the point along the robot to the corresponding segment
        segment_idx = jnp.clip(
            jnp.sum(s > self.L_cum) - 1, 0, self.num_segments - 1
        ).astype(jnp.int32)

        # Compute the point coordinate along the segment in the interval [0, l_segment]
        s_local = s - self.L_cum[segment_idx]

        return segment_idx, s_local

    @eqx.filter_jit
    def strain(self, q: Array) -> Array:
        """
        Compute the strain vector from the generalized coordinates.

        Components use the rod material frame, whose local x-axis is the
        longitudinal backbone direction.

        Args:
            q (Array): generalized coordinates of shape (num_active_strains,).

        Returns:
            xi (Array): strain vector of shape (num_active_strains,)
        """
        xi = self.B_xi @ q + self.xi_ref

        return xi

    def relative_segment_kinematics(self, configuration):
        """Evaluate each constant-strain segment's relative transform and Jacobian.

        Args:
            configuration (Array): Configuration, shape ``(num_coordinates,)``.

        Returns:
            result (tuple[Array, Array, Array]): Local link transforms, body
                Jacobians, and identity joints; see the SoftRobot contract.
        """
        return constant_strain_segment_kinematics(self, configuration)

    def _routing_motion_increments(self, q):
        """Prepare analytical motion increments for relative guide geometry.

        Args:
            q: Configuration, shape ``(num_coordinates,)``.

        Returns:
            Per-link increment sequences and preceding joint increments, or
            ``None`` for unsupported hosts. Each increment contains the twist,
            its coordinate basis, two quadratic-term bases, and their coefficient.
        """
        if type(self) is not PCS or self.floating_base:
            return None
        strains, bases = self.strain_and_basis(
            q, jnp.arange(self.num_segments), self.L_cum[1:]
        )
        zero = jnp.zeros((6, q.size), dtype=q.dtype)
        joint = (jnp.zeros(6, dtype=q.dtype), zero, zero, zero, 0.0)
        links = tuple(
            ((self.L[i] * strains[i], self.L[i] * bases[i], zero, zero, 0.0),)
            for i in range(self.num_segments)
        )
        return links, (joint,) * self.num_segments

    def _affine_strain_quadrature(self, q: Array):
        """Provide material quadrature for shared fixed-routing derivatives.

        Args:
            q: Configuration, shape ``(num_coordinates,)``.

        Returns:
            Segment indices, global points, and physical weights, each shape
            ``(s,)``; strains, shape ``(s, 6)``; and constant strain bases,
            shape ``(s, 6, nq)``. Returns ``None`` for unsupported geometry.
            Samples cover material links and exclude joint guide contributions.
        """
        if type(self) is not PCS or self.floating_base:
            return None
        points = (
            self.L_cum[:-1, None] + self.L[:, None] * self.integration_points[None, :]
        )
        weights = self.L[:, None] * self.integration_weights[None, :]
        segments = jnp.broadcast_to(
            jnp.arange(self.num_segments)[:, None], points.shape
        ).reshape(-1)
        strains, basis = self.strain_and_basis(q, segments, points.reshape(-1))
        return segments, points.reshape(-1), weights.reshape(-1), strains, basis

    def strain_and_basis(
        self, configuration: Array, segment_indices: Array, points: Array
    ) -> tuple[Array, Array]:
        """Evaluate spatial strains and their configuration basis.

        Args:
            configuration: Configuration with shape ``(num_coordinates,)``.
            segment_indices: Sample segment indices with shape ``(num_points,)``.
            points: Global reference backbone abscissae, shape ``(num_points,)``.

        Returns:
            Strains with shape ``(num_points, 6)`` and their analytical basis
            with shape ``(num_points, 6, num_coordinates)``.
        """
        del points
        _, internal = self.split_configuration(configuration)
        strains = self.strain(internal).reshape(self.num_segments, 6)[segment_indices]
        basis = self.B_xi.reshape(self.num_segments, 6, self.num_internal_dofs)
        basis = jnp.pad(
            basis[segment_indices], ((0, 0), (0, 0), (self.num_base_coordinates, 0))
        )
        return strains, basis

    @eqx.filter_jit
    def forward_kinematics(
        self,
        q: Array,
        s: Array,
        *,
        backend: ExecutionBackend | None = None,
    ) -> Array:
        """Compute an SE(3) pose at one curvilinear abscissa.

        Args:
            q: Active generalized strains with shape ``(D,)``.
            s: Scalar curvilinear abscissa.
            backend: Optional execution override. ``None`` uses the model's
                configured backend.

        Returns:
            Homogeneous transform with shape ``(4, 4)``.
        """

        return dispatch_kinematics(
            self,
            q,
            s,
            operation="pose",
            backend=backend,
            capabilities=PCS_KINEMATICS,
            warp_supported=type(self) is PCS,
        )

    @eqx.filter_jit
    def forward_kinematics_abscissa_batched(
        self,
        q: Array,
        s_ps: Array,
        *,
        backend: ExecutionBackend | None = None,
    ) -> Array:
        """Compute SE(3) poses at a batch of curvilinear abscissae.

        Args:
            q: Active generalized strains with shape ``(D,)``.
            s_ps: Curvilinear abscissae with shape ``(N,)``.
            backend: Optional execution override. ``None`` uses the model's
                configured backend.

        Returns:
            Homogeneous transforms with shape ``(N, 4, 4)``.
        """

        return dispatch_kinematics_abscissa_batched(
            self,
            q,
            s_ps,
            operation="pose",
            backend=backend,
            capabilities=PCS_KINEMATICS,
            warp_supported=type(self) is PCS,
        )

    @eqx.filter_jit
    def _forward_kinematics(self, q: Array, s: Array) -> Array:
        """
        Compute the forward kinematics of the robot at a point s along the robot.

        The translational strain components are interpreted in the material
        frame, with axial stretch along local x and shear along local y and z.

        Args:
            q (Array): generalized coordinates of shape (num_active_strains,).
            s (Array): point coordinate along the robot in the interval [0, L].

        Returns:
            g_s (Array): forward kinematics of the robot at point s, shape (4, 4) :
                [[  R,      p],
                [0, 0, 0,   1]] where R is the rotation matrix and p is the position vector.
        """
        xi = self.strain(q).reshape(self.num_segments, 6)

        # Compute the point coordinate along the segment in the interval [0, L_i]
        segment_idx, s_local = self.classify_segment(s)

        def body_segment_i(g_base_i: Array, i: Array) -> tuple[Array, Array]:
            """
            Compute the forward kinematics of the robot for the i-th segment. Either until the tip of the segment or until the point s_local.
            Args:
                g_base_i (Array): transformation matrix of the base of the segment, shape (4, 4).
                i (Array): index of the segment.

            Returns:
                g_i (Array): transformation matrix of the point s_local if i == segment_idx, otherwise the tip of the segment, shape (4, 4).
                g_i (Array): transformation matrix of the point s_local if i == segment_idx, otherwise the tip of the segment, shape (4, 4).
            """
            length_i = jnp.where(i == segment_idx, s_local, self.L[i])
            xi_i = xi[i]

            # Magnus expansion
            Magnus_i = length_i * xi_i

            # Compute the transformation matrix from the base of the segment until length_i using the exponential map
            g_step = se3.exp(Magnus_i, eps=self.global_eps)

            g_i = g_base_i @ g_step

            return g_i, g_i

        indices_link = jnp.arange(self.num_segments)

        g_ini = self.g0  # Initial position and orientation of the robot base

        _, g_ls = lax.scan(f=body_segment_i, init=g_ini, xs=indices_link)

        # # For debugging purposes, you can uncomment the following line to see the list of transformations
        # carry = g_ini
        # g_list = []
        # for i_segment in indices_link:
        #     g_tip_i, g_list_i = body_segment_i(carry, i_segment)
        #     carry = g_tip_i
        #     g_list.append(g_list_i)
        # g_list = jnp.array(g_list)

        g_s = g_ls[segment_idx]

        return g_s

    @eqx.filter_jit
    def _forward_kinematics_arc_length_derivative(self, q: Array, s: Array) -> Array:
        """
        Compute the arc-length derivative of the SE(3) pose at ``s``.

        For PCS, the local segment strain is constant, so
        ``d g(s) / ds = g(s) @ hat(xi_i)`` within segment ``i``.
        """
        _, gs = self._forward_kinematics_and_arc_length_derivative(q, s)
        return gs

    @eqx.filter_jit
    def _forward_kinematics_and_arc_length_derivative(
        self, q: Array, s: Array
    ) -> tuple[Array, Array]:
        """
        Compute the SE(3) pose and its arc-length derivative at ``s``.
        """
        xi = self.strain(q).reshape(self.num_segments, 6)
        segment_idx, _ = self.classify_segment(s)
        xi_i = xi[segment_idx]
        g_s = self._forward_kinematics(q, s)
        return g_s, g_s @ se3.hat(xi_i)

    @eqx.filter_jit
    def forward_kinematics_tips(self, q: Array) -> Array:
        """
        Compute the forward kinematics of the robot at all segment tips.

        Args:
            q (Array): generalized coordinates of shape (num_active_strains,).

        Returns:
            g_tips (Array): forward kinematics of the robot at all segment tips, shape (num_segments, 4, 4) :
                g_tip_i = [[  R,      p],
                           [0, 0, 0,   1]] where R is the rotation matrix and p is the position vector.
        """
        if self.floating_base:
            base_transform = self.base_transform_from_configuration(q)
            _, q_internal = self.split_configuration(q)
            relative_tips = self._fixed_base_robot_at_pose().forward_kinematics_tips(
                q_internal
            )
            return jnp.einsum("ij,njk->nik", base_transform, relative_tips)
        xi = self.strain(q).reshape(self.num_segments, 6)

        def body_segment_i(g_base_i: Array, i: Array) -> tuple[Array, Array]:
            # Magnus expansion
            Magnus_Li = self.L[i] * xi[i]

            # Compute the transformation matrix from the base until the tip of the segment using the exponential map
            g_Li_rel = se3.exp(Magnus_Li, eps=self.global_eps)

            g_Li = g_base_i @ g_Li_rel

            return g_Li, g_Li

        indices_link = jnp.arange(self.num_segments)

        # Initial position and orientation of the robot base
        g_ini = self.g0

        _, g_tips = lax.scan(f=body_segment_i, init=g_ini, xs=indices_link)

        return g_tips

    @eqx.filter_jit
    def _forward_kinematics_abscissa_batched(self, q: Array, s_ps: Array) -> Array:
        """
        Compute the forward kinematics of the robot at a batch of points s_ps along the robot.

        Args:
            q (Array): generalized coordinates of shape (num_active_strains,).
            s_ps (Array): point coordinates along the robot in the interval [0, L] of shape (N,).

        Returns:
            g_ps: forward kinematics of the robot at all points s_ps, shape (N, 4, 4) :
                g_si = [[  R,      p],
                        [0, 0, 0,   1]] where R is the rotation matrix and p is the position vector.
        """
        xi = self.strain(q).reshape(self.num_segments, 6)

        # compute the forward kinematics at the tips
        g_tips = self.forward_kinematics_tips(q)

        # Compute the point coordinates along the segment in the interval [0, L_i]
        segment_indices, s_local_ps = vmap(self.classify_segment)(s_ps)

        # collect the base transform for each segment (g0 for the first, previous tip otherwise)
        g_bases = jnp.concatenate([self.g0[None, :, :], g_tips[:-1]], axis=0)

        # compute the magnus expansion for each point
        magnus = s_local_ps.reshape(-1, 1) * xi[segment_indices]
        # compute the relative transform from the base of the segment to the point
        g_rel = vmap(lambda magnus_i: se3.exp(magnus_i, eps=self.global_eps))(magnus)
        # get the base transform for each point
        g_base_points = g_bases[segment_indices]

        # combine to get the absolute transforms
        g_ps = vmap(lambda g_base_i, g_rel_i: g_base_i @ g_rel_i)(g_base_points, g_rel)

        return g_ps

    @eqx.filter_jit
    def _compute_relative_segment_transforms(self, g_tips: Array) -> Array:
        """Return the SE(3) transforms from each segment base to its distal tip.

        The first entry is measured from the global base pose ``g0``; subsequent entries
        use the distal pose of the previous segment, mirroring the serial chain geometry.

        Args:
            g_tips (Array): absolute tip transforms of shape (num_segments, 4, 4).

        Returns:
            g_rels (Array): relative transforms of shape (num_segments, 4, 4).
        """
        g_tips = jnp.asarray(g_tips).reshape(self.num_segments, 4, 4)

        # prepend the base transform so every segment has its proximal pose available
        g_prev = jnp.concatenate([self.g0[None, :, :], g_tips[:-1]], axis=0)

        def rel_transform(g_prev_i: Array, g_curr_i: Array) -> Array:
            """
            Compute ``g_prev_i^{-1} @ g_curr_i`` without explicitly inverting ``g_prev_i``.
            This is more numerically stable and efficient than computing the inverse directly.
            Args:
                g_prev_i (Array): previous segment tip transform of shape (4, 4).
                g_curr_i (Array): current segment tip transform of shape (4, 4).

            Returns:
                g_rel (Array): relative transform of shape (4, 4).
            """
            R_prev = g_prev_i[:3, :3]
            p_prev = g_prev_i[:3, 3]

            R_curr = g_curr_i[:3, :3]
            p_curr = g_curr_i[:3, 3]

            R_rel = R_prev.T @ R_curr
            p_rel = R_prev.T @ (p_curr - p_prev)

            upper = jnp.concatenate([R_rel, p_rel[:, None]], axis=1)
            lower = jnp.array([0.0, 0.0, 0.0, 1.0], dtype=g_curr_i.dtype)[None, :]
            g_rel = jnp.concatenate([upper, lower], axis=0)
            return g_rel

        g_rels = vmap(rel_transform)(g_prev, g_tips)
        return g_rels

    @eqx.filter_jit
    def inverse_kinematics(self, g_tips: Array) -> Array:
        """
        Recover generalized coordinates from the absolute tip poses of each segment.

        The routine converts each tip pose into a body-relative transform, extracts the
        corresponding twist via the SE(3) logarithmic map, and normalises by segment length
        to obtain the constant strain representation used by the PCS model.

        Args:
            g_tips (Array): homogeneous tip transforms of shape (num_segments, 4, 4).

        Returns:
            q (Array): generalized coordinates ``q`` of shape (num_active_strains,).
        """
        # Relative pose of each segment distal tip with respect to its proximal base
        g_rel = self._compute_relative_segment_transforms(g_tips)

        def _segment_inverse(g_rel_i: Array, length_i: Array) -> Array:
            """
            Map the relative tip pose of a segment to its constant strain twist.
            Args:
                g_rel_i (Array): relative transform of shape (4, 4).
                length_i (Array): length of the segment.

            Returns:
                xi (Array): strain twist of shape (6,).
            """
            xi_mag = se3.log(g_rel_i, eps=self.global_eps)
            return safe_divide(xi_mag, length_i, self.global_eps)

        # Convert every relative transform to segment twist parameters
        xi_segments = vmap(_segment_inverse)(g_rel, self.L)
        xi = xi_segments.reshape(-1)

        # Project the strain difference onto the active strain basis to obtain ``q``
        q = jnp.linalg.pinv(self.B_xi) @ (xi - self.xi_ref)

        return q

    @eqx.filter_jit
    def _final_size_jacobian(self, J_full: Array) -> Array:
        """
        Convert the Jacobian or its derivative from the full computation form to the selected strains form.

        Args:
            J_full (Array): Full Jacobian of shape (num_segments, 6, 6)

        Returns:
            J_selected (Array): Jacobian for the selected strains of shape (6, num_active_strains)
        """
        J_final = J_full.transpose(1, 0, 2).reshape(6, self.num_strains)

        return J_final

    @eqx.filter_jit
    def _J_local_tips(self, q: Array) -> Array:
        """
        Compute the Jacobian of the forward kinematics at the tips of all segments.

        Args:
            q (Array): generalized coordinates of shape (num_active_strains,).

        Returns:
            J_local_tips (Array): Jacobian of the forward kinematics the tips of all segments, shape (num_segments, 6, num_strains)
        """
        xi = self.strain(q).reshape(self.num_segments, 6)

        zeros = jnp.zeros((self.num_segments, 6, 6), dtype=xi.dtype)

        def scan_body(
            J_prev: Array,
            i: Array,
        ) -> tuple[Array, Array]:
            xi_i = lax.dynamic_index_in_dim(xi, i, axis=0, keepdims=False)
            L_i = lax.dynamic_index_in_dim(self.L, i, axis=0, keepdims=False)

            Ad_inv, T = constant_strain_se3._operators(
                xi_i, L_i, self.global_eps, self.tangent_eps
            )

            J_next = self._update_body_jacobian_step(J_prev, i, Ad_inv, T)

            return J_next, J_next

        indices = jnp.arange(self.num_segments, dtype=jnp.int32)
        _, J_target_tips = lax.scan(scan_body, zeros, indices)

        J_local_tips = vmap(self._final_size_jacobian)(J_target_tips)

        return J_local_tips

    @eqx.filter_jit
    def _J_local_abscissa_batched(self, q: Array, s_ps: Array) -> Array:
        """
        Compute the Jacobian for the forward kinematics at a batch of points s_ps along the robot.

        Args:
            q (Array): generalized coordinates of shape (num_active_strains,).
            s_ps (Array): point coordinates along the robot in the interval [0, L] of shape (N,).

        Returns:
            J_local_ps (Array): Jacobians evaluated at all points, shape (N, 6, num_strains)
        """
        # num points
        N = s_ps.shape[0]

        # compute the strain for each segment
        xi = self.strain(q).reshape(self.num_segments, 6)

        # classify all points along the robot to the corresponding segment and compute local coordinates
        segment_indices, s_local_ps = vmap(self.classify_segment)(s_ps)

        # compute the Jacobian at the tips
        J_tips = self._J_local_tips(q)  # shape (num_segments, 6, num_strains)

        # select the base Jacobian for each point (g0 for the first, previous tip otherwise)
        J_bases = jnp.concatenate([jnp.zeros_like(J_tips[:1]), J_tips[:-1]], axis=0)

        J_base_ps = J_bases[segment_indices]
        # select the other variables for each point
        xi_ps = xi[segment_indices]
        idx_ps = segment_indices

        # reshape for easier indexing
        J_base_ps = J_base_ps.reshape(N, 6, self.num_segments, 6).transpose(
            0, 2, 1, 3
        )  # shape (N, 6, num_segments, 6)

        def integrate_segment(
            i: Array,
            xi_i: Array,
            s_local: Array,
            J_base: Array,
        ) -> Array:
            Ad_inv, T = constant_strain_se3._operators(
                xi_i, s_local, self.global_eps, self.tangent_eps
            )

            return self._update_body_jacobian_step(J_base, i, Ad_inv, T)

        # vmap the segment integration over all points
        J_local_ps = vmap(integrate_segment)(idx_ps, xi_ps, s_local_ps, J_base_ps)

        # reshape back to (N, 6, num_strains)
        J_local_ps = vmap(self._final_size_jacobian)(J_local_ps)

        return J_local_ps

    @eqx.filter_jit
    def jacobian_bodyframe(self, q: Array, s: Array) -> Array:
        """
        Compute the Jacobian of the forward kinematics at a point s along the robot in the body frame.

        Args:
            q (Array): generalized coordinates of shape (num_active_strains,).
            s (Array): point coordinate along the robot in the interval [0, L].

        Returns:
            J_local (Array): Jacobian of the forward kinematics at point s in the body frame, shape (6, num_active_strains)
        """
        xi = self.strain(q).reshape(self.num_segments, 6)

        segment_idx, s_local = self.classify_segment(s)

        zeros = jnp.zeros((self.num_segments, 6, 6), dtype=xi.dtype)
        zero_slice = jnp.zeros((6, 6), dtype=xi.dtype)

        def integrate_segment(
            J_prev: Array,
            i: Array,
            xi_i: Array,
            arc_len: Array,
        ) -> Array:
            Ad_inv, T = constant_strain_se3._operators(
                xi_i, arc_len, self.global_eps, self.global_eps
            )

            return self._update_body_jacobian_step(J_prev, i, Ad_inv, T)

        def scan_body(
            carry: tuple[Array, Array, Array],
            i: Array,
        ) -> tuple[tuple[Array, Array, Array], Array]:
            J_prev, J_local, done = carry

            def compute_branch(_: None) -> tuple[tuple[Array, Array, Array], Array]:
                xi_i = lax.dynamic_index_in_dim(xi, i, axis=0, keepdims=False)
                L_i = lax.dynamic_index_in_dim(self.L, i, axis=0, keepdims=False)
                arc_len = jnp.where(i == segment_idx, s_local, L_i)

                J_next = integrate_segment(J_prev, i, xi_i, arc_len)

                is_target = i == segment_idx
                J_target_next = jnp.where(is_target, J_next, J_local)
                done_next = jnp.logical_or(done, is_target)

                return (J_next, J_target_next, done_next), zero_slice

            def skip_branch(_: None) -> tuple[tuple[Array, Array, Array], Array]:
                return (J_prev, J_local, done), zero_slice

            return lax.cond(done, skip_branch, compute_branch, operand=None)

        carry_init = (
            zeros,
            zeros,
            jnp.array(False, dtype=jnp.bool_),
        )

        indices = jnp.arange(self.num_segments, dtype=segment_idx.dtype)
        (_, J_target, _), _ = lax.scan(scan_body, carry_init, indices)

        J_local = self._final_size_jacobian(J_target) @ self.B_xi

        return J_local

    def _pcs_jacobian_step_terms(
        self, xi_i: Array, arc_len: Array
    ) -> tuple[Array, Array]:
        """
        Compute shared constant-strain terms for one PCS Jacobian step.

        Args:
            xi_i: Constant SE(3) strain of segment ``i``, shape ``(6,)``.
            arc_len: Local arc length over which the segment contribution is
                integrated. For segments before the target this is the full
                segment length; for the target segment this is ``s_local``.

        Returns:
            Tuple ``(Ad_inv, T)`` where ``Ad_inv`` is the inverse adjoint of the
            local segment transform and ``T`` is the SE(3) tangent operator.
            Both arrays have shape ``(6, 6)``.
        """
        return constant_strain_se3._operators(
            xi_i, arc_len, self.global_eps, self.global_eps
        )

    def _pcs_jacobian_arc_length_step_terms(
        self, xi_i: Array, arc_len: Array
    ) -> tuple[Array, Array, Array, Array]:
        """
        Compute shared PCS terms for ``J`` and ``dJ/ds`` propagation.

        Args:
            xi_i: Constant SE(3) strain of segment ``i``, shape ``(6,)``.
            arc_len: Local arc length used for the segment step.

        Returns:
            Tuple ``(Ad_inv, T, dAd_inv_ds, dT_ds)``. ``Ad_inv`` and ``T`` are
            the primal Jacobian step terms; ``dAd_inv_ds`` and ``dT_ds`` are the
            analytical derivatives with respect to local arc length.
        """
        Ad_inv, T, adjoint = constant_strain_se3._operators(
            xi_i,
            arc_len,
            self.global_eps,
            self.global_eps,
            return_adjoint=True,
        )
        dAd_inv_ds = -se3.small_adjoint(xi_i) @ Ad_inv
        return Ad_inv, T, dAd_inv_ds, adjoint

    def _pcs_relative_pose(self, xi_i: Array, arc_len: Array) -> Array:
        """
        Compute the relative SE(3) pose for one constant-strain segment slice.

        Args:
            xi_i: Constant SE(3) strain of segment ``i``, shape ``(6,)``.
            arc_len: Local arc length of the slice.

        Returns:
            Relative homogeneous transform ``exp(arc_len * hat(xi_i))`` with
            shape ``(4, 4)``.
        """
        return se3.exp(arc_len * xi_i, eps=self.global_eps)

    def _update_body_jacobian_step(
        self, J_prev: Array, i: Array, Ad_inv: Array, T: Array
    ) -> Array:
        """
        Propagate the block body-frame Jacobian through one PCS segment step.

        Args:
            J_prev: Previous full block Jacobian, shape
                ``(num_segments, 6, 6)``.
            i: Current segment index.
            Ad_inv: Inverse adjoint of the current relative transform.
            T: Tangent operator of the current relative transform.

        Returns:
            Updated full block Jacobian with the active current-segment block
            set to ``Ad_inv @ T``.
        """
        J_rot = jnp.einsum("ij, njk->nik", Ad_inv, J_prev)
        return J_rot.at[i].set(Ad_inv @ T)

    def _update_body_jacobian_time_derivative_step(
        self,
        J_prev: Array,
        Jd_prev: Array,
        i: Array,
        xid_i: Array,
        Ad_inv: Array,
        T: Array,
        Td: Array,
    ) -> tuple[Array, Array]:
        """
        Propagate ``J`` and its time derivative through one PCS segment step.

        Args:
            J_prev: Previous full block body-frame Jacobian.
            Jd_prev: Previous full block body-frame Jacobian time derivative.
            i: Current segment index.
            xid_i: Current segment strain time derivative.
            Ad_inv: Inverse adjoint of the current relative transform.
            T: Tangent operator of the current relative transform.
            Td: Time derivative of ``T`` along ``xid_i``.

        Returns:
            Tuple ``(J_next, Jd_next)`` after the segment update.
        """
        J_next = self._update_body_jacobian_step(J_prev, i, Ad_inv, T)
        eta = lax.dynamic_index_in_dim(J_next, i, axis=0, keepdims=False) @ xid_i
        Ad_inv_dot = -se3.small_adjoint(eta) @ Ad_inv
        Jd_rot = jnp.einsum("ij, njk->nik", Ad_inv, Jd_prev) + jnp.einsum(
            "ij, njk->nik", Ad_inv_dot, J_prev
        )
        Jd_next = Jd_rot.at[i].set(Ad_inv_dot @ T + Ad_inv @ Td)
        return J_next, Jd_next

    def _update_body_jacobian_arc_length_derivative_step(
        self,
        J_prev: Array,
        i: Array,
        Ad_inv: Array,
        T: Array,
        dAd_inv_ds: Array,
        dT_ds: Array,
    ) -> Array:
        """
        Propagate the arc-length derivative of the block body Jacobian.

        Args:
            J_prev: Previous full block body-frame Jacobian.
            i: Current segment index.
            Ad_inv: Inverse adjoint of the current relative transform.
            T: Tangent operator of the current relative transform.
            dAd_inv_ds: Arc-length derivative of ``Ad_inv``.
            dT_ds: Arc-length derivative of ``T``.

        Returns:
            Full block Jacobian arc-length derivative for the current step.
        """
        Js_next = jnp.einsum("ij, njk->nik", dAd_inv_ds, J_prev)
        return Js_next.at[i].set(dAd_inv_ds @ T + Ad_inv @ dT_ds)

    def _jacobian_bodyframe_with_pose(self, q: Array, s: Array) -> tuple[Array, Array]:
        """
        Compute body-frame Jacobian and SE(3) pose in a single segment scan.

        Args:
            q: Active generalized coordinates, shape ``(num_dofs,)``.
            s: Backbone arc-length coordinate.

        Returns:
            Tuple ``(g_s, J_body)`` where ``g_s`` is the pose at ``s`` and
            ``J_body`` maps active velocities to body-frame twists at ``s``.
        """
        xi = self.strain(q).reshape(self.num_segments, 6)
        segment_idx, s_local = self.classify_segment(s)

        zeros = jnp.zeros((self.num_segments, 6, 6), dtype=xi.dtype)

        def scan_body(
            carry: tuple[Array, Array, Array, Array, Array],
            i: Array,
        ) -> tuple[tuple[Array, Array, Array, Array, Array], None]:
            g_prev, J_prev, g_target, J_target, done = carry

            def compute_branch(
                _: None,
            ) -> tuple[tuple[Array, Array, Array, Array, Array], None]:
                xi_i = lax.dynamic_index_in_dim(xi, i, axis=0, keepdims=False)
                L_i = lax.dynamic_index_in_dim(self.L, i, axis=0, keepdims=False)
                arc_len = jnp.where(i == segment_idx, s_local, L_i)

                Ad_inv, T = self._pcs_jacobian_step_terms(xi_i, arc_len)
                g_next = g_prev @ self._pcs_relative_pose(xi_i, arc_len)
                J_next = self._update_body_jacobian_step(J_prev, i, Ad_inv, T)

                is_target = i == segment_idx
                return (
                    g_next,
                    J_next,
                    jnp.where(is_target, g_next, g_target),
                    jnp.where(is_target, J_next, J_target),
                    jnp.logical_or(done, is_target),
                ), None

            def skip_branch(
                _: None,
            ) -> tuple[tuple[Array, Array, Array, Array, Array], None]:
                return (g_prev, J_prev, g_target, J_target, done), None

            return lax.cond(done, skip_branch, compute_branch, operand=None)

        indices = jnp.arange(self.num_segments, dtype=segment_idx.dtype)
        (_, _, g_target, J_target, _), _ = lax.scan(
            scan_body,
            (self.g0, zeros, self.g0, zeros, jnp.array(False, dtype=jnp.bool_)),
            indices,
        )
        return g_target, self._final_size_jacobian(J_target) @ self.B_xi

    def _jacobian_and_arc_length_derivative_bodyframe_with_pose(
        self, q: Array, s: Array
    ) -> tuple[Array, Array, Array]:
        """
        Compute pose, body-frame Jacobian, and arc-length derivative together.
        """
        xi = self.strain(q).reshape(self.num_segments, 6)
        segment_idx, s_local = self.classify_segment(s)

        zeros = jnp.zeros((self.num_segments, 6, 6), dtype=xi.dtype)

        def scan_body(
            carry: tuple[Array, Array, Array, Array, Array, Array],
            i: Array,
        ) -> tuple[tuple[Array, Array, Array, Array, Array, Array], None]:
            g_prev, J_prev, g_target, J_target, Js_target, done = carry

            def compute_branch(
                _: None,
            ) -> tuple[tuple[Array, Array, Array, Array, Array, Array], None]:
                xi_i = lax.dynamic_index_in_dim(xi, i, axis=0, keepdims=False)
                L_i = lax.dynamic_index_in_dim(self.L, i, axis=0, keepdims=False)
                arc_len = jnp.where(i == segment_idx, s_local, L_i)

                Ad_inv, T, dAd_inv_ds, dT_ds = self._pcs_jacobian_arc_length_step_terms(
                    xi_i, arc_len
                )
                g_next = g_prev @ self._pcs_relative_pose(xi_i, arc_len)
                J_next = self._update_body_jacobian_step(J_prev, i, Ad_inv, T)
                Js_next = self._update_body_jacobian_arc_length_derivative_step(
                    J_prev, i, Ad_inv, T, dAd_inv_ds, dT_ds
                )

                is_target = i == segment_idx
                return (
                    g_next,
                    J_next,
                    jnp.where(is_target, g_next, g_target),
                    jnp.where(is_target, J_next, J_target),
                    jnp.where(is_target, Js_next, Js_target),
                    jnp.logical_or(done, is_target),
                ), None

            def skip_branch(
                _: None,
            ) -> tuple[tuple[Array, Array, Array, Array, Array, Array], None]:
                return (g_prev, J_prev, g_target, J_target, Js_target, done), None

            return lax.cond(done, skip_branch, compute_branch, operand=None)

        indices = jnp.arange(self.num_segments, dtype=segment_idx.dtype)
        (_, _, g_target, J_target, Js_target, _), _ = lax.scan(
            scan_body,
            (
                self.g0,
                zeros,
                self.g0,
                zeros,
                zeros,
                jnp.array(False, dtype=jnp.bool_),
            ),
            indices,
        )

        J = self._final_size_jacobian(J_target) @ self.B_xi
        Js = self._final_size_jacobian(Js_target) @ self.B_xi
        return g_target, J, Js

    def _jacobian_and_time_derivative_bodyframe_with_pose(
        self, q: Array, v: Array, s: Array
    ) -> tuple[Array, Array, Array]:
        """Compute pose, body-frame Jacobian, and time derivative together."""
        xi = self.strain(q).reshape(self.num_segments, 6)
        xid = (self.B_xi @ v).reshape(self.num_segments, 6)
        segment_idx, s_local = self.classify_segment(s)

        zeros = jnp.zeros((self.num_segments, 6, 6), dtype=xi.dtype)

        def scan_body(
            carry: tuple[Array, Array, Array, Array, Array, Array, Array],
            i: Array,
        ) -> tuple[tuple[Array, Array, Array, Array, Array, Array, Array], None]:
            g_prev, J_prev, Jd_prev, g_target, J_target, Jd_target, done = carry

            def compute_branch(
                _: None,
            ) -> tuple[tuple[Array, Array, Array, Array, Array, Array, Array], None]:
                xi_i = lax.dynamic_index_in_dim(xi, i, axis=0, keepdims=False)
                xid_i = lax.dynamic_index_in_dim(xid, i, axis=0, keepdims=False)
                L_i = lax.dynamic_index_in_dim(self.L, i, axis=0, keepdims=False)
                arc_len = jnp.where(i == segment_idx, s_local, L_i)

                Ad_inv, T, Td = constant_strain_se3._operators(
                    xi_i,
                    arc_len,
                    self.global_eps,
                    self.global_eps,
                    xid_i,
                )
                g_next = g_prev @ self._pcs_relative_pose(xi_i, arc_len)

                J_next, Jd_next = self._update_body_jacobian_time_derivative_step(
                    J_prev, Jd_prev, i, xid_i, Ad_inv, T, Td
                )

                is_target = i == segment_idx
                return (
                    g_next,
                    J_next,
                    Jd_next,
                    jnp.where(is_target, g_next, g_target),
                    jnp.where(is_target, J_next, J_target),
                    jnp.where(is_target, Jd_next, Jd_target),
                    jnp.logical_or(done, is_target),
                ), None

            def skip_branch(
                _: None,
            ) -> tuple[tuple[Array, Array, Array, Array, Array, Array, Array], None]:
                return (
                    g_prev,
                    J_prev,
                    Jd_prev,
                    g_target,
                    J_target,
                    Jd_target,
                    done,
                ), None

            return lax.cond(done, skip_branch, compute_branch, operand=None)

        indices = jnp.arange(self.num_segments, dtype=segment_idx.dtype)
        (_, _, _, g_target, J_target, Jd_target, _), _ = lax.scan(
            scan_body,
            (
                self.g0,
                zeros,
                zeros,
                self.g0,
                zeros,
                zeros,
                jnp.array(False, dtype=jnp.bool_),
            ),
            indices,
        )

        J = self._final_size_jacobian(J_target) @ self.B_xi
        Jd = self._final_size_jacobian(Jd_target) @ self.B_xi
        return g_target, J, Jd

    @eqx.filter_jit
    def jacobian_and_arc_length_derivative_bodyframe(
        self, q: Array, s: Array
    ) -> tuple[Array, Array]:
        """Compute a body-frame Jacobian and its arc-length derivative.

        Args:
            q: Active generalized strains with shape
                ``(num_active_strains,)``.
            s: Scalar global backbone coordinate.

        Returns:
            A tuple ``(J, J_s)`` containing the body-frame Jacobian and its
            derivative with respect to global arc length. Both arrays have
            shape ``(6, num_active_strains)``.
        """
        xi = self.strain(q).reshape(self.num_segments, 6)
        segment_idx, s_local = self.classify_segment(s)

        zeros = jnp.zeros((self.num_segments, 6, 6), dtype=xi.dtype)
        zero_slice = jnp.zeros((6, 6), dtype=xi.dtype)

        def scan_body(
            carry: tuple[Array, Array, Array, Array],
            i: Array,
        ) -> tuple[tuple[Array, Array, Array, Array], Array]:
            J_prev, J_target, Js_target, done = carry

            def compute_branch(
                _: None,
            ) -> tuple[tuple[Array, Array, Array, Array], Array]:
                xi_i = lax.dynamic_index_in_dim(xi, i, axis=0, keepdims=False)
                L_i = lax.dynamic_index_in_dim(self.L, i, axis=0, keepdims=False)
                arc_len = jnp.where(i == segment_idx, s_local, L_i)

                Ad_inv, T, dAd_inv_ds, dT_ds = self._pcs_jacobian_arc_length_step_terms(
                    xi_i, arc_len
                )
                J_next = self._update_body_jacobian_step(J_prev, i, Ad_inv, T)
                Js_next = self._update_body_jacobian_arc_length_derivative_step(
                    J_prev, i, Ad_inv, T, dAd_inv_ds, dT_ds
                )

                is_target = i == segment_idx
                J_target_next = jnp.where(is_target, J_next, J_target)
                Js_target_next = jnp.where(is_target, Js_next, Js_target)
                done_next = jnp.logical_or(done, is_target)

                return (J_next, J_target_next, Js_target_next, done_next), zero_slice

            def skip_branch(
                _: None,
            ) -> tuple[tuple[Array, Array, Array, Array], Array]:
                return (J_prev, J_target, Js_target, done), zero_slice

            return lax.cond(done, skip_branch, compute_branch, operand=None)

        indices = jnp.arange(self.num_segments, dtype=segment_idx.dtype)
        (_, J_target, Js_target, _), _ = lax.scan(
            scan_body,
            (zeros, zeros, zeros, jnp.array(False, dtype=jnp.bool_)),
            indices,
        )

        J = self._final_size_jacobian(J_target) @ self.B_xi
        Js = self._final_size_jacobian(Js_target) @ self.B_xi
        return J, Js

    @eqx.filter_jit
    def jacobian_arc_length_derivative_bodyframe(self, q: Array, s: Array) -> Array:
        """Compute the body-frame Jacobian derivative with respect to arc length.

        Args:
            q: Active generalized strains with shape
                ``(num_active_strains,)``.
            s: Scalar global backbone coordinate.

        Returns:
            Arc-length derivative with shape
            ``(6, num_active_strains)``.
        """
        _, Js = self.jacobian_and_arc_length_derivative_bodyframe(q, s)
        return Js

    @eqx.filter_jit
    def jacobian_bodyframe_abscissa_batched(self, q: Array, s_ps: Array) -> Array:
        """
        Compute the Jacobian of the forward kinematics at a batch of points s_ps along the robot in the body frame.

        Args:
            q (Array): generalized coordinates of shape (num_active_strains,).
            s_ps (Array): point coordinates along the robot in the interval [0, L] of shape (N,).

        Returns:
            J_local_ps (Array): Jacobians evaluated at all points, shape (N, 6, num_active_strains)
        """
        J_local_ps_ = self._J_local_abscissa_batched(
            q, s_ps
        )  # shape (N, 6, num_strains)

        J_local_ps = jnp.einsum(
            "ijk, kl->ijl", J_local_ps_, self.B_xi
        )  # shape (N, 6, num_active_strains)

        return J_local_ps

    def _rotation_adjoint_from_pose(self, g_s: Array) -> Array:
        """Adjoint of the pose rotation, with zero translational coupling."""
        g_rot = jnp.block(
            [[g_s[:3, :3], jnp.zeros((3, 1))], [jnp.zeros((1, 3)), jnp.ones((1, 1))]]
        )
        return se3.adjoint(g_rot)

    def _body_jacobian_to_inertial(self, g_s: Array, J_local: Array) -> Array:
        """Rotate a PCS body-frame Jacobian into the inertial frame."""
        return self._rotation_adjoint_from_pose(g_s) @ J_local

    @eqx.filter_jit
    def _jacobian_inertialframe(self, q: Array, s: Array) -> Array:
        """
        Compute the Jacobian of the forward kinematics at a point s along the robot in the inertial frame.

        Args:
            q (Array): generalized coordinates of shape (num_active_strains,).
            s (Array): point coordinate along the robot in the interval [0, L].

        Returns:
            J_global (Array): Jacobian of the forward kinematics at point s in the inertial frame, shape (6, num_active_strains)
        """
        g_s, J_local = self._jacobian_bodyframe_with_pose(q, s)
        return self._body_jacobian_to_inertial(g_s, J_local)

    @eqx.filter_jit
    def jacobian_inertialframe(
        self,
        q: Array,
        s: Array,
        *,
        backend: ExecutionBackend | None = None,
    ) -> Array:
        """Compute an inertial Jacobian at one curvilinear abscissa.

        Args:
            q: Active generalized strains with shape ``(D,)``.
            s: Scalar curvilinear abscissa.
            backend: Optional execution override. ``None`` uses the model's
                configured backend.

        Returns:
            Inertial Jacobian with shape ``(6, D)``.
        """

        return dispatch_kinematics(
            self,
            q,
            s,
            operation="jacobian",
            backend=backend,
            capabilities=PCS_KINEMATICS,
            warp_supported=type(self) is PCS,
        )

    @eqx.filter_jit
    def jacobian_inertialframe_abscissa_batched(
        self,
        q: Array,
        s_ps: Array,
        *,
        backend: ExecutionBackend | None = None,
    ) -> Array:
        """Compute inertial Jacobians at a batch of curvilinear abscissae.

        Args:
            q: Active generalized strains with shape ``(D,)``.
            s_ps: Curvilinear abscissae with shape ``(N,)``.
            backend: Optional execution override. ``None`` uses the model's
                configured backend.

        Returns:
            Inertial-frame Jacobians with shape ``(N, 6, D)``.
        """

        return dispatch_kinematics_abscissa_batched(
            self,
            q,
            s_ps,
            operation="jacobian",
            backend=backend,
            capabilities=PCS_KINEMATICS,
            warp_supported=type(self) is PCS,
        )

    @eqx.filter_jit
    def forward_kinematics_and_jacobian_inertialframe(
        self,
        q: Array,
        s: Array,
        *,
        backend: ExecutionBackend | None = None,
    ) -> tuple[Array, Array]:
        """Compute an SE(3) pose and inertial Jacobian in one traversal.

        Args:
            q: Active generalized strains with shape ``(D,)``.
            s: Scalar curvilinear abscissa.
            backend: Optional execution override. ``None`` uses the model's
                configured backend.

        Returns:
            A pose with shape ``(4, 4)`` and an inertial Jacobian with shape
            ``(6, D)``.
        """

        return dispatch_kinematics(
            self,
            q,
            s,
            operation="both",
            backend=backend,
            capabilities=PCS_KINEMATICS,
            warp_supported=type(self) is PCS,
        )

    @eqx.filter_jit
    def forward_kinematics_and_jacobian_inertialframe_abscissa_batched(
        self,
        q: Array,
        s_ps: Array,
        *,
        backend: ExecutionBackend | None = None,
    ) -> tuple[Array, Array]:
        """Compute fused poses and Jacobians for an abscissa batch.

        Args:
            q: Active generalized strains with shape ``(D,)``.
            s_ps: Curvilinear abscissae with shape ``(N,)``.
            backend: Optional execution override. ``None`` uses the model's
                configured backend.

        Returns:
            Poses with shape ``(N, 4, 4)`` and inertial Jacobians with shape
            ``(N, 6, D)``.
        """

        return dispatch_kinematics_abscissa_batched(
            self,
            q,
            s_ps,
            operation="both",
            backend=backend,
            capabilities=PCS_KINEMATICS,
            warp_supported=type(self) is PCS,
        )

    @eqx.filter_jit
    def jacobian_and_arc_length_derivative_inertialframe(
        self, q: Array, s: Array
    ) -> tuple[Array, Array]:
        """Compute an inertial-frame Jacobian and its arc-length derivative.

        Args:
            q: Active generalized strains with shape
                ``(num_active_strains,)``.
            s: Scalar global backbone coordinate.

        Returns:
            A tuple ``(J, J_s)`` containing the inertial-frame Jacobian and its
            derivative with respect to global arc length. Both arrays have
            shape ``(6, num_active_strains)``.
        """
        g_s, J_local, Js_local = (
            self._jacobian_and_arc_length_derivative_bodyframe_with_pose(q, s)
        )
        Ad_g = self._rotation_adjoint_from_pose(g_s)

        xi = self.strain(q).reshape(self.num_segments, 6)
        segment_idx, _ = self.classify_segment(s)
        eta_rot_s = jnp.concatenate([xi[segment_idx, :3], jnp.zeros(3, dtype=xi.dtype)])
        Ad_g_s = Ad_g @ se3.small_adjoint(eta_rot_s)

        J = Ad_g @ J_local
        Js = Ad_g_s @ J_local + Ad_g @ Js_local
        return J, Js

    @eqx.filter_jit
    def jacobian_arc_length_derivative_inertialframe(self, q: Array, s: Array) -> Array:
        """Compute the inertial Jacobian derivative with respect to arc length.

        Args:
            q: Active generalized strains with shape
                ``(num_active_strains,)``.
            s: Scalar global backbone coordinate.

        Returns:
            Arc-length derivative with shape
            ``(6, num_active_strains)``.
        """
        g_s, J_local, Js_local = (
            self._jacobian_and_arc_length_derivative_bodyframe_with_pose(q, s)
        )
        Ad_g = self._rotation_adjoint_from_pose(g_s)

        xi = self.strain(q).reshape(self.num_segments, 6)
        segment_idx, _ = self.classify_segment(s)
        eta_rot_s = jnp.concatenate([xi[segment_idx, :3], jnp.zeros(3, dtype=xi.dtype)])
        Ad_g_s = Ad_g @ se3.small_adjoint(eta_rot_s)
        Js = Ad_g_s @ J_local + Ad_g @ Js_local
        return Js

    @eqx.filter_jit
    def _jacobian_inertialframe_abscissa_batched(self, q: Array, s_ps: Array) -> Array:
        """
        Compute the Jacobian of the forward kinematics at a batch of points s_ps along the robot in the inertial frame.
        Args:
            q (Array): generalized coordinates of shape (num_active_strains,).
            s_ps (Array): point coordinates along the robot in the interval [0, L] of shape (N,).

        Returns:
            J_global_ps (Array): Jacobians evaluated at all points, shape (N, 6, num_active_strains)
        """
        # compute the Jacobian in the body frame
        J_local_ps = self.jacobian_bodyframe_abscissa_batched(
            q, s_ps
        )  # shape (N, 6, num_active_strains)

        g_ps = self._forward_kinematics_abscissa_batched(q, s_ps)  # shape (N, 4, 4)
        # construct g with zero translation for the Adjoint transformation
        g_rot_ps = jnp.block(
            [
                [g_ps[:, :3, :3], jnp.zeros((g_ps.shape[0], 3, 1))],
                [jnp.zeros((g_ps.shape[0], 1, 3)), jnp.ones((g_ps.shape[0], 1, 1))],
            ]
        )  # shape (N, 4, 4)
        Ad_g_ps = vmap(se3.adjoint)(g_rot_ps)  # shape (N, 6, 6)

        J_global_ps = jnp.einsum(
            "nij, njk->nik", Ad_g_ps, J_local_ps
        )  # shape (N, 6, num_active_strains)

        return J_global_ps

    @eqx.filter_jit
    def jacobian_tips(self, q: Array) -> Array:
        """
        Compute inertial-frame Jacobians at all segment tips.

        Args:
            q (Array): generalized coordinates of shape (num_active_strains,).

        Returns:
            J_tips (Array): inertial-frame Jacobians at each segment tip, shape
                (num_segments, 6, num_active_strains).
        """
        if self.floating_base:
            _, q_internal = self.split_configuration(q)
            fixed_base_robot = self._fixed_base_robot_at_pose()
            relative_tips = fixed_base_robot.forward_kinematics_tips(q_internal)
            jacobians_internal = jnp.einsum(
                "ijk,kl->ijl", fixed_base_robot._J_local_tips(q_internal), self.B_xi
            )
            return self._floating_inertial_jacobians(
                q, relative_tips, jacobians_internal
            )
        J_local_tips = jnp.einsum("ijk,kl->ijl", self._J_local_tips(q), self.B_xi)
        g_tips = self.forward_kinematics_tips(q)

        def rotate_pair(g_i: Array, J_i: Array) -> Array:
            R = g_i[:3, :3]
            g_rot = jnp.block(
                [
                    [R, jnp.zeros((3, 1), dtype=R.dtype)],
                    [jnp.zeros((1, 3), dtype=R.dtype), jnp.ones((1, 1), dtype=R.dtype)],
                ]
            )
            return se3.adjoint(g_rot) @ J_i

        return vmap(rotate_pair)(g_tips, J_local_tips)

    @eqx.filter_jit
    def _J_Jd_local_tips(self, q: Array, v: Array) -> tuple[Array, Array]:
        """
        Compute the Jacobian and its time-derivative for the forward kinematics at all segment tips.

        Args:
            q (Array): generalized coordinates of shape (num_active_strains,).
            v (Array): generalized velocities of shape (num_active_strains,).

        Returns:
            J_local_tips (Array): Jacobian of the forward kinematics at point s, shape (num_segments, 6, num_strains)
            Jd_local_tips (Array): Time-derivative of the Jacobian at point s, shape (num_segments, 6, num_strains)
        """
        # compute the strain and strain rate for each segment
        xi = self.strain(q).reshape(self.num_segments, 6)
        xid = (self.B_xi @ v).reshape(self.num_segments, 6)

        # precompute the fused Lie-algebra expressions for all segment tips
        Ad_inv_tips, T_tips, Td_tips = vmap(
            lambda xi_i, xid_i, L_i: constant_strain_se3._operators(
                xi_i,
                L_i,
                self.global_eps,
                self.tangent_eps,
                xid_i,
            )
        )(xi, xid, self.L)

        # initialize zeros
        zeros = jnp.zeros((self.num_segments, 6, 6), dtype=xi.dtype)

        def scan_body(
            carry: tuple[Array, Array],
            i: Array,
        ) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
            J_prev, Jd_prev = carry

            # extract the current segment variables
            xid_i = lax.dynamic_index_in_dim(xid, i, axis=0, keepdims=False)
            Ad_inv_i = lax.dynamic_index_in_dim(Ad_inv_tips, i, axis=0, keepdims=False)
            T_i = lax.dynamic_index_in_dim(T_tips, i, axis=0, keepdims=False)
            Td_i = lax.dynamic_index_in_dim(Td_tips, i, axis=0, keepdims=False)

            J_next, Jd_next = self._update_body_jacobian_time_derivative_step(
                J_prev, Jd_prev, i, xid_i, Ad_inv_i, T_i, Td_i
            )

            return (J_next, Jd_next), (J_next, Jd_next)

        carry_init = (zeros, zeros)

        indices = jnp.arange(self.num_segments, dtype=jnp.int32)
        (_, _), (J_local_tips, Jd_local_tips) = lax.scan(scan_body, carry_init, indices)

        J_local_tips = vmap(self._final_size_jacobian)(J_local_tips)
        Jd_local_tips = vmap(self._final_size_jacobian)(Jd_local_tips)

        return J_local_tips, Jd_local_tips

    @eqx.filter_jit
    def _J_Jd_local_abscissa_batched(
        self, q: Array, v: Array, s_ps: Array
    ) -> tuple[Array, Array]:
        """
        Compute the Jacobian and its time-derivative for the forward kinematics at a batch of points s_ps along the robot.

        Args:
            q (Array): generalized coordinates of shape (num_active_strains,).
            v (Array): generalized velocities of shape (num_active_strains,).
            s_ps (Array): point coordinates along the robot in the interval [0, L] of shape (N,).

        Returns:
            J_local_ps (Array): Jacobians evaluated at all points, shape (N, 6, num_strains)
            Jd_local_ps (Array): Time-derivative of the Jacobians, shape (N, 6, num_strains)
        """
        # num points
        N = s_ps.shape[0]

        # compute the strain and strain rate for each segment
        xi = self.strain(q).reshape(self.num_segments, 6)
        xid = (self.B_xi @ v).reshape(self.num_segments, 6)

        # classify all points along the robot to the corresponding segment and compute local coordinates
        segment_indices, s_local_ps = vmap(self.classify_segment)(s_ps)

        # compute the Jacobian at the tips
        J_tips, Jd_tips = self._J_Jd_local_tips(
            q, v
        )  # shape (num_segments, 6, num_strains)

        # select the base Jacobian for each point (g0 for the first, previous tip otherwise)
        J_bases = jnp.concatenate([jnp.zeros_like(J_tips[:1]), J_tips[:-1]], axis=0)
        Jd_bases = jnp.concatenate([jnp.zeros_like(Jd_tips[:1]), Jd_tips[:-1]], axis=0)

        J_base_ps = J_bases[segment_indices]
        Jd_base_ps = Jd_bases[segment_indices]
        # select the other variables for each point
        xi_ps, xid_ps = xi[segment_indices], xid[segment_indices]
        idx_ps = segment_indices

        # reshape for easier indexing
        J_base_ps = J_base_ps.reshape(N, 6, self.num_segments, 6).transpose(
            0, 2, 1, 3
        )  # shape (N, 6, num_segments, 6)
        Jd_base_ps = Jd_base_ps.reshape(N, 6, self.num_segments, 6).transpose(
            0, 2, 1, 3
        )  # shape (N, 6, num_segments, 6)

        def integrate_segment(
            i: Array,
            xi_i: Array,
            xid_i: Array,
            s_local: Array,
            J_base: Array,
            Jd_base: Array,
        ) -> tuple[Array, Array]:
            Ad_inv, T, Td = constant_strain_se3._operators(
                xi_i,
                s_local,
                self.global_eps,
                self.tangent_eps,
                xid_i,
            )

            J_next, Jd_next = self._update_body_jacobian_time_derivative_step(
                J_base, Jd_base, i, xid_i, Ad_inv, T, Td
            )

            return J_next, Jd_next

        # vmap the segment integration over all points
        J_local_ps, Jd_local_ps = vmap(integrate_segment)(
            idx_ps, xi_ps, xid_ps, s_local_ps, J_base_ps, Jd_base_ps
        )

        # reshape back to (N, 6, num_strains)
        J_local_ps = vmap(self._final_size_jacobian)(J_local_ps)
        Jd_local_ps = vmap(self._final_size_jacobian)(Jd_local_ps)

        return J_local_ps, Jd_local_ps

    @eqx.filter_jit
    def jacobian_and_time_derivative_bodyframe(
        self, q: Array, v: Array, s: Array
    ) -> tuple[Array, Array]:
        """
        Compute the Jacobian and its time-derivative for the forward kinematics at a point s along the robot in the body frame.

        Args:
            q (Array): generalized coordinates of shape (num_active_strains,).
            v (Array): generalized velocities of shape (num_active_strains,).
            s (Array): point coordinate along the robot in the interval [0, L].

        Returns:
            J_local (Array): Jacobian of the forward kinematics at point s in the body frame, shape (6, num_active_strains)
            Jd_local (Array): Time-derivative of the Jacobian at point s in the body frame, shape (6, num_active_strains)
        """
        xi = self.strain(q).reshape(self.num_segments, 6)
        xid = (self.B_xi @ v).reshape(self.num_segments, 6)

        segment_idx, s_local = self.classify_segment(s)

        zeros = jnp.zeros((self.num_segments, 6, 6), dtype=xi.dtype)
        zero_slice = jnp.zeros((6, 6), dtype=xi.dtype)

        def integrate_segment(
            J_prev: Array,
            Jd_prev: Array,
            i: Array,
            xi_i: Array,
            xid_i: Array,
            arc_len: Array,
        ) -> tuple[Array, Array]:
            Ad_inv, T, Td = constant_strain_se3._operators(
                xi_i,
                arc_len,
                self.global_eps,
                self.global_eps,
                xid_i,
            )

            return self._update_body_jacobian_time_derivative_step(
                J_prev, Jd_prev, i, xid_i, Ad_inv, T, Td
            )

        def scan_body(
            carry: tuple[Array, Array, Array, Array, Array],
            i: Array,
        ) -> tuple[tuple[Array, Array, Array, Array, Array], Array]:
            J_prev, Jd_prev, J_target, Jd_target, done = carry

            def compute_branch(
                _: None,
            ) -> tuple[tuple[Array, Array, Array, Array, Array], Array]:
                xi_i = lax.dynamic_index_in_dim(xi, i, axis=0, keepdims=False)
                xid_i = lax.dynamic_index_in_dim(xid, i, axis=0, keepdims=False)
                L_i = lax.dynamic_index_in_dim(self.L, i, axis=0, keepdims=False)
                arc_len = jnp.where(i == segment_idx, s_local, L_i)

                J_next, Jd_next = integrate_segment(
                    J_prev,
                    Jd_prev,
                    i,
                    xi_i,
                    xid_i,
                    arc_len,
                )

                is_target = i == segment_idx
                J_target_next = jnp.where(is_target, J_next, J_target)
                Jd_target_next = jnp.where(is_target, Jd_next, Jd_target)
                done_next = jnp.logical_or(done, is_target)

                return (
                    J_next,
                    Jd_next,
                    J_target_next,
                    Jd_target_next,
                    done_next,
                ), zero_slice

            def skip_branch(
                _: None,
            ) -> tuple[tuple[Array, Array, Array, Array, Array], Array]:
                return (J_prev, Jd_prev, J_target, Jd_target, done), zero_slice

            return lax.cond(done, skip_branch, compute_branch, operand=None)

        carry_init = (
            zeros,
            zeros,
            zeros,
            zeros,
            jnp.array(False, dtype=jnp.bool_),
        )

        indices = jnp.arange(self.num_segments, dtype=segment_idx.dtype)
        (_, _, J_target, Jd_target, _), _ = lax.scan(scan_body, carry_init, indices)

        J_local = self._final_size_jacobian(J_target) @ self.B_xi
        Jd_local = self._final_size_jacobian(Jd_target) @ self.B_xi

        return J_local, Jd_local

    @eqx.filter_jit
    def jacobian_and_time_derivative_bodyframe_abscissa_batched(
        self, q: Array, v: Array, s_ps: Array
    ) -> tuple[Array, Array]:
        """
        Compute the Jacobian and its time-derivative for the forward kinematics at a batch of points s_ps along the robot in the body frame.

        Args:
            q (Array): generalized coordinates of shape (num_active_strains,).
            v (Array): generalized velocities of shape (num_active_strains,).
            s_ps (Array): point coordinates along the robot in the interval [0, L] of shape (N,).

        Returns:
            J_local_ps (Array): Jacobians evaluated at all points, shape (N, 6, num_active_strains)
            Jd_local_ps (Array): Time-derivative of the Jacobians, shape (N, 6, num_active_strains)
        """
        J_local_ps_, Jd_local_ps_ = self._J_Jd_local_abscissa_batched(
            q, v, s_ps
        )  # shape (N, 6, num_strains)

        J_local_ps = jnp.einsum(
            "ijk, kl->ijl", J_local_ps_, self.B_xi
        )  # shape (N, 6, num_active_strains)
        Jd_local_ps = jnp.einsum(
            "ijk, kl->ijl", Jd_local_ps_, self.B_xi
        )  # shape (N, 6, num_active_strains)

        return J_local_ps, Jd_local_ps

    @eqx.filter_jit
    def jacobian_and_time_derivative_inertialframe(
        self, q: Array, v: Array, s: Array
    ) -> tuple[Array, Array]:
        """
        Compute the Jacobian and its time-derivative for the forward kinematics at a point s along the robot in the inertial frame.

        Args:
            q (Array): generalized coordinates of shape (num_active_strains,).
            v (Array): generalized velocities of shape (num_active_strains,).
            s (Array): point coordinate along the robot in the interval [0, L].

        Returns:
            J_global (Array): Jacobian of the forward kinematics at point s in the inertial frame, shape (6, num_active_strains)
            Jd_global (Array): Time-derivative of the Jacobian at point s in the inertial frame, shape (6, num_active_strains)
        """
        J_local, Jd_local = self.jacobian_and_time_derivative_bodyframe(q, v, s)
        g_s = self._forward_kinematics(q, s)
        Ad_g = self._rotation_adjoint_from_pose(g_s)

        # compute the body twist eta
        eta_body = J_local @ v

        # compute the time-derivative of the Adjoint transformation matrix
        omega = eta_body[:3]
        eta_rot = jnp.concatenate([omega, jnp.zeros(3, dtype=eta_body.dtype)])
        Ad_g_dot = Ad_g @ se3.small_adjoint(eta_rot)

        # rotate both J and Jd to the inertial frame
        J_global = jnp.einsum("ij, jk->ik", Ad_g, J_local)
        Jd_global = jnp.einsum("ij, jk->ik", Ad_g, Jd_local) + jnp.einsum(
            "ij, jk->ik", Ad_g_dot, J_local
        )

        return J_global, Jd_global

    def jacobian_and_time_derivative_inertialframe_abscissa_batched(
        self, q: Array, v: Array, s_ps: Array
    ) -> tuple[Array, Array]:
        """
        Compute the Jacobian and its time-derivative for the forward kinematics at a batch of points s_ps along the robot in the inertial frame.

        Args:
            q (Array): generalized coordinates of shape (num_active_strains,).
            v (Array): generalized velocities of shape (num_active_strains,).
            s_ps (Array): point coordinates along the robot in the interval [0, L] of shape (N,).

        Returns:
            J_global_ps (Array): Jacobians evaluated at all points, shape (N, 6, num_active_strains)
            Jd_global_ps (Array): Time-derivative of the Jacobians, shape (N, 6, num_active_strains)
        """
        J_local_ps, Jd_local_ps = (
            self.jacobian_and_time_derivative_bodyframe_abscissa_batched(q, v, s_ps)
        )  # shape (N, 6, num_active_strains)

        g_ps = self._forward_kinematics_abscissa_batched(q, s_ps)  # shape (N, 4, 4)
        # construct g with zero translation for the Adjoint transformation
        g_rot_ps = jnp.block(
            [
                [g_ps[:, :3, :3], jnp.zeros((g_ps.shape[0], 3, 1))],
                [jnp.zeros((g_ps.shape[0], 1, 3)), jnp.ones((g_ps.shape[0], 1, 1))],
            ]
        )  # shape (N, 4, 4)
        Ad_g_ps = vmap(se3.adjoint)(g_rot_ps)  # shape (N, 6, 6)

        # compute the body twist eta for all points
        eta_body_ps = jnp.einsum("ijk, k->ij", J_local_ps, v)  # shape (N, 6)

        # compute the time-derivative of the Adjoint transformation matrix for all points
        omega_ps = eta_body_ps[:, :3]
        eta_rot_ps = jnp.concatenate(
            [omega_ps, jnp.zeros((omega_ps.shape[0], 3), dtype=omega_ps.dtype)],
            axis=1,
        )  # shape (N, 6)
        Ad_g_dot_ps = jnp.einsum(
            "nij, njk->nik", Ad_g_ps, vmap(se3.small_adjoint)(eta_rot_ps)
        )  # shape (N, 6, 6)

        # rotate both J and Jd to the inertial frame
        J_global_ps = jnp.einsum(
            "nij, njk->nik", Ad_g_ps, J_local_ps
        )  # shape (N, 6, num_active_strains)
        Jd_global_ps = jnp.einsum("nij, njk->nik", Ad_g_ps, Jd_local_ps) + jnp.einsum(
            "nij, njk->nik", Ad_g_dot_ps, J_local_ps
        )  # shape (N, 6, num_active_strains)
        return J_global_ps, Jd_global_ps

    @eqx.filter_jit
    def _jacobian(self, q: Array, s: Array) -> Array:
        """Protected SoftRobot hook for the inertial-frame Jacobian."""
        return self._jacobian_inertialframe(q, s)

    @eqx.filter_jit
    def _jacobian_arc_length_derivative(self, q: Array, s: Array) -> Array:
        """Protected SoftRobot hook for the inertial-frame Jacobian arc-length derivative."""
        return self.jacobian_arc_length_derivative_inertialframe(q, s)

    @eqx.filter_jit
    def _jacobian_and_arc_length_derivative(
        self, q: Array, s: Array
    ) -> tuple[Array, Array]:
        """Protected SoftRobot hook for inertial-frame Jacobian arc-length derivative."""
        return self.jacobian_and_arc_length_derivative_inertialframe(q, s)

    @eqx.filter_jit
    def jacobian_abscissa_batched(self, q: Array, s_ps: Array) -> Array:
        """Compute inertial-frame Jacobians at multiple arc-length positions.

        Args:
            q: Active generalized strains with shape
                ``(num_active_strains,)``.
            s_ps: Backbone coordinates with shape ``(num_points,)``.

        Returns:
            Inertial-frame Jacobians with shape
            ``(num_points, 6, num_active_strains)``.
        """
        if self.floating_base:
            _, q_internal = self.split_configuration(q)
            fixed_base_robot = self._fixed_base_robot_at_pose()
            relative_poses = fixed_base_robot._forward_kinematics_abscissa_batched(
                q_internal, s_ps
            )
            jacobians_internal = fixed_base_robot._J_local_abscissa_batched(
                q_internal, s_ps
            )
            return self._floating_inertial_jacobians(
                q, relative_poses, jacobians_internal
            )
        return self._jacobian_inertialframe_abscissa_batched(q, s_ps)

    @eqx.filter_jit
    def _jacobian_and_time_derivative(
        self, q: Array, v: Array, s: Array
    ) -> tuple[Array, Array]:
        """Protected SoftRobot hook for the inertial-frame Jacobian time derivative."""
        return self.jacobian_and_time_derivative_inertialframe(q, v, s)

    @eqx.filter_jit
    def jacobian_and_time_derivative_abscissa_batched(
        self, q: Array, v: Array, s_ps: Array
    ) -> tuple[Array, Array]:
        """Compute batched inertial Jacobians and their time derivatives.

        Args:
            q: Configuration, shape ``(num_coordinates,)``.
            v: Generalized velocity, shape ``(num_velocities,)``.
            s_ps: Backbone coordinates with shape ``(num_points,)``.

        Returns:
            A tuple ``(J, J_dot)`` whose arrays both have shape
            ``(num_points, 6, num_velocities)``.
        """
        if self.floating_base:
            qdot = self.configuration_derivative(q, v)
            return jvp(
                lambda q_value: self.jacobian_abscissa_batched(q_value, s_ps),
                (q,),
                (qdot,),
            )
        return self.jacobian_and_time_derivative_inertialframe_abscissa_batched(
            q, v, s_ps
        )

    # ==========================================
    # Useful functions for the system

    @eqx.filter_jit
    def _local_cross_sectional_area(self, i: Array) -> Array:
        """
        Compute the area of the i-th segment's solid circular cross-section.

        Args:
            i (Array): index of the segment as array of shape ()

        Returns:
            A_i (Array): local cross-sectional area of the i-th segment
        """
        # Cross-sectional area for a circular cross-section
        A_i = jnp.pi * self.r[i] ** 2
        return A_i

    @eqx.filter_jit
    def _local_second_moment_of_area(self, i: Array) -> Array:
        """
        Compute second moments for the i-th segment's solid circular section.

        The local x-axis is longitudinal, so ``I_xx`` is the polar second
        moment and ``I_yy = I_zz`` are the transverse second moments.

        Args:
            i (Array): index of the segment as array of shape ()

        Returns:
            I_i (Array): local second moment of area of the i-th segment as array of shape (3, ) where the entries correspond to [I_xx, I_yy, I_zz]
        """
        # Second moment of area for a circular cross-section
        I_i = jnp.array(
            [
                jnp.pi * self.r[i] ** 4 / 2,  # I_xx
                jnp.pi * self.r[i] ** 4 / 4,  # I_yy
                jnp.pi * self.r[i] ** 4 / 4,  # I_zz
            ]
        )
        return I_i

    def _compute_local_mass_matrix(self, i: Array) -> Array:
        """
        Compute the local mass matrix for the i-th segment.

        The rotational entries use the solid circular cross-section's moments
        expressed about the longitudinal local x-axis and transverse y/z axes.

        Args:
            i (Array): index of the segment as array of shape ()

        Returns:
            M_i (Array): local mass matrix of shape (6, 6) for the i-th segment
        """
        rho_i = self.rho[i]
        A_i = self._local_cross_sectional_area(i)  # Cross-sectional area
        I_i = self._local_second_moment_of_area(
            i
        )  # Second moment of area as array of shape (3, )

        M_i = rho_i * jnp.diag(jnp.array([I_i[0], I_i[1], I_i[2], A_i, A_i, A_i]))
        return M_i

    @eqx.filter_jit
    def _local_mass_matrix(self, i: Array) -> Array:
        """
        Return the cached local mass matrix for the i-th segment.

        Args:
            i (Array): index of the segment as array of shape ()

        Returns:
            M_i (Array): local mass matrix of shape (6, 6) for the i-th segment
        """
        return self.M_segments[i]

    # ===========================================
    # Dynamical matrices computation

    @eqx.filter_jit
    def _inertia_full_matrix(self, q: Array) -> Array:
        """
        Compute the full inertia matrix of the robot.

        Args:
            q (Array): generalized coordinates of shape (num_active_strains,).

        Returns:
            B_full (Array): Full inertia matrix of shape (num_strains, num_strains).
        """
        # compute the gauss quadrature points and weights for each segment
        Xs_scaled, Ws_scaled = vmap(
            scale_gaussian_quadrature, in_axes=(None, None, 0, 0)
        )(
            self.integration_points,
            self.integration_weights,
            self.L_cum[:-1],
            self.L_cum[1:],
        )  # shape (num_segments, num_gauss_points) for both Xs_scaled and Ws_scaled

        # compute the jacobian for each quadrature point
        J_ps = self._J_local_abscissa_batched(
            q, Xs_scaled.flatten()
        )  # shape (num_segments * num_gauss_points, 6, num_active_strains)
        J_ps = J_ps.reshape(
            self.num_segments, self.num_integration_points, *J_ps.shape[1:]
        )  # shape (num_segments, num_gauss_points, 6, num_active_strains)

        def B_i(i: Array) -> Array:
            M_i = self._local_mass_matrix(i)

            def B_ij(j: Array) -> Array:
                # select the j-th quadrature weight
                Ws_ij = Ws_scaled[i][j]
                # select the j-th jacobian
                J_ij = J_ps[i, j]

                B_ij = Ws_ij * J_ij.T @ M_i @ J_ij
                return B_ij

            # we can skip the first and last quadrature points since their weight is zero
            B_blocks_i = vmap(B_ij)(jnp.arange(1, self.num_integration_points - 1))

            # # For debugging purposes, you can uncomment the following line to see the step-by-step computation
            # B_blocks_i = jnp.stack(
            #     [B_j(j) for j in range(self.num_integration_points)], axis=0
            # )

            return B_blocks_i

        B_blocks_tot = vmap(B_i)(jnp.arange(self.num_segments))

        # # For debugging purposes, you can uncomment the following line to see the step-by-step computation
        # B_blocks_tot = jnp.stack([B_i(i) for i in range(self.num_segments)], axis=0)

        B_full = jnp.sum(
            B_blocks_tot, axis=(0, 1)
        )  # Sum over segments and Gauss points

        return B_full

    @eqx.filter_jit
    def inertia_matrix(self, q: Array) -> Array:
        """
        Compute the inertia matrix of the robot.

        Args:
            q (Array): generalized coordinates of shape (num_active_strains,).

        Returns:
            B (Array): Inertia matrix of shape (num_active_strains, num_active_strains).
        """
        return evaluate_dynamics_terms(
            self, q, jnp.zeros((self.num_velocities,), dtype=q.dtype)
        )[0]

    @eqx.filter_jit
    def _coriolis_full_matrix(self, q: Array, v: Array) -> Array:
        """
        Compute the full Coriolis matrix of the robot.

        Args:
            q (Array): generalized coordinates of shape (num_active_strains,).
            v (Array): generalized velocities of shape (num_active_strains,).

        Returns:
            C_full (Array): Full Coriolis matrix of shape (num_strains, num_strains).
        """
        # compute the gauss quadrature points and weights for each segment
        Xs_scaled, Ws_scaled = vmap(
            scale_gaussian_quadrature, in_axes=(None, None, 0, 0)
        )(
            self.integration_points,
            self.integration_weights,
            self.L_cum[:-1],
            self.L_cum[1:],
        )  # shape (num_segments, num_gauss_points) for both Xs_scaled and Ws_scaled

        # compute the jacobian and its time-derivative for each quadrature point
        J_ps, Jd_ps = self._J_Jd_local_abscissa_batched(
            q, v, Xs_scaled.flatten()
        )  # shape (num_segments * num_gauss_points, 6, num_active_strains)
        J_ps = J_ps.reshape(
            self.num_segments, self.num_integration_points, *J_ps.shape[1:]
        )  # shape (num_segments, num_gauss_points, 6, num_active_strains)
        Jd_ps = Jd_ps.reshape(
            self.num_segments, self.num_integration_points, *Jd_ps.shape[1:]
        )  # shape (num_segments, num_gauss_points, 6, num_active_strains)

        def C_i(i: Array) -> Array:
            M_i = self._local_mass_matrix(i)

            def C_ij(j: Array) -> Array:
                # select the j-th quadrature weight
                Ws_ij = Ws_scaled[i][j]
                # select the j-th jacobian and its time-derivative
                J_ij = J_ps[i, j]
                Jd_ij = Jd_ps[i, j]

                C_ij = (
                    Ws_ij
                    * J_ij.T
                    @ (M_i @ Jd_ij + se3.coadjoint(J_ij @ self.B_xi @ v) @ M_i @ J_ij)
                )
                return C_ij

            # we can skip the first and last quadrature points since their weight is zero
            C_blocks_i = vmap(C_ij)(jnp.arange(1, self.num_integration_points - 1))

            return C_blocks_i

        C_blocks_tot = vmap(C_i)(jnp.arange(self.num_segments))

        C_full = jnp.sum(C_blocks_tot, axis=(0, 1))

        return C_full

    def _assemble_floating_dynamics_terms(
        self, q: Array, v: Array
    ) -> tuple[Array, Array, Array]:
        """Use the augmented chain assembly for floating-base matrix queries."""
        return self._assemble_dynamics_terms(q, v)

    @eqx.filter_jit
    def coriolis_matrix(self, q: Array, v: Array) -> Array:
        """
        Compute the Coriolis matrix of the robot.

        Args:
            q: Configuration, shape ``(num_coordinates,)``.
            v: Generalized velocity, shape ``(num_velocities,)``.

        Returns:
            Coriolis matrix, shape ``(num_velocities, num_velocities)``.
        """
        if self._has_custom_inertia and not self.floating_base:
            _, _, jacobians, derivatives = self._integration_kinematics(
                q, v, include_tip=True
            )
            matrices = self.weighted_inertias.reshape(
                (*self.weighted_inertias.shape[:2], 6, 6)
            )

            def contribution(J, Jd, M):
                return J.T @ (M @ Jd + se3.coadjoint(J @ v) @ M @ J)

            return jnp.sum(
                vmap(vmap(contribution))(jacobians, derivatives, matrices), axis=(0, 1)
            )

        if self.floating_base:
            return self._floating_coriolis_matrix(q, v)
        C_full = self._coriolis_full_matrix(q, v)

        C = self.B_xi.T @ C_full @ self.B_xi

        return C

    def _gravity_quadrature_kinematics(
        self, q: Array, *, with_jacobians: bool
    ) -> tuple[Array, Array, Array | None]:
        """
        Return quadrature mass points in the active kinematics frame.

        Args:
            q (Array): Fixed-base generalized coordinates or total floating-base
                configuration.
            with_jacobians (bool): Whether to compute the analytical linear
                Jacobians at the quadrature points.

        Returns:
            point_positions (Array): Quadrature-point positions in the inertial
                frame for a fixed base or the base frame for a floating base.
            weighted_masses (Array): Quadrature-weighted point masses.
            linear_jacobians (Array | None): Linear Jacobians in the same frame
                as ``point_positions``, or ``None`` when not requested.
        """
        q_internal = self.split_configuration(q)[1] if self.floating_base else q
        kinematics_robot = self._fixed_base_robot_at_pose()
        points = self.dynamics_local_points[:, :-1] + self.L_cum[:-1, None]
        num_points = points.shape[1]
        points_flat = points.reshape(-1)
        point_poses = kinematics_robot._forward_kinematics_abscissa_batched(
            q_internal, points_flat
        ).reshape(self.num_segments, num_points, 4, 4)
        point_positions = point_poses[..., :3, 3]
        weighted_masses = self.weighted_mass_diagonals[..., 3]
        if not with_jacobians:
            return point_positions, weighted_masses, None

        jacobians_body_full = kinematics_robot._J_local_abscissa_batched(
            q_internal, points_flat
        ).reshape(
            self.num_segments,
            num_points,
            6,
            self.num_strains,
        )
        jacobians_body = jnp.einsum("...ij,jk->...ik", jacobians_body_full, self.B_xi)
        linear_jacobians = jnp.einsum(
            "...ij,...jk->...ik",
            point_poses[..., :3, :3],
            jacobians_body[..., 3:, :],
        ).reshape(
            self.num_segments,
            num_points,
            3,
            self.num_internal_dofs,
        )
        return point_positions, weighted_masses, linear_jacobians

    @eqx.filter_jit
    def _gravitational_force(self, q: Array) -> Array:
        """
        Compute the gravitational force acting on the robot.

        Args:
            q (Array): Fixed-base generalized coordinates or total floating-base
                configuration.

        Returns:
            G (Array): Gravitational force in generalized-velocity coordinates.
        """
        if self._has_custom_inertia:
            return self._assemble_dynamics_terms(
                q, jnp.zeros(self.num_velocities, dtype=q.dtype)
            )[2]

        point_positions, weighted_masses, linear_jacobians = (
            self._gravity_quadrature_kinematics(q, with_jacobians=True)
        )
        assert linear_jacobians is not None
        if not self.floating_base:
            return -jnp.einsum(
                "...,...ij,i->j", weighted_masses, linear_jacobians, self.g[3:]
            )
        return self._gravitational_force_from_base_relative_points(
            q,
            point_positions,
            weighted_masses,
            linear_jacobians,
        )

    def _material_operators(self) -> tuple[Array, Array, Array]:
        """Return unit Young, shear, and material-damping link matrices."""
        area = jnp.pi * self.r**2
        transverse = jnp.pi * self.r**4 / 4.0
        polar = 2.0 * transverse
        zeros = jnp.zeros_like(self.L)
        young = self.L[:, None, None] * vmap(jnp.diag)(
            jnp.stack([zeros, transverse, transverse, area, zeros, zeros], axis=1)
        )
        shear = self.L[:, None, None] * vmap(jnp.diag)(
            jnp.stack([polar, zeros, zeros, zeros, area, area], axis=1)
        )
        damping = self.L[:, None, None] * vmap(jnp.diag)(
            jnp.stack(
                [polar, 3.0 * transverse, 3.0 * transverse, 3.0 * area, area, area],
                axis=1,
            )
        )
        return young, shear, damping

    def _compute_stiffness_full_matrix(self) -> Array:
        """Assemble canonical per-link generalized stiffness blocks."""
        return blk_diag(self._current_body_params().link.stiffness)

    @eqx.filter_jit
    def _stiffness(self, formulate_in_strain_space: bool = False) -> Array:
        if formulate_in_strain_space:
            return self.K_full

        return self.K_active

    @eqx.filter_jit
    def _stiffness_full_matrix(self) -> Array:
        """
        Compute the full stiffness matrix of the robot.

        Returns:
            K_full (Array): Full stiffness matrix of shape (num_strains, num_strains).
        """
        return self.K_full

    @eqx.filter_jit
    def stiffness_matrix(self) -> Array:
        """
        Compute the stiffness matrix of the robot.

        Returns:
            K (Array): Stiffness matrix of shape (num_active_strains, num_active_strains).
        """
        if self.floating_base:
            return jnp.pad(
                self.K_active,
                ((self.num_base_velocities, 0), (self.num_base_velocities, 0)),
            )
        return self.K_active

    @eqx.filter_jit
    def _elastic_force(self, q: Array) -> Array:
        """
        Compute the elastic forces of the robot.

        Args:
            q (Array): generalized coordinates of shape (num_active_strains,).

        Returns:
            tau_el (Array): Elastic force of shape (num_active_strains,).
        """
        if self.floating_base:
            _, q_internal = self.split_configuration(q)
            internal = self.K_active @ q_internal + self.passive_elastic_force(
                q_internal
            )
            return jnp.pad(internal, (self.num_base_velocities, 0))
        return self.K_active @ q + self.passive_elastic_force(q)

    @eqx.filter_jit
    def _damping_full_matrix(self) -> Array:
        """
        Compute the full damping matrix of the robot.

        Args:
            None

        Returns:
            D (Array): Full damping matrix of shape (num_strains, num_strains).
        """
        return self.D_full

    def _intrinsic_stiffness_and_damping(self):
        """Return constant intrinsic stiffness and damping matrices.

        Returns:
            Internal-coordinate stiffness and damping, or ``None`` when the
            model uses a general constitutive law or a floating state layout.
        """
        if type(self) is not PCS or self.floating_base:
            return None
        return self.K_active, self.D_active

    @eqx.filter_jit
    def damping_matrix(self, q: Array) -> Array:
        """
        Compute the damping matrix of the robot.

        Args:
            q (Array): generalized coordinates of shape (num_active_strains,).

        Returns:
            D (Array): Damping matrix of shape (num_active_strains, num_active_strains).
        """
        if self.floating_base:
            _, q_internal = self.split_configuration(q)
            internal = self.D_active + self.passive_damping_matrix(q_internal)
            return jnp.pad(
                internal,
                ((self.num_base_velocities, 0), (self.num_base_velocities, 0)),
            )
        return self.D_active + self.passive_damping_matrix(q)

    def _elastic_energy(self, q: Array) -> Array:
        """Return body strain energy plus installed passive-element energy."""
        return 0.5 * q @ self.K_active @ q + self.passive_elastic_energy(q)

    def actuation_matrix(
        self, q: Array, *, backend: ExecutionBackend | None = None
    ) -> Array:
        """Return the actuator matrix through the selected execution backend."""

        if self.floating_base:
            _, q_internal = self.split_configuration(q)
            internal = self._fixed_base_robot_at_pose().actuation_matrix(
                q_internal, backend=backend
            )
            return jnp.pad(internal, ((self.num_base_velocities, 0), (0, 0)))
        return dispatch_actuation_matrix(
            self, q, backend=backend, capabilities=PCS_ACTUATION
        )

    def actuation_force(
        self,
        q: Array,
        u: Array,
        v: Array | None = None,
        *,
        backend: ExecutionBackend | None = None,
    ) -> Array:
        """Return generalized actuator force through the selected backend."""

        if self.floating_base:
            _, q_internal = self.split_configuration(q)
            v_internal = None
            if v is not None:
                _, v_internal = self.split_velocity(v)
            internal = self._fixed_base_robot_at_pose().actuation_force(
                q_internal, u, v_internal, backend=backend
            )
            return jnp.pad(internal, (self.num_base_velocities, 0))
        return dispatch_actuation_force(
            self, q, u, v, backend=backend, capabilities=PCS_ACTUATION
        )

    def _threadlike_local_geometry(
        self,
        segment_index: Array,
        strain: Array,
        s: Array,
        routing: ThreadlikeRouting,
        path_params: BaseThreadlikeRoutingParams,
        start_segment_index: Array,
        end_segment_index: Array,
    ) -> tuple[Array, Array, Array]:
        """Return one spatial routed-path offset, unit tangent, and activity.

        Args:
            segment_index: Scalar index of the segment containing the node.
            strain: PCS strain with shape ``(6,)``.
            s: Scalar backbone abscissa of the node.
            routing: Routed-path family being integrated.
            path_params: Parameters of the single path.
            start_segment_index: Scalar index of the path's first segment.
            end_segment_index: Scalar index of the path's last segment.

        Returns:
            offset: Material-frame routing offset with shape ``(3,)``.
            unit_tangent: Material-frame unit tangent with shape ``(3,)``.
            active: Scalar indicating whether the path traverses the segment.
        """
        active = (start_segment_index <= segment_index) & (
            segment_index <= end_segment_index
        )
        offset = routing.offset(path_params, s)
        offset_derivative = routing.derivative(path_params, s)
        tangent = threadlike_tangent(strain[:3], strain[3:], offset, offset_derivative)
        return offset, safe_normalize(tangent, eps=self.global_eps), active

    def _threadlike_local_length_gradient(
        self, offset: Array, unit_tangent: Array, active: Array
    ) -> Array:
        """Return one spatial routed-path length gradient density, ``d|t|/dxi``.

        Args:
            offset: Material-frame routing offset with shape ``(3,)``.
            unit_tangent: Material-frame unit tangent with shape ``(3,)``.
            active: Scalar indicating whether the path traverses the segment.

        Returns:
            length_gradient_density: Routed-length gradient density with shape
                ``(6,)``.
        """
        basis = jnp.hstack([so3.skew(offset) @ unit_tangent, unit_tangent])
        return active * basis

    def _threadlike_turn_rates(
        self,
        xi: Array,
        routing: ThreadlikeRouting,
        segment_index: Array,
        s_ps: Array,
    ) -> Array:
        """Evaluate analytical spatial-path turn rates at backbone abscissae.

        Args:
            xi: Piecewise-constant PCS strains with shape
                ``(self.num_segments, 6)``.
            routing: Routed-path family.
            segment_index: Segment containing every supplied abscissa.
            s_ps: Backbone abscissae with shape ``(num_points,)``.

        Returns:
            Turn rates with shape ``(num_points, routing.num_paths)``.
        """
        xi_i = xi[segment_index]

        def point_rates(s: Array) -> Array:
            """Return all path-turn rates at one backbone abscissa."""

            def path_rate(path_params: BaseThreadlikeRoutingParams) -> Array:
                """Return one routed path's turn rate at the abscissa."""
                offset = routing.offset(path_params, s)
                offset_derivative = routing.derivative(path_params, s)
                offset_second_derivative = routing.second_derivative(path_params, s)
                return threadlike_constant_strain_turn_rate(
                    xi_i[:3],
                    xi_i[3:],
                    offset,
                    offset_derivative,
                    offset_second_derivative,
                    eps=self.global_eps,
                )

            return vmap(path_rate)(routing.params)

        return vmap(point_rates)(s_ps)

    def _threadlike_boundary_turn(
        self,
        xi: Array,
        routing: ThreadlikeRouting,
        left_segment_index: Array,
    ) -> Array:
        """Return one-sided path-turn angles at a PCS segment boundary.

        Args:
            xi: Piecewise-constant PCS strains with shape
                ``(self.num_segments, 6)``.
            routing: Routed-path family.
            left_segment_index: Scalar index of the segment immediately before
                the boundary.

        Returns:
            Unsigned tangent angles with shape ``(routing.num_paths,)``.
        """
        s = self.L_cum[left_segment_index + 1]

        def path_angle(path_params: BaseThreadlikeRoutingParams) -> Array:
            """Return one routed path's tangent jump at the boundary."""
            offset = routing.offset(path_params, s)
            offset_derivative = routing.derivative(path_params, s)

            def unit_tangent(strain: Array) -> Array:
                """Return the path unit tangent for one-sided segment strain."""
                tangent = threadlike_tangent(
                    strain[:3], strain[3:], offset, offset_derivative
                )
                return safe_normalize(tangent, eps=self.global_eps)

            return threadlike_turning_angle(
                unit_tangent(xi[left_segment_index]),
                unit_tangent(xi[left_segment_index + 1]),
            )

        return vmap(path_angle)(routing.params)

    def _threadlike_accumulated_turn(
        self,
        xi: Array,
        routing: ThreadlikeRouting,
        s: Array,
    ) -> Array:
        """Integrate unsigned routed-path turn from each anchor through ``s``.

        Args:
            xi: Piecewise-constant PCS strains with shape
                ``(self.num_segments, 6)``.
            routing: Routed-path family.
            s: Scalar backbone abscissa.

        Returns:
            Accumulated turn in radians with shape ``(routing.num_paths,)``.
        """
        normalized_s_ps = jnp.broadcast_to(
            self.integration_points[None, :],
            (self.num_segments, self.num_integration_points),
        )
        weights = jnp.broadcast_to(
            self.integration_weights[None, :], normalized_s_ps.shape
        )
        return integrate_accumulated_turn(
            lambda segment_index, s_ps: self._threadlike_turn_rates(
                xi, routing, segment_index, s_ps
            ),
            lambda left_segment_index: self._threadlike_boundary_turn(
                xi, routing, left_segment_index
            ),
            s,
            self.L_cum[:-1],
            self.L,
            normalized_s_ps,
            weights,
            routing.params.start_segment_index_array,
            routing.params.end_segment_index_array,
        )

    def _threadlike_actuation_matrix(
        self,
        q: Array,
        routing: ThreadlikeRouting,
        friction: ThreadlikeFriction | None = None,
    ) -> Array:
        """Integrate the threadlike anchor-effort map in the PCS basis.

        Args:
            q: Generalized coordinates of shape ``(num_dofs,)``.
            routing: Routed-path family with ``routing.num_paths`` paths.
            friction: Optional friction model. ``None`` or any model whose
                ``is_frictionless`` is set skips the weighting entirely.

        Returns:
            A: Effort-to-generalized-force matrix with shape
                ``(self.num_internal_dofs, routing.num_paths)``.
        """
        params = routing.params
        count = params.num_paths
        if count == 0:
            return jnp.zeros((self.num_internal_dofs, 0), dtype=q.dtype)
        xi = self.strain(q).reshape((self.num_segments, 6))

        has_friction = friction is not None and not friction.is_frictionless
        accumulated_turn = None
        if has_friction:
            s_ps = (
                self.L_cum[:-1, None]
                + self.L[:, None] * (self.integration_points[None, :])
            )
            accumulated_turn = vmap(
                lambda segment_s_ps: vmap(
                    lambda s: self._threadlike_accumulated_turn(xi, routing, s)
                )(segment_s_ps)
            )(s_ps)

        def segment_matrix(segment_index: Array) -> Array:
            """Integrate the effort map over one PCS segment."""
            points, weights = scale_gaussian_quadrature(
                self.integration_points,
                self.integration_weights,
                self.L_cum[segment_index],
                self.L_cum[segment_index + 1],
            )

            def point_matrix(point_index: Array) -> Array:
                """Return one quadrature node's weighted effort-map density."""
                offset, unit_tangent, active = vmap(
                    self._threadlike_local_geometry,
                    in_axes=(None, None, None, None, 0, 0, 0),
                    out_axes=0,
                )(
                    segment_index,
                    xi[segment_index],
                    points[point_index],
                    routing,
                    params,
                    params.start_segment_index_array,
                    params.end_segment_index_array,
                )
                basis = vmap(self._threadlike_local_length_gradient, out_axes=1)(
                    offset, unit_tangent, active
                )
                weighted = weights[point_index] * basis
                if not has_friction:
                    return weighted
                assert accumulated_turn is not None
                return (
                    weighted
                    * friction.effort_ratio(
                        accumulated_turn[segment_index, point_index]
                    )[None, :]
                )

            return jnp.sum(
                vmap(point_matrix)(jnp.arange(self.num_integration_points)), axis=0
            )

        full_matrix = vmap(segment_matrix)(jnp.arange(self.num_segments)).reshape(
            self.num_strains, count
        )
        return self.B_xi.T @ full_matrix

    def _threadlike_path_length_jacobian(
        self, q: Array, routing: ThreadlikeRouting
    ) -> Array:
        """Return the Jacobian of unscaled PCS routed-path lengths.

        Args:
            q: Generalized coordinates with shape
                ``(self.num_internal_dofs,)``.
            routing: Routed-path family.

        Returns:
            J_l: Path-length Jacobian with shape
                ``(routing.num_paths, self.num_internal_dofs)``. It maps
                generalized velocity to unscaled path-length rates as
                ``path_velocity = J_l @ v``.
        """
        return self._threadlike_actuation_matrix(q, routing).T

    def _threadlike_path_lengths(self, q: Array, routing: ThreadlikeRouting) -> Array:
        """Integrate raw threadlike path lengths without signed work scaling.

        Args:
            q: Generalized coordinates with shape
                ``(self.num_internal_dofs,)``.
            routing: Routed-path family.

        Returns:
            Physical path lengths with shape ``(routing.num_paths,)``.
        """
        params = routing.params
        if params.num_paths == 0:
            return jnp.zeros((0,), dtype=q.dtype)
        xi = self.strain(q).reshape((self.num_segments, 6))

        def segment_density(segment_index: Array) -> Array:
            points, weights = scale_gaussian_quadrature(
                self.integration_points,
                self.integration_weights,
                self.L_cum[segment_index],
                self.L_cum[segment_index + 1],
            )

            def point_density(point_index: Array) -> Array:
                s = points[point_index]

                def path_density(
                    path_params: BaseThreadlikeRoutingParams,
                    start_segment_index: Array,
                    end_segment_index: Array,
                ) -> Array:
                    active = (start_segment_index <= segment_index) & (
                        segment_index <= end_segment_index
                    )
                    offset = jnp.append(routing.offset(path_params, s), 1.0)
                    derivative = jnp.append(routing.derivative(path_params, s), 1.0)
                    tangent = (derivative + se3.hat(xi[segment_index]) @ offset)[:-1]
                    return active * safe_norm(tangent)

                density = vmap(path_density)(
                    params,
                    params.start_segment_index_array,
                    params.end_segment_index_array,
                )
                return weights[point_index] * density

            return jnp.sum(
                vmap(point_density)(jnp.arange(self.num_integration_points)), axis=0
            )

        return jnp.sum(vmap(segment_density)(jnp.arange(self.num_segments)), axis=0)

    def _threadlike_path_positions(
        self, q: Array, s: Array, routing: ThreadlikeRouting
    ) -> Array:
        """Return spatial routed-path positions at a backbone abscissa.

        Args:
            q: Generalized coordinates with shape
                ``(self.num_internal_dofs,)``.
            s: Scalar backbone abscissa.
            routing: Routed-path family.

        Returns:
            Path positions with shape ``(routing.num_paths, 3)``.
        """
        params = routing.params
        if params.num_paths == 0:
            return jnp.zeros((0, 3), dtype=q.dtype)

        def path_position(
            path_params: BaseThreadlikeRoutingParams,
            start_segment_index: Array,
            end_segment_index: Array,
        ) -> Array:
            start = self.L_cum[start_segment_index]
            end = self.L_cum[end_segment_index + 1]
            s_clamped = jnp.clip(s, start, end)
            # This hook is vectorized by renderer-side actuator adapters. Use
            # the protected JAX primitive so nested vmaps do not re-enter the
            # device-selected scalar execution adapter.
            pose = self._absolute_forward_kinematics(q, s_clamped)
            point = pose @ jnp.append(routing.offset(path_params, s_clamped), 1.0)
            return point[:-1]

        return vmap(path_position)(
            params,
            params.start_segment_index_array,
            params.end_segment_index_array,
        )

    def _gravitational_energy_q_jvp_tangent(self, q: Array, dq: Array) -> Array:
        """Differentiate scalar gravitational energy for a configuration direction.

        Args:
            q: Configuration, shape ``(num_coordinates,)``.
            dq: Configuration direction with the shape of ``q``.

        Returns:
            Scalar gravitational-energy direction.
        """
        return jvp(self._gravitational_energy, (q,), (dq,))[1]

    @eqx.filter_jit
    def _gravitational_energy(self, q: Array) -> Array:
        """
        Compute the gravitational energy of the robot.

        Args:
            q (Array): Fixed-base generalized coordinates or total floating-base
                configuration.

        Returns:
            U_G (Array): Gravitational energy of the robot.
        """
        if self._has_custom_inertia:
            model = self
            if self.floating_base:
                base_pose, internal = self.split_configuration(q)
                model = self._fixed_base_robot_at_pose(base_pose)
                q = internal
            _, poses, _, _ = model._integration_kinematics(
                q, jnp.zeros(model.num_internal_dofs, dtype=q.dtype), include_tip=True
            )
            matrices = self.weighted_inertias.reshape(
                (*self.weighted_inertias.shape[:2], 6, 6)
            )
            mass, first_moment = mass_first_moment(matrices)
            mass_positions = mass[..., None] * poses[..., :3, 3] + jnp.einsum(
                "...ij,...j->...i", poses[..., :3, :3], first_moment
            )
            return -jnp.sum(mass_positions @ self.g[3:])

        point_positions, weighted_masses, _ = self._gravity_quadrature_kinematics(
            q, with_jacobians=False
        )
        if not self.floating_base:
            return -jnp.sum(weighted_masses * (point_positions @ self.g[3:]))
        return self._gravitational_energy_from_base_relative_points(
            q, point_positions, weighted_masses
        )

    @eqx.filter_jit
    def _active_J_Jd_local_tips_from_strain(
        self,
        xi: Array,
        xid: Array,
        prepared_adjoint_powers: constant_strain_se3._PreparedAdjointPowers,
        B_xi_segments: Array,
        v: Array,
        convective_only_jd: bool = False,
        jacobian_initial: Array | None = None,
        jacobian_dot_velocity_initial: Array | None = None,
    ) -> tuple[Array, Array, Array]:
        """
        Propagate active-coordinate local Jacobians to every segment tip.

        The recurrence remains in each segment's body frame and uses prepared
        constant-strain operators. It can propagate either the complete
        Jacobian time derivative or only its contraction with ``v``. The
        returned inverse adjoints let dynamics-only callers propagate local
        quantities, such as gravity, without constructing absolute poses.

        Args:
            xi: Segment strains with shape ``(self.num_segments, 6)``.
            xid: Segment strain rates with shape ``(self.num_segments, 6)``.
            prepared_adjoint_powers: Prepared constant-strain operators for
                every segment.
            B_xi_segments: Active strain bases with shape
                ``(self.num_segments, 6, self.num_internal_dofs)``.
            v: Active generalized velocities, shape ``(self.num_internal_dofs,)``.
            convective_only_jd: If true, propagate ``Jd @ v`` instead of the
                complete Jacobian time derivative.
            jacobian_initial: Initial body Jacobian supplied by the proximal chain.
            jacobian_dot_velocity_initial: Initial contracted body-Jacobian rate from the proximal chain.

        Returns:
            Tuple ``(J_tips, Jdot_or_Jdot_v_tips, Ad_inv_tips)``. ``J_tips`` has
            shape ``(self.num_segments, 6, self.num_internal_dofs)``. The second array
            has the same shape when ``convective_only_jd`` is false and shape
            ``(self.num_segments, 6)`` otherwise. ``Ad_inv_tips`` contains the
            inverse adjoint of each segment-tip transform with shape
            ``(self.num_segments, 6, 6)``.
        """
        zeros = (
            jnp.zeros((6, self.num_internal_dofs), dtype=xi.dtype)
            if jacobian_initial is None
            else jacobian_initial
        )
        operators_tips = vmap(
            lambda prepared_adjoint_powers_i, L_i: (
                constant_strain_se3._kinematic_operators_from_prepared(
                    prepared_adjoint_powers_i,
                    L_i,
                    self.global_eps,
                    self.tangent_eps,
                    convective_only=convective_only_jd,
                )
            )
        )(prepared_adjoint_powers, self.L)
        if convective_only_jd:
            Ad_inv_tips, Ad_inv_T_tips, Td_tips = operators_tips
            T_tips = None
            Jdot_or_Jdot_v_zeros = (
                jnp.zeros((6,), dtype=xi.dtype)
                if jacobian_dot_velocity_initial is None
                else jacobian_dot_velocity_initial
            )
        else:
            Ad_inv_tips, Ad_inv_T_tips, T_tips, Td_tips = operators_tips
            Jdot_or_Jdot_v_zeros = zeros

        def scan_body(
            carry: tuple[Array, Array], i: Array
        ) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
            J_prev, Jdot_or_Jdot_v_prev = carry

            xid_i = lax.dynamic_index_in_dim(xid, i, axis=0, keepdims=False)
            B_xi_i = lax.dynamic_index_in_dim(B_xi_segments, i, axis=0, keepdims=False)
            Ad_inv_i = lax.dynamic_index_in_dim(Ad_inv_tips, i, axis=0, keepdims=False)
            Ad_inv_T_i = lax.dynamic_index_in_dim(
                Ad_inv_T_tips, i, axis=0, keepdims=False
            )
            Td_i = lax.dynamic_index_in_dim(Td_tips, i, axis=0, keepdims=False)

            J_segment = Ad_inv_T_i @ B_xi_i
            J_next = Ad_inv_i @ J_prev + J_segment

            eta = Ad_inv_T_i @ xid_i

            if convective_only_jd:
                Jdot_v_next = (
                    Ad_inv_i @ Jdot_or_Jdot_v_prev
                    - se3.small_adjoint_action(eta, Ad_inv_i @ (J_prev @ v))
                    + Ad_inv_i @ (Td_i @ xid_i)
                )
                Jdot_or_Jdot_v_next = Jdot_v_next
            else:
                assert T_tips is not None
                Ad_inv_dot = -se3.small_adjoint(eta) @ Ad_inv_i
                T_i = lax.dynamic_index_in_dim(T_tips, i, axis=0, keepdims=False)
                Jd_segment = (Ad_inv_dot @ T_i + Ad_inv_i @ Td_i) @ B_xi_i
                Jd_next = (
                    Ad_inv_i @ Jdot_or_Jdot_v_prev + Ad_inv_dot @ J_prev + Jd_segment
                )
                Jdot_or_Jdot_v_next = Jd_next

            return (J_next, Jdot_or_Jdot_v_next), (J_next, Jdot_or_Jdot_v_next)

        indices = jnp.arange(self.num_segments, dtype=jnp.int32)
        (_, _), (J_tips, Jdot_or_Jdot_v_tips) = lax.scan(
            scan_body, (zeros, Jdot_or_Jdot_v_zeros), indices
        )

        return J_tips, Jdot_or_Jdot_v_tips, Ad_inv_tips

    @eqx.filter_jit
    def integration_kinematics(self, q: Array, v: Array) -> tuple[Array, Array, Array]:
        """
        Return integration-point kinematics in active generalized coordinates.

        The stored quadrature grid includes zero-weight endpoint nodes; this
        method ignores those endpoints and evaluates only the nonzero-weight
        interior quadrature nodes. The coordinates are generalized coordinates
        for active strain components only.

        Args:
            q: Active generalized coordinates, shape ``(self.num_internal_dofs,)``.
            v: Active generalized velocities, shape ``(self.num_internal_dofs,)``.

        Returns:
            Tuple ``(g_ps, J_ps, Jd_ps)``. ``g_ps`` contains SE(3) poses with
            shape ``(self.num_segments, self.num_gauss_points, 4, 4)``.
            ``J_ps`` contains body-frame Jacobians in active generalized
            coordinates with shape
            ``(self.num_segments, self.num_gauss_points, 6, self.num_internal_dofs)``.
            ``Jd_ps`` contains their time derivatives with the same shape as
            ``J_ps``.
        """
        _, g_ps, J_ps, Jd_ps = self._integration_kinematics(q, v)
        return g_ps, J_ps, Jd_ps

    @eqx.filter_jit
    def _integration_kinematics(
        self,
        q: Array,
        v: Array,
        convective_only_jd: bool = False,
        *,
        include_tip: bool = False,
    ) -> tuple[Array, Array, Array, Array]:
        """
        Return weights, poses, active Jacobians, and derivative information.

        Args:
            q: Active generalized coordinates, shape ``(self.num_internal_dofs,)``.
            v: Active generalized velocities, shape ``(self.num_internal_dofs,)``.
            convective_only_jd: If true, return ``Jd @ v`` directly instead
                of materializing the complete Jacobian time derivative.
            include_tip: Whether to retain endpoint samples for attached tip inertias.

        Returns:
            Tuple ``(weights, poses, jacobians, jacobian_derivatives)``.
            ``weights`` has shape
            ``(self.num_segments, self.num_gauss_points)``; ``poses`` has
            shape ``(self.num_segments, self.num_gauss_points, 4, 4)``; and
            ``jacobians`` has shape
            ``(self.num_segments, self.num_gauss_points, 6, self.num_internal_dofs)``.
            If ``convective_only_jd`` is true, the fourth array contains
            ``Jd @ v`` with shape
            ``(self.num_segments, self.num_gauss_points, 6)``. Otherwise it
            contains the complete Jacobian derivatives with the same shape as
            ``jacobians``.
        """
        xi = self.strain(q).reshape(self.num_segments, 6)
        xid = (self.B_xi @ v).reshape(self.num_segments, 6)
        B_xi_segments = self.B_xi.reshape(self.num_segments, 6, self.num_internal_dofs)
        prepared_adjoint_powers = vmap(constant_strain_se3._prepare_adjoint_powers)(
            xi, xid
        )

        Xs_inner, Ws_inner = vmap(
            scale_interior_gaussian_quadrature, in_axes=(None, None, 0, 0)
        )(
            self.integration_points,
            self.integration_weights,
            self.L_cum[:-1],
            self.L_cum[1:],
        )
        s_local = Xs_inner - self.L_cum[:-1, None]
        if include_tip:
            s_local = jnp.concatenate((s_local, self.L[:, None]), axis=1)
            Ws_inner = jnp.concatenate(
                (Ws_inner, jnp.ones_like(Ws_inner[:, :1])), axis=1
            )

        def scan_fk(g_base: Array, i: Array) -> tuple[Array, Array]:
            xi_i = lax.dynamic_index_in_dim(xi, i, axis=0, keepdims=False)
            L_i = lax.dynamic_index_in_dim(self.L, i, axis=0, keepdims=False)
            g_tip = g_base @ se3.exp(L_i * xi_i, eps=self.global_eps)
            return g_tip, g_base

        indices = jnp.arange(self.num_segments, dtype=jnp.int32)
        _, g_bases = lax.scan(scan_fk, self.g0, indices)

        def segment_poses(g_base_i: Array, xi_i: Array, s_local_i: Array) -> Array:
            def pose_at_s(s_local_ij: Array) -> Array:
                g_rel = se3.exp(s_local_ij * xi_i, eps=self.global_eps)
                return g_base_i @ g_rel

            return vmap(pose_at_s)(s_local_i)

        g_ps = vmap(segment_poses)(g_bases, xi, s_local)

        J_tips, Jdot_or_Jdot_v_tips, _ = self._active_J_Jd_local_tips_from_strain(
            xi,
            xid,
            prepared_adjoint_powers,
            B_xi_segments,
            v,
            convective_only_jd=convective_only_jd,
        )
        zeros_tip = jnp.zeros_like(J_tips[:1])
        Jdot_or_Jdot_v_zeros_tip = jnp.zeros_like(Jdot_or_Jdot_v_tips[:1])
        J_bases = jnp.concatenate([zeros_tip, J_tips[:-1]], axis=0)
        Jdot_or_Jdot_v_bases = jnp.concatenate(
            [Jdot_or_Jdot_v_zeros_tip, Jdot_or_Jdot_v_tips[:-1]], axis=0
        )

        def segment_jacobians(
            xi_i: Array,
            xid_i: Array,
            prepared_adjoint_powers_i: constant_strain_se3._PreparedAdjointPowers,
            B_xi_i: Array,
            J_base_i: Array,
            Jdot_or_Jdot_v_base_i: Array,
            s_local_i: Array,
        ) -> tuple[Array, Array]:
            def jacobian_at_s(s_local_ij: Array) -> tuple[Array, Array]:
                operators = constant_strain_se3._kinematic_operators_from_prepared(
                    prepared_adjoint_powers_i,
                    s_local_ij,
                    self.global_eps,
                    self.tangent_eps,
                    convective_only=convective_only_jd,
                )
                if convective_only_jd:
                    Ad_inv, Ad_inv_T, Td = operators
                    T = None
                else:
                    Ad_inv, Ad_inv_T, T, Td = operators
                J_segment = Ad_inv_T @ B_xi_i
                J_next = Ad_inv @ J_base_i + J_segment

                eta = Ad_inv_T @ xid_i
                Ad_inv_dot = -se3.small_adjoint(eta) @ Ad_inv

                if convective_only_jd:
                    Jdot_v_next = (
                        Ad_inv @ Jdot_or_Jdot_v_base_i
                        + Ad_inv_dot @ (J_base_i @ v)
                        + Ad_inv @ (Td @ xid_i)
                    )
                    Jdot_or_Jdot_v_next = Jdot_v_next
                else:
                    assert T is not None
                    Jd_segment = (Ad_inv_dot @ T + Ad_inv @ Td) @ B_xi_i
                    Jd_next = (
                        Ad_inv @ Jdot_or_Jdot_v_base_i
                        + Ad_inv_dot @ J_base_i
                        + Jd_segment
                    )
                    Jdot_or_Jdot_v_next = Jd_next

                return J_next, Jdot_or_Jdot_v_next

            return vmap(jacobian_at_s)(s_local_i)

        J_ps, Jdot_or_Jdot_v_ps = vmap(segment_jacobians)(
            xi,
            xid,
            prepared_adjoint_powers,
            B_xi_segments,
            J_bases,
            Jdot_or_Jdot_v_bases,
            s_local,
        )

        return Ws_inner, g_ps, J_ps, Jdot_or_Jdot_v_ps

    def _dynamics_strain_inputs(
        self,
        q: Array,
        v: Array,
    ) -> tuple[Array, Array, Array]:
        """
        Return segment strains, strain rates, and active strain bases.

        Args:
            q: Active generalized coordinates, shape ``(self.num_velocities,)``.
            v: Active generalized velocities, shape ``(self.num_velocities,)``.

        Returns:
            Tuple ``(xi, xid, B_xi_segments)``. The strain arrays have shape
            ``(self.num_segments, 6)`` and the basis has shape
            ``(self.num_segments, 6, self.num_velocities)``.
        """
        return (
            self.strain(q).reshape(self.num_segments, 6),
            (self.B_xi @ v).reshape(self.num_segments, 6),
            self.B_xi.reshape(self.num_segments, 6, self.num_velocities),
        )

    def _dynamics_quadrature(self) -> tuple[Array, Array]:
        """
        Return dynamics quadrature weights and segment-local abscissae.

        Returns:
            Tuple ``(weights, s_local)``. Both arrays have shape
            ``(self.num_segments, self.num_gauss_points)``.
        """
        abscissae, weights = vmap(
            scale_interior_gaussian_quadrature,
            in_axes=(None, None, 0, 0),
        )(
            self.integration_points,
            self.integration_weights,
            self.L_cum[:-1],
            self.L_cum[1:],
        )
        return weights, abscissae - self.L_cum[:-1, None]

    @eqx.filter_jit
    def _dynamics_integration_kinematics(
        self, q: Array, v: Array
    ) -> tuple[Array, Array, Array, Array]:
        """
        Return dynamics-only quadrature kinematics in local body frames.

        Unlike :meth:`_integration_kinematics`, this path does not construct
        absolute SE(3) poses. It propagates gravity between segment frames with
        inverse adjoints and directly computes the convective contraction
        ``Jd @ v`` needed by :meth:`dynamics_terms`.

        Args:
            q: Configuration, shape ``(num_coordinates,)``.
            v: Generalized velocity, shape ``(num_velocities,)``.

        Returns:
            Tuple ``(weights, gravity, jacobians, jacobian_dot_v)``.
            ``weights`` has shape
            ``(self.num_segments, self.num_gauss_points)``; ``gravity`` and
            ``jacobian_dot_v`` have shape
            ``(self.num_segments, self.num_gauss_points, 6)``; and
            ``jacobians`` has shape
            ``(self.num_segments, self.num_gauss_points, 6, num_velocities)``.
        """
        # Preserve the exact fixed-base hot path from PR #183. This static
        # branch returns before any augmented operands or shapes are created.
        if not self.floating_base:
            xi = self.strain(q).reshape(self.num_segments, 6)
            xid = (self.B_xi @ v).reshape(self.num_segments, 6)
            B_xi_segments = self.B_xi.reshape(
                self.num_segments, 6, self.num_internal_dofs
            )
            prepared_adjoint_powers = vmap(constant_strain_se3._prepare_adjoint_powers)(
                xi, xid
            )

            Xs_inner, Ws_inner = vmap(
                scale_interior_gaussian_quadrature, in_axes=(None, None, 0, 0)
            )(
                self.integration_points,
                self.integration_weights,
                self.L_cum[:-1],
                self.L_cum[1:],
            )
            s_local = Xs_inner - self.L_cum[:-1, None]

            J_tips, Jdot_v_tips, Ad_inv_tips = self._active_J_Jd_local_tips_from_strain(
                xi,
                xid,
                prepared_adjoint_powers,
                B_xi_segments,
                v,
                convective_only_jd=True,
            )
            J_bases = jnp.concatenate([jnp.zeros_like(J_tips[:1]), J_tips[:-1]], axis=0)
            Jdot_v_bases = jnp.concatenate(
                [jnp.zeros_like(Jdot_v_tips[:1]), Jdot_v_tips[:-1]], axis=0
            )

            gravity_base_initial = se3.adjoint_inverse(self.g0) @ self.g

            def scan_gravity(
                gravity_base: Array, Ad_inv_tip: Array
            ) -> tuple[Array, Array]:
                gravity_tip = Ad_inv_tip @ gravity_base
                return gravity_tip, gravity_base

            _, gravity_bases = lax.scan(scan_gravity, gravity_base_initial, Ad_inv_tips)

            def segment_kinematics(
                xid_i: Array,
                prepared_adjoint_powers_i: (constant_strain_se3._PreparedAdjointPowers),
                B_xi_i: Array,
                gravity_base_i: Array,
                J_base_i: Array,
                Jdot_v_base_i: Array,
                s_local_i: Array,
            ) -> tuple[Array, Array, Array]:
                def kinematics_at_s(
                    s_local_ij: Array,
                ) -> tuple[Array, Array, Array]:
                    Ad_inv, Ad_inv_T, Td = (
                        constant_strain_se3._kinematic_operators_from_prepared(
                            prepared_adjoint_powers_i,
                            s_local_ij,
                            self.global_eps,
                            self.tangent_eps,
                            convective_only=True,
                        )
                    )
                    J_segment = Ad_inv_T @ B_xi_i
                    J_next = Ad_inv @ J_base_i + J_segment

                    eta = Ad_inv_T @ xid_i
                    Jdot_v_next = (
                        Ad_inv @ Jdot_v_base_i
                        - se3.small_adjoint_action(eta, Ad_inv @ (J_base_i @ v))
                        + Ad_inv @ (Td @ xid_i)
                    )
                    gravity_local = Ad_inv @ gravity_base_i
                    return gravity_local, J_next, Jdot_v_next

                return vmap(kinematics_at_s)(s_local_i)

            gravity_ps, J_ps, Jdot_v_ps = vmap(segment_kinematics)(
                xid,
                prepared_adjoint_powers,
                B_xi_segments,
                gravity_bases,
                J_bases,
                Jdot_v_bases,
                s_local,
            )
            if self._has_custom_inertia:
                gravity_tips = jnp.einsum("nij,nj->ni", Ad_inv_tips, gravity_bases)
                gravity_ps = jnp.concatenate(
                    (gravity_ps, gravity_tips[:, None]), axis=1
                )
                J_ps = jnp.concatenate((J_ps, J_tips[:, None]), axis=1)
                Jdot_v_ps = jnp.concatenate((Jdot_v_ps, Jdot_v_tips[:, None]), axis=1)
                Ws_inner = jnp.concatenate(
                    (Ws_inner, jnp.ones((self.num_segments, 1))), axis=1
                )
            return Ws_inner, gravity_ps, J_ps, Jdot_v_ps

        q = self.normalize_configuration(q)
        _, q_internal = self.split_configuration(q)
        _, v_internal = self.split_velocity(v)
        (
            jacobian_base,
            jacobian_dot_velocity_initial,
            _,
            gravity_base_initial,
        ) = self._floating_base_body_kinematics(q, v)
        jacobian_initial = jnp.pad(jacobian_base, ((0, 0), (0, self.num_internal_dofs)))

        xi = self.strain(q_internal).reshape(self.num_segments, 6)
        xid = (self.B_xi @ v_internal).reshape(self.num_segments, 6)
        basis_internal = self.B_xi.reshape(self.num_segments, 6, self.num_internal_dofs)
        B_xi_segments = jnp.pad(
            basis_internal,
            ((0, 0), (0, 0), (self.num_base_velocities, 0)),
        )
        prepared_adjoint_powers = vmap(constant_strain_se3._prepare_adjoint_powers)(
            xi, xid
        )

        Xs_inner, Ws_inner = vmap(
            scale_interior_gaussian_quadrature, in_axes=(None, None, 0, 0)
        )(
            self.integration_points,
            self.integration_weights,
            self.L_cum[:-1],
            self.L_cum[1:],
        )
        s_local = Xs_inner - self.L_cum[:-1, None]

        J_tips, Jdot_v_tips, Ad_inv_tips = self._active_J_Jd_local_tips_from_strain(
            xi,
            xid,
            prepared_adjoint_powers,
            B_xi_segments,
            v,
            convective_only_jd=True,
            jacobian_initial=jacobian_initial,
            jacobian_dot_velocity_initial=jacobian_dot_velocity_initial,
        )
        J_bases = jnp.concatenate([jacobian_initial[None], J_tips[:-1]], axis=0)
        Jdot_v_bases = jnp.concatenate(
            [jacobian_dot_velocity_initial[None], Jdot_v_tips[:-1]], axis=0
        )

        def scan_gravity(gravity_base: Array, Ad_inv_tip: Array) -> tuple[Array, Array]:
            gravity_tip = Ad_inv_tip @ gravity_base
            return gravity_tip, gravity_base

        _, gravity_bases = lax.scan(scan_gravity, gravity_base_initial, Ad_inv_tips)

        def segment_kinematics(
            xid_i: Array,
            prepared_adjoint_powers_i: constant_strain_se3._PreparedAdjointPowers,
            B_xi_i: Array,
            gravity_base_i: Array,
            J_base_i: Array,
            Jdot_v_base_i: Array,
            s_local_i: Array,
        ) -> tuple[Array, Array, Array]:
            def kinematics_at_s(
                s_local_ij: Array,
            ) -> tuple[Array, Array, Array]:
                Ad_inv, Ad_inv_T, Td = (
                    constant_strain_se3._kinematic_operators_from_prepared(
                        prepared_adjoint_powers_i,
                        s_local_ij,
                        self.global_eps,
                        self.tangent_eps,
                        convective_only=True,
                    )
                )
                J_segment = Ad_inv_T @ B_xi_i
                J_next = Ad_inv @ J_base_i + J_segment

                eta = Ad_inv_T @ xid_i
                Jdot_v_next = (
                    Ad_inv @ Jdot_v_base_i
                    - se3.small_adjoint_action(eta, Ad_inv @ (J_base_i @ v))
                    + Ad_inv @ (Td @ xid_i)
                )
                gravity_local = Ad_inv @ gravity_base_i
                return gravity_local, J_next, Jdot_v_next

            return vmap(kinematics_at_s)(s_local_i)

        gravity_ps, J_ps, Jdot_v_ps = vmap(segment_kinematics)(
            xid,
            prepared_adjoint_powers,
            B_xi_segments,
            gravity_bases,
            J_bases,
            Jdot_v_bases,
            s_local,
        )
        if self._has_custom_inertia:
            gravity_tips = jnp.einsum("nij,nj->ni", Ad_inv_tips, gravity_bases)
            gravity_ps = jnp.concatenate((gravity_ps, gravity_tips[:, None]), axis=1)
            J_ps = jnp.concatenate((J_ps, J_tips[:, None]), axis=1)
            Jdot_v_ps = jnp.concatenate((Jdot_v_ps, Jdot_v_tips[:, None]), axis=1)
            Ws_inner = jnp.concatenate(
                (Ws_inner, jnp.ones((self.num_segments, 1))), axis=1
            )
        return Ws_inner, gravity_ps, J_ps, Jdot_v_ps

    def _assemble_dynamics_terms_from_kinematics(
        self,
        v: Array,
        weights: Array,
        gravity: Array,
        jacobians: Array,
        convective: Array,
        *,
        v_direction: Array | None = None,
        gravity_directions: Array | None = None,
        jacobian_directions: Array | None = None,
        convective_directions: Array | None = None,
    ) -> tuple[Array, Array, Array] | tuple[Array, Array, Array, Array, Array, Array]:
        """
        Assemble dynamics terms and optional contracted state derivatives.

        Args:
            v: Active generalized velocities, shape ``(self.num_velocities,)``.
            weights: Segment quadrature weights, shape
                ``(self.num_segments, self.num_gauss_points)``.
            gravity: Body-frame gravity at each quadrature point.
            jacobians: Active body Jacobians at each quadrature point.
            convective: Contractions ``Jdot @ v`` at each quadrature point.
            v_direction: Optional contracted velocity direction.
            gravity_directions: Optional directional gravity derivatives.
            jacobian_directions: Optional directional Jacobian derivatives.
            convective_directions: Optional directional derivatives of
                ``Jdot @ v``.

        Returns:
            Tuple ``(B, Cv, G)`` when no directional arrays are supplied.
            Supplying them appends ``(dB, dCv, dG)``. Matrices have shape
            ``(self.num_velocities, self.num_velocities)`` and vectors have shape
            ``(self.num_velocities,)``.
        """
        directional_arguments = (
            v_direction,
            gravity_directions,
            jacobian_directions,
            convective_directions,
        )
        has_direction = all(value is not None for value in directional_arguments)
        if (
            any(value is not None for value in directional_arguments)
            and not has_direction
        ):
            raise ValueError("Directional kinematics must be supplied together.")
        if has_direction:
            assert v_direction is not None
            assert gravity_directions is not None
            assert jacobian_directions is not None
            assert convective_directions is not None

        inertia = jnp.zeros(
            (self.num_velocities, self.num_velocities), dtype=jacobians.dtype
        )
        coriolis_v = jnp.zeros((self.num_velocities,), dtype=jacobians.dtype)
        gravity_force = jnp.zeros((self.num_velocities,), dtype=jacobians.dtype)
        if has_direction:
            inertia_direction = jnp.zeros_like(inertia)
            coriolis_v_direction = jnp.zeros_like(coriolis_v)
            gravity_force_direction = jnp.zeros_like(gravity_force)

        # This trace-time loop intentionally keeps each contraction at its causal
        # prefix width; scan/fori_loop require a fixed-width body and do extra work.
        for segment_index, dof_end in enumerate(self._segment_dof_ends):
            mass_diagonal = jnp.diagonal(self.M_segments[segment_index])
            jacobian = jacobians[segment_index, :, :, :dof_end]
            weight = weights[segment_index]

            def mass_action(
                value: Array,
                diagonal: Array = mass_diagonal,
            ) -> Array:
                shape = (1, diagonal.shape[0]) + (1,) * (value.ndim - 2)
                return diagonal.reshape(shape) * value

            flattened_rows = self.num_gauss_points * 6
            jacobian_flat = jacobian.reshape(flattened_rows, dof_end)
            weighted_mass_jacobian = (
                weight[:, None, None] * mass_action(jacobian)
            ).reshape(flattened_rows, dof_end)
            inertia_segment = jacobian_flat.T @ weighted_mass_jacobian

            eta = jacobian @ v[:dof_end]
            momentum = mass_action(eta)
            wrench = mass_action(convective[segment_index]) + vmap(
                se3.coadjoint_action,
            )(eta, momentum)
            weighted_wrench = (weight[:, None] * wrench).reshape(-1)
            coriolis_segment = jacobian_flat.T @ weighted_wrench

            weighted_mass_gravity = (
                weight[:, None] * mass_action(gravity[segment_index])
            ).reshape(-1)
            gravity_segment = -jacobian_flat.T @ weighted_mass_gravity

            inertia = inertia.at[:dof_end, :dof_end].add(inertia_segment)
            coriolis_v = coriolis_v.at[:dof_end].add(coriolis_segment)
            gravity_force = gravity_force.at[:dof_end].add(gravity_segment)

            if has_direction:
                jacobian_direction = jacobian_directions[
                    segment_index,
                    :,
                    :,
                    :dof_end,
                ]
                jacobian_direction_flat = jacobian_direction.reshape(
                    flattened_rows,
                    dof_end,
                )
                weighted_mass_jacobian_direction = (
                    weight[:, None, None] * mass_action(jacobian_direction)
                ).reshape(flattened_rows, dof_end)
                inertia_direction_segment = (
                    jacobian_direction_flat.T @ weighted_mass_jacobian
                    + jacobian_flat.T @ weighted_mass_jacobian_direction
                )

                eta_direction = (
                    jacobian_direction @ v[:dof_end] + jacobian @ v_direction[:dof_end]
                )
                momentum_direction = mass_action(eta_direction)
                wrench_direction = (
                    mass_action(convective_directions[segment_index])
                    + vmap(se3.coadjoint_action)(eta_direction, momentum)
                    + vmap(se3.coadjoint_action)(eta, momentum_direction)
                )
                weighted_wrench_direction = (
                    weight[:, None] * wrench_direction
                ).reshape(-1)
                coriolis_direction_segment = (
                    jacobian_direction_flat.T @ weighted_wrench
                    + jacobian_flat.T @ weighted_wrench_direction
                )

                weighted_mass_gravity_direction = (
                    weight[:, None] * mass_action(gravity_directions[segment_index])
                ).reshape(-1)
                gravity_direction_segment = -(
                    jacobian_direction_flat.T @ weighted_mass_gravity
                    + jacobian_flat.T @ weighted_mass_gravity_direction
                )

                inertia_direction = inertia_direction.at[
                    :dof_end,
                    :dof_end,
                ].add(inertia_direction_segment)
                coriolis_v_direction = coriolis_v_direction.at[:dof_end].add(
                    coriolis_direction_segment
                )
                gravity_force_direction = gravity_force_direction.at[:dof_end].add(
                    gravity_direction_segment
                )

        if not has_direction:
            return inertia, coriolis_v, gravity_force
        return (
            inertia,
            coriolis_v,
            gravity_force,
            inertia_direction,
            coriolis_v_direction,
            gravity_force_direction,
        )

    @eqx.filter_jit
    def _dynamics_terms_with_state_pushforward(
        self,
        q: Array,
        v: Array,
        q_direction: Array,
        v_direction: Array,
    ) -> tuple[Array, Array, Array, Array, Array, Array]:
        """
        Assemble dynamics terms and one analytical state pushforward.

        Segment power preparation is shared by every quadrature point and the
        segment tip. The recurrence propagates the body Jacobian, convective
        acceleration, and gravity together with one contracted state
        direction. Floating states and custom inertia use the shared spatial
        motion-node derivative recurrence.

        Args:
            q: Generalized coordinates, shape ``(self.num_coordinates,)``.
            v: Active generalized velocities, shape ``(self.num_velocities,)``.
            q_direction: Contracted configuration direction with the same
                shape as ``q``.
            v_direction: Contracted velocity direction with the same shape
                as ``v``.

        Returns:
            Tuple ``(B, Cv, G, dB, dCv, dG)``. The first three arrays are
            the primal dynamics terms. The final three are their directional
            state derivatives; ``B`` and ``dB`` have shape
            ``(self.num_velocities, self.num_velocities)`` and all vectors have shape
            ``(self.num_velocities,)``.
        """
        if not self._supports_analytical_inertia_derivatives():
            values, directions = jvp(
                self._assemble_dynamics_terms, (q, v), (q_direction, v_direction)
            )
            return (*values, *directions)
        if (
            self.floating_base or self._has_custom_inertia
        ) and self._supports_analytical_inertia_derivatives():
            return _inertia_derivatives.dynamics_terms_pushforward(
                self, q, v, q_direction, v_direction
            )
        xi, xid, B_xi_segments = self._dynamics_strain_inputs(q, v)
        configuration_directions = (self.B_xi @ q_direction).reshape(
            self.num_segments,
            6,
        )
        rate_directions = (self.B_xi @ v_direction).reshape(
            self.num_segments,
            6,
        )
        prepared = vmap(constant_strain_se3._prepare_state_directional_powers)(
            xi,
            xid,
            configuration_directions,
            rate_directions,
        )

        weights, s_local = self._dynamics_quadrature()

        zeros_6 = jnp.zeros((6,), dtype=q.dtype)
        zeros_6n = jnp.zeros((6, self.num_velocities), dtype=q.dtype)
        gravity_initial = se3.adjoint_inverse(self.g0) @ self.g
        carry_initial = (
            zeros_6n,
            zeros_6n,
            zeros_6,
            zeros_6,
            gravity_initial,
            zeros_6,
        )

        def propagate_kinematics(
            carry: tuple[Array, Array, Array, Array, Array, Array],
            prepared_i: constant_strain_se3._PreparedStateDirectionalPowers,
            basis_i: Array,
            xid_i: Array,
            configuration_direction_i: Array,
            rate_direction_i: Array,
            s_i: Array,
        ) -> tuple[Array, Array, Array, Array, Array, Array]:
            (
                jacobian_base,
                jacobian_direction_base,
                convective_base,
                convective_direction_base,
                gravity_base,
                gravity_direction_base,
            ) = carry
            (
                inverse_adjoint,
                transported_tangent,
                transported_tangent_velocity_direction,
                transported_tangent_configuration_direction,
                transported_tangent_mixed_direction,
                transported_tangent_rate_direction,
            ) = constant_strain_se3._kinematic_operators_from_state_directional_powers(
                prepared_i,
                s_i,
                self.global_eps,
                self.tangent_eps,
            )

            pose_direction_local = transported_tangent @ configuration_direction_i
            inverse_adjoint_direction = -vmap(
                se3.small_adjoint_action,
                in_axes=(None, 1),
                out_axes=1,
            )(pose_direction_local, inverse_adjoint)
            eta_local = transported_tangent @ xid_i
            eta_direction_local = (
                transported_tangent_configuration_direction @ xid_i
                + transported_tangent @ rate_direction_i
            )
            base_velocity = jacobian_base @ v
            base_velocity_direction = (
                jacobian_direction_base @ v + jacobian_base @ v_direction
            )
            transported_base_velocity = inverse_adjoint @ base_velocity
            transported_base_velocity_direction = (
                inverse_adjoint_direction @ base_velocity
                + inverse_adjoint @ base_velocity_direction
            )

            transported_tangent_velocity_direction_direction = (
                transported_tangent_mixed_direction + transported_tangent_rate_direction
            )
            local_convective = transported_tangent_velocity_direction @ xid_i
            local_convective_direction = (
                transported_tangent_velocity_direction_direction @ xid_i
                + transported_tangent_velocity_direction @ rate_direction_i
            )

            jacobian = inverse_adjoint @ jacobian_base + transported_tangent @ basis_i
            jacobian_direction = (
                inverse_adjoint_direction @ jacobian_base
                + inverse_adjoint @ jacobian_direction_base
                + transported_tangent_configuration_direction @ basis_i
            )
            convective = (
                inverse_adjoint @ convective_base
                - se3.small_adjoint_action(
                    eta_local,
                    transported_base_velocity,
                )
                + local_convective
            )
            convective_direction = (
                inverse_adjoint_direction @ convective_base
                + inverse_adjoint @ convective_direction_base
                - se3.small_adjoint_action(
                    eta_direction_local,
                    transported_base_velocity,
                )
                - se3.small_adjoint_action(
                    eta_local,
                    transported_base_velocity_direction,
                )
                + local_convective_direction
            )
            gravity = inverse_adjoint @ gravity_base
            gravity_direction = (
                inverse_adjoint_direction @ gravity_base
                + inverse_adjoint @ gravity_direction_base
            )
            return (
                jacobian,
                jacobian_direction,
                convective,
                convective_direction,
                gravity,
                gravity_direction,
            )

        def propagate_tip(
            carry: tuple[Array, Array, Array, Array, Array, Array],
            inputs: tuple[
                constant_strain_se3._PreparedStateDirectionalPowers,
                Array,
                Array,
                Array,
                Array,
                Array,
            ],
        ) -> tuple[
            tuple[Array, Array, Array, Array, Array, Array],
            tuple[Array, Array, Array, Array, Array, Array],
        ]:
            next_carry = propagate_kinematics(carry, *inputs)
            return next_carry, next_carry

        _, tip_values = lax.scan(
            propagate_tip,
            carry_initial,
            (
                prepared,
                B_xi_segments,
                xid,
                configuration_directions,
                rate_directions,
                self.L,
            ),
        )
        base_values = tree_util.tree_map(
            lambda initial, tips: jnp.concatenate([initial[None], tips[:-1]]),
            carry_initial,
            tip_values,
        )

        def segment_kinematics(
            carry_i: tuple[Array, Array, Array, Array, Array, Array],
            prepared_i: constant_strain_se3._PreparedStateDirectionalPowers,
            basis_i: Array,
            xid_i: Array,
            configuration_direction_i: Array,
            rate_direction_i: Array,
            s_local_i: Array,
        ) -> tuple[Array, Array, Array, Array, Array, Array]:
            return vmap(
                lambda s_i: propagate_kinematics(
                    carry_i,
                    prepared_i,
                    basis_i,
                    xid_i,
                    configuration_direction_i,
                    rate_direction_i,
                    s_i,
                )
            )(s_local_i)

        (
            jacobians,
            jacobian_directions,
            convective,
            convective_directions,
            gravity,
            gravity_directions,
        ) = vmap(segment_kinematics)(
            base_values,
            prepared,
            B_xi_segments,
            xid,
            configuration_directions,
            rate_directions,
            s_local,
        )

        return self._assemble_dynamics_terms_from_kinematics(
            v,
            weights,
            gravity,
            jacobians,
            convective,
            v_direction=v_direction,
            gravity_directions=gravity_directions,
            jacobian_directions=jacobian_directions,
            convective_directions=convective_directions,
        )

    def dynamics_terms(
        self,
        q: Array,
        v: Array,
        *,
        backend: ExecutionBackend | None = None,
    ) -> tuple[Array, Array, Array]:
        """Assemble spatial PCS dynamics terms for one or many environments.

        ``backend=None`` uses the model's configured :attr:`backend`. Warp is
        selected for forward-only GPU execution with any positive quadrature
        count; CPU execution and all forward- or reverse-mode differentiation
        use the JAX implementation. Applying :func:`jax.vmap` to scalar calls
        invokes one batch-shaped Warp pipeline rather than mapping independent
        batch-one launches.

        The Warp implementation uses FP64 local constant-strain operators and
        one persistent cooperative chain block per environment. Its generated
        source is independent of the batch size and segment count. Install the
        optional dependency with ``pip install soromox[warp]`` before explicitly
        requesting it.

        Args:
            q: Configuration, shape ``(num_coordinates,)`` or
                ``(batch_size, num_coordinates)``.
            v: Generalized velocity, shape ``(num_velocities,)`` or
                ``(batch_size, num_velocities)``.
            backend: Optional per-call override: ``"auto"``, ``"jax"``, or
                ``"warp"``. ``None`` uses :attr:`backend`.

        Returns:
            Tuple ``(B, Cv, G)`` with the same optional leading batch dimension
            as the inputs. ``B`` is the active inertia matrix, ``Cv`` is the
            Coriolis/centrifugal force action, and ``G`` is generalized gravity.

        Raises:
            ValueError: If the backend or input shapes are invalid, or a Warp
                batch is empty.
            TypeError: If Warp is selected for non-FP64 states.
            ImportError: If Warp is selected but ``warp-lang`` is unavailable.
        """

        return dispatch_dynamics_terms(
            self,
            q,
            v,
            backend=backend,
            capabilities=PCS_DYNAMICS,
            warp_supported=type(self) is PCS,
        )

    def _analytical_dynamics_terms_jvp(self, primals, tangents):
        """Supply supported PCS term actions to the shared derivative boundary.

        Args:
            primals: Model, configuration, and generalized velocity.
            tangents: Corresponding directions; inactive leaves are ``None``.

        Returns:
            Primal dynamics terms and their directional derivatives.
        """
        return _derivatives.terms_jvp(primals, tangents)

    @eqx.filter_jit
    def _assemble_dynamics_terms(
        self, q: Array, v: Array
    ) -> tuple[Array, Array, Array]:
        """
        Assemble forward-dynamics terms in active generalized coordinates.

        For floating robots the base velocities precede the active strain rates.

        Args:
            q: Configuration, shape ``(num_coordinates,)``.
            v: Generalized velocity, shape ``(num_velocities,)``.

        Returns:
            Tuple ``(B, Cv, G)``. ``B`` is the active-coordinate inertia
            matrix with shape ``(num_velocities, num_velocities)``. ``Cv`` is
            the active Coriolis/centrifugal force vector with shape
            ``(num_velocities,)``. ``G`` is the active generalized gravity
            vector with shape ``(num_velocities,)``.
        """
        weights, gravity, jacobians, jacobian_dot_v = (
            self._dynamics_integration_kinematics(q, v)
        )
        inertia = jnp.zeros(
            (self.num_velocities, self.num_velocities), dtype=jacobians.dtype
        )
        coriolis_v = jnp.zeros((self.num_velocities,), dtype=jacobians.dtype)
        gravity_force = jnp.zeros((self.num_velocities,), dtype=jacobians.dtype)

        # This trace-time loop intentionally keeps each contraction at its causal
        # prefix width; scan/fori_loop require a fixed-width body and do extra work.
        for segment_index, dof_end in enumerate(self._segment_dof_ends):
            velocity_end = self.num_base_velocities + dof_end
            packed_mass = self.weighted_inertias[segment_index]
            jacobian = jacobians[segment_index, :, :, :velocity_end]

            def mass_action(value: Array, packed: Array = packed_mass) -> Array:
                return spatial_mass_action(packed, value)

            flattened_rows = jacobian.shape[0] * 6
            jacobian_flat = jacobian.reshape(flattened_rows, velocity_end)
            weighted_mass_jacobian = mass_action(jacobian).reshape(
                flattened_rows, velocity_end
            )
            inertia_segment = jacobian_flat.T @ weighted_mass_jacobian

            eta = jacobian @ v[:velocity_end]
            momentum = mass_action(eta)
            coadjoint_momentum = vmap(se3.coadjoint_action)(eta, momentum)
            wrench = mass_action(jacobian_dot_v[segment_index]) + coadjoint_momentum
            coriolis_segment = jacobian_flat.T @ wrench.reshape(-1)
            gravity_segment = -jacobian_flat.T @ (
                mass_action(gravity[segment_index])
            ).reshape(-1)

            inertia = inertia.at[:velocity_end, :velocity_end].add(inertia_segment)
            coriolis_v = coriolis_v.at[:velocity_end].add(coriolis_segment)
            gravity_force = gravity_force.at[:velocity_end].add(gravity_segment)

        return inertia, coriolis_v, gravity_force

    def forward_dynamics(
        self,
        t: Array,
        y: Array,
        actuation_args: tuple | None = None,
        *,
        backend: ExecutionBackend | None = None,
    ) -> Array:
        """Compute the time derivative of a spatial PCS state.

        Args:
            t: Current integration time. PCS dynamics are autonomous, so the
                value is accepted for solver compatibility but is not otherwise
                used.
            y: State ``[q, v, auxiliary]`` with shape ``(state_size,)``.
            actuation_args: Optional tuple containing the actuation input ``u``
                and, optionally, an external generalized force ``tau_ext``. A
                one-element tuple is interpreted as ``(u,)`` and a two-element
                tuple as ``(u, tau_ext)``. Missing values default to zero.
            backend: Optional execution-backend override for the inertia,
                Coriolis, and gravity terms. ``None`` uses :attr:`backend`.

        Returns:
            State derivative ``[qdot, a, auxiliary_dot]`` with the same shape as ``y``.

        Raises:
            ValueError: If ``actuation_args`` does not contain one or two
                elements.
        """
        return evaluate_forward_dynamics(
            self, t, y, actuation_args, backend, PCS_DYNAMICS
        )

    def _supports_spatial_inertia_solver(self) -> bool:
        """Report spatial inertia solver support, independently of AD mode."""
        return type(self) is PCS

    def _supports_analytical_inertia_derivatives(self) -> bool:
        """Check whether the recurrence can differentiate mass, bias and gravity.

        Returns:
            Whether the model uses the standard spatial state and inertia layout.
        """
        return type(self) is PCS

    def _supports_analytical_dynamics_derivatives(self) -> bool:
        """Check whether inertia and force Jacobians can be combined for dynamics.

        Returns:
            Whether the model has the standard configuration/velocity state layout.
            Each physical term selects its own derivative implementation.
        """
        return type(self) is PCS and self.num_auxiliary_states == 0

    def _prepare_spatial_inertia_solver(self, q):
        """Prepare the model-specific spatial factors for explicit Jacobians.

        Args:
            q: Configuration vector.

        Returns:
            A callable solving force vectors or columns.
        """
        return _spatial.prepare_inertia_solver(self, q)

    def _forward_dynamics_with_spatial_inertia_solver(self, t, y, actuation_args=None):
        """Evaluate forward dynamics using a spatial inertia solver.

        Args:
            t: Integration time.
            y: Packed state.
            actuation_args: Optional control and external-force tuple.

        Returns:
            Packed state derivative with zero auxiliary rates.
        """
        return _spatial.forward(self, t, y, actuation_args)

    def _analytical_forward_dynamics_jvp(
        self, primals: tuple[Any, ...], tangents: tuple[Any, ...]
    ) -> tuple[Array, Array] | None:
        """Supply supported PCS actions to forward-dynamics composition.

        Args:
            primals: Model, time, packed state, and optional actuation arguments.
            tangents: Corresponding directions; inactive leaves are ``None``.

        Returns:
            Packed output and direction, or ``None`` for unsupported inertia or state layouts.
        """
        if not self._supports_analytical_inertia_derivatives():
            return None
        return _derivatives.forward_dynamics_jvp(primals, tangents)

    @eqx.filter_jit
    def _local_id_jacobian_kinematics(
        self,
        segment_idx: Array,
        H: Array,
        q: Array,
        v: Array,
        a: Array,
    ) -> tuple[Array, Array, Array, Array, Array]:
        """
        Compute the local kinematics used by the inverse-dynamics Jacobian passes.

        Args:
            segment_idx (Array): Index of the PCS segment containing the
                interval. Shape is ``()``.
            H (Array): Length of the local quadrature interval. Shape is
                ``()``.
            q (Array): Active generalized coordinates. Shape is
                ``(self.num_velocities,)``.
            v (Array): Active generalized velocities. Shape is
                ``(self.num_velocities,)``.
            a (Array): Active generalized accelerations. Shape is
                ``(self.num_velocities,)``.

        Returns:
            tuple[Array, Array, Array, Array, Array]: Tuple
            ``(g_local, S, Sd, deta_dq, detad_dq)``, where ``g_local`` is the
            interval transformation with shape ``(4, 4)``. The remaining
            arrays have shape ``(6, self.num_velocities)`` and contain the local
            joint motion subspace, its time derivative, and the configuration
            derivatives of the local velocity and acceleration twists.
        """
        B_xi_segments = self.B_xi.reshape(
            self.num_segments,
            6,
            self.num_velocities,
        )
        xi_ref_segments = self.xi_ref.reshape(self.num_segments, 6)

        B_xi_i = B_xi_segments[segment_idx]
        xi_ref_i = xi_ref_segments[segment_idx]

        (
            g_local,
            S,
            Sd,
            deta_dq,
            detad_dq,
        ) = motion_subspace_with_derivatives(
            H * (B_xi_i @ q + xi_ref_i), H * B_xi_i, v, a, eps=self.global_eps
        )

        return g_local, S, Sd, deta_dq, detad_dq

    def _inverse_dynamics_interval_kinematics(
        self,
        q: Array,
        v: Array,
        a: Array,
    ) -> tuple[
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
    ]:
        """Evaluate local kinematics shared by the inertial derivative passes.

        Args:
            q: Configuration, shape ``(num_coordinates,)``.
            v: Generalized velocity, shape ``(num_velocities,)``.
            a: Generalized acceleration, shape ``(num_velocities,)``.

        Returns:
            Tuple of segment indices, interval lengths, mass weights, local poses,
            motion subspaces and time derivatives, twist/acceleration Jacobians,
            and inverse adjoints. Each array has a leading quadrature-interval axis.
        """
        Xs_nodes, Ws_nodes = vmap(
            scale_gaussian_quadrature,
            in_axes=(None, None, 0, 0),
        )(
            self.integration_points,
            self.integration_weights,
            self.L_cum[:-1],
            self.L_cum[1:],
        )
        s_local_nodes = Xs_nodes - self.L_cum[:-1, None]
        H_steps = jnp.diff(s_local_nodes, axis=1)
        n_steps = self.num_integration_points - 1
        segment_indices = jnp.repeat(
            jnp.arange(self.num_segments, dtype=jnp.int32),
            n_steps,
        )
        H_flat = H_steps.reshape(-1)
        mass_weights = Ws_nodes[:, 1:].reshape(-1)
        g_local, S, Sd, deta_dq, detad_dq = vmap(
            self._local_id_jacobian_kinematics,
            in_axes=(0, 0, None, None, None),
        )(
            segment_indices,
            H_flat,
            q,
            v,
            a,
        )
        Adginv = vmap(se3.adjoint_inverse)(g_local)
        return (
            segment_indices,
            H_flat,
            mass_weights,
            g_local,
            S,
            Sd,
            deta_dq,
            detad_dq,
            Adginv,
        )

    def _segment_local_dof_layout(self) -> tuple[Array, Array]:
        """Build the padded segment-local coordinate layout.

        Returns:
            Integer coordinate indices and validity masks, each of shape
            ``(num_segments, max_local_dofs)``.
        """
        dof_starts = (0, *self._segment_dof_ends[:-1])
        dof_counts = tuple(
            end - start
            for start, end in zip(
                dof_starts,
                self._segment_dof_ends,
                strict=True,
            )
        )
        max_local_dofs = max(dof_counts, default=0)
        indices = jnp.asarray(
            [
                [
                    start + offset if offset < count else 0
                    for offset in range(max_local_dofs)
                ]
                for start, count in zip(dof_starts, dof_counts, strict=True)
            ],
            dtype=jnp.int32,
        )
        mask = jnp.asarray(
            [
                [offset < count for offset in range(max_local_dofs)]
                for count in dof_counts
            ],
        )
        return indices, mask

    @eqx.filter_jit
    def _inverse_dynamics_jacobian_forward_pass(
        self,
        q: Array,
        v: Array,
        a: Array,
    ) -> tuple[
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
    ]:
        """
        Propagate ID-Jacobian kinematics through all quadrature intervals.

        The propagated derivative quantities are ``J = d(eta) / d(v)``,
        ``Jdot = d(J) / dt``, ``R = d(eta) / d(q)``,
        ``A = d(etad) / d(q)``, and
        ``Y = d(etad) / d(v) = Jdot + R``.

        Local interval quantities are evaluated in parallel with vmap. A
        single parent-to-child scan then propagates the global quantities.
        All returned arrays use flattened segment-major interval ordering.

        Args:
            q (Array): Active generalized coordinates. Shape is
                ``(self.num_velocities,)``.
            v (Array): Active generalized velocities. Shape is
                ``(self.num_velocities,)``.
            a (Array): Active generalized accelerations. Shape is
                ``(self.num_velocities,)``.

        Returns:
            tuple[Array, ...]: Tuple ``(segment_indices, H, mass_weights, g,
            eta, etad, J, Jdot, R, A, Y, Adginv, S)``. Let
            ``num_intervals = self.num_segments *
            (self.num_integration_points - 1)``. ``segment_indices``, ``H``,
            and ``mass_weights`` have shape ``(num_intervals,)``; ``g`` has
            shape ``(num_intervals, 4, 4)``; ``eta`` and ``etad`` have shape
            ``(num_intervals, 6)``; ``J``, ``Jdot``, ``R``, ``A``, ``Y``,
            and ``S`` have shape
            ``(num_intervals, 6, self.num_velocities)``; and ``Adginv`` has shape
            ``(num_intervals, 6, 6)``.
        """
        (
            segment_indices,
            H_flat,
            mass_weights,
            g_local,
            S,
            Sd,
            deta_dq,
            detad_dq,
            Adginv,
        ) = self._inverse_dynamics_interval_kinematics(
            q,
            v,
            a,
        )

        zeros_6n = jnp.zeros((6, self.num_velocities), dtype=q.dtype)
        zeros_6 = jnp.zeros((6,), dtype=q.dtype)
        carry_init = (
            self.g0,
            zeros_6,
            zeros_6,
            zeros_6n,
            zeros_6n,
            zeros_6n,
            zeros_6n,
        )

        def propagate_interval(
            carry: tuple[Array, Array, Array, Array, Array, Array, Array],
            local: tuple[Array, Array, Array, Array, Array, Array],
        ) -> tuple[
            tuple[Array, Array, Array, Array, Array, Array, Array],
            tuple[Array, Array, Array, Array, Array, Array, Array, Array],
        ]:
            (
                g_base,
                eta_base,
                etad_base,
                J_base,
                Jdot_base,
                R_base,
                A_base,
            ) = carry
            g_local_i, Adginv_i, S_i, Sd_i, deta_dq_i, detad_dq_i = local

            eta_local = S_i @ v
            etad_local = S_i @ a + Sd_i @ v
            eta_plus = eta_base + eta_local  # Intermediate velocity twist
            etad_plus = etad_base + etad_local + se3.small_adjoint(eta_base) @ eta_local

            g_tip = g_base @ g_local_i
            eta_tip = Adginv_i @ eta_plus
            etad_tip = Adginv_i @ etad_plus

            J_pre = J_base + S_i
            Jdot_pre = Jdot_base + Sd_i - se3.small_adjoint(eta_local) @ J_pre
            J_tip = Adginv_i @ J_pre
            Jdot_tip = Adginv_i @ Jdot_pre

            R_local = se3.small_adjoint(eta_plus) @ S_i + deta_dq_i
            R_tip = Adginv_i @ (R_base + R_local)

            A_local = (
                se3.small_adjoint(etad_plus) @ S_i
                + se3.small_adjoint(eta_base) @ deta_dq_i
                + detad_dq_i
            )
            A_pre = A_base - se3.small_adjoint(eta_local) @ R_base + A_local
            A_tip = Adginv_i @ A_pre
            Y_tip = Jdot_tip + R_tip

            carry_next = (
                g_tip,
                eta_tip,
                etad_tip,
                J_tip,
                Jdot_tip,
                R_tip,
                A_tip,
            )
            output = (
                g_tip,
                eta_tip,
                etad_tip,
                J_tip,
                Jdot_tip,
                R_tip,
                A_tip,
                Y_tip,
            )
            return carry_next, output

        (
            _,
            (
                g,
                eta,
                etad,
                J,
                Jdot,
                R,
                A,
                Y,
            ),
        ) = lax.scan(
            propagate_interval,
            carry_init,
            (g_local, Adginv, S, Sd, deta_dq, detad_dq),
        )

        return (
            segment_indices,
            H_flat,
            mass_weights,
            g,
            eta,
            etad,
            J,
            Jdot,
            R,
            A,
            Y,
            Adginv,
            S,
        )

    def _inertial_motion_nodes(self, q):
        """Prepare constant-strain cells shared by matrix and product rules.

        Args:
            q: Configuration, shape ``(nq,)``.

        Returns:
            Integrated twists ``(nodes, 6)``, local bases ``(nodes, 6, m)``,
            global velocity indices ``(nodes, m)``, and weighted spatial inertias.
            Padded indices equal ``num_velocities``.
        """
        _, qi = self.split_configuration(q)
        points, _ = vmap(scale_gaussian_quadrature, in_axes=(None, None, 0, 0))(
            self.integration_points,
            self.integration_weights,
            self.L_cum[:-1],
            self.L_cum[1:],
        )
        steps = jnp.diff(points, axis=1)
        ids, mask = self._segment_local_dof_layout()
        bases = self.B_xi.reshape(self.num_segments, 6, self.num_internal_dofs)
        bases = vmap(lambda b, i, m: b[:, i] * m[None])(bases, ids, mask)
        references = self.xi_ref.reshape(self.num_segments, 6)
        segment = jnp.repeat(jnp.arange(self.num_segments), steps.shape[1])
        local_ids = ids[segment]
        local_mask = mask[segment]
        basis = steps.reshape(-1, 1, 1) * bases[segment]
        omega = (
            jnp.einsum("nij,nj->ni", basis, qi[local_ids] * local_mask)
            + steps.reshape(-1, 1) * references[segment]
        )
        inertias = self.weighted_inertias
        if not self._has_custom_inertia:
            inertias = jnp.concatenate(
                (inertias, jnp.zeros_like(inertias[:, :1])), axis=1
            )
        indices = jnp.where(
            local_mask, local_ids + self.num_base_velocities, self.num_velocities
        )
        return omega, basis, indices, inertias.reshape(-1, inertias.shape[-1])

    def _inertial_derivative_nodes(self, q, v, a):
        """Prepare local blocks for shared inertial-effort Jacobians.

        Args:
            q: Configuration, shape ``(nq,)``.
            v: Generalized velocity, shape ``(nv,)``.
            a: Fixed acceleration, shape ``(nv,)``.

        Returns:
            Local operator arrays, global velocity indices, and weighted inertias.
        """
        omega, basis, indices, inertias = self._inertial_motion_nodes(q)
        operators = vmap(
            lambda w, b, v, a: _inertia_derivatives.local_operators(
                w,
                b,
                jnp.zeros_like(b),
                jnp.zeros_like(b),
                0.0,
                v,
                a,
                eps=self.global_eps,
                tangent_eps=self.tangent_eps,
                quadratic=False,
            )
        )(omega, basis, jnp.pad(v, (0, 1))[indices], jnp.pad(a, (0, 1))[indices])
        return operators, indices, inertias

    def _project_inertial_wrenches(self, subspaces, totals, root, base_j, indices):
        """Sum cell contributions before scattering segment effort columns.

        Args:
            subspaces: Local subspaces in the wrench frames, shape ``(nodes, 6, m)``.
            totals: Composite wrenches, shape ``(nodes, 6, columns)``.
            root: Composite root wrench, shape ``(6, columns)``.
            base_j: Root motion map, shape ``(6, nv)``.
            indices: Global velocity indices, shape ``(nodes, m)``.

        Returns:
            Generalized effort columns, shape ``(nv, columns)``.
        """
        n = self.num_segments
        cells = subspaces.shape[0] // n
        local_size, columns = subspaces.shape[-1], totals.shape[-1]
        subspaces = subspaces.reshape(n, cells * 6, local_size)
        totals = totals.reshape(n, cells * 6, columns)
        efforts = jnp.swapaxes(subspaces, 1, 2) @ totals
        ids = indices.reshape(n, cells, local_size)[:, 0]
        result = jnp.zeros((self.num_velocities, columns), dtype=totals.dtype)
        result = result.at[ids.reshape(-1)].add(
            efforts.reshape(-1, columns), mode="drop"
        )
        return result + base_j.T @ root if self.floating_base else result

    def _recursive_state_pushforward_nodes(self, q, v, dq, dv):
        """Prepare local body operators contracted with one state direction.

        Args:
            q: Configuration, shape ``(nq,)``.
            v: Generalized velocity, shape ``(nv,)``.
            dq: Configuration direction, shape ``(nq,)``.
            dv: Velocity direction, shape ``(nv,)``.

        Returns:
            Inverse adjoints, body pose variations, and paired motion operators
            and directions; global velocity indices and weighted spatial
            inertias for the shared forward/backward scan.
        """
        omega, basis, indices, inertias = self._inertial_motion_nodes(q)
        q_indices = indices + self.num_base_coordinates - self.num_base_velocities
        local_dq = jnp.pad(dq, (0, 1))[q_indices]

        def local(w, b, v, dq, dv):
            zero = jnp.zeros_like(b)
            return _inertia_derivatives.local_operators_pushforward(
                self,
                w,
                b,
                zero,
                b @ dq,
                zero,
                zero,
                v,
                dv,
            )

        operators = vmap(local)(
            omega,
            basis,
            jnp.pad(v, (0, 1))[indices],
            local_dq,
            jnp.pad(dv, (0, 1))[indices],
        )
        return operators, indices, inertias

    @eqx.filter_jit
    def _inertial_force_jacobians(
        self,
        q: Array,
        v: Array,
        a: Array,
    ) -> tuple[Array, Array]:
        """
        Recurse the composite wrench and its Jacobians from tip to base.

        These derivatives describe inertial effort ``M @ a + Cv + G``.
        Passive elastic/damping forces are excluded. Differentiate
        :meth:`inverse_dynamics` for the complete required generalized effort.

        At an interval, ``F_res`` is the resultant spatial wrench
        produced by that interval and every interval downstream toward the
        robot tip, transported into the current interval's base frame. It is
        ordered as ``[moment, force]`` and is projected into generalized
        coordinates by ``S.T @ F_res``.

        Args:
            q (Array): Generalized coordinates. Shape is
                ``(self.num_coordinates,)``.
            v (Array): Active generalized velocities. Shape is
                ``(self.num_velocities,)``.
            a (Array): Active generalized accelerations. Shape is
                ``(self.num_velocities,)``.

        Returns:
            tuple[Array, Array]: The inverse-dynamics derivatives
            ``(dID_dq, dID_dv)``. Their shapes are ``(self.num_velocities, self.num_coordinates)``
            and ``(self.num_velocities, self.num_velocities)``. The acceleration derivative
            ``dID/da`` is the generalized inertia matrix and should be
            obtained from the forward-dynamics primal or ``inertia_matrix``.
        """
        if (
            self.floating_base or self._has_custom_inertia
        ) and self._supports_analytical_inertia_derivatives():
            return _inertia_derivatives.inertial_force_jacobians(self, q, v, a)
        if not self._supports_analytical_inertia_derivatives():
            return super()._inertial_force_jacobians(q, v, a)
        (
            segment_indices,
            H_steps,
            mass_weights,
            g,
            eta,
            etad,
            J,
            _,
            R,
            A,
            Y,
            Adginv,
            S,
        ) = self._inverse_dynamics_jacobian_forward_pass(q, v, a)

        zeros_6 = jnp.zeros((6,), dtype=q.dtype)
        zeros_6n = jnp.zeros((6, self.num_velocities), dtype=q.dtype)
        zeros_nn = jnp.zeros((self.num_velocities, self.num_velocities), dtype=q.dtype)
        B_xi_segments = self.B_xi.reshape(
            self.num_segments,
            6,
            self.num_velocities,
        )
        xi_ref_segments = self.xi_ref.reshape(self.num_segments, 6)
        carry_init = (
            zeros_6,
            zeros_6n,
            zeros_6n,
            zeros_nn,
            zeros_nn,
        )

        def propagate_interval_backward(
            carry: tuple[Array, Array, Array, Array, Array],
            step_idx: Array,
        ) -> tuple[
            tuple[Array, Array, Array, Array, Array],
            None,
        ]:
            (
                F_res_child,
                dF_res_dq_child,
                dF_res_dv_child,
                dID_dq,
                dID_dv,
            ) = carry

            segment_idx = segment_indices[step_idx]
            mass_diagonal = mass_weights[step_idx] * jnp.diagonal(
                self.M_segments[segment_idx]
            )
            g_i = g[step_idx]
            eta_i = eta[step_idx]
            etad_i = etad[step_idx]
            J_i = J[step_idx]
            R_i = R[step_idx]
            A_i = A[step_idx]
            Y_i = Y[step_idx]
            Adginv_i = Adginv[step_idx]
            S_i = S[step_idx]

            def mass_action(value: Array) -> Array:
                shape = (mass_diagonal.shape[0],) + (1,) * (value.ndim - 1)
                return mass_diagonal.reshape(shape) * value

            M_eta = mass_action(eta_i)
            gravity_i = se3.adjoint_inverse(g_i) @ self.g
            F_i = (
                mass_action(etad_i)
                + se3.coadjoint_action(eta_i, M_eta)
                - mass_action(gravity_i)
            )

            def convective_force_jacobian(twist_jacobian: Array) -> Array:
                mass_twist_jacobian = mass_action(twist_jacobian)
                return vmap(
                    se3.coadjoint_action,
                    in_axes=(None, 1),
                    out_axes=1,
                )(eta_i, mass_twist_jacobian) + vmap(
                    se3.coadjoint_action,
                    in_axes=(1, None),
                    out_axes=1,
                )(twist_jacobian, M_eta)

            configuration_convective_jacobian = convective_force_jacobian(R_i)
            velocity_convective_jacobian = convective_force_jacobian(J_i)
            gravity_twist_jacobian = vmap(
                se3.small_adjoint_action,
                in_axes=(None, 1),
                out_axes=1,
            )(gravity_i, J_i)

            F_res_tip = F_res_child + F_i
            dF_res_dq_tip = (
                dF_res_dq_child
                + mass_action(A_i)
                + configuration_convective_jacobian
                - mass_action(gravity_twist_jacobian)
            )
            dF_res_dv_tip = (
                dF_res_dv_child + mass_action(Y_i) + velocity_convective_jacobian
            )

            coAdg = Adginv_i.T
            F_res = coAdg @ F_res_tip
            dF_res_dq = coAdg @ dF_res_dq_tip
            dF_res_dv = coAdg @ dF_res_dv_tip

            dF_res_dq = dF_res_dq + vmap(
                se3.coadjoint_action,
                in_axes=(1, None),
                out_axes=1,
            )(S_i, F_res)

            B_xi_i = B_xi_segments[segment_idx]
            xi_ref_i = xi_ref_segments[segment_idx]
            H_i = H_steps[step_idx]

            dSTF_res_dq = motion_subspace_wrench_jacobian(
                H_i * (B_xi_i @ q + xi_ref_i), H_i * B_xi_i, F_res, eps=self.global_eps
            )

            dID_dq = dID_dq + S_i.T @ dF_res_dq + dSTF_res_dq
            dID_dv = dID_dv + S_i.T @ dF_res_dv

            carry_next = (
                F_res,
                dF_res_dq,
                dF_res_dv,
                dID_dq,
                dID_dv,
            )
            return carry_next, None

        num_intervals = segment_indices.shape[0]
        reverse_indices = jnp.arange(
            num_intervals - 1,
            -1,
            -1,
            dtype=jnp.int32,
        )
        (
            (
                _,
                _,
                _,
                dID_dq,
                dID_dv,
            ),
            _,
        ) = lax.scan(
            propagate_interval_backward,
            carry_init,
            reverse_indices,
        )

        return dID_dq, dID_dv

    @eqx.filter_jit
    def _inertial_force_state_pushforward(
        self,
        q: Array,
        v: Array,
        a: Array,
        q_directions: Array,
        v_directions: Array,
    ) -> Array:
        """Apply the state derivative of inertial effort to direction columns.

        Args:
            q: Configuration, shape ``(num_coordinates,)``.
            v: Generalized velocity, shape ``(num_velocities,)``.
            a: Fixed generalized acceleration, shape ``(num_velocities,)``.
            q_directions: Configuration directions, shape ``(nq, k)``.
            v_directions: Velocity directions, shape ``(nv, k)``.

        Returns:
            Direction columns of ``M @ a + Cv + G``, shape ``(nv, k)``.
        """
        if self._supports_analytical_inertia_derivatives():
            return _inertia_derivatives.inertial_state_directions(
                self, q, v, a, q_directions, v_directions
            )

        def inertial_force(position, velocity):
            mass, convective, gravity = self.dynamics_terms(
                position, velocity, backend="jax"
            )
            return mass @ a + convective + gravity

        return vmap(
            lambda dq, dv: jvp(inertial_force, (q, v), (dq, dv))[1],
            in_axes=(1, 1),
            out_axes=1,
        )(q_directions, v_directions)

    def _analytical_inverse_dynamics_jvp(self, primals, tangents):
        """Supply supported PCS actions to inverse-dynamics composition.

        Args:
            primals: Model, configuration, velocity, and acceleration.
            tangents: Corresponding directions; inactive leaves are ``None``.

        Returns:
            Required effort and direction, or ``None`` for unsupported inertia or state layouts.
        """
        if not self._supports_analytical_inertia_derivatives():
            return None
        return _derivatives.inverse_dynamics_jvp(primals, tangents)

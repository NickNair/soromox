import math
from collections.abc import Callable
from dataclasses import replace
from typing import Any, Self

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array, lax, vmap

from soromox.actuation.core import Actuator, PassiveElement
from soromox.actuation.friction import (
    ThreadlikeFriction,
    integrate_accumulated_turn,
    threadlike_tangent,
    threadlike_turn_rate,
    threadlike_turning_angle,
)
from soromox.actuation.threadlike import (
    BaseThreadlikeRoutingParams,
    ThreadlikeRouting,
)
from soromox.autodiff import custom_jvp_enabled
from soromox.execution import (
    GVS_ACTUATION,
    GVS_DYNAMICS,
    GVS_KINEMATICS,
    ExecutionBackend,
    GVSBackendParams,
    InertiaSolver,
    default_gvs_block_dim,
    dispatch_actuation_force,
    dispatch_actuation_matrix,
    dispatch_dynamics_terms,
    dispatch_kinematics,
    dispatch_kinematics_abscissa_batched,
    evaluate_forward_dynamics,
)
from soromox.execution.transforms import (
    _assemble_forward_dynamics,
    evaluate_dynamics_terms,
)
from soromox.systems import _inertia_derivatives
from soromox.systems.components import (
    ContinuumLinkParams,
    IsotropicMaterial,
    IsotropicMaterialParams,
)
from soromox.systems.components.inertia import (
    has_custom_inertia,
    mass_first_moment,
    weighted_inertias,
)
from soromox.systems.gvs import (
    _constitutive,
    _derivatives,
)
from soromox.systems.gvs import _dynamics as _gvs_dynamics
from soromox.systems.gvs import _kinematics as general_kinematics
from soromox.systems.gvs._assembly import assign_gvs_runtime_arrays
from soromox.systems.gvs._material import (
    parallel_sections,
    prepare_sectional_operators,
    section_groups,
)
from soromox.systems.gvs._runtime import SegmentRuntimeData
from soromox.systems.gvs._strain_operands import (
    strain_operands,
    supports_strain_parameterization,
)
from soromox.systems.gvs.construction import (
    _prepare_material_operators,
    _resolve_structure,
    _strain_basis_at_points,
    material_operators_from_params,
    params_and_structure_from_segments,
    section_dimensions_at_points,
    section_properties_at_points,
)
from soromox.systems.gvs.joint_bases import (
    B_Cylindrical,
    B_Fixed,
    B_Free,
    B_Helical,
    B_Planar,
    B_Prismatic,
    B_Revolute,
    B_Spherical,
)
from soromox.systems.gvs.operands import JointOperand
from soromox.systems.gvs.params import GVSParams
from soromox.systems.gvs.primitives import Basis, Joint
from soromox.systems.gvs.specs import GVSSegment
from soromox.systems.gvs.strain_bases import (
    B_IMQ,
    B_Chebychev,
    B_Fourier,
    B_Gaussian,
    B_LegendrePolynomial,
    B_Monomial,
    dB_Chebychev,
    dB_Fourier,
    dB_Gaussian,
    dB_IMQ,
    dB_LegendrePolynomial,
    dB_Monomial,
)
from soromox.systems.gvs.strain_parameterization import FixedBasisStrainParameterization
from soromox.systems.gvs.strain_parameterization._layout import (
    parameterization_layout,
)
from soromox.systems.gvs.structures import (
    GVSJointStructure,
    GVSLinkStructure,
    GVSStrainBasisStructure,
    GVSStructure,
)
from soromox.systems.params import _contains_tracer
from soromox.systems.soft_robot import SoftRobot
from soromox.utils.geometry import poses
from soromox.utils.integration import gauss_quadrature
from soromox.utils.lie_algebra import se3, so3
from soromox.utils.numerics import safe_divide, safe_norm, safe_normalize

__all__ = ["GVS"]

_DEFAULT_NUM_DYNAMICS_PREFIX_BUCKETS = 4


def _equal_count_prefix_buckets(
    active_prefixes: tuple[int, ...], bucket_count: int
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Partition ordered segments into equally populated prefix buckets."""
    effective_bucket_count = min(bucket_count, len(active_prefixes))
    bucket_ends = tuple(
        math.ceil(len(active_prefixes) * index / effective_bucket_count)
        for index in range(1, effective_bucket_count + 1)
    )
    widths = tuple(active_prefixes[end - 1] for end in bucket_ends)
    bucket_indices = tuple(
        next(index for index, end in enumerate(bucket_ends) if segment < end)
        for segment in range(len(active_prefixes))
    )
    return widths, bucket_indices


class GVS(SoftRobot):
    """
    Geometric Variable Strain (GVS) model for 3D soft continuum robots.

    This class implements the geometric and dynamic modeling of a 3D soft robot
    using the Cosserat rod theory with geometric variable strain parametrizations.
    It supports computation of forward kinematics, Jacobians, and dynamic matrices
    for robots with arbitrary combinations of link cross-sections, joint types, and
    strain basis functions.

    Attributes:
        num_segments: Number of segments (links) in the robot.
        max_dof: Maximum number of degrees of freedom (DOFs) per link or joint.
        max_num_gauss_points: Maximum number of Gauss points per link used for integration.
        max_num_integration_points: Maximum number of integration points per link (= max_num_gauss_points + 2).
        num_dofs: Total number of DOFs for the robot (sum of joint + link DOFs).
        num_padded_dofs: Theoretical maximum number of DOFs (num_segments * 2 * max_dof).
        num_dynamics_prefix_buckets: Upper bound on the number of specialized
            active-DOF widths compiled for the dynamics reductions. A segment
            can depend only on its own and preceding segments' DOFs, so ordered
            segments are grouped into at most this many buckets and each bucket
            reduces only up to its largest required DOF prefix. Higher values
            remove more zero-padded arithmetic, but add compiled branches and
            can increase JAX compilation time. The default is 4; a value of 1
            uses one full-width reduction branch.
        active_dof_map: Basis matrix mapping active DOFs into the full padded
            joint/link coordinate space.
        backend_params: Optional tuning parameters for the GVS execution
            backend. The default rounds the coordinate count plus two force columns
            up to a multiple of 64 threads, capped at 320.
        scale_rotational_basis_by_length: If True, apply scaling to the angular component of the strain basis matrix for improved numerical stability.
        segment_lengths, segment_end_positions: Length of each link, and cumulative link lengths.
        num_integration_points: Number of integration/evaluation points for each link.
        dofs_per_segment: Number of DOFs for each link/joint pair (shape: num_segments x 2).
        integration_points, integration_weights: Gauss quadrature nodes and weights for each link.
        sectional_elastic, sectional_viscous: Physical stiffness and damping
            at interior Gauss points, stored as six diagonal entries with a
            singleton final axis unless a link supplies a dense material.
        mass_matrices: Mass matrices at integration points. Generalized link
            stiffness and damping are stored canonically in ``params.segments[i].link``.
        B_joint, B_Xs, B_Z1, B_Z2: Basis matrices for joints and links at quadrature points and intermediate points.
        xi_ref_joint, xi_ref_Xs, xi_ref_Z1, xi_ref_Z2: Reference strain vectors for joints and links.
        joint_stiffness: Cached padded joint stiffness matrices. Canonical joint
            stiffness and damping are stored in ``params.segments[i].joint``.
        K_full: Precomputed full stiffness matrix for the robot.
        D_full: Precomputed full damping matrix for the robot.
        g0: Initial pose of the robot base as an SE(3) transformation matrix.
        g: Gravitational acceleration vector in 6D wrench form.
        basis_type_index: Index of the strain basis type used for each segment.
        basis_active_params, basis_order_params: Parameters controlling the strain
            basis DOFs and orders.

    Notes
    -----
    - The GVS model generalizes PCS by allowing the strain distribution in each segment
      to be expressed in arbitrary basis functions (monomials, Fourier, Gaussian, etc.),
      rather than assuming it to be constant.
    - The strain vector per segment is composed of 6 components:
      [kappa_x, kappa_y, kappa_z, sigma_x, sigma_y, sigma_z]. The material-frame
      local x-axis is the longitudinal backbone direction, independent of the
      base pose's orientation in the inertial frame. Consequently, sigma_x = 1
      represents a straight, unstretched link along local x, while sigma_y and
      sigma_z represent transverse shear.
    - The joint and link strain contributions are treated separately, with their DOFs
      padded or truncated to `max_dof` for consistent computation.
    - Link cross-section geometry can vary along the length and supports circular,
      rectangular, and elliptical shapes.

    References:
        Renda, F., Armanini, C., Lebastard, V., Candelier, F., & Boyer, F. (2020).
        A geometric variable-strain approach for static modeling of soft manipulators
        with tendon and fluidic actuation. IEEE Robotics and Automation Letters,
        5(3), 4006-4013.

        Boyer, F., Lebastard, V., Candelier, F., & Renda, F. (2020). Dynamics of
        continuum and soft robots: A strain parameterization based approach. IEEE
        Transactions on Robotics, 37(3), 847-863.

        Mathew, A. T., Feliu-Talegon, D., Alkayas, A. Y., Boyer, F., & Renda, F.
        (2025). Reduced order modeling of hybrid soft-rigid robots using global,
        local, and state-dependent strain parameterization. The International
        Journal of Robotics Research, 44(1), 129-154.
    """

    # Static attributes
    num_segments: int = eqx.field(static=True)  # Number of links in the robot
    max_dof: int = eqx.field(
        static=True
    )  # Maximum number of DOFs for one link of the robot
    max_num_gauss_points: int = eqx.field(
        static=True
    )  # Maximum number of Gauss points for one link of the robot
    max_num_integration_points: int = eqx.field(
        static=True
    )  # Maximum number of integration points for one link of the robot
    num_gauss_points: Array

    num_padded_dofs: int = eqx.field(
        static=True
    )  # Total number of DOFs for the robot, considering the maximum DOFs per link: num_segments * 2 * max_dof
    num_dynamics_prefix_buckets: int = eqx.field(static=True)
    active_dof_prefixes: tuple[int, ...] = eqx.field(static=True)

    backend: ExecutionBackend = eqx.field(static=True, default="auto")
    backend_params: GVSBackendParams = eqx.field(static=True)

    Z1: float = eqx.field(static=True, default=0.5 - math.sqrt(3) / 6)
    Z2: float = eqx.field(static=True, default=0.5 + math.sqrt(3) / 6)

    active_dof_map: Array  # Active-DOF basis for the padded coordinate space.
    # Active selectors by segment/block.
    active_dof_map_blocks: Array
    scale_rotational_basis_by_length: bool = eqx.field(static=True)

    # Dynamic attributes
    segment_lengths: Array  # List of lengths for each link (num_segments, )
    segment_end_positions: Array  # Cumulative lengths of the links (num_segments + 1, )
    num_integration_points: (
        Array  # List of number of evaluation points for each link (num_segments, )
    )
    dofs_per_segment: Array  # List of number of DOFs for each link (num_segments, )
    integration_points: Array  # List of integration points for each link (num_segments, max_num_integration_points)
    integration_weights: Array  # List of weights for each link (num_segments, max_num_integration_points)
    # Length-scaled non-endpoint quadrature weights.
    inner_integration_weights: Array
    mass_diagonals: Array
    # Model-invariant operands reused by the batched Warp dynamics backend.
    cell_widths: Array
    link_basis_rows: Array
    scaled_B_Z1_values: Array
    scaled_B_Z2_values: Array
    weighted_inertias: Array
    gravity_base: Array

    B_joint: Array
    B_Xs: Array
    B_Z1: Array
    B_Z2: Array

    xi_ref_joint: Array
    xi_ref_Xs: Array
    xi_ref_Z1: Array
    xi_ref_Z2: Array

    joint_stiffness: Array  # Joint stiffness matrix (num_segments, max_dof, max_dof)
    # Precomputed full stiffness and damping matrices
    K_full: Array  # Full stiffness matrix (num_padded_dofs, num_padded_dofs)
    K: Array  # Active-coordinate stiffness matrix (num_dofs, num_dofs)
    D_full: Array  # Full damping matrix (num_padded_dofs, num_padded_dofs)
    D_active: Array  # Active-coordinate damping matrix (num_dofs, num_dofs)
    # Geometry reference operators: Cowper shear/damping use nu=0 here.
    # link_matrices_from_material evaluates them at the supplied material nu.
    young_stiffness_operator: Array
    shear_stiffness_operator: Array
    material_damping_operator: Array
    # Shape (segments, points, 6, 1) for diagonal laws or (..., 6, 6) for dense laws.
    sectional_elastic: Array
    sectional_viscous: Array
    gather_indices: Array  # Indices for active-to-padded coordinate gather
    gather_mask: Array  # Valid-entry mask for active-to-padded coordinate gather
    # Runtime-shaped maps consumed by the optional Warp dynamics backend.
    joint_local_to_global: Array
    joint_global_to_local: Array
    link_local_to_global: Array
    link_global_to_local: Array
    active_dofs_per_segment: Array

    g0: Array  # Initial base pose (4,4)
    g: Array  # Gravity vector (6,)

    # Addition to compute forward kinematics at s
    basis_type_index: Array  # Index of the basis type for each segment (num_segments,)
    basis_active_params: Array  # Parameters for the basis DOFs (num_segments, max_dof)
    basis_order_params: (
        Array  # Parameters for the basis orientation (num_segments, max_dof)
    )
    cross_section_geometry_index: Array  # CrossSectionGeometry index for each segment
    radius_params: Array  # Circular params (num_segments, 2)
    height_params: Array  # Rectangular height params (num_segments, 2)
    width_params: Array  # Rectangular width params (num_segments, 2)
    semi_major_params: Array  # Elliptical semi-major params (num_segments, 2)
    semi_minor_params: Array  # Elliptical semi-minor params (num_segments, 2)
    params: GVSParams
    _cross_section_coefficients: Array
    structure: GVSStructure = eqx.field(static=True)

    def __init__(
        self,
        params: GVSParams,
        structure: GVSStructure,
        actuators: Actuator | tuple[Actuator, ...] | None = None,
        passive_elements: PassiveElement | tuple[PassiveElement, ...] | None = (),
        num_dynamics_prefix_buckets: int = _DEFAULT_NUM_DYNAMICS_PREFIX_BUCKETS,
        backend: ExecutionBackend = "auto",
        backend_params: GVSBackendParams | None = None,
        base_pose: Array | None = None,
        floating_base: bool = False,
        inertia_solver: InertiaSolver = "auto",
        **kwargs: Any,
    ) -> None:
        """Initialize a GVS robot from typed parameters and static structure.

        Args:
            base_pose: Fixed base pose as translation and orientation; omitted for a floating base.
            floating_base: Whether base pose and velocity are included in the runtime state.
            params: Canonical dynamic link, joint, gravity, and base-pose
                parameters.
            structure: Static segment, strain-basis, quadrature, and padding
                configuration corresponding to ``params``.
            actuators: Optional actuator or tuple of actuators attached to the
                model.
            passive_elements: Optional passive element or tuple of passive
                elements. Pass ``None`` or an empty tuple to disable them.
            num_dynamics_prefix_buckets: Upper bound on the number of
                specialized active-DOF widths compiled for dynamics. Ordered
                segments are grouped into at most this many buckets, and each
                bucket reduces only up to the largest causal DOF prefix needed
                by one of its segments. Higher values remove more zero-padded
                arithmetic, but add compiled branches and can increase JAX
                compilation time. The default is 4; a value of 1 uses one
                full-width reduction branch.
            inertia_solver: Static implementation of the inertia equation within
                forward dynamics. ``"auto"`` uses spatial block elimination on
                CPU with JAX/auto and dense factorization on accelerators or with
                explicit Warp. Subclasses default to dense solves on all devices.
                ``"dense"`` forces the dense inertia solve;
                ``"spatial"`` forces JAX spatial elimination on CPU or GPU.
                Applies to forward evaluation and its derivatives. See
                ``with_inertia_solver`` for supported combinations.
            backend: Preferred execution backend for accelerated GVS methods.
                ``"auto"`` selects Warp on GPU and JAX on CPU. Currently the
                Warp implementation covers supported kinematics and dynamics
                operations. Transformations that request derivatives always
                use JAX. JAX array placement selects the device.
            backend_params: Optional tuning parameters for accelerated GVS
                execution. The default block size is selected from the model's
                active coordinate count.
            **kwargs: Additional keyword arguments forwarded to
                :class:`BaseContinuumSoftRobot`.

        Raises:
            TypeError: If ``params`` or ``structure`` has the wrong type.
            ValueError: If the parameter arrays are inconsistent with the
                static structure or an actuator configuration is invalid.

        Returns:
            None. Initializes the instance and validates its static layout.
        """
        if not isinstance(params, GVSParams):
            raise TypeError("params must be a GVSParams instance.")
        if not isinstance(structure, GVSStructure):
            raise TypeError("structure must be a GVSStructure instance.")
        if isinstance(num_dynamics_prefix_buckets, bool) or not isinstance(
            num_dynamics_prefix_buckets, int
        ):
            raise TypeError("num_dynamics_prefix_buckets must be an integer.")
        if num_dynamics_prefix_buckets < 1:
            raise ValueError("num_dynamics_prefix_buckets must be positive.")
        if backend not in ("auto", "jax", "warp"):
            raise ValueError(
                f"backend must be one of 'auto', 'jax', or 'warp', got {backend!r}."
            )
        if backend_params is not None and not isinstance(
            backend_params, GVSBackendParams
        ):
            raise TypeError("backend_params must be a GVSBackendParams instance.")
        params.validate_for_update_against_structure(structure)
        packed = params._pack(structure)
        structure = _resolve_structure(packed, structure)
        resolved_base_pose = None if floating_base else base_pose
        super().__init__(
            base_pose=resolved_base_pose,
            floating_base=floating_base,
            inertia_solver=inertia_solver,
            **kwargs,
        )

        if backend == "warp" and any(
            not supports_strain_parameterization(segment.strain_parameterization)
            for segment in params.segments
        ):
            raise NotImplementedError(
                "No native Warp adapter is available for this strain parameterization."
            )
        self.params = params
        self._cross_section_coefficients = packed.link.cross_section.coefficients
        self.structure = structure
        self.num_dynamics_prefix_buckets = num_dynamics_prefix_buckets
        self.backend = backend
        self.scale_rotational_basis_by_length = bool(
            structure.scale_rotational_basis_by_length
        )
        assign_gvs_runtime_arrays(
            self,
            segments=structure.segments,
            params=packed,
            max_dof=structure.max_dof,
            max_num_gauss_points=structure.max_num_gauss_points,
            g=params.gravity,
            p0=self._kinematic_base_pose,
        )
        if backend_params is None:
            backend_params = GVSBackendParams(
                warp_block_dim=default_gvs_block_dim(self.num_velocities)
            )
        self.backend_params = backend_params
        self._configure_actuation(actuators, passive_elements)
        self.precompute()

    @staticmethod
    def params_from_segments(
        segments: list[GVSSegment] | tuple[GVSSegment, ...],
        *,
        gravity: Array | None = None,
        max_dof: int | None = None,
        max_num_gauss_points: int | None = None,
        scale_rotational_basis_by_length: bool = False,
    ) -> tuple[GVSParams, GVSStructure]:
        """Build typed GVS params and static structure from segment specs.

        This is the user-facing bridge between the natural GVS construction
        language, a sequence of ``GVSSegment`` objects, and the typed PyTree
        params used for JAX-friendly updates. Per-segment choices such as joint
        family, basis family, quadrature count, and cross-section family remain
        static in ``GVSStructure``. Numeric link, joint, and reference-strain
        values are copied into ``GVSParams``.
        Gravity is physical model data. Fixed mounting is supplied separately
        when constructing :class:`GVS`.

        Args:
            segments: Non-empty sequence of joint-link-basis segment
                specifications.
            gravity: Optional world-frame gravity vector with shape ``(3,)``.
            max_dof: Optional common padded dimension for every link and joint
                generalized matrix. The required maximum is inferred when
                omitted.
            max_num_gauss_points: Optional common quadrature padding size. The
                largest segment rule is used when omitted.
            scale_rotational_basis_by_length: Whether to divide rotational
                strain-basis rows by their link length.

        Returns:
            A tuple containing canonical :class:`GVSParams` and its matching
            static :class:`GVSStructure`.

        Raises:
            KeyError: If a segment uses an unsupported joint or basis type.
            ValueError: If no segments are supplied, a specification is
                invalid, or a requested padding size is too small.
        """
        return params_and_structure_from_segments(
            segments,
            gravity=gravity,
            max_dof=max_dof,
            max_num_gauss_points=max_num_gauss_points,
            scale_rotational_basis_by_length=scale_rotational_basis_by_length,
        )

    @classmethod
    def from_segments(
        cls,
        segments: list[GVSSegment] | tuple[GVSSegment, ...],
        *,
        gravity: Array | None = None,
        base_pose: Array | None = None,
        max_dof: int | None = None,
        max_num_gauss_points: int | None = None,
        scale_rotational_basis_by_length: bool = False,
        num_dynamics_prefix_buckets: int = _DEFAULT_NUM_DYNAMICS_PREFIX_BUCKETS,
        **kwargs: Any,
    ) -> "GVS":
        """Construct a GVS model directly from user-facing segment specs.

        Omitted ``base_pose`` and ``gravity`` use the standard upright spatial
        mounting and negative-z Earth gravity.

        Args:
            segments: Non-empty sequence of joint-link-basis segment
                specifications.
            gravity: Optional world-frame gravity vector with shape ``(3,)``.
            base_pose: Optional base translation and unit quaternion with shape
                ``(7,)``.
            max_dof: Optional common padded dimension for link and joint
                generalized matrices.
            max_num_gauss_points: Optional common quadrature padding size.
            scale_rotational_basis_by_length: Whether to normalize rotational
                strain-basis rows by link length.
            num_dynamics_prefix_buckets: Upper bound on the number of
                specialized active-DOF widths compiled for dynamics. Segments
                are grouped in order, and each bucket reduces only up to its
                largest required causal DOF prefix. Higher values trade more
                compiled branches for less zero-padded arithmetic. The default
                is 4; a value of 1 uses one full-width reduction branch.
            **kwargs: Additional keyword arguments forwarded to the GVS
                constructor, including ``inertia_solver``, ``backend``, actuators,
                or passive elements. See ``with_inertia_solver``
                for solver choices and device routing.

        Returns:
            A fully initialized GVS model.

        Raises:
            TypeError: If a constructor argument has an invalid type.
            KeyError: If a segment uses an unsupported joint or basis type.
            ValueError: If a segment specification, padding size, parameter
                array, or attached component is invalid.
        """
        params, structure = cls.params_from_segments(
            segments,
            gravity=gravity,
            max_dof=max_dof,
            max_num_gauss_points=max_num_gauss_points,
            scale_rotational_basis_by_length=scale_rotational_basis_by_length,
        )
        return cls(
            params=params,
            structure=structure,
            num_dynamics_prefix_buckets=num_dynamics_prefix_buckets,
            base_pose=base_pose,
            **kwargs,
        )

    @property
    def is_planar(self) -> bool:
        """Return whether the system is planar.

        Returns:
            Always ``False`` because GVS uses spatial rigid transformations.
        """
        return False

    @property
    def segment_length(self) -> Array:
        """Return the per-segment backbone lengths.

        Returns:
            Array with shape ``(num_segments,)``.
        """
        return jnp.asarray(self.segment_lengths)

    def cross_section_geometry(
        self, q: Array, s: Array
    ) -> tuple[Array, Array, Array | None]:
        """Evaluate cross-section geometry at a backbone coordinate.

        Args:
            q: Generalized coordinates. Cross-section geometry is currently
                configuration-independent, but ``q`` is accepted to implement
                the common continuum-robot interface.
            s: Scalar global backbone coordinate.

        Returns:
            Tuple ``(geometry, outer_dimensions, inner_dimensions)`` from the
            same profiles used for mechanics. Inner dimensions are None for
            entirely solid models, or zero at solid stations of mixed models.
            ``geometry`` is the integer :class:`CrossSectionGeometry` tag.
            Outer dimensions contain radius (repeated to keep two entries)
            for a circle, height and width for a rectangle, or semi-major and
            semi-minor radii for an ellipse.

        Raises:
            ValueError: If ``s`` cannot be assigned to a segment.
        """
        segment_idx, s_local = self.classify_segment(s)
        length_i = self.segment_lengths[segment_idx]
        x = safe_divide(s_local, length_i, self.global_eps)
        has_cavities = any(segment.link.hollow for segment in self.structure.segments)

        def branch(structure):
            def evaluate(operand):
                coefficients, point = operand
                outer, inner = section_dimensions_at_points(
                    coefficients, structure, point
                )
                # All branches have two dimensions so mixed families can be vmapped.
                if outer.shape[-1] == 1:
                    outer = jnp.repeat(outer, 2)
                    if inner is not None:
                        inner = jnp.repeat(inner, 2)
                if has_cavities and inner is None:
                    inner = jnp.zeros_like(outer)
                return (
                    jnp.asarray(structure.cross_section_geometry, dtype=jnp.int32),
                    outer,
                    inner,
                )

            return evaluate

        return lax.switch(
            segment_idx,
            tuple(branch(segment.link) for segment in self.structure.segments),
            (self._cross_section_coefficients[segment_idx], x),
        )

    @staticmethod
    @eqx.filter_jit
    def _build_segment_i(
        *,
        joint_structure: GVSJointStructure,
        link_structure: GVSLinkStructure,
        basis_structure: GVSStrainBasisStructure | None,
        link_dof: int | None = None,
        length: Array,
        density: Array,
        cross_section_coefficients: Array,
        reference_strain: Array,
        joint_stiffness: Array,
        num_gauss_points: int,
        max_dof: int,
        max_num_integration_points: int,
        z1: float,
        z2: float,
    ) -> SegmentRuntimeData:
        """Build padded segment arrays with a computation reusable across robots.

        Args:
            joint_structure: Static joint family, axis, and kinematic choices.
            link_structure: Static cross-section geometry and profile metadata.
            basis_structure: Static strain basis family, selectors, and orders.
            link_dof: Active link-coordinate count; inferred from the basis when
                omitted.
            length: Physical link length in metres.
            density: Material density in kilograms per cubic metre.
            cross_section_coefficients: Packed section profile coefficients.
            reference_strain: Six material-frame reference strain components.
            joint_stiffness: Joint stiffness matrix before padding.
            num_gauss_points: Number of interior Gauss-Legendre points.
            max_dof: Padded width of the joint and link coordinate arrays.
            max_num_integration_points: Padded node count, including endpoints.
            z1: First normalized Magnus quadrature location within a cell.
            z2: Second normalized Magnus quadrature location within a cell.

        Returns:
            SegmentRuntimeData containing padded geometry, mass, basis,
            reference-strain, joint-stiffness, and quadrature arrays.
        """
        # === Joint attributes
        jointtype = joint_structure.type

        dof_joint = Joint.DICT_JOINT_TYPE_DOF[jointtype]
        K_joint = jnp.asarray(joint_stiffness)

        joint_operand = JointOperand(
            axis_idx=Joint.AXIS_MAP[joint_structure.axis],
            plane_idx=Joint.PLANE_MAP[joint_structure.plane],
            pitch=joint_structure.pitch,
        )

        # The joint family is structural data, known before tracing.
        joint_function = {
            "revolute": B_Revolute,
            "prismatic": B_Prismatic,
            "helical": B_Helical,
            "cylindrical": B_Cylindrical,
            "planar": B_Planar,
            "spherical": B_Spherical,
            "free": B_Free,
            "fixed": B_Fixed,
        }[jointtype]
        B_joint_full = Joint.make_B_branch(
            B_fn=joint_function, dof_joint=dof_joint, max_dof=max_dof
        )(joint_operand)
        strain_selector_joint = jnp.concatenate(
            [
                jnp.ones(dof_joint, dtype=bool),
                jnp.zeros(max_dof - dof_joint, dtype=bool),
            ]
        )

        xi_ref_joint = jnp.zeros((6,))
        K_joint = jnp.asarray(K_joint).reshape((dof_joint, dof_joint))
        K_joint_full = jnp.pad(
            K_joint,
            ((0, max_dof - dof_joint), (0, max_dof - dof_joint)),
            mode="constant",
        )  # shape (6, max_dof)

        # === Link attributes
        rho = jnp.asarray(density)
        L = jnp.asarray(length)

        # === Basis attributes
        if basis_structure is None:
            dof_link = link_dof
        else:
            basetype = basis_structure.type
            basistype_idx = Basis.BASISTYPE_MAP[basetype]
            with jax.ensure_compile_time_eval():
                Bdof = jnp.asarray(basis_structure.strain_selector).flatten()
                Bodr = jnp.asarray(basis_structure.basis_order).flatten()
                dof_link = int(Basis.DOF_BRANCHES[basistype_idx]((Bdof, Bodr)))
        xi_ref = jnp.asarray(reference_strain).reshape(6, 1)
        strain_selector_link = jnp.concatenate(
            [
                jnp.ones(dof_link, dtype=jnp.bool_),
                jnp.zeros(max_dof - dof_link, dtype=jnp.bool_),
            ]
        )

        # Gauss points and weights
        integration_points, integration_weights, num_integration_points_i = (
            gauss_quadrature(N_GQ=num_gauss_points)
        )

        deltas = (
            integration_points[1:] - integration_points[:-1]
        )  # Array of shape (num_integration_points - 1, )

        B_Xs = _strain_basis_at_points(basis_structure, integration_points, max_dof)
        B_Z1 = _strain_basis_at_points(
            basis_structure, integration_points[:-1] + z1 * deltas, max_dof
        )
        B_Z2 = _strain_basis_at_points(
            basis_structure, integration_points[:-1] + z2 * deltas, max_dof
        )

        # Compute the initial strain vectors at the integration points
        def xi_reffn(x: Array) -> Array:
            return xi_ref  # TODO: allow to have an expression for xi_ref

        xi_ref_Xs = vmap(xi_reffn)(integration_points).squeeze()
        xi_ref_Z1 = vmap(xi_reffn)(integration_points[:-1] + z1 * deltas).squeeze()
        xi_ref_Z2 = vmap(xi_reffn)(integration_points[:-1] + z2 * deltas).squeeze()

        # Compute the mass, stiffness, and damping matrices at the integration points
        Ix_p, Iy_p, Iz_p, A_p = section_properties_at_points(
            cross_section_coefficients, link_structure, integration_points
        )

        # Prepare the component vectors
        Ms_diag = jnp.stack([Ix_p, Iy_p, Iz_p, A_p, A_p, A_p], axis=1)  # Shape: (np, 6)

        # Pad the arrays to the maximum number of integration points and DOFs
        # Repeat the normalized terminal node so heterogeneous quadrature rows
        # remain nondecreasing and add only zero-width cells. Zero padding would
        # turn ``[..., 1]`` into ``[..., 1, 0, ...]`` and create a spurious
        # negative-width cell for runtime sample lookup.
        integration_points_full = jnp.pad(
            integration_points,
            (0, max_num_integration_points - num_integration_points_i),
            mode="edge",
        )
        integration_weights_full = jnp.pad(
            integration_weights,
            (0, max_num_integration_points - num_integration_points_i),
            mode="constant",
        )

        Ms_full = jnp.pad(
            rho * Ms_diag,
            ((0, max_num_integration_points - num_integration_points_i), (0, 0)),
        )
        B_Xs_full = jnp.pad(
            B_Xs,
            (
                (0, max_num_integration_points - num_integration_points_i),
                (0, 0),
                (0, 0),
            ),
            mode="constant",
        )
        B_Z1_full = jnp.pad(
            B_Z1,
            (
                (0, max_num_integration_points - num_integration_points_i),
                (0, 0),
                (0, 0),
            ),
            mode="constant",
        )
        B_Z2_full = jnp.pad(
            B_Z2,
            (
                (0, max_num_integration_points - num_integration_points_i),
                (0, 0),
                (0, 0),
            ),
            mode="constant",
        )

        xi_ref_Xs_full = jnp.pad(
            xi_ref_Xs,
            ((0, max_num_integration_points - num_integration_points_i), (0, 0)),
            mode="constant",
        )
        xi_ref_Z1_full = jnp.pad(
            xi_ref_Z1,
            ((0, max_num_integration_points - num_integration_points_i), (0, 0)),
            mode="constant",
        )
        xi_ref_Z2_full = jnp.pad(
            xi_ref_Z2,
            ((0, max_num_integration_points - num_integration_points_i), (0, 0)),
            mode="constant",
        )

        dofs_joint_link = jnp.stack([dof_joint, dof_link])

        strain_selector_segment = jnp.concatenate(
            [strain_selector_joint, strain_selector_link], axis=0
        )

        return SegmentRuntimeData(
            L=L,
            num_integration_points=jnp.array(num_integration_points_i),
            dofs_joint_link=dofs_joint_link,
            strain_selector=strain_selector_segment,
            integration_points=integration_points_full,
            integration_weights=integration_weights_full,
            mass_diagonals=Ms_full,
            B_joint=B_joint_full,
            B_Xs=B_Xs_full,
            B_Z1=B_Z1_full,
            B_Z2=B_Z2_full,
            xi_ref_joint=xi_ref_joint,
            xi_ref_Xs=xi_ref_Xs_full,
            xi_ref_Z1=xi_ref_Z1_full,
            xi_ref_Z2=xi_ref_Z2_full,
            joint_stiffness=K_joint_full,
        )

    def _compact_link_basis_operands(
        self, segment_lengths: Array
    ) -> tuple[Array, Array, Array]:
        """Pack the structurally one-row columns of every link strain basis.

        Every active generalized-coordinate column in a link basis belongs to
        exactly one of the six strain rows. Storing that row index and its value
        avoids dense ``(6, self.max_dof)`` matrix products in the dynamics path.
        Columns used only for padding receive row index ``-1``.

        When rotational basis scaling is enabled, the values for strain rows
        ``0:3`` are divided by the supplied link lengths. Passing lengths into
        this helper keeps them dynamic JAX parameters: :meth:`with_params`
        recomputes these compact values whenever a user updates link lengths.

        Args:
            segment_lengths: Current physical link lengths, shape
                ``(self.num_segments,)``.

        Returns:
            Tuple ``(basis_rows, B_Z1_values, B_Z2_values)``. ``basis_rows`` has
            shape ``(self.num_segments, self.max_dof)`` and maps active columns
            to strain rows. Each values array has shape
            ``(self.num_segments, self.max_num_integration_points - 1,
            self.max_dof)`` and contains the corresponding scalar basis value
            at a Magnus quadrature point.
        """
        active = self.basis_active_params.astype(jnp.int32)
        orders = self.basis_order_params.astype(jnp.int32)
        standard_widths = active * (orders + 1)
        fourier_widths = active * (2 * orders + 1)
        widths = jnp.where(
            (self.basis_type_index == Basis.BASISTYPE_MAP["fourier"])[:, None],
            fourier_widths,
            standard_widths,
        )
        offsets = jnp.concatenate(
            [
                jnp.zeros((self.num_segments, 1), dtype=jnp.int32),
                jnp.cumsum(widths[:, :-1], axis=1),
            ],
            axis=1,
        )
        columns = jnp.arange(self.max_dof, dtype=jnp.int32)[None, None, :]
        row_numbers = jnp.arange(6, dtype=jnp.int32)[None, :, None]
        active_columns = (columns >= offsets[:, :, None]) & (
            columns < (offsets + widths)[:, :, None]
        )
        rows = jnp.max(jnp.where(active_columns, row_numbers, -1), axis=1)

        B_Z1 = self.B_Z1
        B_Z2 = self.B_Z2
        if self.scale_rotational_basis_by_length:
            scales = segment_lengths[:, None, None, None]
            B_Z1 = B_Z1.at[:, :, :3].divide(scales)
            B_Z2 = B_Z2.at[:, :, :3].divide(scales)
        gather_rows = jnp.maximum(rows, 0)[:, None, None, :]
        values_Z1 = jnp.take_along_axis(B_Z1, gather_rows, axis=2).squeeze(2)
        values_Z2 = jnp.take_along_axis(B_Z2, gather_rows, axis=2).squeeze(2)
        return rows.astype(jnp.int32), values_Z1, values_Z2

    def _warp_strain_operands(self):
        """Serialize strain functions for native execution.

        Returns:
            Kernel-independent GVS strain operands.
        """
        return strain_operands(self)

    @property
    def _supports_warp_strain(self) -> bool:
        """Evaluate supports warp strain.

        Returns:
            True when all segment parameterizations have native Warp adapters.
        """
        return all(
            supports_strain_parameterization(segment.strain_parameterization)
            for segment in self.params.segments
        )

    @property
    def _uses_fixed_strain_basis(self) -> bool:
        """Whether every segment uses a fixed strain basis and cached operators.

        Returns:
            True when every segment uses the cached fixed-basis execution path.
        """
        return all(
            type(segment.strain_parameterization) is FixedBasisStrainParameterization
            for segment in self.params.segments
        )

    @property
    def _has_custom_inertia(self) -> bool:
        """Select full inertia storage from static optional-parameter presence.

        Returns:
            True when any segment supplies sectional or attached tip inertia.
        """
        return any(has_custom_inertia(segment.link) for segment in self.params.segments)

    def precompute(self) -> None:
        """Precompute padded gathers and canonical system matrices.

        Prepare the physical material matrices at the interior Gauss points,
        refresh the material unit responses and project constant link and joint
        matrices into active generalized coordinates.

        Returns:
            ``None``. Cached arrays on the model are replaced in place during
            initial construction.
        """
        packed = self.params._pack(self.structure)
        dofs_flat = self.dofs_per_segment.reshape(-1)
        active_dof_prefixes = tuple(
            int(value) for value in jnp.cumsum(jnp.sum(self.dofs_per_segment, axis=1))
        )
        object.__setattr__(self, "active_dof_prefixes", active_dof_prefixes)
        start_indices_flat = jnp.cumsum(jnp.pad(dofs_flat, (1, 0)))[:-1]
        start_indices = start_indices_flat.reshape(self.num_segments, 2)
        gather_indices = start_indices[..., None] + jnp.arange(self.max_dof)
        gather_mask = jnp.arange(self.max_dof) < self.dofs_per_segment[..., None]
        local_to_global = jnp.where(gather_mask, gather_indices, -1).astype(jnp.int32)
        global_columns = jnp.arange(self.num_internal_dofs, dtype=jnp.int32)[
            None, None, :
        ]
        local_columns = jnp.arange(self.max_dof, dtype=jnp.int32)[None, :, None]

        def invert_local_map(local_map: Array) -> Array:
            matches = local_map[:, :, None] == global_columns
            return jnp.max(jnp.where(matches, local_columns, -1), axis=1)

        joint_local_to_global = local_to_global[:, 0]
        link_local_to_global = local_to_global[:, 1]
        active_dofs_per_segment = jnp.cumsum(
            jnp.sum(self.dofs_per_segment, axis=1), dtype=jnp.int32
        )

        young_operator, shear_operator, damping_operator = _prepare_material_operators(
            packed, self.structure
        )
        groups = section_groups(self.structure, self.integration_points)
        elastic, viscous = prepare_sectional_operators(
            self.params,
            self.structure,
            self.integration_points[:, 1:-1],
            parallel_sections(self.params, self.structure, groups),
        )
        object.__setattr__(self, "sectional_elastic", elastic)
        object.__setattr__(self, "sectional_viscous", viscous)
        K_full = self._stiffness_full_matrix(packed)
        D_full = self._damping_full_matrix(packed)
        object.__setattr__(
            self,
            "active_dof_map_blocks",
            self.active_dof_map.reshape(
                self.num_segments, 2, self.max_dof, self.num_internal_dofs
            ),
        )
        inner_integration_weights = (
            self.integration_weights[:, 1 : self.max_num_integration_points - 1]
            * self.segment_lengths[:, None]
        )
        object.__setattr__(self, "inner_integration_weights", inner_integration_weights)
        object.__setattr__(
            self,
            "cell_widths",
            self.integration_points[:, 1:] - self.integration_points[:, :-1],
        )
        link_basis_rows, scaled_B_Z1_values, scaled_B_Z2_values = (
            self._compact_link_basis_operands(self.segment_lengths)
        )
        object.__setattr__(self, "link_basis_rows", link_basis_rows)
        object.__setattr__(self, "scaled_B_Z1_values", scaled_B_Z1_values)
        object.__setattr__(self, "scaled_B_Z2_values", scaled_B_Z2_values)
        object.__setattr__(
            self, "weighted_inertias", self._prepare_inertias(packed.link)
        )
        object.__setattr__(self, "gravity_base", se3.adjoint_inverse(self.g0) @ self.g)
        object.__setattr__(self, "gather_indices", gather_indices)
        object.__setattr__(self, "gather_mask", gather_mask)
        object.__setattr__(self, "joint_local_to_global", joint_local_to_global)
        object.__setattr__(
            self, "joint_global_to_local", invert_local_map(joint_local_to_global)
        )
        object.__setattr__(self, "link_local_to_global", link_local_to_global)
        object.__setattr__(
            self, "link_global_to_local", invert_local_map(link_local_to_global)
        )
        object.__setattr__(self, "active_dofs_per_segment", active_dofs_per_segment)
        object.__setattr__(self, "young_stiffness_operator", young_operator)
        object.__setattr__(self, "shear_stiffness_operator", shear_operator)
        object.__setattr__(self, "material_damping_operator", damping_operator)
        object.__setattr__(self, "K_full", K_full)
        object.__setattr__(
            self, "K", self.active_dof_map.T @ K_full @ self.active_dof_map
        )
        object.__setattr__(self, "D_full", D_full)
        object.__setattr__(
            self, "D_active", self.active_dof_map.T @ D_full @ self.active_dof_map
        )

    def _link_parameter_arrays(
        self, link: ContinuumLinkParams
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
        """
        Build link-derived GVS arrays from dynamic link params.

        This helper recomputes only quantities that depend on the physical link
        parameters: length, cross-section geometry, and local mass matrices. It
        deliberately leaves the joint basis, link strain basis, reference strain,
        canonical generalized matrices, and active-coordinate layout unchanged.
        That makes it suitable for geometry updates that keep the GVS
        discretization and generalized coordinates fixed.

        Args:
            link: Dynamic per-segment geometry, density, and material parameters.

        Returns:
            A tuple containing:

            - ``segment_lengths``: segment lengths, shape ``(self.num_segments,)``.
            - ``segment_end_positions``: cumulative segment endpoints including zero, shape
              ``(self.num_segments + 1,)``.
            - ``mass_diagonals``: six geometric mass entries per stored quadrature node,
              shape ``(self.num_segments, self.max_num_integration_points, 6)``.
            - ``cross_section_geometry_index``: cross-section enum indices, shape
              ``(self.num_segments,)``.
            - ``radius_params``: circular radius interpolation parameters, shape
              ``(self.num_segments, 2)``.
            - ``height_params``: rectangular height interpolation parameters, shape
              ``(self.num_segments, 2)``.
            - ``width_params``: rectangular width interpolation parameters, shape
              ``(self.num_segments, 2)``.
            - ``semi_major_params``: elliptical semi-major-axis interpolation
              parameters, shape ``(self.num_segments, 2)``.
            - ``semi_minor_params``: elliptical semi-minor-axis interpolation
              parameters, shape ``(self.num_segments, 2)``.

        Raises:
            ValueError: If link params do not contain one entry per segment.
        """
        if link.length.shape != (self.num_segments,):
            raise ValueError(
                "link params must contain one entry per segment, "
                f"got {link.length.shape[0]} for {self.num_segments} segments."
            )

        segment_length_items = []
        mass_diagonal_items = []
        cross_section_geometry_items = []
        radius_param_items = []
        height_param_items = []
        width_param_items = []
        semi_major_param_items = []
        semi_minor_param_items = []

        for i_segment, segment_structure in enumerate(self.structure.segments):
            cross_section_geometry_idx = int(
                segment_structure.link.cross_section_geometry
            )

            rho = jnp.asarray(link.density[i_segment], dtype=jnp.float64)
            L = jnp.asarray(link.length[i_segment], dtype=jnp.float64)
            coefficients = link.cross_section.coefficients[i_segment]
            pairs = []
            start = 0
            for profile_type, count in zip(
                segment_structure.link.cross_section_profile_types,
                segment_structure.link.cross_section_profile_parameter_counts,
                strict=True,
            ):
                values = coefficients[start : start + count]
                pairs.append(
                    (values[0], values[0])
                    if profile_type == "constant"
                    else (values[0], values[1])
                )
                start += count
            zero_pair = (jnp.array(0.0), jnp.array(0.0))
            r_params = pairs[0] if cross_section_geometry_idx == 0 else zero_pair
            h_params, w_params = (
                pairs[:2] if cross_section_geometry_idx == 1 else (zero_pair, zero_pair)
            )
            a_params, b_params = (
                pairs[:2] if cross_section_geometry_idx == 2 else (zero_pair, zero_pair)
            )

            Ix_p, Iy_p, Iz_p, A_p = section_properties_at_points(
                coefficients, segment_structure.link, self.integration_points[i_segment]
            )

            Ms_diag = jnp.stack([Ix_p, Iy_p, Iz_p, A_p, A_p, A_p], axis=1)

            segment_length_items.append(L)
            mass_diagonal_items.append(rho * Ms_diag)
            cross_section_geometry_items.append(cross_section_geometry_idx)
            radius_param_items.append(jnp.stack(r_params))
            height_param_items.append(jnp.stack(h_params))
            width_param_items.append(jnp.stack(w_params))
            semi_major_param_items.append(jnp.stack(a_params))
            semi_minor_param_items.append(jnp.stack(b_params))

        segment_lengths = jnp.stack(segment_length_items)
        segment_end_positions = jnp.cumsum(
            jnp.concatenate(
                [jnp.zeros(1, dtype=segment_lengths.dtype), segment_lengths]
            )
        )

        return (
            segment_lengths,
            segment_end_positions,
            jnp.stack(mass_diagonal_items),
            jnp.asarray(cross_section_geometry_items, dtype=jnp.int32),
            jnp.asarray(radius_param_items, dtype=jnp.float64),
            jnp.asarray(height_param_items, dtype=jnp.float64),
            jnp.asarray(width_param_items, dtype=jnp.float64),
            jnp.asarray(semi_major_param_items, dtype=jnp.float64),
            jnp.asarray(semi_minor_param_items, dtype=jnp.float64),
        )

    def _reference_strain_runtime_arrays(
        self, reference_strain: Array
    ) -> tuple[Array, Array, Array, Array]:
        """Build padded GVS reference-strain arrays without changing layout."""
        reference_strain = jnp.asarray(reference_strain, dtype=jnp.float64)
        if reference_strain.shape != (self.num_segments, 6):
            raise ValueError(
                "reference_strain must have shape "
                f"({self.num_segments}, 6), got {reference_strain.shape}."
            )
        xs_mask = (
            jnp.arange(self.max_num_integration_points)[None, :]
            < self.num_integration_points[:, None]
        )
        z_mask = jnp.arange(self.max_num_integration_points - 1)[None, :] < (
            self.num_integration_points[:, None] - 1
        )
        xi_ref_joint = jnp.zeros_like(self.xi_ref_joint)
        xi_ref_Xs = reference_strain[:, None, :] * xs_mask[:, :, None]
        xi_ref_Z1 = reference_strain[:, None, :] * z_mask[:, :, None]
        xi_ref_Z2 = reference_strain[:, None, :] * z_mask[:, :, None]
        return xi_ref_joint, xi_ref_Xs, xi_ref_Z1, xi_ref_Z2

    def with_params(self, params: GVSParams) -> "GVS":
        """Return a model copy using a complete parameter PyTree.

        Rebuild the mass data, physical matrices at the quadrature points and
        material unit responses. Links with explicit generalized stiffness and
        damping use the matrices supplied in ``params``.

        Args:
            params: Complete replacement parameter object compatible with this
                model's static :class:`GVSStructure`.

        Returns:
            A new GVS model with refreshed runtime arrays and projected system
            matrices. The original model is unchanged.

        Raises:
            TypeError: If ``params`` is not a :class:`GVSParams`.
            ValueError: If a parameter shape or value is invalid or changes the
                model's static padded layout.
        """
        return self._refresh_params(params, None)

    def make_parameter_updater(self) -> Callable[[GVSParams], "GVS"]:
        """Build a reusable compiled update for repeated designs of this model.

        Use with valid parameters of the same layout. As in a JIT of
        ``with_params``, eager value checks are skipped. Under JAX transforms
        the entire update stays inside the trace.

        Returns:
            A callable taking a complete GVSParams and returning a new GVS.
        """
        groups = section_groups(self.structure, self.integration_points)
        if not groups:
            return eqx.filter_jit(lambda params: self.with_params(params))

        @eqx.filter_jit
        def refresh(params, chunks):
            return self._refresh_params(params, chunks)

        def update(params):
            if not isinstance(params, GVSParams):
                raise TypeError("params must be a GVSParams instance.")
            chunks = parallel_sections(params, self.structure, groups)
            return refresh(params, chunks)

        return update

    def _refresh_params(self, params, chunks):
        """Validate and refresh the model, reusing any prepared sectional data."""
        if not isinstance(params, GVSParams):
            raise TypeError("params must be a GVSParams instance.")
        params.validate_for_update_against_structure(self.structure)
        for old, new in zip(self.params.segments, params.segments, strict=True):
            if parameterization_layout(
                old.strain_parameterization
            ) != parameterization_layout(new.strain_parameterization):
                raise ValueError(
                    "Changing the strain parameterization requires reconstruction."
                )
        packed = params._pack(self.structure)
        # Keep eager material validation here. Fuse the numerical refresh
        # and reuse its executable across designs with the same layout.
        operators = _prepare_material_operators(packed, self.structure)
        if chunks is None and not _contains_tracer(params):
            groups = section_groups(self.structure, self.integration_points)
            chunks = parallel_sections(params, self.structure, groups)
        return self._with_prepared_params(params, packed, operators, chunks)

    @eqx.filter_jit
    def _with_prepared_params(self, params, packed, operators, chunks):
        """Refresh dynamic model arrays after parameter validation."""
        young_operator, shear_operator, damping_operator = operators
        link_arrays = self._link_parameter_arrays(packed.link)
        (
            xi_ref_joint,
            xi_ref_Xs,
            xi_ref_Z1,
            xi_ref_Z2,
        ) = self._reference_strain_runtime_arrays(packed.link.reference_strain)

        joint_stiffness = jnp.asarray(packed.joint.stiffness, dtype=jnp.float64)
        if joint_stiffness.shape != self.joint_stiffness.shape:
            raise ValueError(
                "joint_stiffness shape changes the padded GVS layout; "
                f"expected {self.joint_stiffness.shape}, got {joint_stiffness.shape}."
            )

        gravity = jnp.asarray(params.gravity, dtype=jnp.float64)
        if gravity.shape != (3,):
            raise ValueError(f"gravity must have shape (3,), got {gravity.shape}.")
        updated_self = eqx.tree_at(
            lambda model: (
                model.params,
                model._cross_section_coefficients,
                model.segment_lengths,
                model.segment_end_positions,
                model.mass_diagonals,
                model.cross_section_geometry_index,
                model.radius_params,
                model.height_params,
                model.width_params,
                model.semi_major_params,
                model.semi_minor_params,
                model.xi_ref_joint,
                model.xi_ref_Xs,
                model.xi_ref_Z1,
                model.xi_ref_Z2,
                model.joint_stiffness,
                model.g0,
                model.g,
            ),
            self,
            (
                params,
                packed.link.cross_section.coefficients,
                *link_arrays,
                xi_ref_joint,
                xi_ref_Xs,
                xi_ref_Z1,
                xi_ref_Z2,
                joint_stiffness,
                poses.quaternion_pose_to_transform(self._kinematic_base_pose),
                jnp.concatenate([jnp.zeros(3, dtype=gravity.dtype), gravity]),
            ),
        )
        K_full = updated_self._stiffness_full_matrix(packed)
        D_full = updated_self._damping_full_matrix(packed)
        if self.scale_rotational_basis_by_length:
            link_basis_rows, scaled_B_Z1_values, scaled_B_Z2_values = (
                updated_self._compact_link_basis_operands(updated_self.segment_lengths)
            )
        else:
            link_basis_rows = self.link_basis_rows
            scaled_B_Z1_values = self.scaled_B_Z1_values
            scaled_B_Z2_values = self.scaled_B_Z2_values
        updated_self = eqx.tree_at(
            lambda model: (
                model.inner_integration_weights,
                model.link_basis_rows,
                model.scaled_B_Z1_values,
                model.scaled_B_Z2_values,
                model.gravity_base,
                model.young_stiffness_operator,
                model.shear_stiffness_operator,
                model.material_damping_operator,
                model.sectional_elastic,
                model.sectional_viscous,
                model.K_full,
                model.K,
                model.D_full,
                model.D_active,
            ),
            updated_self,
            (
                updated_self.integration_weights[
                    :, 1 : updated_self.max_num_integration_points - 1
                ]
                * updated_self.segment_lengths[:, None],
                link_basis_rows,
                scaled_B_Z1_values,
                scaled_B_Z2_values,
                se3.adjoint_inverse(updated_self.g0) @ updated_self.g,
                young_operator,
                shear_operator,
                damping_operator,
                *prepare_sectional_operators(
                    params, self.structure, self.integration_points[:, 1:-1], chunks
                ),
                K_full,
                updated_self.active_dof_map.T @ K_full @ updated_self.active_dof_map,
                D_full,
                updated_self.active_dof_map.T @ D_full @ updated_self.active_dof_map,
            ),
        )

        return eqx.tree_at(
            lambda model: model.weighted_inertias,
            updated_self,
            updated_self._prepare_inertias(packed.link),
        )

    def update_params(self, **updates: Array) -> "GVS":
        """Return a copy with selected top-level parameter fields replaced.

        Args:
            **updates: Fields of :class:`GVSParams` to replace, typically
                ``segments`` or ``gravity``.

        Returns:
            A new validated GVS model containing the replacements.

        Raises:
            TypeError: If an unknown field is supplied or a replacement has an
                invalid type.
            ValueError: If the resulting parameters are incompatible with the
                model's static structure.
        """
        return self.with_params(self.params.replace(**updates))

    def update_link_params(self, **updates: Any) -> "GVS":
        """Replace link fields for every segment in public coordinate order.

        Args:
            **updates: Fields of :class:`GVSLinkParams`, each supplied as a
                sequence with one value per segment. Uniform shapes may be
                stacked in an array. Matrices use active, unpadded coordinates.
                Use ``None`` to clear an optional field on every segment.

        Returns:
            A model with updated segment parameters and refreshed caches.

        Raises:
            ValueError: If a sequence has the wrong length, a value changes the
                layout, or generalized matrices conflict with a physical material.
        """
        return self._update_segment_components("link", updates)

    def update_joint_params(self, **updates: Any) -> "GVS":
        """Replace joint fields for every segment in public coordinate order.

        Args:
            **updates: ``stiffness`` or ``damping`` sequences with one active,
                unpadded matrix per segment. Uniform shapes may be stacked.

        Returns:
            A model with updated joint parameters and assembled matrices.

        Raises:
            ValueError: If a sequence length or a joint matrix shape is invalid.
        """
        return self._update_segment_components("joint", updates)

    def _update_segment_components(self, owner: str, updates: dict) -> Self:
        """Apply per-segment values to canonical link or joint fields.

        Args:
            owner: Component field, ``"link"`` or ``"joint"``.
            updates: Field names mapped to sequences, or None for optional fields.

        Returns:
            A validated model with the selected component fields replaced.
        """
        for name, values in updates.items():
            if values is not None and len(values) != self.num_segments:
                raise ValueError(f"{name} requires one value per segment.")
        segments = tuple(
            segment.replace(
                **{
                    owner: getattr(segment, owner).replace(
                        **{
                            name: None if values is None else values[i]
                            for name, values in updates.items()
                        }
                    )
                }
            )
            for i, segment in enumerate(self.params.segments)
        )
        return self.with_params(self.params.replace(segments=segments))

    def link_matrices_from_material(
        self, material: IsotropicMaterialParams
    ) -> tuple[Array, Array]:
        """Map isotropic material variables to canonical GVS link matrices.

        Args:
            material: Scalar or per-segment Young's modulus, either shear
                modulus or Poisson's ratio, and optional material damping
                coefficient. Scalars are broadcast over all segments.

        Returns:
            A tuple ``(stiffness, damping)`` whose arrays both have shape
            ``(num_segments, max_dof, max_dof)``. Inactive padded coordinates
            remain zero.

        Raises:
            ValueError: If a material field is not scalar or does not have
                shape ``(num_segments,)``.
        """
        if not self._uses_fixed_strain_basis:
            raise NotImplementedError(
                "Fixed material projections require FixedBasisStrainParameterization; use elastic_force_derivative_q(q)."
            )
        material = material.broadcast(self.num_segments)
        shear_modulus = material._resolved_shear_modulus()
        young_operator = self.young_stiffness_operator
        shear_operator = self.shear_stiffness_operator
        damping_operator = self.material_damping_operator
        if any(
            segment.link.constitutive_law.requires_poisson_ratio(
                segment.link.cross_section_geometry
            )
            for segment in self.structure.segments
        ):
            young_operator, shear_operator, damping_operator = (
                material_operators_from_params(
                    self.params._pack(self.structure),
                    self.structure,
                    poisson_ratios=material.young_modulus / (2 * shear_modulus) - 1,
                )
            )
        stiffness = (
            material.young_modulus[:, None, None] * young_operator
            + shear_modulus[:, None, None] * shear_operator
        )
        if material.material_damping_coefficient is None:
            damping = jnp.zeros_like(damping_operator)
        else:
            damping = (
                material.material_damping_coefficient[:, None, None] * damping_operator
            )
        return stiffness, damping

    def with_isotropic_material(self, material: IsotropicMaterialParams) -> Self:
        """Store a canonical isotropic material on each link and refresh caches.

        Subsequent grouped geometry and material updates rebuild constant
        projections for fixed-basis fields. General fields project at the current q.

        Args:
            material: Scalar or per-segment isotropic material variables.

        Returns:
            A new GVS model with per-link material parameters and refreshed
            prepared matrices for fixed-basis fields.

        Raises:
            ValueError: If a material field cannot be broadcast to one value
                per segment.
        """

        material = material.broadcast(self.num_segments)
        segments = []
        for i, segment in enumerate(self.params.segments):
            physical = IsotropicMaterial(
                young_modulus=material.young_modulus[i],
                shear_modulus=None
                if material.shear_modulus is None
                else material.shear_modulus[i],
                poisson_ratio=None
                if material.poisson_ratio is None
                else material.poisson_ratio[i],
                material_damping_coefficient=None
                if material.material_damping_coefficient is None
                else material.material_damping_coefficient[i],
            )
            segments.append(
                segment.replace(
                    link=segment.link.replace(
                        material=physical, stiffness=None, damping=None
                    )
                )
            )
        return self.with_params(self.params.replace(segments=tuple(segments)))

    # Gathering functions =========================================================
    @eqx.filter_jit
    def _min_size_gathered(self, vec_min_size_flat: Array) -> Array:
        """
        Function to split the joint coordinates into segments and pad them to the maximum DOF.

        Args:
            vec_min_size_flat (Array): shape (num_dofs, 1) or (num_dofs,) JAX array
                Joint coordinates or joint velocities.

        Returns:
            vec_gathered (Array): shape (num_segments, 2, max_dof) JAX array
                Padded joint coordinates.
        """
        vec = jnp.asarray(vec_min_size_flat).reshape(-1)  # Ensure q is a 1D array
        vec_padded = jnp.concatenate([vec, jnp.zeros(self.max_dof, dtype=vec.dtype)])
        vec_gathered = (
            jnp.take(vec_padded, self.gather_indices, mode="clip") * self.gather_mask
        )

        return vec_gathered

    @eqx.filter_jit
    def _max_size_gathered(self, vec_max_size: Array) -> Array:
        """
        Gather the configuration vector into the shape (num_segments, 2, max_dof).

        Args:
            vec_max_size (Array): configuration vector of shape (num_segments * 2 * max_dof, )

        Returns:
            vec_gathered (Array): gathered configuration vector of shape (num_segments, 2, max_dof)
        """
        vec_gathered = vec_max_size.reshape(self.num_segments, 2, self.max_dof)
        return vec_gathered

    @eqx.filter_jit
    def _eval_B_segment(self, i_segment: Array, X: Array) -> Array:
        """
        Evaluate the basis functions for a given segment at specified points.

        Args:
            i_segment (Array): Index of the segment to evaluate.
            X (Array): shape (len(X),) JAX array of points at which to evaluate the basis functions.

        Returns:
            Array: shape (len(X), 6, max_dof) JAX array containing the evaluated basis functions
                for the specified segment at the given points.
        """
        basistype_idx = self.basis_type_index[i_segment]
        Bdof = self.basis_active_params[i_segment]
        Bodr = self.basis_order_params[i_segment]
        B_branches = [
            lambda operand: vmap(
                lambda xx: B_Monomial(xx, operand[1], operand[2], self.max_dof)
            )(operand[0]),
            lambda operand: vmap(
                lambda xx: B_LegendrePolynomial(
                    xx, operand[1], operand[2], self.max_dof
                )
            )(operand[0]),
            lambda operand: vmap(
                lambda xx: B_Chebychev(xx, operand[1], operand[2], self.max_dof)
            )(operand[0]),
            lambda operand: vmap(
                lambda xx: B_Fourier(xx, operand[1], operand[2], self.max_dof)
            )(operand[0]),
            lambda operand: vmap(
                lambda xx: B_Gaussian(xx, operand[1], operand[2], self.max_dof)
            )(operand[0]),
            lambda operand: vmap(
                lambda xx: B_IMQ(xx, operand[1], operand[2], self.max_dof)
            )(operand[0]),
        ]
        if isinstance(i_segment, int):
            basis = self.structure.segments[i_segment].basis
            if basis is not None:
                # Static segment traversal needs only this family's program.
                # Avoid tracing every other family for each partial-cell query.
                return B_branches[Basis.BASISTYPE_MAP[basis.type]]((X, Bdof, Bodr))
        return lax.switch(
            basistype_idx, B_branches, (X, Bdof, Bodr)
        )  # (len(X), 6, max_dof)

    @eqx.filter_jit
    def _eval_dB_segment(self, i_segment: Array, X: Array) -> Array:
        """
        Evaluate ``dB/dX`` for a given segment at normalized positions ``X``.

        Args:
            i_segment: Segment index.
            X: Normalized points in ``[0, 1]`` with shape ``(len(X),)``.

        Returns:
            Basis derivatives with shape ``(len(X), 6, self.max_dof)``.
        """
        basistype_idx = self.basis_type_index[i_segment]
        Bdof = self.basis_active_params[i_segment]
        Bodr = self.basis_order_params[i_segment]
        dB_branches = [
            lambda operand: vmap(
                lambda xx: dB_Monomial(xx, operand[1], operand[2], self.max_dof)
            )(operand[0]),
            lambda operand: vmap(
                lambda xx: dB_LegendrePolynomial(
                    xx, operand[1], operand[2], self.max_dof
                )
            )(operand[0]),
            lambda operand: vmap(
                lambda xx: dB_Chebychev(xx, operand[1], operand[2], self.max_dof)
            )(operand[0]),
            lambda operand: vmap(
                lambda xx: dB_Fourier(xx, operand[1], operand[2], self.max_dof)
            )(operand[0]),
            lambda operand: vmap(
                lambda xx: dB_Gaussian(xx, operand[1], operand[2], self.max_dof)
            )(operand[0]),
            lambda operand: vmap(
                lambda xx: dB_IMQ(xx, operand[1], operand[2], self.max_dof)
            )(operand[0]),
        ]
        if isinstance(i_segment, int):
            field = self.params.segments[i_segment].strain_parameterization
            if type(field) is FixedBasisStrainParameterization:
                derivatives = vmap(field.basis_derivative)(X)
                return jnp.pad(
                    derivatives,
                    ((0, 0), (0, 0), (0, self.max_dof - field.num_coordinates)),
                )
        return lax.switch(basistype_idx, dB_branches, (X, Bdof, Bodr))

    def _scaled_link_basis_pair(
        self, length: Array, B_Z1: Array, B_Z2: Array
    ) -> tuple[Array, Array]:
        """
        Apply optional rotational scaling to one pair of link strain bases.

        The GVS link integrator evaluates the strain basis at two internal points
        of each integration cell, denoted ``Z1`` and ``Z2``. Each basis maps the
        padded link coordinates ``q_i`` to a six-dimensional strain contribution:

        ``xi_Zk = B_Zk @ q_i + xi_ref_Zk`` for ``k in {1, 2}``.

        If ``scale_rotational_basis_by_length`` is enabled, the first three rows of
        each basis matrix, corresponding to rotational strain coordinates, are
        divided by the physical link length. The translational rows are left
        unchanged. This helper centralizes that scaling so every Jacobian path
        uses the same convention.

        Args:
            length: Physical length of the current link. Shape ``()``.
            B_Z1: Link strain basis at the first Magnus quadrature point, shape
                ``(6, self.max_dof)``.
            B_Z2: Link strain basis at the second Magnus quadrature point, shape
                ``(6, self.max_dof)``.

        Returns:
            A tuple ``(B_Z1_scaled, B_Z2_scaled)``. Each entry has shape
            ``(6, self.max_dof)``. If rotational scaling is disabled, these are
            the input basis matrices unchanged. If it is enabled, rows ``0:3`` are
            divided by ``length``.
        """
        if self.scale_rotational_basis_by_length:
            B_Z1 = B_Z1.at[:3, :].divide(length)
            B_Z2 = B_Z2.at[:3, :].divide(length)
        return B_Z1, B_Z2

    def _magnus_and_basis_from_strains(
        self,
        length: Array,
        H: Array,
        xi_Z1: Array,
        xi_Z2: Array,
        B_Z1: Array,
        B_Z2: Array,
    ) -> tuple[Array, Array, Array]:
        """
        Compute one second-order GVS Magnus increment and its basis Jacobian.

        This helper is the shared algebraic core for the GVS Jacobian and Jdot
        paths. It expects the strains and basis matrices for the two internal
        cell quadrature points to have already been assembled. If rotational
        basis scaling is active, callers must pass already-scaled bases and the
        corresponding strains.

        For normalized cell width ``H`` and physical link length ``length``, the
        two-point Magnus approximation used here is:

        ``c = sqrt(3) * length**2 * H**2 / 12``

        ``Magnus = length * H / 2 * (xi_Z1 + xi_Z2) + c * ad(xi_Z1) @ xi_Z2``

        Its coordinate Jacobian with respect to the padded link coordinate
        vector ``q_i`` is:

        ``B_Magnus = length * H / 2 * (B_Z1 + B_Z2)``
        ``+ c * (ad(xi_Z1) @ B_Z2 - ad(xi_Z2) @ B_Z1)``

        The returned ``B_Magnus`` maps padded link coordinate rates to the
        Magnus increment rate: ``Magnusd = B_Magnus @ v_i``.

        Args:
            length: Physical length of the current link. Shape ``()``.
            H: Normalized cell width. This is either a full-cell width
                ``integration_points[j + 1] - integration_points[j]`` or a partial-cell width ``Hp``. Shape
                ``()``.
            xi_Z1: Strain vector at the first Magnus quadrature point, shape
                ``(6,)``.
            xi_Z2: Strain vector at the second Magnus quadrature point, shape
                ``(6,)``.
            B_Z1: Link strain basis at the first quadrature point, shape
                ``(6, self.max_dof)``.
            B_Z2: Link strain basis at the second quadrature point, shape
                ``(6, self.max_dof)``.

        Returns:
            Tuple ``(Magnus, B_Magnus, comm_coeff)``:
            ``Magnus`` is the se(3) increment for the cell, shape ``(6,)``.
            ``B_Magnus`` is ``d(Magnus) / d(q_i)``, shape
            ``(6, self.max_dof)``.
            ``comm_coeff`` is the scalar coefficient ``c`` above, shape ``()``.
        """
        ad_xi_Z1 = se3.small_adjoint(xi_Z1)
        ad_xi_Z2 = se3.small_adjoint(xi_Z2)
        comm_coeff = jnp.sqrt(3) * (length**2) * H**2 / 12

        Magnus = length * (H / 2) * (xi_Z1 + xi_Z2) + (comm_coeff * (ad_xi_Z1 @ xi_Z2))
        B_Magnus = length * (H / 2) * (B_Z1 + B_Z2) + (
            comm_coeff * (ad_xi_Z1 @ B_Z2 - ad_xi_Z2 @ B_Z1)
        )
        return Magnus, B_Magnus, comm_coeff

    def _magnus_jacobian_step_terms(
        self,
        length: Array,
        H: Array,
        q_i: Array,
        B_Z1: Array,
        B_Z2: Array,
        xi_ref_Z1: Array,
        xi_ref_Z2: Array,
    ) -> tuple[Array, Array, Array, Array]:
        """
        Compute local terms for propagating a body-frame Jacobian through a cell.

        This is the Jacobian-only helper for a full or partial GVS link cell. It
        assembles the two quadrature-point strains from the current link
        coordinates, computes the two-point Magnus increment, and returns the
        relative transform/tangent terms required by the recurrence:

        ``J_next = Ad_step_inv @ (J_prev + T_block)``

        where ``T_block`` is zero except for the current link block, which is
        ``T_step @ B_Magnus``. The helper deliberately does not compute
        Jdot-only quantities such as ``Td_step`` or ``B_Magnus_dot``; callers in
        J-only paths avoid that extra work.

        Args:
            length: Physical length of the current link. Shape ``()``.
            H: Normalized cell width. This may be a full cell width or a partial
                cell width. Shape ``()``.
            q_i: Padded generalized coordinates for the current link strain
                basis, shape ``(self.max_dof,)``.
            B_Z1: Link strain basis at the first Magnus quadrature point, shape
                ``(6, self.max_dof)``.
            B_Z2: Link strain basis at the second Magnus quadrature point, shape
                ``(6, self.max_dof)``.
            xi_ref_Z1: Reference strain at the first quadrature point, shape
                ``(6,)``.
            xi_ref_Z2: Reference strain at the second quadrature point, shape
                ``(6,)``.

        Returns:
            Tuple ``(g_step, T_step, Ad_step_inv, B_Magnus)``:
            ``g_step`` is the relative SE(3) transform for the cell, shape
            ``(4, 4)``; ``T_step`` is the tangent map of the Magnus increment,
            shape ``(6, 6)``; ``Ad_step_inv`` is ``Ad(g_step)^(-1)``, shape
            ``(6, 6)``; ``B_Magnus`` is ``d(Magnus) / d(q_i)``, shape
            ``(6, self.max_dof)``.
        """
        B_Z1, B_Z2 = self._scaled_link_basis_pair(length, B_Z1, B_Z2)
        xi_Z1 = B_Z1 @ q_i + xi_ref_Z1
        xi_Z2 = B_Z2 @ q_i + xi_ref_Z2

        Magnus, B_Magnus, _ = self._magnus_and_basis_from_strains(
            length, H, xi_Z1, xi_Z2, B_Z1, B_Z2
        )
        g_step = se3.exp(Magnus, self.global_eps)
        T_step = se3.left_jacobian(Magnus, eps=self.tangent_eps)
        Ad_step_inv = se3.adjoint_inverse(g_step)
        return g_step, T_step, Ad_step_inv, B_Magnus

    def _magnus_jacobian_time_derivative_step_terms(
        self,
        length: Array,
        H: Array,
        q_i: Array,
        v_i: Array,
        B_Z1: Array,
        B_Z2: Array,
        xi_ref_Z1: Array,
        xi_ref_Z2: Array,
    ) -> tuple[Array, Array, Array, Array, Array, Array]:
        """
        Compute local terms for propagating ``J`` and ``Jdot`` through a cell.

        This is the analytical derivative helper for a full or partial GVS link
        cell. It shares the same Magnus and ``B_Magnus`` algebra as
        ``_magnus_jacobian_step_terms`` and additionally computes the tangent-map
        derivative and the time derivative of the Magnus basis Jacobian.

        With ``xid_Zk = B_Zk @ v_i`` and
        ``c = sqrt(3) * length**2 * H**2 / 12``, the basis-Jacobian time derivative is:

        ``B_Magnus_dot = c * (ad(xid_Z1) @ B_Z2 - ad(xid_Z2) @ B_Z1)``

        The returned terms are sufficient for the local product-rule recurrence:

        ``J_next = Ad_step_inv @ (J_prev + T_block)``

        ``Jdot_next = Ad_step_inv @ (Jdot_prev + Tdot_block)``
        ``+ Ad_step_inv_dot @ (J_prev + T_block)``

        where ``T_block = T_step @ B_Magnus`` and
        ``Tdot_block = Td_step @ B_Magnus + T_step @ B_Magnus_dot``. No runtime
        autodiff is used in this helper.

        Args:
            length: Physical length of the current link. Shape ``()``.
            H: Normalized cell width. This may be a full cell width or a partial
                cell width. Shape ``()``.
            q_i: Padded generalized coordinates for the current link strain
                basis, shape ``(self.max_dof,)``.
            v_i: Padded generalized velocities for the current link strain
                basis, shape ``(self.max_dof,)``.
            B_Z1: Link strain basis at the first Magnus quadrature point, shape
                ``(6, self.max_dof)``.
            B_Z2: Link strain basis at the second Magnus quadrature point, shape
                ``(6, self.max_dof)``.
            xi_ref_Z1: Reference strain at the first quadrature point, shape
                ``(6,)``.
            xi_ref_Z2: Reference strain at the second quadrature point, shape
                ``(6,)``.

        Returns:
            Tuple ``(g_step, T_step, Td_step, Ad_step_inv, B_Magnus,
            B_Magnus_dot)``. ``g_step`` has shape ``(4, 4)``; ``T_step``,
            ``Td_step``, and ``Ad_step_inv`` have shape ``(6, 6)``;
            ``B_Magnus`` and ``B_Magnus_dot`` have shape
            ``(6, self.max_dof)``.
        """
        B_Z1, B_Z2 = self._scaled_link_basis_pair(length, B_Z1, B_Z2)
        xi_Z1 = B_Z1 @ q_i + xi_ref_Z1
        xi_Z2 = B_Z2 @ q_i + xi_ref_Z2
        xid_Z1 = B_Z1 @ v_i
        xid_Z2 = B_Z2 @ v_i

        Magnus, B_Magnus, comm_coeff = self._magnus_and_basis_from_strains(
            length, H, xi_Z1, xi_Z2, B_Z1, B_Z2
        )
        B_Magnus_dot = comm_coeff * (
            se3.small_adjoint(xid_Z1) @ B_Z2 - se3.small_adjoint(xid_Z2) @ B_Z1
        )
        Magnusd = B_Magnus @ v_i

        g_step, T_step, Td_step = (
            se3._exp_with_left_jacobian_and_directional_derivative(
                Magnus, Magnusd, self.global_eps, self.tangent_eps
            )
        )
        Ad_step_inv = se3.adjoint_inverse(g_step)
        return g_step, T_step, Td_step, Ad_step_inv, B_Magnus, B_Magnus_dot

    def _magnus_arc_length_derivative_step_terms(
        self,
        length: Array,
        H: Array,
        q_i: Array,
        B_Z1: Array,
        B_Z2: Array,
        dB_Z1_dH: Array,
        dB_Z2_dH: Array,
        xi_ref_Z1: Array,
        xi_ref_Z2: Array,
    ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
        """
        Compute one partial-cell Magnus step and its derivative with respect to ``H``.

        ``H`` is the normalized partial-cell width. The basis derivative inputs
        are already differentiated with respect to ``H`` through the moving
        quadrature sample locations.
        """
        B_Z1, B_Z2 = self._scaled_link_basis_pair(length, B_Z1, B_Z2)
        dB_Z1_dH, dB_Z2_dH = self._scaled_link_basis_pair(length, dB_Z1_dH, dB_Z2_dH)

        xi_Z1 = B_Z1 @ q_i + xi_ref_Z1
        xi_Z2 = B_Z2 @ q_i + xi_ref_Z2
        xi_Z1_H = dB_Z1_dH @ q_i
        xi_Z2_H = dB_Z2_dH @ q_i

        ad_xi_Z1 = se3.small_adjoint(xi_Z1)
        ad_xi_Z2 = se3.small_adjoint(xi_Z2)
        ad_xi_Z1_H = se3.small_adjoint(xi_Z1_H)
        ad_xi_Z2_H = se3.small_adjoint(xi_Z2_H)

        comm_coeff = jnp.sqrt(3) * (length**2) * H**2 / 12
        comm_coeff_H = jnp.sqrt(3) * (length**2) * H / 6

        Magnus = length * (H / 2) * (xi_Z1 + xi_Z2) + (comm_coeff * (ad_xi_Z1 @ xi_Z2))
        Magnus_H = (
            length / 2 * (xi_Z1 + xi_Z2)
            + length * (H / 2) * (xi_Z1_H + xi_Z2_H)
            + comm_coeff_H * (ad_xi_Z1 @ xi_Z2)
            + comm_coeff * (ad_xi_Z1_H @ xi_Z2 + ad_xi_Z1 @ xi_Z2_H)
        )

        B_Magnus = length * (H / 2) * (B_Z1 + B_Z2) + (
            comm_coeff * (ad_xi_Z1 @ B_Z2 - ad_xi_Z2 @ B_Z1)
        )
        B_Magnus_H = (
            length / 2 * (B_Z1 + B_Z2)
            + length * (H / 2) * (dB_Z1_dH + dB_Z2_dH)
            + comm_coeff_H * (ad_xi_Z1 @ B_Z2 - ad_xi_Z2 @ B_Z1)
            + comm_coeff
            * (
                ad_xi_Z1_H @ B_Z2
                + ad_xi_Z1 @ dB_Z2_dH
                - ad_xi_Z2_H @ B_Z1
                - ad_xi_Z2 @ dB_Z1_dH
            )
        )

        g_step, T_step, T_step_H = (
            se3._exp_with_left_jacobian_and_directional_derivative(
                Magnus, Magnus_H, self.global_eps, self.tangent_eps
            )
        )
        Ad_step_inv = se3.adjoint_inverse(g_step)
        eta_step_H = Ad_step_inv @ (T_step @ Magnus_H)

        return (
            g_step,
            T_step,
            T_step_H,
            Ad_step_inv,
            B_Magnus,
            B_Magnus_H,
            eta_step_H,
        )

    def _joint_jacobian_step_terms(
        self, B_joint: Array, xi_ref_joint: Array, q_joint: Array
    ) -> tuple[Array, Array, Array]:
        """
        Compute joint-local terms for body-frame Jacobian propagation.

        This helper is the joint analogue of the link-cell Magnus helper used in
        the GVS Jacobian recurrences. It evaluates the current joint strain,
        maps it to an SE(3) transform, and computes the product that contributes
        the current joint block to the body-frame Jacobian.

        Args:
            B_joint: Padded joint basis for one segment, shape
                ``(6, self.max_dof)``.
            xi_ref_joint: Reference joint strain, shape ``(6,)``.
            q_joint: Padded generalized joint coordinates for the same segment,
                shape ``(self.max_dof,)``.

        Returns:
            Tuple ``(g_joint, Ad_joint_inv, T_joint_B)``:
            ``g_joint`` is the joint SE(3) transform, shape ``(4, 4)``;
            ``Ad_joint_inv`` is ``se3.adjoint_inverse(g_joint)``, shape
            ``(6, 6)``; ``T_joint_B`` is the tangent-map/basis product
            ``T(g_joint) @ B_joint``, shape ``(6, self.max_dof)``.
        """
        xi_joint = B_joint @ q_joint + xi_ref_joint
        g_joint = se3.exp(xi_joint, self.global_eps)
        T_joint = se3.left_jacobian(xi_joint, eps=self.tangent_eps)
        return g_joint, se3.adjoint_inverse(g_joint), T_joint @ B_joint

    def _joint_jacobian_time_derivative_step_terms(
        self, B_joint: Array, xi_ref_joint: Array, q_joint: Array, v_joint: Array
    ) -> tuple[Array, Array, Array, Array, Array, Array]:
        """
        Compute joint-local terms for coupled ``J`` and ``Jdot`` propagation.

        The returned values support the same product-rule recurrence used by
        the link-cell derivative helpers:

        ``J_next = Ad_inv @ (J_prev + T_joint_B_block)``

        ``Jdot_next = Ad_inv @ (Jdot_prev + Td_joint_B_block)``
        ``+ Ad_inv_dot @ (J_prev + T_joint_B_block)``

        Args:
            B_joint: Padded joint basis for one segment, shape
                ``(6, self.max_dof)``.
            xi_ref_joint: Reference joint strain, shape ``(6,)``.
            q_joint: Padded generalized joint coordinates for the segment,
                shape ``(self.max_dof,)``.
            v_joint: Padded generalized joint velocities for the segment,
                shape ``(self.max_dof,)``.

        Returns:
            Tuple ``(g_joint, Ad_joint_inv, Ad_joint_inv_dot, T_joint_B,
            Td_joint_B, joint_velocity)``. ``g_joint`` has shape ``(4, 4)``;
            ``Ad_joint_inv`` and ``Ad_joint_inv_dot`` have shape ``(6, 6)``;
            ``T_joint_B`` and ``Td_joint_B`` have shape
            ``(6, self.max_dof)``; ``joint_velocity`` is
            ``T_joint_B @ v_joint`` with shape ``(6,)``.
        """
        xi_joint = B_joint @ q_joint + xi_ref_joint
        xid_joint = B_joint @ v_joint
        g_joint, T_joint, Td_joint = (
            se3._exp_with_left_jacobian_and_directional_derivative(
                xi_joint, xid_joint, self.global_eps, self.tangent_eps
            )
        )
        T_joint_B = T_joint @ B_joint
        joint_velocity = T_joint_B @ v_joint
        Ad_joint_inv = se3.adjoint_inverse(g_joint)
        eta_joint_step = Ad_joint_inv @ joint_velocity
        Ad_joint_inv_dot = -se3.small_adjoint(eta_joint_step) @ Ad_joint_inv
        return (
            g_joint,
            Ad_joint_inv,
            Ad_joint_inv_dot,
            T_joint_B,
            Td_joint @ B_joint,
            joint_velocity,
        )

    def _jacobian_blocks_to_flat(self, J_blocks: Array) -> Array:
        """
        Flatten segmented full-coordinate Jacobian blocks.

        Args:
            J_blocks: Jacobian blocks grouped as
                ``(self.num_segments, 2, 6, self.max_dof)``, where axis 1
                distinguishes joint and link coordinates.

        Returns:
            J_flat: Flattened full-coordinate Jacobian, shape
            ``(6, self.num_segments * 2 * self.max_dof)``.
        """
        return jnp.transpose(J_blocks, (2, 0, 1, 3)).reshape(
            6, self.num_segments * 2 * self.max_dof
        )

    def _flat_jacobian_to_blocks(self, J_flat: Array) -> Array:
        """
        Restore segmented blocks from a flattened full-coordinate Jacobian.

        Args:
            J_flat: Flattened full-coordinate Jacobian, shape
                ``(6, self.num_segments * 2 * self.max_dof)``.

        Returns:
            J_blocks: Jacobian blocks grouped as
            ``(self.num_segments, 2, 6, self.max_dof)``.
        """
        return jnp.transpose(
            J_flat.reshape(6, self.num_segments, 2, self.max_dof), (1, 2, 0, 3)
        )

    def _rotation_adjoint_from_pose(self, g: Array) -> Array:
        """
        Build the SE(3) adjoint associated with only the pose rotation.

        GVS body-frame Jacobians are rotated into the inertial frame using the
        orientation of the evaluated pose, not the full translational adjoint.
        This helper constructs the corresponding zero-translation SE(3) adjoint.

        Args:
            g: Homogeneous SE(3) pose, shape ``(4, 4)``.

        Returns:
            Ad_g_rot: Rotation-only adjoint matrix, shape ``(6, 6)``.
        """
        R = g[:3, :3]
        g_rot = jnp.block(
            [
                [R, jnp.zeros((3, 1), dtype=R.dtype)],
                [jnp.zeros((1, 3), dtype=R.dtype), jnp.ones((1, 1), dtype=R.dtype)],
            ]
        )
        return se3.adjoint(g_rot)

    def _body_jacobian_to_inertial(self, g: Array, J_body: Array) -> Array:
        """
        Rotate a body-frame Jacobian into the inertial frame.

        Args:
            g: Homogeneous SE(3) pose at the Jacobian evaluation point, shape
                ``(4, 4)``.
            J_body: Body-frame Jacobian, shape ``(6, self.num_internal_dofs)``.

        Returns:
            J_inertial: Inertial-frame Jacobian, shape
            ``(6, self.num_internal_dofs)``.
        """
        return self._rotation_adjoint_from_pose(g) @ J_body

    def _body_jacobian_time_derivative_to_inertial(
        self, g: Array, J_body: Array, Jd_body: Array, v: Array
    ) -> tuple[Array, Array]:
        """
        Rotate body-frame ``J`` and ``Jdot`` into the inertial frame.

        The derivative includes the time derivative of the rotation-only
        adjoint, computed from the angular part of ``J_body @ v``.

        Args:
            g: Homogeneous SE(3) pose at the Jacobian evaluation point, shape
                ``(4, 4)``.
            J_body: Body-frame Jacobian, shape ``(6, self.num_internal_dofs)``.
            Jd_body: Body-frame Jacobian time derivative, shape
                ``(6, self.num_internal_dofs)``.
            v: Active generalized velocities, shape
                ``(self.num_internal_dofs,)``.

        Returns:
            Tuple ``(J_inertial, Jd_inertial)`` where both arrays have shape
            ``(6, self.num_internal_dofs)``.
        """
        Ad_g = self._rotation_adjoint_from_pose(g)
        eta_body = J_body @ v
        eta_rot = jnp.concatenate([eta_body[:3], jnp.zeros(3, dtype=eta_body.dtype)])
        Ad_g_dot = Ad_g @ se3.small_adjoint(eta_rot)
        return Ad_g @ J_body, Ad_g @ Jd_body + Ad_g_dot @ J_body

    def _body_jacobian_arc_length_derivative_to_inertial(
        self, g: Array, J_body: Array, Js_body: Array, gs: Array
    ) -> tuple[Array, Array]:
        """
        Rotate body-frame ``J`` and ``dJ/ds`` into the inertial frame.
        """
        Ad_g = self._rotation_adjoint_from_pose(g)
        omega_hat_body_s = g[:3, :3].T @ gs[:3, :3]
        omega_body_s = 0.5 * jnp.array(
            [
                omega_hat_body_s[2, 1] - omega_hat_body_s[1, 2],
                omega_hat_body_s[0, 2] - omega_hat_body_s[2, 0],
                omega_hat_body_s[1, 0] - omega_hat_body_s[0, 1],
            ],
            dtype=g.dtype,
        )
        eta_rot_s = jnp.concatenate(
            [omega_body_s, jnp.zeros(3, dtype=omega_body_s.dtype)]
        )
        Ad_g_s = Ad_g @ se3.small_adjoint(eta_rot_s)
        return Ad_g @ J_body, Ad_g_s @ J_body + Ad_g @ Js_body

    def _inertia_integrand(self, weight: Array, J: Array, M: Array) -> Array:
        """
        Compute one quadrature contribution to the generalized inertia matrix.

        Args:
            weight: Length-scaled quadrature weight, shape ``()``.
            J: Body-frame Jacobian at the quadrature node, shape
                ``(6, self.num_internal_dofs)``.
            M: Local spatial mass matrix at the quadrature node, shape
                ``(6, 6)``.

        Returns:
            B_ij: Inertia contribution ``weight * J.T @ M @ J``, shape
            ``(self.num_internal_dofs, self.num_internal_dofs)``.
        """
        return weight * (J.T @ M @ J)

    def _coriolis_matrix_integrand(
        self, weight: Array, J: Array, Jd: Array, M: Array, v: Array
    ) -> Array:
        """
        Compute one quadrature contribution to the Coriolis matrix.

        Args:
            weight: Length-scaled quadrature weight, shape ``()``.
            J: Body-frame Jacobian at the quadrature node, shape
                ``(6, self.num_internal_dofs)``.
            Jd: Body-frame Jacobian time derivative at the quadrature node, shape
                ``(6, self.num_internal_dofs)``.
            M: Local spatial mass matrix at the quadrature node, shape
                ``(6, 6)``.
            v: Active generalized velocities, shape
                ``(self.num_internal_dofs,)``.

        Returns:
            C_ij: Coriolis matrix contribution, shape
            ``(self.num_internal_dofs, self.num_internal_dofs)``.
        """
        eta = J @ v
        return weight * (J.T @ (M @ Jd + se3.coadjoint(eta) @ M @ J))

    def _coriolis_force_integrand(
        self, weight: Array, J: Array, Jdot_v: Array, M: Array, v: Array
    ) -> Array:
        """
        Compute one quadrature contribution to the convective force vector.

        This is the direct ``C(q, v) @ v`` integrand used by the optimized
        forward-dynamics path. It avoids materializing the full Coriolis matrix
        when only its product with ``v`` is required.

        Args:
            weight: Length-scaled quadrature weight, shape ``()``.
            J: Body-frame Jacobian at the quadrature node, shape
                ``(6, self.num_internal_dofs)``.
            Jdot_v: Contracted body-frame Jacobian time derivative at the
                quadrature node, shape ``(6,)``.
            M: Local spatial mass matrix at the quadrature node, shape
                ``(6, 6)``.
            v: Active generalized velocities, shape
                ``(self.num_internal_dofs,)``.

        Returns:
            Cv_ij: Convective force contribution, shape
            ``(self.num_internal_dofs,)``.
        """
        eta = J @ v
        return weight * (J.T @ (M @ Jdot_v + se3.coadjoint(eta) @ M @ eta))

    # =========================================================================
    @eqx.filter_jit
    def _forward_kinematics_gauss(self, q_gathered: Array) -> Array:
        """
        Compute the forward kinematics transformation matrices at all significant points

        Args:
            q_gathered (Array): shape (num_segments, 2, max_dof) JAX array
                Joint coordinates.

        Returns:
            g_list (Array): shape (num_segments, max_num_integration_points, 4, 4) JAX array
                Forward kinematics transformation matrices at all significant points
        """

        def body_segment_i(carry: Array, i_segment: Array) -> tuple[Array, Array]:
            """Propagate transforms for a segment and collect frames.

            Args:
                carry (Array): Current tip transform `g_tip`, shape (4, 4).
                i_segment (Array): Segment index.

            Returns:
                g_tip_link (Array): Updated tip transform after this segment, shape (4, 4).
                g_link (Array): Per-point transforms for this segment, shape (max_num_integration_points, 4, 4).
            """
            g_tip = carry

            # Joint =======================
            B_joint_i = self.B_joint[i_segment]  # shape (6, max_dof)
            xi_ref_joint_i = self.xi_ref_joint[i_segment]  # shape (6,)
            q_joint_i = q_gathered[i_segment, 0]  # shape (max_dof,)

            xi_joint_i = B_joint_i @ q_joint_i + xi_ref_joint_i  # shape (6,)

            g_joint_i = se3.exp(xi_joint_i, self.global_eps)  # shape (4, 4)

            g_j = g_tip @ g_joint_i  # Start with the last transformation matrix

            # Link ========================
            Xs_i = self.integration_points[
                i_segment
            ]  # shape (max_num_integration_points,)
            xi_ref_Z1_i = self.xi_ref_Z1[
                i_segment
            ]  # shape (max_num_integration_points - 1, 6)
            xi_ref_Z2_i = self.xi_ref_Z2[
                i_segment
            ]  # shape (max_num_integration_points - 1, 6)
            length_i = self.segment_lengths[i_segment]  # shape (1,)
            B_Z1_i = self.B_Z1[
                i_segment
            ]  # shape (max_num_integration_points - 1, 6, max_dof)
            B_Z2_i = self.B_Z2[
                i_segment
            ]  # shape (max_num_integration_points - 1, 6, max_dof)

            q_i = q_gathered[i_segment, 1]

            def body_eval_points(carry, j_eval):
                """Advance one cell via Magnus and accumulate the frame.

                Args:
                    carry: Previous transform `g_j_prev`, shape (4, 4).
                    j_eval: Cell index (int).

                Returns:
                    g_j (Array): New transform after the cell, shape (4, 4) (carry).
                    g_j (Array): Same transform as scan output, shape (4, 4).
                """
                g_j_prev = carry

                H = Xs_i[j_eval + 1] - Xs_i[j_eval]
                xi_ref_Z1_j = xi_ref_Z1_i[j_eval]
                xi_ref_Z2_j = xi_ref_Z2_i[j_eval]
                B_Z1_j = B_Z1_i[j_eval]
                B_Z2_j = B_Z2_i[j_eval]

                if self.scale_rotational_basis_by_length:
                    B_Z1_j = B_Z1_j.at[:3, :].divide(length_i)
                    B_Z2_j = B_Z2_j.at[:3, :].divide(length_i)

                xi_Z1_j = B_Z1_j @ q_i + xi_ref_Z1_j
                xi_Z2_j = B_Z2_j @ q_i + xi_ref_Z2_j

                # Magnus expansion
                ad_xi_Z1_j = se3.small_adjoint(xi_Z1_j)
                Magnus_j = length_i * (H / 2) * (xi_Z1_j + xi_Z2_j) + (
                    jnp.sqrt(3) * (length_i**2) * H**2 / 12
                ) * (ad_xi_Z1_j @ xi_Z2_j)

                g_step = se3.exp(Magnus_j, self.global_eps)

                g_j = g_j_prev @ g_step

                return g_j, g_j

            indices_eval_points = jnp.arange(self.max_num_integration_points - 1)

            g_tip_link, g_link = lax.scan(
                f=body_eval_points,
                init=g_j,  # Start with the last transformation matrix
                xs=indices_eval_points,
            )

            # # For debugging purposes, you can uncomment the following lines to see the step-by-step computation
            # carry = g_j
            # g_link = []
            # for x in indices_eval_points:
            #     g_j, g_j = body_eval_points(carry, x)
            #     carry = g_j
            #     g_link.append(g_j)
            # g_tip_link = g_j
            # g_link = jnp.array(g_link)

            g_link = jnp.concatenate((jnp.expand_dims(g_j, axis=0), g_link), axis=0)

            return g_tip_link, g_link

        indices_link = jnp.arange(0, self.num_segments)

        g_ini = self.g0

        _, g_list = lax.scan(f=body_segment_i, init=g_ini, xs=indices_link)

        # # For debugging purposes, you can uncomment the following lines to see the step-by-step computation
        # carry = g_ini
        # g_list = []
        # for x in indices_link:
        #     g_tip_link, g_link = body_segment_i(carry, x)
        #     carry = g_tip_link
        #     g_list.append(g_link)
        # g_tip_final = g_tip_link
        # g_list = jnp.array(g_list)

        return g_list

    @eqx.filter_jit
    def strain(self, q: Array, s: Array, *, segment_index: int | None = None) -> Array:
        """Physical strain at global abscissa s; boundaries use the proximal link.

        A static segment_index selects the other side of a joint explicitly.
        Reference strain is added once. q contains full robot coordinates.

        Args:
            q: Full robot configuration, shape ``(num_coordinates,)``.
            s: Scalar global reference-backbone abscissa in metres.
            segment_index: Static zero-based segment index; omitted queries use the
                proximal boundary convention.

        Returns:
            Physical angular-first strain, shape ``(6,)``, including the reference
            strain.
        """
        q, s = general_kinematics.validate_query(self, q, s, "jax")
        if segment_index is not None and (
            not isinstance(segment_index, int)
            or not 0 <= segment_index < self.num_segments
        ):
            raise ValueError("segment_index must be a static valid segment index.")
        return general_kinematics.strain_query(self, q, s, segment_index=segment_index)

    @eqx.filter_jit
    def strain_jacobian(
        self, q: Array, s: Array, *, segment_index: int | None = None
    ) -> Array:
        """Evaluate strain jacobian.

        Args:
            q: Full robot configuration, shape ``(num_coordinates,)``.
            s: Scalar global reference-backbone abscissa in metres.
            segment_index: Static zero-based segment index; omitted queries use the
                proximal boundary convention.

        Returns:
            Coordinate derivative of strain, shape ``(6, num_coordinates)``; base and
            joint columns are zero.
        """
        q, s = general_kinematics.validate_query(self, q, s, "jax")
        if segment_index is not None and (
            not isinstance(segment_index, int)
            or not 0 <= segment_index < self.num_segments
        ):
            raise ValueError("segment_index must be a static valid segment index.")
        return general_kinematics.strain_query(
            self, q, s, segment_index=segment_index, linearize=True
        )[1]

    @eqx.filter_jit
    def strain_abscissa_batched(self, q: Array, s: Array) -> Array:
        """Strain samples for a one-dimensional array of global abscissae.

        Args:
            q: Configuration coordinates in the ordering expected by this operation.
            s: One-dimensional array of global backbone abscissae in metres.

        Returns:
            Physical strain samples, shape ``(points, 6)``.
        """
        q, s = general_kinematics.validate_query(self, q, s, "jax", batched=True)
        return vmap(lambda position: self.strain(q, position))(s)

    @eqx.filter_jit
    def strain_jacobian_abscissa_batched(self, q: Array, s: Array) -> Array:
        """Strain coordinate Jacobians at a batch of global abscissae.

        Args:
            q: Configuration coordinates in the ordering expected by this operation.
            s: One-dimensional array of global backbone abscissae in metres.

        Returns:
            Strain-coordinate Jacobians, shape ``(points, 6, num_coordinates)``.
        """
        q, s = general_kinematics.validate_query(self, q, s, "jax", batched=True)
        return vmap(lambda position: self.strain_jacobian(q, position))(s)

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
            jnp.sum(s > self.segment_end_positions) - 1, 0, self.num_segments - 1
        )

        # Compute the point coordinate along the segment in the interval [0, l_segment]
        s_local = s - self.segment_end_positions[segment_idx]

        return segment_idx, s_local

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
            q: Active generalized coordinates with shape ``(D,)``.
            s: Scalar curvilinear abscissa.
            backend: Optional execution override. ``None`` uses the model's
                configured backend.

        Returns:
            Homogeneous transform with shape ``(4, 4)``.
        """
        if not self._supports_warp_strain:
            q, s = general_kinematics.validate_query(self, q, s, backend)
            return general_kinematics.pose(self, q, s)

        return dispatch_kinematics(
            self,
            q,
            s,
            operation="pose",
            backend=backend,
            capabilities=GVS_KINEMATICS,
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
            q: Active generalized coordinates with shape ``(D,)``.
            s_ps: Curvilinear abscissae with shape ``(N,)``.
            backend: Optional execution override. ``None`` uses the model's
                configured backend.

        Returns:
            Homogeneous transforms with shape ``(N, 4, 4)``.
        """
        if not self._supports_warp_strain:
            q, s_ps = general_kinematics.validate_query(
                self, q, s_ps, backend, batched=True
            )
            return vmap(lambda s: general_kinematics.pose(self, q, s))(s_ps)

        return dispatch_kinematics_abscissa_batched(
            self,
            q,
            s_ps,
            operation="pose",
            backend=backend,
            capabilities=GVS_KINEMATICS,
        )

    @eqx.filter_jit
    def _forward_kinematics(self, q: Array, s: Array) -> Array:
        """
        Compute the forward kinematics of the robot at a point s along the robot.

        Args:
            q (Array): generalized coordinates of shape (num_active_strains,).
            s (Array): point coordinate along the robot in the interval [0, L].

        Returns:
            g_s (Array): forward kinematics of the robot at point s, shape (4, 4) :
                [[  R,      p],
                [0, 0, 0,   1]] where R is the rotation matrix and p is the position vector.
        """
        if not self._uses_fixed_strain_basis:
            return general_kinematics.pose(self, q, s)
        q_gathered = self._min_size_gathered(q)

        # Compute the point coordinate along the segment in the interval [0, l_segment]
        segment_idx, s_local = self.classify_segment(s)

        def body_segment_i(carry: Array, i_segment: Array) -> tuple[Array, Array]:
            """Compose joint transform and integrate the link up to `s`.

            Args:
                carry: Current tip transform `g_tip`, shape (4, 4).
                i_segment: Segment index (int).

            Returns:
                g_out (Array): Updated tip transform (carry), shape (4, 4).
                g_out (Array): Same transform as scan output, shape (4, 4).
            """
            g_tip = carry

            # Joint =======================
            B_joint = self.B_joint[i_segment]
            xi_ref_joint = self.xi_ref_joint[i_segment]
            q_joint_i = q_gathered[i_segment, 0]

            g_joint_i = se3.exp(B_joint @ q_joint_i + xi_ref_joint, self.global_eps)

            g_j = g_tip @ g_joint_i

            # Link ========================
            Xs_i = self.integration_points[i_segment]
            xi_ref_Z1_i = self.xi_ref_Z1[i_segment]
            xi_ref_Z2_i = self.xi_ref_Z2[i_segment]
            length_i = self.segment_lengths[i_segment]
            B_Z1_i = self.B_Z1[i_segment]
            B_Z2_i = self.B_Z2[i_segment]

            q_i = q_gathered[i_segment, 1]

            def cell_step(j: Array) -> Array:
                """Compute the relative transform of one complete Magnus cell.

                Args:
                    j (Array): Cell index.

                Returns:
                    Array: Relative transform, shape (4, 4).
                """

                H = Xs_i[j + 1] - Xs_i[j]
                B_Z1_j = B_Z1_i[j]
                B_Z2_j = B_Z2_i[j]
                if self.scale_rotational_basis_by_length:
                    B_Z1_j = B_Z1_j.at[:3, :].divide(length_i)
                    B_Z2_j = B_Z2_j.at[:3, :].divide(length_i)

                xi_Z1_j = (B_Z1_j @ q_i) + xi_ref_Z1_i[j]
                xi_Z2_j = (B_Z2_j @ q_i) + xi_ref_Z2_i[j]

                # Magnus expansion
                ad_xi_Z1_j = se3.small_adjoint(xi_Z1_j)
                Magnus_j = (H / 2) * length_i * (xi_Z1_j + xi_Z2_j) + (
                    jnp.sqrt(3) * (length_i**2) * H**2 / 12
                ) * (ad_xi_Z1_j @ xi_Z2_j)
                return se3.exp(Magnus_j, self.global_eps)

            # Cell exponentials are independent; only pose composition is serial.
            # Batch the expensive work before entering the small matrix-product scan.
            cell_indices = jnp.arange(self.max_num_integration_points - 1)
            cell_steps = vmap(cell_step)(cell_indices)

            # if segment before s: make entire link and return
            def do_full_link() -> Array:
                """Integrate the entire link (segment before the target `s`).

                Returns:
                    g_tip_link (Array): Tip transform after this link, shape (4, 4).
                """
                g_tip_link, _ = lax.scan(
                    lambda g, step: (g @ step, None), g_j, cell_steps
                )
                return g_tip_link

            # if segment is the one where s is located, we need to do a partial link
            def do_partial_link() -> Array:
                """Pose after integrating the query link up to its partial-cell abscissa.

                Returns:
                    Pose after integrating the query link up to its partial-cell
                    abscissa.
                """
                return general_kinematics.fixed_basis_link_pose(
                    self, i_segment, q_i, g_j, s, s_local, cell_steps
                )

            g_out = lax.cond(
                i_segment < segment_idx,
                lambda _: do_full_link(),
                lambda _: do_partial_link(),
                operand=None,
            )

            return g_out, g_out

        g0 = self.g0

        # Keep segment indices static so cached bases and inactive joint columns
        # can be folded by XLA, as in the segment-local parameterization path.
        g_s = g0
        for i in range(self.num_segments):
            g_s = lax.cond(
                i <= segment_idx,
                lambda g, i=i: body_segment_i(g, i)[0],
                lambda g: g,
                g_s,
            )
        return g_s

    def _forward_kinematics_arc_length_jvp(
        self, q: Array, s: Array, sd: Array
    ) -> tuple[Array, Array]:
        """Differentiate the scalar pose recurrence along the backbone.

        Args:
            q: Configuration, shape ``(num_coordinates,)``.
            s: Scalar backbone coordinate.
            sd: Scalar backbone direction.

        Returns:
            Pose and its directional derivative in the stored pose representation.
        """
        return jax.jvp(
            lambda s_value: self._absolute_forward_kinematics(q, s_value), (s,), (sd,)
        )

    @eqx.filter_jit
    def _forward_kinematics_arc_length_derivative(self, q: Array, s: Array) -> Array:
        """
        Compute the arc-length derivative of the SE(3) pose at ``s``.
        """
        _, gs = self._forward_kinematics_and_arc_length_derivative(q, s)
        return gs

    @eqx.filter_jit
    def _forward_kinematics_and_arc_length_derivative(
        self, q: Array, s: Array
    ) -> tuple[Array, Array]:
        """Compute the SE(3) pose and its arc-length derivative at ``s``.

        Args:
            q: Configuration coordinates in the ordering expected by this operation.
            s: Backbone abscissa at which to evaluate the requested quantity.

        Returns:
            Homogeneous pose and its physical-abscissa derivative, each shape ``(4,
            4)``.
        """
        if not self._uses_fixed_strain_basis:
            return jax.jvp(
                lambda position: general_kinematics.pose(self, q, position),
                (s,),
                (jnp.ones_like(s),),
            )
        q_gathered = self._min_size_gathered(q)
        segment_idx, s_local = self.classify_segment(s)

        def body_segment_i(
            carry: tuple[Array, Array], i_segment: Array
        ) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
            g_tip, g_s_tip = carry

            B_joint = self.B_joint[i_segment]
            xi_ref_joint = self.xi_ref_joint[i_segment]
            q_joint_i = q_gathered[i_segment, 0]
            g_joint_i = se3.exp(B_joint @ q_joint_i + xi_ref_joint, self.global_eps)
            g_j = g_tip @ g_joint_i

            Xs_i = self.integration_points[i_segment]
            xi_ref_Z1_i = self.xi_ref_Z1[i_segment]
            xi_ref_Z2_i = self.xi_ref_Z2[i_segment]
            length_i = self.segment_lengths[i_segment]
            B_Z1_i = self.B_Z1[i_segment]
            B_Z2_i = self.B_Z2[i_segment]
            q_i = q_gathered[i_segment, 1]

            def full_cell(carry: Array, j_eval: Array) -> tuple[Array, None]:
                g_prev = carry
                H = Xs_i[j_eval + 1] - Xs_i[j_eval]
                g_step, *_ = self._magnus_jacobian_step_terms(
                    length_i,
                    H,
                    q_i,
                    B_Z1_i[j_eval],
                    B_Z2_i[j_eval],
                    xi_ref_Z1_i[j_eval],
                    xi_ref_Z2_i[j_eval],
                )
                return g_prev @ g_step, None

            def do_full_link() -> tuple[Array, Array]:
                g_end, _ = lax.scan(
                    full_cell, g_j, jnp.arange(self.max_num_integration_points - 1)
                )
                return g_end, jnp.zeros_like(g_end)

            def do_partial_link() -> tuple[Array, Array]:
                x = s_local / length_i
                j = jnp.clip(
                    jnp.searchsorted(Xs_i, x) - 1,
                    0,
                    self.max_num_integration_points - 2,
                )
                H = Xs_i[j + 1] - Xs_i[j]
                Hp = jnp.clip(x - Xs_i[j], 0.0, H)

                def full_cell_masked(carry: Array, idx: Array) -> tuple[Array, None]:
                    g_next, _ = full_cell(carry, idx)
                    return lax.select(idx < j, g_next, carry), None

                g_in, _ = lax.scan(
                    full_cell_masked,
                    g_j,
                    jnp.arange(self.max_num_integration_points - 1),
                )

                Xp = jnp.array([Xs_i[j] + self.Z1 * Hp, Xs_i[j] + self.Z2 * Hp])
                Bp = self._eval_B_segment(i_segment, Xp)
                dBp = self._eval_dB_segment(i_segment, Xp)
                dBp_dH = jnp.stack([self.Z1 * dBp[0], self.Z2 * dBp[1]])

                (
                    g_step,
                    _T_step,
                    _T_step_H,
                    _Ad_step_inv,
                    _B_Magnus,
                    _B_Magnus_H,
                    eta_step_H,
                ) = self._magnus_arc_length_derivative_step_terms(
                    length_i,
                    Hp,
                    q_i,
                    Bp[0],
                    Bp[1],
                    dBp_dH[0],
                    dBp_dH[1],
                    xi_ref_Z1_i[j],
                    xi_ref_Z2_i[j],
                )

                g_out = g_in @ g_step
                eta_step_s = eta_step_H / length_i
                return g_out, g_out @ se3.hat(eta_step_s)

            return lax.cond(
                i_segment < segment_idx,
                lambda _: do_full_link(),
                lambda _: do_partial_link(),
                operand=None,
            )

        def step(
            carry: tuple[Array, Array], i: Array
        ) -> tuple[tuple[Array, Array], None]:
            g_curr, g_s_curr = carry
            g_next, g_s_next = body_segment_i(carry, i)
            return (
                jnp.where(i <= segment_idx, g_next, g_curr),
                jnp.where(i <= segment_idx, g_s_next, g_s_curr),
            ), None

        (g_s, g_s_derivative), _ = lax.scan(
            step,
            (self.g0, jnp.zeros_like(self.g0)),
            jnp.arange(self.num_segments),
        )

        return g_s, g_s_derivative

    @eqx.filter_jit
    def forward_kinematics_tips(self, q: Array) -> Array:
        """
        Compute the forward kinematics at all link tips.

        Args:
            q (Array): generalized coordinates of shape (num_active_strains,).

        Returns:
            g_tips (Array): forward kinematics at each link tip, shape
                (num_segments, 4, 4).
        """
        if not self._uses_fixed_strain_basis:
            return vmap(lambda s: general_kinematics.pose(self, q, s))(
                self.segment_end_positions[1:]
            )
        if self.floating_base:
            base_transform = self.base_transform_from_configuration(q)
            _, q_internal = self.split_configuration(q)
            relative_tips = self._fixed_base_robot_at_pose().forward_kinematics_tips(
                q_internal
            )
            return jnp.einsum("ij,njk->nik", base_transform, relative_tips)
        q_gathered = self._min_size_gathered(q)
        return self._forward_kinematics_gauss(q_gathered)[:, -1]

    @eqx.filter_jit
    def _forward_kinematics_abscissa_batched(self, q: Array, s_ps: Array) -> Array:
        """
        Compute the forward kinematics of the robot at a batch of points along the backbone.

        Args:
            q (Array): generalized coordinates of shape (num_active_strains,).
            s_ps (Array): points along the robot arclength in the interval [0, L], shape (N,).

        Returns:
            Array: shape (N, 4, 4) with the homogeneous transforms evaluated at each ``s``.
        """
        if not self._uses_fixed_strain_basis:
            return vmap(lambda s: general_kinematics.pose(self, q, s))(s_ps)
        q_gathered = self._min_size_gathered(q)
        g_gauss = self._forward_kinematics_gauss(q_gathered)
        s_flat = jnp.asarray(s_ps).reshape(-1)

        def fk_single(s_val: Array) -> Array:
            i, s_local = self.classify_segment(s_val)

            length_i = self.segment_lengths[i]
            length_safe = jnp.where(jnp.abs(length_i) < self.global_eps, 1.0, length_i)
            x_norm = jnp.where(
                jnp.abs(length_i) < self.global_eps,
                0.0,
                jnp.clip(s_local / length_safe, 0.0, 1.0),
            )

            Xs_i = self.integration_points[i]
            g_nodes = g_gauss[i]
            q_link = q_gathered[i, 1]
            xi_ref_Z1_i = self.xi_ref_Z1[i]
            xi_ref_Z2_i = self.xi_ref_Z2[i]

            cell_idx = jnp.clip(
                jnp.searchsorted(Xs_i, x_norm, side="right") - 1,
                0,
                self.max_num_integration_points - 2,
            )

            distances = jnp.abs(Xs_i - x_norm)
            closest_idx = jnp.argmin(distances)
            base_idx = jnp.minimum(closest_idx, cell_idx)

            g_base = g_nodes[base_idx]
            x_base = Xs_i[base_idx]

            Hp_signed = x_norm - x_base
            ds = Hp_signed * length_i

            def compute_partial_cell(_) -> Array:
                Xp = jnp.array(
                    [x_base + self.Z1 * Hp_signed, x_base + self.Z2 * Hp_signed]
                )
                Bp = self._eval_B_segment(i, Xp)
                Bp_Z1, Bp_Z2 = self._scaled_link_basis_pair(length_i, Bp[0], Bp[1])
                xi_Z1 = Bp_Z1 @ q_link + xi_ref_Z1_i[cell_idx]
                xi_Z2 = Bp_Z2 @ q_link + xi_ref_Z2_i[cell_idx]
                ad_xi_Z1 = se3.small_adjoint(xi_Z1)
                Magnus = (ds / 2.0) * (xi_Z1 + xi_Z2) + (
                    jnp.sqrt(3.0) * ds * ds / 12.0
                ) * (ad_xi_Z1 @ xi_Z2)
                return se3.exp(Magnus, self.global_eps)

            g_partial = lax.cond(
                jnp.logical_or(
                    jnp.abs(Hp_signed) <= self.global_eps,
                    jnp.abs(length_i) < self.global_eps,
                ),
                lambda _: jnp.eye(4, dtype=g_base.dtype),
                compute_partial_cell,
                operand=None,
            )

            return g_base @ g_partial

        g_ps = vmap(fk_single)(s_flat)

        return g_ps

    @eqx.filter_jit
    def _jacobian_gauss(self, q_gathered: Array) -> Array:
        """
        Compute the Jacobian matrices at all significant points of the robot.

        Args:
            q_gathered (Array): shape (num_segments, 2, max_dof) JAX array
                Joint coordinates.

        Returns:
            J_list (Array): shape (num_segments, max_num_integration_points, num_segments, 2, 6, max_dof) JAX array
                Jacobian matrices at all significant points
                J_list[i_segment, j_nip, k_link, type_contrib, s, d]
                    i_segment : link for which we calculate the Jacobian
                    j_nip : evaluation point index on i_segment
                    k_link : contributing link (i.e. the part of the kinematic chain that influences this point)
                    type_contrib ∈ {0,1} : type of contribution :
                        0 = articulation (joint)
                        1 = rigid segment (Magnus step)
                    s ∈ {0..5} : spatial components of viscinematics (twist)
                    d ∈ {0..max_dof-1} : partial derivative with respect to the d-th DoF of the link k_link
        """

        def body_segment_i(
            carry: Array, i_segment: Array
        ) -> tuple[tuple[Array, Array], Array]:
            """Accumulate transforms/Jacobians for a segment.

            Args:
                carry: Tuple (g_tip, J_tip) with shapes (4, 4) and
                    (num_segments, 2, 6, max_dof).
                i_segment: Segment index (int).

            Returns:
                Tuple[Tuple[Array, Array], Array]:
                    - (g_tip_link, J_tip_link): tip state with
                      shapes (4, 4) and (num_segments, 2, 6, max_dof).
                    - J_link: per-point Jacobians for this segment, shape
                      (max_num_integration_points, num_segments, 2, 6, max_dof).
            """
            g_tip, J_tip = carry

            # Joint ============================
            B_joint_i = self.B_joint[i_segment]  # (6, max_dof)
            xi_ref_joint_i = self.xi_ref_joint[i_segment]  # (6,)
            q_joint_i = q_gathered[i_segment, 0]

            g_joint_i, Ad_g_joint_inv, T_joint_B_i = self._joint_jacobian_step_terms(
                B_joint_i, xi_ref_joint_i, q_joint_i
            )

            T_g_joint_i_B_joint_i = (
                jnp.zeros((self.num_segments, 2, 6, self.max_dof))
                .at[i_segment, 0]
                .set(T_joint_B_i)
            )

            g_j = g_tip @ g_joint_i  # shape (4, 4)
            J_j = jnp.einsum(
                "ij,nmjk->nmik", Ad_g_joint_inv, (J_tip + T_g_joint_i_B_joint_i)
            )  # shape (num_segments, 6, max_dof)

            # Link ========================
            Xs_i = self.integration_points[
                i_segment
            ]  # shape (max_num_integration_points,)
            xi_ref_Z1_i = self.xi_ref_Z1[
                i_segment
            ]  # shape (max_num_integration_points - 1, 6)
            xi_ref_Z2_i = self.xi_ref_Z2[
                i_segment
            ]  # shape (max_num_integration_points - 1, 6)
            length_i = self.segment_lengths[i_segment]  # shape (1,)
            B_Z1_i = self.B_Z1[
                i_segment
            ]  # shape (max_num_integration_points - 1, 6, max_dof)
            B_Z2_i = self.B_Z2[
                i_segment
            ]  # shape (max_num_integration_points - 1, 6, max_dof)

            q_i = q_gathered[i_segment, 1]

            def body_eval_points(
                carry: Array, j_eval: Array
            ) -> tuple[tuple[Array, Array], Array]:
                """Advance one cell and update the Jacobian via Magnus terms.

                Args:
                    carry (Array): Tuple (g_prev, J_prev) with shapes (4, 4) and
                        (num_segments, 2, 6, max_dof).
                    j_eval (Array): Cell index (int).

                Returns:
                    Tuple[Tuple[Array, Array], Array]:
                        - (g_next, J_next): updated carry with same shapes as input.
                        - J_next: Jacobian, shape
                          (num_segments, 2, 6, max_dof).
                """
                g_prev, J_prev = carry

                H = Xs_i[j_eval + 1] - Xs_i[j_eval]
                g_step, T_step, Ad_g_step_inv, B_Magnus_j = (
                    self._magnus_jacobian_step_terms(
                        length_i,
                        H,
                        q_i,
                        B_Z1_i[j_eval],
                        B_Z2_i[j_eval],
                        xi_ref_Z1_i[j_eval],
                        xi_ref_Z2_i[j_eval],
                    )
                )

                T_step_B_step = (
                    jnp.zeros((self.num_segments, 2, 6, self.max_dof))
                    .at[i_segment, 1]
                    .set(T_step @ B_Magnus_j)
                )

                g_next = g_prev @ g_step
                J_next = jnp.einsum(
                    "ij,nmjk->nmik", Ad_g_step_inv, (J_prev + T_step_B_step)
                )  # shape (num_segments, 6, max_dof)

                return (g_next, J_next), J_next

            indices_eval_points = jnp.arange(self.max_num_integration_points - 1)

            (g_tip_link, J_tip_link), J_link = lax.scan(
                f=body_eval_points, init=(g_j, J_j), xs=indices_eval_points
            )

            # # For debugging purposes, you can uncomment the following lines to see the step-by-step computation
            # carry = (g_j, J_j)
            # J_link = []
            # for x in indices_eval_points:
            #     (g_j, J_j), J_j_here = body_eval_points(carry, x)
            #     carry = (g_j, J_j)
            #     J_link.append(J_j_here)
            # (g_tip_link, J_tip_link) = carry
            # J_link = jnp.array(J_link)  # shape (max_num_integration_points - 1, num_segments, 6, max_dof)

            J_link = jnp.concatenate((jnp.expand_dims(J_j, axis=0), J_link), axis=0)
            return (g_tip_link, J_tip_link), J_link

        indices_link = jnp.arange(0, self.num_segments)

        g_init = self.g0

        J_init = jnp.zeros((self.num_segments, 2, 6, self.max_dof))

        _, J_list = lax.scan(f=body_segment_i, init=(g_init, J_init), xs=indices_link)

        # # For debugging purposes, you can uncomment the following lines to see the step-by-step computation
        # carry = (g_init, J_init)
        # J_list = []
        # for x in indices_link:
        #     (g_tip_link, J_tip_link), J_j = body_segment_i(carry, x)
        #     carry = (g_tip_link, J_tip_link)
        #     J_list.append(J_j)
        # J_list = jnp.array(J_list)

        # (num_segments, max_num_integration_points, num_segments, 2, 6, max_dof) => (num_segments, max_num_integration_points, 6, num_segments*2*max_dof)
        J_reordered = jnp.transpose(J_list, (0, 1, 4, 2, 3, 5))
        J = J_reordered.reshape(
            self.num_segments,
            self.max_num_integration_points,
            6,
            self.num_segments * 2 * self.max_dof,
        )

        return J

    @eqx.filter_jit
    def _jacobian_bodyframe_terms(self, q: Array, s: Array) -> tuple[Array, Array]:
        """
        Compute the pose and body-frame Jacobian at ``s`` in one scan.

        Args:
            q (Array): Fixed-base generalized coordinates or total floating-base
                configuration.
            s (Array): point coordinate along the robot in the interval [0, L].

        Returns:
            g_s (Array): SE(3) pose at point s.
            J_local (Array): Body-frame Jacobian at point s.
        """
        if not self._uses_fixed_strain_basis:
            return general_kinematics.pose(self, q, s, linearize=True)
        q_gathered = self._min_size_gathered(q)

        # classify where s lies
        segment_idx, s_local = self.classify_segment(s)

        def body_segment_i(
            carry: Array, i_segment: Array
        ) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
            """Propagate body-frame Jacobian across a segment up to `s`.

            Args:
                carry (Array): Tuple (g_tip, J_tip) with shapes (4, 4) and
                    (num_segments, 2, 6, max_dof).
                i_segment (Array): Segment index (int).

            Returns:
                Tuple[Tuple[Array, Array], Tuple[Array, Array]]:
                    - (g_pass, J_pass): tip state to pass forward.
                    - (g_pass, J_pass): same as scan output.
            """
            g_tip, J_tip = carry

            # Joint ============================
            B_joint_i = self.B_joint[i_segment]  # (6, max_dof)
            xi_ref_joint_i = self.xi_ref_joint[i_segment]  # (6,)
            q_joint_i = q_gathered[i_segment, 0]

            g_joint_i, Ad_g_joint_inv, T_joint_B_i = self._joint_jacobian_step_terms(
                B_joint_i, xi_ref_joint_i, q_joint_i
            )

            # contribution of this joint to its own block
            T_g_joint_B_joint_i = (
                jnp.zeros((self.num_segments, 2, 6, self.max_dof))
                .at[i_segment, 0]
                .set(T_joint_B_i)
            )

            # Work directly in physical coordinates (consistent with FK scaling)
            g_j = g_tip @ g_joint_i
            J_j = jnp.einsum(
                "ij,nmjk->nmik", Ad_g_joint_inv, (J_tip + T_g_joint_B_joint_i)
            )

            # Link ========================
            Xs_i = self.integration_points[i_segment]  # (max_num_integration_points,)
            xi_ref_Z1_i = self.xi_ref_Z1[i_segment]  # (max_num_integration_points-1, 6)
            xi_ref_Z2_i = self.xi_ref_Z2[i_segment]  # (max_num_integration_points-1, 6)
            length_i = self.segment_lengths[i_segment]
            B_Z1_i = self.B_Z1[i_segment]  # (max_num_integration_points-1, 6, max_dof)
            B_Z2_i = self.B_Z2[i_segment]  # (max_num_integration_points-1, 6, max_dof)

            q_i = q_gathered[i_segment, 1]

            def full_cell(
                carry: Array, j_eval: Array
            ) -> tuple[tuple[Array, Array], None]:
                """Consume a full cell; update g and J in body frame.

                Args:
                    carry (Array): Tuple (g_prev, J_prev) with shapes (4, 4) and
                        (num_segments, 2, 6, max_dof).
                    j_eval (Array): Cell index.

                Returns:
                    Tuple[Tuple[Array, Array], None]: Updated carry and dummy output.
                """
                g_prev, J_prev = carry

                H = Xs_i[j_eval + 1] - Xs_i[j_eval]
                g_step, T_step, Ad_step_inv, B_Magnus_j = (
                    self._magnus_jacobian_step_terms(
                        length_i,
                        H,
                        q_i,
                        B_Z1_i[j_eval],
                        B_Z2_i[j_eval],
                        xi_ref_Z1_i[j_eval],
                        xi_ref_Z2_i[j_eval],
                    )
                )

                # add contribution for this link block
                T_block = (
                    jnp.zeros((self.num_segments, 2, 6, self.max_dof))
                    .at[i_segment, 1]
                    .set(T_step @ B_Magnus_j)
                )

                g_next = g_prev @ g_step
                J_next = jnp.einsum("ij,nmjk->nmik", Ad_step_inv, (J_prev + T_block))

                return (g_next, J_next), None

            # If this segment is before the target, consume all cells.
            def do_full_link() -> tuple[Array, Array]:
                """Segment before target `s`: consume all its cells.

                Returns:
                    Tuple[Array, Array]: (g_end, J_end), shapes (4, 4) and
                    (num_segments, 2, 6, max_dof).
                """
                (g_end, J_end), _ = lax.scan(
                    full_cell,
                    (g_j, J_j),
                    jnp.arange(self.max_num_integration_points - 1),
                )
                return g_end, J_end

            # If this segment is the one containing s, step up to the cell j-1 (masked), then do a partial cell of size Hp.
            def do_partial_link() -> tuple[Array, Array]:
                """Segment containing `s`: consume up to j-1, then partial cell.

                Returns:
                    Tuple[Array, Array]: (g_out, J_out) at location `s`.
                """
                x = s_local / length_i
                j = jnp.clip(
                    jnp.searchsorted(Xs_i, x) - 1,
                    0,
                    self.max_num_integration_points - 2,
                )
                H = Xs_i[j + 1] - Xs_i[j]
                Hp = jnp.clip(x - Xs_i[j], 0.0, H)

                # masked full cells up to j-1
                def full_cell_masked(
                    carry: Array, idx: Array
                ) -> tuple[tuple[Array, Array], None]:
                    """Advance only while idx < j; otherwise keep state unchanged.

                    Args:
                        carry: Tuple (g_prev, J_prev).
                        idx: Cell index being processed.

                    Returns:
                        Tuple[Tuple[Array, Array], None]: Updated or kept carry and dummy output.
                    """
                    (g_prev, J_prev), _ = full_cell(carry, idx)
                    # keep state unchanged once idx >= j
                    g_keep, J_keep = carry
                    g_out = lax.select(idx < j, g_prev, g_keep)
                    J_out = lax.select(idx < j, J_prev, J_keep)
                    return (g_out, J_out), None

                (g_in, J_in), _ = lax.scan(
                    full_cell_masked,
                    (g_j, J_j),
                    jnp.arange(self.max_num_integration_points - 1),
                )

                # partial cell j with Hp
                Xp = jnp.array([Xs_i[j] + self.Z1 * Hp, Xs_i[j] + self.Z2 * Hp])
                Bp = self._eval_B_segment(i_segment, Xp)
                g_step, T_step, Ad_step_inv, B_Magnus_p = (
                    self._magnus_jacobian_step_terms(
                        length_i,
                        Hp,
                        q_i,
                        Bp[0],
                        Bp[1],
                        xi_ref_Z1_i[j],
                        xi_ref_Z2_i[j],
                    )
                )

                T_block = (
                    jnp.zeros((self.num_segments, 2, 6, self.max_dof))
                    .at[i_segment, 1]
                    .set(T_step @ B_Magnus_p)
                )

                g_out = g_in @ g_step
                J_out = jnp.einsum("ij,nmjk->nmik", Ad_step_inv, (J_in + T_block))
                return g_out, J_out

            g_pass, J_pass = lax.cond(
                i_segment < segment_idx,
                lambda _: do_full_link(),
                lambda _: do_partial_link(),
                operand=None,
            )

            return (g_pass, J_pass), (g_pass, J_pass)

        # walk the chain, but freeze state after we pass the segment that contains s
        def step(carry: Array, i: Array) -> tuple[tuple[Array, Array], None]:
            """Walk segments; freeze state after the one containing `s`.

            Args:
                carry: Tuple (g_curr, J_curr).
                i: Segment index.

            Returns:
                Tuple[Tuple[Array, Array], None]: Next carry and dummy output.
            """
            (g_curr, J_curr), _ = body_segment_i(carry, i)
            g_next = jnp.where(i <= segment_idx, g_curr, carry[0])
            J_next = jnp.where(i <= segment_idx, J_curr, carry[1])
            return (g_next, J_next), None

        g0 = self.g0

        J0 = jnp.zeros((self.num_segments, 2, 6, self.max_dof))
        (g_s, J_full), _ = lax.scan(step, (g0, J0), jnp.arange(self.num_segments))

        # J_full is (num_segments,2,6,max_dof) at location s in body frame.
        # Flatten to (6, num_segments*2*max_dof), then project to active strains.
        J_local = self._jacobian_blocks_to_flat(J_full) @ self.active_dof_map

        return g_s, J_local

    @eqx.filter_jit
    def jacobian_bodyframe(self, q: Array, s: Array) -> Array:
        """Compute the body-frame geometric Jacobian at one point.

        Args:
            q: Active generalized coordinates with shape ``(num_dofs,)``.
            s: Scalar global backbone coordinate in the interval from zero to
                the total robot length.

        Returns:
            Body-frame Jacobian with shape ``(6, num_dofs)``.
        """
        _, J_local = self._jacobian_bodyframe_terms(q, s)
        return J_local

    @eqx.filter_jit
    def _jacobian_and_arc_length_derivative_bodyframe_terms(
        self, q: Array, s: Array
    ) -> tuple[Array, Array, Array, Array]:
        """Compute pose, body-frame Jacobian, and arc-length terms at ``s``.

        Args:
            q: Configuration coordinates in the ordering expected by this operation.
            s: Backbone abscissa at which to evaluate the requested quantity.

        Returns:
            Body-frame geometric Jacobian and its physical-abscissa derivative.
        """
        if not self._uses_fixed_strain_basis:
            (g, jacobian), (gs, js) = jax.jvp(
                lambda position: general_kinematics.pose(
                    self, q, position, linearize=True
                ),
                (s,),
                (jnp.ones_like(s),),
            )
            return g, jacobian, js, gs
        q_gathered = self._min_size_gathered(q)
        segment_idx, s_local = self.classify_segment(s)
        gs0 = jnp.zeros((4, 4), dtype=q.dtype)

        def body_segment_i(
            carry: tuple[Array, Array, Array, Array], i_segment: Array
        ) -> tuple[Array, Array, Array, Array]:
            g_tip, J_tip, Js_tip, gs_tip = carry

            B_joint_i = self.B_joint[i_segment]
            xi_ref_joint_i = self.xi_ref_joint[i_segment]
            q_joint_i = q_gathered[i_segment, 0]

            g_joint_i, Ad_g_joint_inv, T_joint_B_i = self._joint_jacobian_step_terms(
                B_joint_i, xi_ref_joint_i, q_joint_i
            )
            T_g_joint_B_joint_i = (
                jnp.zeros((self.num_segments, 2, 6, self.max_dof))
                .at[i_segment, 0]
                .set(T_joint_B_i)
            )

            g_j = g_tip @ g_joint_i
            J_j = jnp.einsum(
                "ij,nmjk->nmik", Ad_g_joint_inv, J_tip + T_g_joint_B_joint_i
            )

            Xs_i = self.integration_points[i_segment]
            xi_ref_Z1_i = self.xi_ref_Z1[i_segment]
            xi_ref_Z2_i = self.xi_ref_Z2[i_segment]
            length_i = self.segment_lengths[i_segment]
            B_Z1_i = self.B_Z1[i_segment]
            B_Z2_i = self.B_Z2[i_segment]
            q_i = q_gathered[i_segment, 1]

            def full_cell(
                carry: tuple[Array, Array], j_eval: Array
            ) -> tuple[tuple[Array, Array], None]:
                g_prev, J_prev = carry
                H = Xs_i[j_eval + 1] - Xs_i[j_eval]
                g_step, T_step, Ad_step_inv, B_Magnus_j = (
                    self._magnus_jacobian_step_terms(
                        length_i,
                        H,
                        q_i,
                        B_Z1_i[j_eval],
                        B_Z2_i[j_eval],
                        xi_ref_Z1_i[j_eval],
                        xi_ref_Z2_i[j_eval],
                    )
                )

                T_block = (
                    jnp.zeros((self.num_segments, 2, 6, self.max_dof))
                    .at[i_segment, 1]
                    .set(T_step @ B_Magnus_j)
                )

                g_next = g_prev @ g_step
                J_next = jnp.einsum("ij,nmjk->nmik", Ad_step_inv, J_prev + T_block)
                return (g_next, J_next), None

            def do_full_link() -> tuple[Array, Array, Array, Array]:
                (g_end, J_end), _ = lax.scan(
                    full_cell,
                    (g_j, J_j),
                    jnp.arange(self.max_num_integration_points - 1),
                )
                return g_end, J_end, jnp.zeros_like(J_end), gs0

            def do_partial_link() -> tuple[Array, Array, Array, Array]:
                x = s_local / length_i
                j = jnp.clip(
                    jnp.searchsorted(Xs_i, x) - 1,
                    0,
                    self.max_num_integration_points - 2,
                )
                H = Xs_i[j + 1] - Xs_i[j]
                Hp = jnp.clip(x - Xs_i[j], 0.0, H)

                def full_cell_masked(
                    carry: tuple[Array, Array], idx: Array
                ) -> tuple[tuple[Array, Array], None]:
                    g_next, J_next = full_cell(carry, idx)[0]
                    g_keep, J_keep = carry
                    return (
                        lax.select(idx < j, g_next, g_keep),
                        lax.select(idx < j, J_next, J_keep),
                    ), None

                (g_in, J_in), _ = lax.scan(
                    full_cell_masked,
                    (g_j, J_j),
                    jnp.arange(self.max_num_integration_points - 1),
                )

                Xp = jnp.array([Xs_i[j] + self.Z1 * Hp, Xs_i[j] + self.Z2 * Hp])
                Bp = self._eval_B_segment(i_segment, Xp)
                dBp = self._eval_dB_segment(i_segment, Xp)
                dBp_dH = jnp.stack([self.Z1 * dBp[0], self.Z2 * dBp[1]])

                (
                    g_step,
                    T_step,
                    T_step_H,
                    Ad_step_inv,
                    B_Magnus_p,
                    B_Magnus_H_p,
                    eta_step_H,
                ) = self._magnus_arc_length_derivative_step_terms(
                    length_i,
                    Hp,
                    q_i,
                    Bp[0],
                    Bp[1],
                    dBp_dH[0],
                    dBp_dH[1],
                    xi_ref_Z1_i[j],
                    xi_ref_Z2_i[j],
                )

                T_block = jnp.zeros_like(J_in).at[i_segment, 1].set(T_step @ B_Magnus_p)
                T_block_H = (
                    jnp.zeros_like(J_in)
                    .at[i_segment, 1]
                    .set(T_step_H @ B_Magnus_p + T_step @ B_Magnus_H_p)
                )
                Ad_step_inv_H = -se3.small_adjoint(eta_step_H) @ Ad_step_inv

                g_out = g_in @ g_step
                J_out = jnp.einsum("ij,nmjk->nmik", Ad_step_inv, J_in + T_block)
                J_H = jnp.einsum(
                    "ij,nmjk->nmik", Ad_step_inv_H, J_in + T_block
                ) + jnp.einsum("ij,nmjk->nmik", Ad_step_inv, T_block_H)
                Js = J_H / length_i
                gs = g_out @ se3.hat(eta_step_H / length_i)
                return g_out, J_out, Js, gs

            return lax.cond(
                i_segment < segment_idx,
                lambda _: do_full_link(),
                lambda _: do_partial_link(),
                operand=None,
            )

        def step(
            carry: tuple[Array, Array, Array, Array], i: Array
        ) -> tuple[tuple[Array, Array, Array, Array], None]:
            g_curr, J_curr, Js_curr, gs_curr = carry
            g_next, J_next, Js_next, gs_next = body_segment_i(carry, i)
            return (
                jnp.where(i <= segment_idx, g_next, g_curr),
                jnp.where(i <= segment_idx, J_next, J_curr),
                jnp.where(i <= segment_idx, Js_next, Js_curr),
                jnp.where(i <= segment_idx, gs_next, gs_curr),
            ), None

        J0 = jnp.zeros((self.num_segments, 2, 6, self.max_dof))
        (g_s, J_full, Js_full, gs), _ = lax.scan(
            step,
            (self.g0, J0, J0, gs0),
            jnp.arange(self.num_segments),
        )

        J_body = self._jacobian_blocks_to_flat(J_full) @ self.active_dof_map
        Js_body = self._jacobian_blocks_to_flat(Js_full) @ self.active_dof_map
        return g_s, J_body, Js_body, gs

    @eqx.filter_jit
    def jacobian_and_arc_length_derivative_bodyframe(
        self, q: Array, s: Array
    ) -> tuple[Array, Array]:
        """Compute a body-frame Jacobian and its arc-length derivative.

        Args:
            q: Active generalized coordinates with shape ``(num_dofs,)``.
            s: Scalar global backbone coordinate.

        Returns:
            A tuple ``(J, J_s)`` containing the body-frame Jacobian and its
            derivative with respect to global arc length. Both arrays have
            shape ``(6, num_dofs)``.
        """
        _, J_body, Js_body, _ = (
            self._jacobian_and_arc_length_derivative_bodyframe_terms(q, s)
        )
        return J_body, Js_body

    @eqx.filter_jit
    def jacobian_arc_length_derivative_bodyframe(self, q: Array, s: Array) -> Array:
        """Compute the body-frame Jacobian derivative with respect to arc length.

        Args:
            q: Active generalized coordinates with shape ``(num_dofs,)``.
            s: Scalar global backbone coordinate.

        Returns:
            Arc-length derivative with shape ``(6, num_dofs)``.
        """
        _, Js = self.jacobian_and_arc_length_derivative_bodyframe(q, s)
        return Js

    @eqx.filter_jit
    def jacobian_bodyframe_abscissa_batched(self, q: Array, s_ps: Array) -> Array:
        """
        Compute the body-frame Jacobian at multiple arclength locations.

        Args:
            q (Array): generalized coordinates of shape (num_active_strains,).
            s_ps (Array): points along the backbone in [0, L], shape (N,).

        Returns:
            Array: Jacobians with shape (N, 6, num_active_strains).
        """
        if not self._uses_fixed_strain_basis:
            return vmap(
                lambda s: general_kinematics.pose(self, q, s, linearize=True)[1]
            )(s_ps)
        q_gathered = self._min_size_gathered(q)
        J_gauss_full = self._jacobian_gauss(q_gathered)

        s_flat = jnp.asarray(s_ps).reshape(-1)

        def body_single(s_val: Array) -> Array:
            i, s_local = self.classify_segment(s_val)

            length_i = self.segment_lengths[i]
            length_safe = jnp.where(jnp.abs(length_i) < self.global_eps, 1.0, length_i)
            x_norm = jnp.where(
                jnp.abs(length_i) < self.global_eps,
                0.0,
                jnp.clip(s_local / length_safe, 0.0, 1.0),
            )

            Xs_i = self.integration_points[i]
            J_nodes = J_gauss_full[i]
            q_link = q_gathered[i, 1]
            xi_ref_Z1_i = self.xi_ref_Z1[i]
            xi_ref_Z2_i = self.xi_ref_Z2[i]

            cell_idx = jnp.clip(
                jnp.searchsorted(Xs_i, x_norm, side="right") - 1,
                0,
                self.max_num_integration_points - 2,
            )

            distances = jnp.abs(Xs_i - x_norm)
            closest_idx = jnp.argmin(distances)
            base_idx = jnp.minimum(closest_idx, cell_idx)

            J_base_flat = J_nodes[base_idx]
            J_blocks_base = self._flat_jacobian_to_blocks(J_base_flat)
            x_base = Xs_i[base_idx]

            Hp = x_norm - x_base

            def integrate_partial(_) -> Array:
                Xp = jnp.array(
                    [x_base + self.Z1 * Hp, x_base + self.Z2 * Hp], dtype=x_norm.dtype
                )
                Bp = self._eval_B_segment(i, Xp)
                _g_step, T_step, Ad_step_inv, B_Magnus = (
                    self._magnus_jacobian_step_terms(
                        length_i,
                        Hp,
                        q_link,
                        Bp[0],
                        Bp[1],
                        xi_ref_Z1_i[cell_idx],
                        xi_ref_Z2_i[cell_idx],
                    )
                )

                T_block = jnp.zeros_like(J_blocks_base).at[i, 1].set(T_step @ B_Magnus)

                return jnp.einsum(
                    "ij,nmjk->nmik", Ad_step_inv, (J_blocks_base + T_block)
                )

            J_blocks = lax.cond(
                jnp.logical_or(
                    jnp.abs(Hp) <= self.global_eps,
                    jnp.abs(length_i) < self.global_eps,
                ),
                lambda _: J_blocks_base,
                integrate_partial,
                operand=None,
            )

            J_flat = self._jacobian_blocks_to_flat(J_blocks)
            return J_flat @ self.active_dof_map

        return vmap(body_single)(s_flat)

    @eqx.filter_jit
    def jacobian_and_time_derivative_bodyframe_abscissa_batched(
        self, q: Array, v: Array, s_ps: Array
    ) -> tuple[Array, Array]:
        """
        Compute body-frame Jacobians and time derivatives at multiple arclength locations.

        Args:
            q (Array): generalized coordinates of shape (num_active_strains,).
            v (Array): generalized velocities of shape (num_active_strains,).
            s_ps (Array): points along the backbone in [0, L], shape (N,).

        Returns:
            Tuple[Array, Array]: Jacobians and derivatives with shape
            (N, 6, num_active_strains).
        """
        if not self._uses_fixed_strain_basis:
            return vmap(
                lambda s: general_kinematics.jacobian_rate(self, q, v, s, body=True)
            )(s_ps)
        q_gathered = self._min_size_gathered(q)
        v_gathered = self._min_size_gathered(v)
        J_gauss_full = self._jacobian_gauss(q_gathered)
        Jd_gauss_full = self._jacobian_time_derivative_gauss(q_gathered, v_gathered)

        s_flat = jnp.asarray(s_ps).reshape(-1)

        def body_single(s_val: Array) -> tuple[Array, Array]:
            i, s_local = self.classify_segment(s_val)

            length_i = self.segment_lengths[i]
            length_safe = jnp.where(jnp.abs(length_i) < self.global_eps, 1.0, length_i)
            x_norm = jnp.where(
                jnp.abs(length_i) < self.global_eps,
                0.0,
                jnp.clip(s_local / length_safe, 0.0, 1.0),
            )

            Xs_i = self.integration_points[i]
            J_nodes = J_gauss_full[i]
            Jd_nodes = Jd_gauss_full[i]
            q_link = q_gathered[i, 1]
            v_link = v_gathered[i, 1]
            xi_ref_Z1_i = self.xi_ref_Z1[i]
            xi_ref_Z2_i = self.xi_ref_Z2[i]

            cell_idx = jnp.clip(
                jnp.searchsorted(Xs_i, x_norm, side="right") - 1,
                0,
                self.max_num_integration_points - 2,
            )

            distances = jnp.abs(Xs_i - x_norm)
            closest_idx = jnp.argmin(distances)
            base_idx = jnp.minimum(closest_idx, cell_idx)

            J_base_flat = J_nodes[base_idx]
            Jd_base_flat = Jd_nodes[base_idx]
            J_blocks_base = self._flat_jacobian_to_blocks(J_base_flat)
            Jd_blocks_base = self._flat_jacobian_to_blocks(Jd_base_flat)
            x_base = Xs_i[base_idx]

            Hp = x_norm - x_base

            def integrate_partial(_) -> tuple[Array, Array]:
                Xp = jnp.array(
                    [x_base + self.Z1 * Hp, x_base + self.Z2 * Hp], dtype=x_norm.dtype
                )
                Bp = self._eval_B_segment(i, Xp)
                (
                    _g_step,
                    T_step,
                    Td_step,
                    Ad_step_inv,
                    B_Magnus,
                    B_Magnus_dot,
                ) = self._magnus_jacobian_time_derivative_step_terms(
                    length_i,
                    Hp,
                    q_link,
                    v_link,
                    Bp[0],
                    Bp[1],
                    xi_ref_Z1_i[cell_idx],
                    xi_ref_Z2_i[cell_idx],
                )

                T_block = jnp.zeros_like(J_blocks_base).at[i, 1].set(T_step @ B_Magnus)
                Td_block = (
                    jnp.zeros_like(Jd_blocks_base)
                    .at[i, 1]
                    .set(Td_step @ B_Magnus + T_step @ B_Magnus_dot)
                )

                eta_step = Ad_step_inv @ (T_step @ B_Magnus @ v_link)
                Ad_step_inv_dot = -se3.small_adjoint(eta_step) @ Ad_step_inv

                J_blocks = jnp.einsum(
                    "ij,nmjk->nmik", Ad_step_inv, J_blocks_base + T_block
                )
                Jd_blocks = jnp.einsum(
                    "ij,nmjk->nmik", Ad_step_inv, Jd_blocks_base + Td_block
                ) + jnp.einsum(
                    "ij,nmjk->nmik", Ad_step_inv_dot, J_blocks_base + T_block
                )
                return J_blocks, Jd_blocks

            J_blocks, Jd_blocks = lax.cond(
                jnp.logical_or(
                    jnp.abs(Hp) <= self.global_eps,
                    jnp.abs(length_i) < self.global_eps,
                ),
                lambda _: (J_blocks_base, Jd_blocks_base),
                integrate_partial,
                operand=None,
            )

            J_flat = self._jacobian_blocks_to_flat(J_blocks)
            Jd_flat = self._jacobian_blocks_to_flat(Jd_blocks)
            return J_flat @ self.active_dof_map, Jd_flat @ self.active_dof_map

        return vmap(body_single)(s_flat)

    @eqx.filter_jit
    def _jacobian_inertialframe(self, q: Array, s: Array) -> Array:
        """
        Compute the Jacobian of the forward kinematics at a point s along the robot in the inertial frame.

        Args:
            q (Array): generalized coordinates of shape (num_active_configurations,).
            s (Array): point coordinate along the robot in the interval [0, L].

        Returns:
            J_global (Array): Jacobian of the forward kinematics at point s in the inertial frame, shape (6, num_active_configurations)
        """
        g_s, J_local = self._jacobian_bodyframe_terms(q, s)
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
            q: Active generalized coordinates with shape ``(D,)``.
            s: Scalar curvilinear abscissa.
            backend: Optional execution override. ``None`` uses the model's
                configured backend.

        Returns:
            Inertial Jacobian with shape ``(6, D)``.
        """
        if not self._supports_warp_strain:
            q, s = general_kinematics.validate_query(self, q, s, backend)
            return general_kinematics.inertial(self, q, s)[1]

        return dispatch_kinematics(
            self,
            q,
            s,
            operation="jacobian",
            backend=backend,
            capabilities=GVS_KINEMATICS,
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
            q: Active generalized coordinates with shape ``(D,)``.
            s_ps: Curvilinear abscissae with shape ``(N,)``.
            backend: Optional execution override. ``None`` uses the model's
                configured backend.

        Returns:
            Inertial-frame Jacobians with shape ``(N, 6, D)``.
        """
        if not self._supports_warp_strain:
            q, s_ps = general_kinematics.validate_query(
                self, q, s_ps, backend, batched=True
            )
            return vmap(lambda s: general_kinematics.inertial(self, q, s)[1])(s_ps)

        return dispatch_kinematics_abscissa_batched(
            self,
            q,
            s_ps,
            operation="jacobian",
            backend=backend,
            capabilities=GVS_KINEMATICS,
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
            q: Active generalized coordinates with shape ``(D,)``.
            s: Scalar curvilinear abscissa.
            backend: Optional execution override. ``None`` uses the model's
                configured backend.

        Returns:
            A pose with shape ``(4, 4)`` and an inertial Jacobian with shape
            ``(6, D)``.
        """
        if not self._supports_warp_strain:
            q, s = general_kinematics.validate_query(self, q, s, backend)
            return general_kinematics.inertial(self, q, s)

        return dispatch_kinematics(
            self,
            q,
            s,
            operation="both",
            backend=backend,
            capabilities=GVS_KINEMATICS,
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
            q: Active generalized coordinates with shape ``(D,)``.
            s_ps: Curvilinear abscissae with shape ``(N,)``.
            backend: Optional execution override. ``None`` uses the model's
                configured backend.

        Returns:
            Poses with shape ``(N, 4, 4)`` and inertial Jacobians with shape
            ``(N, 6, D)``.
        """
        if not self._supports_warp_strain:
            q, s_ps = general_kinematics.validate_query(
                self, q, s_ps, backend, batched=True
            )
            return vmap(lambda s: general_kinematics.inertial(self, q, s))(s_ps)

        return dispatch_kinematics_abscissa_batched(
            self,
            q,
            s_ps,
            operation="both",
            backend=backend,
            capabilities=GVS_KINEMATICS,
        )

    @eqx.filter_jit
    def jacobian_and_arc_length_derivative_inertialframe(
        self, q: Array, s: Array
    ) -> tuple[Array, Array]:
        """Compute an inertial-frame Jacobian and its arc-length derivative.

        Args:
            q: Active generalized coordinates with shape ``(num_dofs,)``.
            s: Scalar global backbone coordinate.

        Returns:
            A tuple ``(J, J_s)`` containing the inertial-frame Jacobian and its
            derivative with respect to global arc length. Both arrays have
            shape ``(6, num_dofs)``.
        """
        if not self._uses_fixed_strain_basis:
            return jax.jvp(
                lambda position: general_kinematics.inertial(self, q, position)[1],
                (s,),
                (jnp.ones_like(s),),
            )
        g_s, J_body, Js_body, gs = (
            self._jacobian_and_arc_length_derivative_bodyframe_terms(q, s)
        )
        return self._body_jacobian_arc_length_derivative_to_inertial(
            g_s, J_body, Js_body, gs
        )

    @eqx.filter_jit
    def jacobian_arc_length_derivative_inertialframe(self, q: Array, s: Array) -> Array:
        """Compute the inertial Jacobian derivative with respect to arc length.

        Args:
            q: Active generalized coordinates with shape ``(num_dofs,)``.
            s: Scalar global backbone coordinate.

        Returns:
            Arc-length derivative with shape ``(6, num_dofs)``.
        """
        g_s, J_body, Js_body, gs = (
            self._jacobian_and_arc_length_derivative_bodyframe_terms(q, s)
        )
        _, Js = self._body_jacobian_arc_length_derivative_to_inertial(
            g_s, J_body, Js_body, gs
        )
        return Js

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
    def _jacobian(self, q: Array, s: Array) -> Array:
        """
        Compute the inertial-frame Jacobian at a point along the robot.

        This public adapter satisfies the SoftRobot interface while preserving
        the explicit body-frame and inertial-frame GVS Jacobian methods.
        """
        return self._jacobian_inertialframe(q, s)

    def _floating_jacobian(self, q: Array, s: Array) -> Array:
        """Supply the shared SoftRobot interface with the full velocity Jacobian.

        Args:
            q: Configuration coordinates in the ordering expected by this operation.
            s: Backbone abscissa at which to evaluate the requested quantity.

        Returns:
            Geometric Jacobian including floating-base velocity columns.
        """
        if not self._uses_fixed_strain_basis:
            return general_kinematics.inertial(self, q, s)[1]
        return super()._floating_jacobian(q, s)

    @eqx.filter_jit
    def jacobian_tips(self, q: Array) -> Array:
        """
        Compute inertial-frame Jacobians at all link tips.

        Args:
            q (Array): generalized coordinates of shape (num_active_strains,).

        Returns:
            J_tips (Array): inertial-frame Jacobians at each link tip, shape
                (num_segments, 6, num_dofs).
        """
        if not self._uses_fixed_strain_basis:
            return vmap(lambda s: general_kinematics.inertial(self, q, s)[1])(
                self.segment_end_positions[1:]
            )
        if self.floating_base:
            _, q_internal = self.split_configuration(q)
            fixed_base_robot = self._fixed_base_robot_at_pose()
            q_gathered = fixed_base_robot._min_size_gathered(q_internal)
            relative_tips = fixed_base_robot._forward_kinematics_gauss(q_gathered)[
                :, -1
            ]
            jacobians_internal = (
                fixed_base_robot._jacobian_gauss(q_gathered)[:, -1]
                @ fixed_base_robot.active_dof_map
            )
            return self._floating_inertial_jacobians(
                q, relative_tips, jacobians_internal
            )
        q_gathered = self._min_size_gathered(q)
        J_local_tips = self._jacobian_gauss(q_gathered)[:, -1] @ self.active_dof_map
        g_tips = self.forward_kinematics_tips(q)

        return vmap(self._body_jacobian_to_inertial)(g_tips, J_local_tips)

    @eqx.filter_jit
    def _jacobian_inertialframe_abscissa_batched(self, q: Array, s_ps: Array) -> Array:
        """
        Compute the inertial-frame Jacobian at multiple arclength locations.

        Args:
            q (Array): generalized coordinates of shape (num_active_strains,).
            s_ps (Array): points along the backbone in [0, L], shape (N,).

        Returns:
            Array: Jacobians with shape (N, 6, num_active_strains).
        """
        if not self._uses_fixed_strain_basis:
            return vmap(lambda s: general_kinematics.inertial(self, q, s)[1])(s_ps)
        J_body = self.jacobian_bodyframe_abscissa_batched(
            q, s_ps
        )  # (N, 6, num_active_strains)
        g_ps = self._forward_kinematics_abscissa_batched(q, s_ps)  # (N, 4, 4)

        return vmap(self._body_jacobian_to_inertial)(g_ps, J_body)

    @eqx.filter_jit
    def jacobian_abscissa_batched(self, q: Array, s_ps: Array) -> Array:
        """
        Compute inertial-frame Jacobians at multiple arclength locations.

        This public adapter satisfies the batched SoftRobot interface while
        preserving the explicit GVS body-frame and inertial-frame methods.

        Args:
            q (Array): generalized coordinates of shape
                ``(num_active_strains,)``.
            s_ps (Array): arclength locations in ``[0, self.segment_lengths]``, shape
                ``(N,)``.

        Returns:
            J_global (Array): inertial-frame Jacobians with shape
                ``(N, 6, num_active_strains)``.
        """
        if self.floating_base:
            _, q_internal = self.split_configuration(q)
            fixed_base_robot = self._fixed_base_robot_at_pose()
            relative_poses = fixed_base_robot._forward_kinematics_abscissa_batched(
                q_internal, s_ps
            )
            jacobians_internal = fixed_base_robot.jacobian_bodyframe_abscissa_batched(
                q_internal, s_ps
            )
            return self._floating_inertial_jacobians(
                q, relative_poses, jacobians_internal
            )
        return self._jacobian_inertialframe_abscissa_batched(q, s_ps)

    @eqx.filter_jit
    def _jacobian_time_derivative_gauss(
        self, q_gathered: Array, v_gathered: Array
    ) -> Array:
        """
        Compute the Jacobian time derivative matrices at all significant points of the robot.

        Args:
            q_gathered (Array): shape (num_segments, 2, max_dof) JAX array
                Joint coordinates.

            v_gathered (Array): shape (num_segments, 2, max_dof) JAX array
                Joint velocities.

        Returns:
            Jd_list (Array): shape (num_segments, max_num_integration_points, 6, num_segments*2*max_dof) JAX array
                Jacobian time derivative matrices at all significant points
        """

        def body_segment_i(
            carry: tuple[Array, Array, Array, Array], i_segment: Array
        ) -> tuple[tuple[Array, Array, Array, Array], Array]:
            """Accumulate transforms/Jacobians/Jdot for one segment."""
            g_tip, J_tip, Jd_tip, eta_tip = carry

            # Joint ============================
            B_joint_i = self.B_joint[i_segment]
            xi_ref_joint_i = self.xi_ref_joint[i_segment]
            q_joint_i = q_gathered[i_segment, 0]
            v_joint_i = v_gathered[i_segment, 0]

            (
                g_joint_i,
                Ad_g_joint_inv,
                Ad_g_joint_inv_dot,
                T_joint_B_i,
                Td_joint_B_i,
                joint_velocity_i,
            ) = self._joint_jacobian_time_derivative_step_terms(
                B_joint_i, xi_ref_joint_i, q_joint_i, v_joint_i
            )

            T_g_joint_B_joint_i = (
                jnp.zeros((self.num_segments, 2, 6, self.max_dof))
                .at[i_segment, 0]
                .set(T_joint_B_i)
            )
            Td_g_joint_B_joint_i = (
                jnp.zeros((self.num_segments, 2, 6, self.max_dof))
                .at[i_segment, 0]
                .set(Td_joint_B_i)
            )

            eta_j = Ad_g_joint_inv @ (eta_tip + joint_velocity_i)

            g_j = g_tip @ g_joint_i
            J_j = jnp.einsum(
                "ij,nmjk->nmik", Ad_g_joint_inv, J_tip + T_g_joint_B_joint_i
            )
            Jd_j = jnp.einsum(
                "ij,nmjk->nmik", Ad_g_joint_inv, Jd_tip + Td_g_joint_B_joint_i
            ) + jnp.einsum(
                "ij,nmjk->nmik",
                Ad_g_joint_inv_dot,
                J_tip + T_g_joint_B_joint_i,
            )

            # Link ========================
            Xs_i = self.integration_points[i_segment]
            xi_ref_Z1_i = self.xi_ref_Z1[i_segment]
            xi_ref_Z2_i = self.xi_ref_Z2[i_segment]
            length_i = self.segment_lengths[i_segment]
            B_Z1_i = self.B_Z1[i_segment]
            B_Z2_i = self.B_Z2[i_segment]

            q_i = q_gathered[i_segment, 1]
            v_i = v_gathered[i_segment, 1]

            def body_eval_points(
                carry: tuple[Array, Array, Array, Array], j_eval: Array
            ) -> tuple[tuple[Array, Array, Array, Array], Array]:
                """Advance one integration cell and update Jdot analytically."""
                g_prev, J_prev, Jd_prev, eta_prev = carry

                H = Xs_i[j_eval + 1] - Xs_i[j_eval]
                (
                    g_step,
                    T_step,
                    Td_step,
                    Ad_step_inv,
                    B_Magnus_j,
                    B_Magnus_dot_j,
                ) = self._magnus_jacobian_time_derivative_step_terms(
                    length_i,
                    H,
                    q_i,
                    v_i,
                    B_Z1_i[j_eval],
                    B_Z2_i[j_eval],
                    xi_ref_Z1_i[j_eval],
                    xi_ref_Z2_i[j_eval],
                )

                T_block = (
                    jnp.zeros((self.num_segments, 2, 6, self.max_dof))
                    .at[i_segment, 1]
                    .set(T_step @ B_Magnus_j)
                )
                Td_block = (
                    jnp.zeros((self.num_segments, 2, 6, self.max_dof))
                    .at[i_segment, 1]
                    .set(Td_step @ B_Magnus_j + T_step @ B_Magnus_dot_j)
                )

                eta_step = Ad_step_inv @ (T_step @ B_Magnus_j @ v_i)
                eta_next = Ad_step_inv @ (eta_prev + T_step @ B_Magnus_j @ v_i)
                Ad_step_inv_dot = -se3.small_adjoint(eta_step) @ Ad_step_inv

                g_next = g_prev @ g_step
                J_next = jnp.einsum("ij,nmjk->nmik", Ad_step_inv, J_prev + T_block)
                Jd_next = jnp.einsum(
                    "ij,nmjk->nmik", Ad_step_inv, Jd_prev + Td_block
                ) + jnp.einsum("ij,nmjk->nmik", Ad_step_inv_dot, J_prev + T_block)

                return (g_next, J_next, Jd_next, eta_next), Jd_next

            (g_tip_link, J_tip_link, Jd_tip_link, eta_tip_link), Jd_link = lax.scan(
                f=body_eval_points,
                init=(g_j, J_j, Jd_j, eta_j),
                xs=jnp.arange(self.max_num_integration_points - 1),
            )

            Jd_link = jnp.concatenate((jnp.expand_dims(Jd_j, axis=0), Jd_link), axis=0)
            return (g_tip_link, J_tip_link, Jd_tip_link, eta_tip_link), Jd_link

        J_init = jnp.zeros((self.num_segments, 2, 6, self.max_dof))
        Jd_init = jnp.zeros((self.num_segments, 2, 6, self.max_dof))
        eta_init = jnp.zeros((6,))

        _, Jd_list = lax.scan(
            f=body_segment_i,
            init=(self.g0, J_init, Jd_init, eta_init),
            xs=jnp.arange(self.num_segments),
        )

        Jd_reordered = jnp.transpose(Jd_list, (0, 1, 4, 2, 3, 5))
        return Jd_reordered.reshape(
            self.num_segments,
            self.max_num_integration_points,
            6,
            self.num_segments * 2 * self.max_dof,
        )

    @eqx.filter_jit
    def _jacobian_and_time_derivative_bodyframe_terms(
        self, q: Array, v: Array, s: Array
    ) -> tuple[Array, Array, Array]:
        """
        Compute pose, body-frame Jacobian, and time derivative at ``s``.
        Args:
            q (Array): generalized coordinates of shape (num_dofs,).
            v (Array): generalized velocities of shape (num_dofs,).
            s (Array): point coordinate along the robot in the interval [0, L].

        Returns:
            J_local (Array): Jacobian of the forward kinematics at point s in the body frame, shape (6, num_active_strains)
            Jd_local (Array): Jacobian time derivative of the forward kinematics at point s in the body frame, shape (6, num_active_strains)
        """
        if not self._uses_fixed_strain_basis:
            jacobian, rate = general_kinematics.jacobian_rate(self, q, v, s, body=True)
            return general_kinematics.pose(self, q, s), jacobian, rate
        q_gathered = self._min_size_gathered(q)
        v_gathered = self._min_size_gathered(v)

        # Segment containing s and its local arclength.
        segment_idx, s_local = self.classify_segment(s)

        def body_segment_i(
            carry: tuple[Array, Array, Array, Array], i_segment: Array
        ) -> tuple[
            tuple[Array, Array, Array, Array], tuple[Array, Array, Array, Array]
        ]:
            """Propagate body-frame Jdot across a segment up to `s`.

            Args:
                carry (Array): Tuple (g_tip, J_tip, Jd_tip, eta_tip).
                i_segment (Array): Segment index.

            Returns:
                Tuple[Tuple[Array, Array, Array, Array], Tuple[Array, Array, Array, Array]]:
                    - (g_pass, J_pass, Jd_pass, eta_pass): scaled tip state to pass forward.
                    - (g_pass, J_pass, Jd_pass, eta_pass): same as scan output.
            """
            g_tip, J_tip, Jd_tip, eta_tip = carry

            # Joint ============================
            B_joint_i = self.B_joint[i_segment]  # (6, max_dof)
            xi_ref_joint_i = self.xi_ref_joint[i_segment]  # (6,)
            q_joint_i = q_gathered[i_segment, 0]  # (max_dof,)
            v_joint_i = v_gathered[i_segment, 0]  # (max_dof,)

            (
                g_joint_i,
                Ad_g_joint_inv,
                Ad_g_joint_inv_dot,
                T_joint_B_i,
                Td_joint_B_i,
                joint_velocity_i,
            ) = self._joint_jacobian_time_derivative_step_terms(
                B_joint_i, xi_ref_joint_i, q_joint_i, v_joint_i
            )

            # contribution of this joint to its own block
            T_g_joint_B_joint_i = (
                jnp.zeros((self.num_segments, 2, 6, self.max_dof))
                .at[i_segment, 0]
                .set(T_joint_B_i)
            )
            Td_g_joint_B_joint_i = (
                jnp.zeros((self.num_segments, 2, 6, self.max_dof))
                .at[i_segment, 0]
                .set(Td_joint_B_i)
            )

            # forward kinematics of joint
            g_j = g_tip @ g_joint_i
            # bodyframe Jacobian of joint
            J_j = jnp.einsum(
                "ij,nmjk->nmik", Ad_g_joint_inv, (J_tip + T_g_joint_B_joint_i)
            )  # (num_segments, 2, 6, 6)

            # compute the bodyframe velocity
            eta_j = Ad_g_joint_inv @ (eta_tip + joint_velocity_i)  # (6,)

            # compute the bodyframe Jacobian time derivative
            Jd_j = jnp.einsum(
                "ij,nmjk->nmik", Ad_g_joint_inv, Jd_tip + Td_g_joint_B_joint_i
            ) + jnp.einsum(
                "ij,nmjk->nmik",
                Ad_g_joint_inv_dot,
                J_tip + T_g_joint_B_joint_i,
            )

            # Link ========================
            Xs_i = self.integration_points[i_segment]  # (max_num_integration_points,)
            xi_ref_Z1_i = self.xi_ref_Z1[i_segment]  # (max_num_integration_points-1,6)
            xi_ref_Z2_i = self.xi_ref_Z2[i_segment]  # (max_num_integration_points-1,6)
            length_i = self.segment_lengths[i_segment]
            B_Z1_i = self.B_Z1[i_segment]  # (max_num_integration_points-1,6,max_dof)
            B_Z2_i = self.B_Z2[i_segment]  # (max_num_integration_points-1,6,max_dof)

            q_i = q_gathered[i_segment, 1]
            v_i = v_gathered[i_segment, 1]

            def full_cell(
                carry: tuple[Array, Array, Array, Array], j_eval: Array
            ) -> tuple[tuple[Array, Array, Array, Array], None]:
                """Consume a full cell; update g, Jdot and convective term.

                Args:
                    carry (Array): Tuple (g_prev, J_prev, Jd_prev, eta_prev).
                    j_eval (Array): Cell index (int).

                Returns:
                    Tuple[Tuple[Array, Array, Array, Array], None]: Updated carry and dummy output.
                """
                g_prev, J_prev, Jd_prev, eta_prev = carry

                H = Xs_i[j_eval + 1] - Xs_i[j_eval]
                (
                    g_step,
                    T_step,
                    Td_step,
                    Ad_step_inv,
                    B_Magnus_j,
                    B_Magnus_dot_j,
                ) = self._magnus_jacobian_time_derivative_step_terms(
                    length_i,
                    H,
                    q_i,
                    v_i,
                    B_Z1_i[j_eval],
                    B_Z2_i[j_eval],
                    xi_ref_Z1_i[j_eval],
                    xi_ref_Z2_i[j_eval],
                )

                # contribution of this link cell to its own block
                T_block = (
                    jnp.zeros((self.num_segments, 2, 6, self.max_dof))
                    .at[i_segment, 1]
                    .set(T_step @ B_Magnus_j)
                )
                Td_block = (
                    jnp.zeros((self.num_segments, 2, 6, self.max_dof))
                    .at[i_segment, 1]
                    .set(Td_step @ B_Magnus_j + T_step @ B_Magnus_dot_j)
                )

                g_next = g_prev @ g_step
                J_next = jnp.einsum("ij,nmjk->nmik", Ad_step_inv, (J_prev + T_block))
                eta_step = Ad_step_inv @ (T_step @ B_Magnus_j @ v_i)
                eta_next = Ad_step_inv @ (eta_prev + T_step @ B_Magnus_j @ v_i)

                # compute the bodyframe Jacobian time derivative
                Ad_step_inv_dot = -se3.small_adjoint(eta_step) @ Ad_step_inv
                Jd_next = jnp.einsum(
                    "ij,nmjk->nmik", Ad_step_inv, (Jd_prev + Td_block)
                ) + jnp.einsum("ij,nmjk->nmik", Ad_step_inv_dot, J_prev + T_block)

                return (g_next, J_next, Jd_next, eta_next), None

            # Case 1: segment entirely before s → consume every cell
            def do_full_link() -> tuple[Array, Array, Array, Array]:
                """Segment before target `s`: integrate all its cells (Jdot).

                Returns:
                    Tuple[Array, Array, Array, Array]: (g_end, J_end, Jd_end, eta_end).
                """
                (g_end, J_end, Jd_end, eta_end), _ = lax.scan(
                    full_cell,
                    (g_j, J_j, Jd_j, eta_j),
                    jnp.arange(self.max_num_integration_points - 1),
                )
                return g_end, J_end, Jd_end, eta_end

            # Case 2: segment containing s → full cells up to j-1 then partial cell Hp
            def do_partial_link() -> tuple[Array, Array, Array, Array]:
                """Segment containing `s`: consume up to j-1, then partial cell.

                Returns:
                    Tuple[Array, Array, Array, Array]: (g_out, J_out, Jd_out, eta_out) at `s`.
                """
                x = s_local / length_i
                j = jnp.clip(
                    jnp.searchsorted(Xs_i, x) - 1,
                    0,
                    self.max_num_integration_points - 2,
                )
                H = Xs_i[j + 1] - Xs_i[j]
                Hp = jnp.clip(x - Xs_i[j], 0.0, H)

                # consume up to j-1 (masked)
                def full_cell_masked(
                    carry: tuple[Array, Array, Array, Array], idx: Array
                ) -> tuple[tuple[Array, Array, Array, Array], None]:
                    """Advance only for idx < j; keep state otherwise.

                    Args:
                        carry (Array): Tuple (g_p, J_p, Jd_p, eta_p).
                        idx (Array): Cell index (int).

                    Returns:
                        Tuple[Tuple[Array, Array, Array, Array], None]: Updated or kept carry; dummy output.
                    """
                    (g_p, J_p, Jd_p, eta_p), _ = full_cell(carry, idx)
                    g_keep, J_keep, Jd_keep, eta_keep = carry
                    return (
                        lax.select(idx < j, g_p, g_keep),
                        lax.select(idx < j, J_p, J_keep),
                        lax.select(idx < j, Jd_p, Jd_keep),
                        lax.select(idx < j, eta_p, eta_keep),
                    ), None

                (g_in, J_in, Jd_in, eta_in), _ = lax.scan(
                    full_cell_masked,
                    (g_j, J_j, Jd_j, eta_j),
                    jnp.arange(self.max_num_integration_points - 1),
                )

                # partial cell j of size Hp
                Xp = jnp.array([Xs_i[j] + self.Z1 * Hp, Xs_i[j] + self.Z2 * Hp])
                Bp = self._eval_B_segment(i_segment, Xp)
                (
                    g_step,
                    T_step,
                    Td_step,
                    Ad_step_inv,
                    B_Magnus_p,
                    B_Magnus_dot_p,
                ) = self._magnus_jacobian_time_derivative_step_terms(
                    length_i,
                    Hp,
                    q_i,
                    v_i,
                    Bp[0],
                    Bp[1],
                    xi_ref_Z1_i[j],
                    xi_ref_Z2_i[j],
                )

                T_block = (
                    jnp.zeros((self.num_segments, 2, 6, self.max_dof))
                    .at[i_segment, 1]
                    .set(T_step @ B_Magnus_p)
                )
                Td_block = (
                    jnp.zeros((self.num_segments, 2, 6, self.max_dof))
                    .at[i_segment, 1]
                    .set(Td_step @ B_Magnus_p + T_step @ B_Magnus_dot_p)
                )

                g_out = g_in @ g_step
                J_out = jnp.einsum("ij,nmjk->nmik", Ad_step_inv, (J_in + T_block))
                eta_step = Ad_step_inv @ (T_step @ B_Magnus_p @ v_i)
                eta_out = Ad_step_inv @ (eta_in + T_step @ B_Magnus_p @ v_i)

                # compute the bodyframe Jacobian time derivative
                Ad_step_inv_dot = -se3.small_adjoint(eta_step) @ Ad_step_inv
                Jd_out = jnp.einsum(
                    "ij,nmjk->nmik", Ad_step_inv, (Jd_in + Td_block)
                ) + jnp.einsum("ij,nmjk->nmik", Ad_step_inv_dot, J_in + T_block)

                return g_out, J_out, Jd_out, eta_out

            g_out, J_out, Jd_out, eta_out = lax.cond(
                i_segment < segment_idx,
                lambda _: do_full_link(),
                lambda _: do_partial_link(),
                operand=None,
            )

            return (g_out, J_out, Jd_out, eta_out), (g_out, J_out, Jd_out, eta_out)

        # Traverse the chain; freeze the state after the segment containing s
        def step(
            carry: tuple[Array, Array, Array, Array], i: Array
        ) -> tuple[tuple[Array, Array, Array, Array], None]:
            """Walk segments; freeze state after the segment containing `s`.

            Args:
                carry (Array): Tuple (g_curr, J_curr, Jd_curr, eta_curr).
                i (Array): Segment index (int).

            Returns:
                Tuple[Tuple[Array, Array, Array, Array], None]: Next carry and dummy output.
            """
            (g_curr, J_curr, Jd_curr, eta_curr), _ = body_segment_i(carry, i)
            g_next = jnp.where(i <= segment_idx, g_curr, carry[0])
            J_next = jnp.where(i <= segment_idx, J_curr, carry[1])
            Jd_next = jnp.where(i <= segment_idx, Jd_curr, carry[2])
            eta_next = jnp.where(i <= segment_idx, eta_curr, carry[3])
            return (g_next, J_next, Jd_next, eta_next), None

        g0 = self.g0

        J0 = jnp.zeros((self.num_segments, 2, 6, self.max_dof))
        Jd0 = jnp.zeros((self.num_segments, 2, 6, self.max_dof))
        eta0 = jnp.zeros((6,))
        (g_s, J_full, Jd_full, eta_full), _ = lax.scan(
            step, (g0, J0, Jd0, eta0), jnp.arange(self.num_segments)
        )

        J_local = self._jacobian_blocks_to_flat(J_full) @ self.active_dof_map
        Jd_local = self._jacobian_blocks_to_flat(Jd_full) @ self.active_dof_map

        return g_s, J_local, Jd_local

    @eqx.filter_jit
    def jacobian_and_time_derivative_bodyframe(
        self, q: Array, v: Array, s: Array
    ) -> tuple[Array, Array]:
        """Compute a body-frame Jacobian and its time derivative.

        Args:
            q: Active generalized coordinates with shape ``(num_dofs,)``.
            v: Active generalized velocities with shape ``(num_dofs,)``.
            s: Scalar global backbone coordinate.

        Returns:
            A tuple ``(J, J_dot)`` containing the body-frame Jacobian and its
            time derivative. Both arrays have shape ``(6, num_dofs)``.
        """
        _, J_local, Jd_local = self._jacobian_and_time_derivative_bodyframe_terms(
            q, v, s
        )
        return J_local, Jd_local

    @eqx.filter_jit
    def jacobian_and_time_derivative_inertialframe(
        self, q: Array, v: Array, s: Array
    ) -> tuple[Array, Array]:
        """
        Compute the Jacobian and its time-derivative for the forward kinematics at a point s along the robot in the inertial frame.

        Args:
            q (Array): generalized coordinates of shape (num_active_configurations,).
            v (Array): generalized velocities of shape (num_active_configurations,).
            s (Array): point coordinate along the robot in the interval [0, L].

        Returns:
            J_global (Array): Jacobian of the forward kinematics at point s in the inertial frame, shape (6, num_active_configurations)
            Jd_global (Array): Time-derivative of the Jacobian at point s in the inertial frame, shape (6, num_active_configurations)
        """
        if not self._uses_fixed_strain_basis:
            return general_kinematics.jacobian_rate(self, q, v, s)
        g_s, J_local, Jd_local = self._jacobian_and_time_derivative_bodyframe_terms(
            q, v, s
        )
        return self._body_jacobian_time_derivative_to_inertial(
            g_s, J_local, Jd_local, v
        )

    @eqx.filter_jit
    def jacobian_and_time_derivative_inertialframe_abscissa_batched(
        self, q: Array, v: Array, s_ps: Array
    ) -> tuple[Array, Array]:
        """
        Compute inertial-frame Jacobians and time derivatives at multiple arclengths.

        Args:
            q (Array): generalized coordinates of shape (num_active_strains,).
            v (Array): generalized velocities of shape (num_active_strains,).
            s_ps (Array): points along the backbone in [0, L], shape (N,).

        Returns:
            Tuple[Array, Array]: Jacobians and derivatives with shape
            (N, 6, num_active_strains).
        """
        if not self._uses_fixed_strain_basis:
            return vmap(lambda s: general_kinematics.jacobian_rate(self, q, v, s))(s_ps)
        J_body, Jd_body = self.jacobian_and_time_derivative_bodyframe_abscissa_batched(
            q, v, s_ps
        )
        g_ps = self._forward_kinematics_abscissa_batched(q, s_ps)

        return vmap(
            self._body_jacobian_time_derivative_to_inertial, in_axes=(0, 0, 0, None)
        )(g_ps, J_body, Jd_body, v)

    @eqx.filter_jit
    def _jacobian_and_time_derivative(
        self, q: Array, v: Array, s: Array
    ) -> tuple[Array, Array]:
        """
        Compute the Jacobian and its time derivative at a point s along the robot.

        Args:
            q (Array): generalized coordinates of shape (num_dofs,).
            v (Array): generalized velocities of shape (num_dofs,).
            s (Array): point coordinate along the robot in the interval [0, L].

        Returns:
            J (Array): Jacobian matrix of shape (6, num_dofs).
            Jd (Array): Time derivative of the Jacobian, shape (6, num_dofs).
        """
        return self.jacobian_and_time_derivative_inertialframe(q, v, s)

    @eqx.filter_jit
    def jacobian_and_time_derivative_abscissa_batched(
        self, q: Array, v: Array, s_ps: Array
    ) -> tuple[Array, Array]:
        """
        Compute inertial-frame Jacobians and time derivatives at multiple points.

        This public adapter satisfies the batched SoftRobot interface while
        preserving the explicit GVS body-frame and inertial-frame methods.

        Args:
            q (Array): generalized coordinates of shape
                ``(num_active_strains,)``.
            v (Array): generalized velocities of shape
                ``(num_active_strains,)``.
            s_ps (Array): arclength locations in ``[0, self.segment_lengths]``, shape
                ``(N,)``.

        Returns:
            Tuple[Array, Array]: inertial-frame Jacobians and time derivatives.
            Each array has shape ``(N, 6, num_active_strains)``.
        """
        if self.floating_base:
            qdot = self.configuration_derivative(q, v)
            return jax.jvp(
                lambda q_value: self.jacobian_abscissa_batched(q_value, s_ps),
                (q,),
                (qdot,),
            )
        return self.jacobian_and_time_derivative_inertialframe_abscissa_batched(
            q, v, s_ps
        )

    def _active_selector_blocks(self) -> Array:
        """
        Return active-coordinate selectors grouped by segment and local block.

        ``self.active_dof_map`` maps active GVS coordinates to the padded full
        coordinate layout. For local active-coordinate assembly, it is useful to
        view that matrix as per-segment joint/link selector blocks.

        Returns:
            selector_blocks: Active selectors with shape
            ``(self.num_segments, 2, self.max_dof, self.num_internal_dofs)``.
            Axis 1 is ``0`` for joint coordinates and ``1`` for link coordinates.
        """
        return self.active_dof_map_blocks

    def _inner_quadrature_weights(self) -> Array:
        """
        Return length-scaled quadrature weights without endpoint nodes.

        GVS quadrature stores the two link endpoints, but their weights are zero.
        Dynamics assembly only needs the interior nodes and scales each segment's
        normalized weights by its physical length.

        Returns:
            weights: Interior quadrature weights, shape
            ``(self.num_segments, self.max_num_integration_points - 2)``.
        """
        return self.inner_integration_weights

    @property
    def mass_matrices(self) -> Array:
        """Expand the geometric inertia diagonals at all nodes on request."""
        return self.mass_diagonals[..., None] * jnp.eye(
            6, dtype=self.mass_diagonals.dtype
        )

    @property
    def inner_mass_diagonals(self) -> Array:
        """Return the six geometric inertia entries at the interior nodes."""
        return self.mass_diagonals[:, 1:-1]

    @property
    def inner_mass_matrices(self) -> Array:
        """Expand the interior geometric inertia diagonals on request."""
        return self.inner_mass_diagonals[..., None] * jnp.eye(
            6, dtype=self.mass_diagonals.dtype
        )

    @property
    def inner_weighted_mass_diagonals(self) -> Array:
        """Return the weighted geometric inertia entries, excluding tip inertia."""
        if self.weighted_inertias.shape[-1] == 6:
            return self.weighted_inertias
        return self.inner_integration_weights[..., None] * self.inner_mass_diagonals

    def _prepare_inertias(self, link: ContinuumLinkParams) -> Array:
        """Pack full spatial matrices only for links with custom inertia."""
        if has_custom_inertia(link):
            return weighted_inertias(
                link, self.inner_mass_matrices, self.inner_integration_weights
            )
        return self.inner_integration_weights[..., None] * self.inner_mass_diagonals

    def _inner_mass_matrices(self) -> Array:
        """
        Return local mass matrices without endpoint nodes.

        Returns:
            Ms_inner: Local spatial mass matrices at interior quadrature nodes,
            shape ``(self.num_segments, self.max_num_integration_points - 2, 6, 6)``.
        """
        return self.inner_mass_matrices

    @eqx.filter_jit
    def _integration_pose_jacobians(
        self, q: Array, *, include_tip: bool = False
    ) -> tuple[Array, Array, Array]:
        """
        Return active pose/Jacobian data at interior quadrature nodes.

        The zero-weight endpoint nodes are omitted from the returned arrays. The
        segment-tip cell is still advanced internally so the next segment receives
        the correct base pose and Jacobian. This helper is intentionally
        J-only; callers that need ``Jdot`` should use
        ``integration_kinematics``.

        Args:
            include_tip: Whether to retain endpoint samples for attached tip inertias.
            q: Active generalized coordinates, shape
                ``(self.num_internal_dofs,)``.

        Returns:
            Tuple ``(weights, g_quads, J_quads)``. ``weights`` contains
            length-scaled interior quadrature weights with shape
            ``(self.num_segments, self.max_num_integration_points - 2)``. ``g_quads`` contains
            poses at those nodes with shape
            ``(self.num_segments, self.max_num_integration_points - 2, 4, 4)``. ``J_quads``
            contains active-coordinate body-frame Jacobians with shape
            ``(self.num_segments, self.max_num_integration_points - 2, 6, self.num_internal_dofs)``.
        """
        if not self._uses_fixed_strain_basis:
            return general_kinematics.quadrature(self, q, include_tip=include_tip)
        count = self.max_num_integration_points - (1 if include_tip else 2)
        q_gathered = self._min_size_gathered(q)
        selector_blocks = self._active_selector_blocks()
        weights = self._inner_quadrature_weights()

        def body_segment_i(
            carry: tuple[Array, Array], i_segment: Array
        ) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
            g_tip, J_tip = carry

            B_joint_i = self.B_joint[i_segment]
            xi_ref_joint_i = self.xi_ref_joint[i_segment]
            q_joint_i = q_gathered[i_segment, 0]
            selector_joint_i = selector_blocks[i_segment, 0]

            g_joint_i, Ad_g_joint_inv, T_joint_B_i = self._joint_jacobian_step_terms(
                B_joint_i, xi_ref_joint_i, q_joint_i
            )

            T_joint_active = T_joint_B_i @ selector_joint_i
            g_j = g_tip @ g_joint_i
            J_j = Ad_g_joint_inv @ (J_tip + T_joint_active)

            Xs_i = self.integration_points[i_segment]
            xi_ref_Z1_i = self.xi_ref_Z1[i_segment]
            xi_ref_Z2_i = self.xi_ref_Z2[i_segment]
            length_i = self.segment_lengths[i_segment]
            B_Z1_i = self.B_Z1[i_segment]
            B_Z2_i = self.B_Z2[i_segment]
            q_i = q_gathered[i_segment, 1]
            selector_link_i = selector_blocks[i_segment, 1]

            def body_eval_point(
                carry_link: tuple[Array, Array], j_eval: Array
            ) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
                g_prev, J_prev = carry_link
                H = Xs_i[j_eval + 1] - Xs_i[j_eval]

                g_step, T_step, Ad_step_inv, B_Magnus_j = (
                    self._magnus_jacobian_step_terms(
                        length_i,
                        H,
                        q_i,
                        B_Z1_i[j_eval],
                        B_Z2_i[j_eval],
                        xi_ref_Z1_i[j_eval],
                        xi_ref_Z2_i[j_eval],
                    )
                )

                T_active = T_step @ B_Magnus_j @ selector_link_i
                g_next = g_prev @ g_step
                J_next = Ad_step_inv @ (J_prev + T_active)
                return (g_next, J_next), (g_next, J_next)

            (g_tip_link, J_tip_link), (g_link_nodes, J_link_nodes) = lax.scan(
                body_eval_point,
                (g_j, J_j),
                jnp.arange(self.max_num_integration_points - 1),
            )

            return (g_tip_link, J_tip_link), (
                g_link_nodes[:count],
                J_link_nodes[:count],
            )

        J_init = jnp.zeros((6, self.num_internal_dofs), dtype=self.active_dof_map.dtype)
        (_, _), (g_quads, J_quads) = lax.scan(
            body_segment_i, (self.g0, J_init), jnp.arange(self.num_segments)
        )

        if include_tip:
            weights = jnp.concatenate((weights, jnp.ones_like(weights[:, :1])), axis=1)
        return weights, g_quads, J_quads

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
            Tuple ``(g_quads, J_quads, Jd_quads)``. ``g_quads`` contains SE(3)
            poses with shape
            ``(self.num_segments, self.max_num_integration_points - 2, 4, 4)``.
            ``J_quads`` contains body-frame Jacobians in active generalized
            coordinates with shape
            ``(self.num_segments, self.max_num_integration_points - 2, 6,
            self.num_internal_dofs)``.
            ``Jd_quads`` contains their time derivatives with the same shape as
            ``J_quads``.
        """
        _, g_quads, J_quads, Jd_quads = self._integration_kinematics(q, v)
        return g_quads, J_quads, Jd_quads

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
        Return active kinematic data at interior quadrature nodes.

        This is the active-coordinate counterpart of the public/full Gauss
        kinematics path. It keeps the segment and quadrature axes explicit,
        projects local joint/link contributions into active coordinates as they
        are assembled, and drops zero-weight endpoint outputs. When
        ``convective_only_jd`` is true, it propagates the exact contraction
        ``Jd @ v`` directly instead of materializing the full Jacobian time
        derivative required by public kinematic methods.

        Args:
            include_tip: Whether to retain endpoint samples for attached tip inertias.
            q: Active generalized coordinates, shape
                ``(self.num_internal_dofs,)``.
            v: Active generalized velocities, shape
                ``(self.num_internal_dofs,)``.
            convective_only_jd: If true, return ``Jd @ v`` directly instead
                of the complete Jacobian time derivative.

        Returns:
            Tuple ``(weights, g_quads, J_quads, Jd_quads)``. ``weights`` has
            shape ``(self.num_segments, self.max_num_integration_points - 2)``; ``g_quads`` has
            shape ``(self.num_segments, self.max_num_integration_points - 2, 4, 4)``;
            ``J_quads`` has shape
            ``(self.num_segments, self.max_num_integration_points - 2, 6,
            self.num_internal_dofs)``. ``Jd_quads`` has the same shape in the full path;
            in the convective path it instead has shape
            ``(self.num_segments, self.max_num_integration_points - 2, 6)``.
        """
        if not self._uses_fixed_strain_basis:
            weights, g, jacobian = general_kinematics.quadrature(
                self, q, include_tip=include_tip
            )
            qdot = self.configuration_derivative(q, v)
            rate = jax.jvp(
                lambda q: general_kinematics.quadrature(
                    self, q, include_tip=include_tip
                )[2],
                (q,),
                (qdot,),
            )[1]
            if convective_only_jd:
                rate = rate @ v
            return weights, g, jacobian, rate
        count = self.max_num_integration_points - (1 if include_tip else 2)
        q_gathered = self._min_size_gathered(q)
        v_gathered = self._min_size_gathered(v)
        selector_blocks = self._active_selector_blocks()
        weights = self._inner_quadrature_weights()

        def body_segment_i(
            carry: tuple[Array, Array, Array, Array], i_segment: Array
        ) -> tuple[tuple[Array, Array, Array, Array], tuple[Array, Array, Array]]:
            g_tip, J_tip, Jdot_or_Jdot_v_tip, eta_tip = carry

            B_joint_i = self.B_joint[i_segment]
            xi_ref_joint_i = self.xi_ref_joint[i_segment]
            q_joint_i = q_gathered[i_segment, 0]
            v_joint_i = v_gathered[i_segment, 0]
            selector_joint_i = selector_blocks[i_segment, 0]

            (
                g_joint_i,
                Ad_g_joint_inv,
                Ad_g_joint_inv_dot,
                T_joint_B_i,
                Td_joint_B_i,
                joint_velocity,
            ) = self._joint_jacobian_time_derivative_step_terms(
                B_joint_i, xi_ref_joint_i, q_joint_i, v_joint_i
            )
            eta_j = Ad_g_joint_inv @ (eta_tip + joint_velocity)

            T_joint_active = T_joint_B_i @ selector_joint_i

            g_j = g_tip @ g_joint_i
            J_j = Ad_g_joint_inv @ (J_tip + T_joint_active)
            if convective_only_jd:
                # Contract before propagation. The omitted local term is
                # Ad_g_joint_inv_dot @ (T_joint_active @ v), which vanishes:
                # T_joint_active @ v = joint_velocity and the helper builds
                # Ad_dot from eta_joint = Ad_inv @ joint_velocity, so the term
                # reduces to -ad_eta_joint @ eta_joint = 0.
                Jdot_v_j = Ad_g_joint_inv @ (
                    Jdot_or_Jdot_v_tip + Td_joint_B_i @ v_joint_i
                ) + Ad_g_joint_inv_dot @ (J_tip @ v)
                Jdot_or_Jdot_v_j = Jdot_v_j
            else:
                Td_joint_active = Td_joint_B_i @ selector_joint_i
                Jd_j = Ad_g_joint_inv @ (
                    Jdot_or_Jdot_v_tip + Td_joint_active
                ) + Ad_g_joint_inv_dot @ (J_tip + T_joint_active)
                Jdot_or_Jdot_v_j = Jd_j

            Xs_i = self.integration_points[i_segment]
            xi_ref_Z1_i = self.xi_ref_Z1[i_segment]
            xi_ref_Z2_i = self.xi_ref_Z2[i_segment]
            length_i = self.segment_lengths[i_segment]
            B_Z1_i = self.B_Z1[i_segment]
            B_Z2_i = self.B_Z2[i_segment]
            q_i = q_gathered[i_segment, 1]
            v_i = v_gathered[i_segment, 1]
            selector_link_i = selector_blocks[i_segment, 1]

            def body_eval_point(
                carry_link: tuple[Array, Array, Array, Array], j_eval: Array
            ) -> tuple[tuple[Array, Array, Array, Array], tuple[Array, Array, Array]]:
                g_prev, J_prev, Jdot_or_Jdot_v_prev, eta_prev = carry_link
                H = Xs_i[j_eval + 1] - Xs_i[j_eval]

                (
                    g_step,
                    T_step,
                    Td_step,
                    Ad_step_inv,
                    B_Magnus_j,
                    B_Magnus_dot_j,
                ) = self._magnus_jacobian_time_derivative_step_terms(
                    length_i,
                    H,
                    q_i,
                    v_i,
                    B_Z1_i[j_eval],
                    B_Z2_i[j_eval],
                    xi_ref_Z1_i[j_eval],
                    xi_ref_Z2_i[j_eval],
                )

                link_velocity = T_step @ B_Magnus_j @ v_i
                eta_step = Ad_step_inv @ link_velocity
                eta_next = Ad_step_inv @ (eta_prev + link_velocity)
                Ad_step_inv_dot = -se3.small_adjoint(eta_step) @ Ad_step_inv

                T_active = T_step @ B_Magnus_j @ selector_link_i
                g_next = g_prev @ g_step
                J_next = Ad_step_inv @ (J_prev + T_active)
                if convective_only_jd:
                    tangent_velocity_dot = (
                        Td_step @ B_Magnus_j + T_step @ B_Magnus_dot_j
                    ) @ v_i
                    # As at the joint, the omitted
                    # Ad_step_inv_dot @ (T_active @ v) term is
                    # -ad_eta_step @ eta_step and therefore exactly zero.
                    Jdot_v_next = Ad_step_inv @ (
                        Jdot_or_Jdot_v_prev + tangent_velocity_dot
                    ) + Ad_step_inv_dot @ (J_prev @ v)
                    Jdot_or_Jdot_v_next = Jdot_v_next
                else:
                    Td_active = (
                        Td_step @ B_Magnus_j + T_step @ B_Magnus_dot_j
                    ) @ selector_link_i
                    Jd_next = Ad_step_inv @ (
                        Jdot_or_Jdot_v_prev + Td_active
                    ) + Ad_step_inv_dot @ (J_prev + T_active)
                    Jdot_or_Jdot_v_next = Jd_next

                return (g_next, J_next, Jdot_or_Jdot_v_next, eta_next), (
                    g_next,
                    J_next,
                    Jdot_or_Jdot_v_next,
                )

            (
                (
                    g_tip_link,
                    J_tip_link,
                    Jdot_or_Jdot_v_tip_link,
                    eta_tip_link,
                ),
                (g_link_nodes, J_link_nodes, Jdot_or_Jdot_v_link_nodes),
            ) = lax.scan(
                body_eval_point,
                (g_j, J_j, Jdot_or_Jdot_v_j, eta_j),
                jnp.arange(self.max_num_integration_points - 1),
            )

            return (g_tip_link, J_tip_link, Jdot_or_Jdot_v_tip_link, eta_tip_link), (
                g_link_nodes[:count],
                J_link_nodes[:count],
                Jdot_or_Jdot_v_link_nodes[:count],
            )

        J_init = jnp.zeros((6, self.num_internal_dofs), dtype=self.active_dof_map.dtype)
        if convective_only_jd:
            Jdot_or_Jdot_v_init = jnp.zeros((6,), dtype=self.active_dof_map.dtype)
        else:
            Jdot_or_Jdot_v_init = jnp.zeros(
                (6, self.num_internal_dofs), dtype=self.active_dof_map.dtype
            )
        eta_init = jnp.zeros((6,), dtype=self.active_dof_map.dtype)
        (_, _, _, _), (g_quads, J_quads, Jdot_or_Jdot_v_quads) = lax.scan(
            body_segment_i,
            (self.g0, J_init, Jdot_or_Jdot_v_init, eta_init),
            jnp.arange(self.num_segments),
        )

        if include_tip:
            weights = jnp.concatenate((weights, jnp.ones_like(weights[:, :1])), axis=1)
        return weights, g_quads, J_quads, Jdot_or_Jdot_v_quads

    # The selected implementations own their JIT boundaries. Keeping this
    # transform-aware dispatcher outside ``filter_jit`` lets JVP and transpose
    # rules select JAX before a forward-only Warp primal is staged.
    def dynamics_terms(
        self,
        q: Array,
        v: Array,
        *,
        backend: ExecutionBackend | None = None,
    ) -> tuple[Array, Array, Array]:
        """Assemble single- or multi-environment forward-dynamics terms.

        With ``"warp"``, all general-joint and spatially varying link Lie terms
        are prepared by runtime-shaped kernels. One persistent cooperative block
        per environment propagates motion forward and composite wrenches
        backward, projecting local joint and rod coordinates to assemble ``B``,
        ``C @ v``, and ``G``.
        Generated Warp source is independent of the batch size, number of
        segments, basis order, quadrature count, and supported joint family.

        ``backend=None`` uses the model's configured ``backend``.
        ``"auto"`` selects Warp on GPU and JAX on CPU, without a model-order or
        batch-size crossover policy. Forward- and reverse-mode differentiation
        always use the JAX assembly, including when primal execution selects
        Warp. Applying :func:`jax.vmap` to scalar calls invokes the batch-shaped
        Warp pipeline once rather than mapping batch-one kernel launches.

        Warp is an optional dependency. Install ``soromox[warp]`` before
        explicitly requesting that backend. The current kernels use FP64 to
        preserve the numerical behavior of GVS dynamics.

        Args:
            q: Configuration with shape ``(num_coordinates,)`` or
                ``(batch_size, num_coordinates)``.
            v: Generalized velocities with shape ``(num_velocities,)`` or
                ``(batch_size, num_velocities)``, matching the batch of ``q``.
            backend: Optional per-call override: ``"auto"``, ``"jax"``, or
                ``"warp"``.

        Returns:
            ``(B, Cv, G)`` with the same optional leading batch dimension as
            the inputs.

        Raises:
            ValueError: If the backend or input shapes are invalid, or an empty
                batch is sent to Warp.
            TypeError: If Warp is requested for non-FP64 inputs.
            ImportError: If Warp is requested but not installed.
        """
        if not self._supports_warp_strain:
            _gvs_dynamics.validate_strain_backend(self, backend)
            q, v = jnp.asarray(q), jnp.asarray(v)
            if q.ndim == 2 and v.ndim == 2:
                if q.shape[0] != v.shape[0]:
                    raise ValueError("q and v batch sizes must agree.")
                return vmap(lambda qi, vi: evaluate_dynamics_terms(self, qi, vi))(q, v)
            if q.shape != (self.num_coordinates,) or v.shape != (self.num_velocities,):
                raise ValueError("Invalid configuration or velocity shape.")
            return evaluate_dynamics_terms(self, q, v)
        return dispatch_dynamics_terms(
            self,
            q,
            v,
            backend=backend,
            capabilities=GVS_DYNAMICS,
        )

    def _analytical_dynamics_terms_jvp(self, primals, tangents):
        """Compose the model's state recurrence with dynamics terms derivatives.

        Args:
            primals: Model, configuration, and velocity.
            tangents: Corresponding directions, with ``None`` for inactive inputs.

        Returns:
            Dynamics terms and their directions, or ``None`` when the model's
            inertia/state layout requires the general differentiation path.
        """
        if not self._supports_analytical_inertia_derivatives():
            return None
        return _derivatives.terms_jvp(primals, tangents)

    def forward_dynamics(
        self,
        t: Array,
        y: Array,
        actuation_args: tuple | None = None,
        *,
        backend: ExecutionBackend | None = None,
    ) -> Array:
        """Compute the time derivative of a GVS state.

        Args:
            t: Integration time; it does not affect the autonomous GVS dynamics.
            y: State ``[q, v, auxiliary]`` with shape ``(state_size,)``.
            actuation_args: Optional tuple containing the actuation input ``u``
                and, optionally, an external generalized force ``tau_ext``. A
                one-element tuple is interpreted as ``(u,)`` and a two-element
                tuple as ``(u, tau_ext)``. Missing values default to zero.
            backend: Optional execution-backend override for the inertia,
                Coriolis, and gravity terms. ``None`` uses :attr:`backend`.

        Returns:
            Time derivatives of the configuration, generalized velocity and
            auxiliary state, with the same shape as ``y``.

        Raises:
            ValueError: If ``actuation_args`` does not contain one or two
                elements.
        """
        capabilities = GVS_DYNAMICS if self._supports_warp_strain else None
        if not self._supports_warp_strain:
            _gvs_dynamics.validate_strain_backend(self, backend)
            backend = "jax"
        # Concrete calls need only the compiled primal. Avoid passing the
        # grouped parameter tree through the custom-JVP boundary on every
        # Python step. Traced state, time, control, or model leaves retain the
        # transformation boundary, including Warp-to-JAX derivative routing.
        if not _contains_tracer((self, t, y, actuation_args)):
            return _assemble_forward_dynamics(
                self,
                t,
                y,
                actuation_args,
                backend=backend,
                capabilities=capabilities,
            )
        return evaluate_forward_dynamics(
            self,
            t,
            y,
            actuation_args,
            backend,
            capabilities,
        )

    def _analytical_forward_dynamics_jvp(self, primals, tangents):
        """Compose the model's state recurrence with forward dynamics derivatives.

        Args:
            primals: Model, time, packed state, and optional actuation arguments.
            tangents: Corresponding directions, with ``None`` for inactive inputs.

        Returns:
            Packed state derivative and its direction, or ``None`` when the model's
            inertia/state layout requires the general differentiation path.
        """
        if (
            not self._supports_analytical_inertia_derivatives()
            or not self._supports_analytical_dynamics_derivatives()
        ):
            return None
        return _derivatives.forward_dynamics_jvp(primals, tangents)

    def _prepare_spatial_inertia_solver(self, q):
        """Prepare the model-specific spatial factors for explicit Jacobians.

        Args:
            q: Configuration vector.

        Returns:
            A callable solving force vectors or columns.
        """
        return _gvs_dynamics.prepare_inertia_solver(self, q)

    def _forward_dynamics_with_spatial_inertia_solver(self, t, y, actuation_args=None):
        """Evaluate forward dynamics using a spatial inertia solver.

        Args:
            t: Integration time.
            y: Packed state.
            actuation_args: Optional control and external-force tuple.

        Returns:
            Packed state derivative with zero auxiliary rates.
        """
        return _gvs_dynamics.forward_dynamics(self, t, y, actuation_args)

    def _solve_inertia(self, inertia: Array, rhs: Array) -> Array:
        """Solve the positive-definite generalized mass system.

        Symmetrization removes roundoff asymmetry from spatial assembly. CPU
        and accelerator execution both use a Cholesky factorization.

        Args:
            inertia: Mass matrix, shape ``(num_velocities, num_velocities)``.
            rhs: Generalized force, shape ``(num_velocities,)``.

        Returns:
            Generalized acceleration, shape ``(num_velocities,)``.
        """
        symmetric = 0.5 * (inertia + inertia.T)
        factor = jnp.linalg.cholesky(symmetric)
        return jax.scipy.linalg.cho_solve((factor, True), rhs)

    @eqx.filter_jit
    def _assemble_dynamics_terms(
        self, q: Array, v: Array
    ) -> tuple[Array, Array, Array]:
        """Assemble inertial, convective and gravitational terms using JAX.

        Local joint and Magnus-cell motion propagates forward. Body Jacobian
        projection or a composite-wrench sweep assembles generalized terms,
        supporting fixed and floating bases and full inertias.

        Args:
            q: Configuration, shape ``(num_coordinates,)``.
            v: Generalized velocity, shape ``(num_velocities,)``.

        Returns:
            Mass matrix ``B`` of shape ``(num_velocities, num_velocities)``,
            convective force ``C @ v`` and gravity force ``G``, each of shape
            ``(num_velocities,)``. Passive and applied forces are excluded.
        """
        return _gvs_dynamics.assemble_dynamics_terms(self, q, v)

    def _assemble_floating_dynamics_terms(
        self, q: Array, v: Array
    ) -> tuple[Array, Array, Array]:
        """Assemble dynamics including the six floating-base velocity coordinates.

        Args:
            q: Floating-base configuration, shape ``(num_coordinates,)``.
            v: Generalized velocity, shape ``(num_velocities,)``.

        Returns:
            Mass matrix of shape ``(num_velocities, num_velocities)``, convective
            force and gravity force, each of shape ``(num_velocities,)``.
        """
        return self._assemble_dynamics_terms(q, v)

    @eqx.filter_jit
    def _inverse_dynamics(self, q: Array, v: Array, a: Array) -> Array:
        """Compute required generalized effort with a spatial wrench sweep.

        Args:
            q: Configuration, shape ``(num_coordinates,)``.
            v: Generalized velocity, shape ``(num_velocities,)``.
            a: Generalized acceleration, shape ``(num_velocities,)``.

        Returns:
            Required effort ``B @ a + C @ v + G + passive_force(q, v)``,
            shape ``(num_velocities,)``.
        """
        return _gvs_dynamics.inverse_dynamics(self, q, v, a) + self.passive_force(q, v)

    def _analytical_inverse_dynamics_jvp(self, primals, tangents):
        """Compose the model's state recurrence with inverse dynamics derivatives.

        Args:
            primals: Model, configuration, velocity, and acceleration.
            tangents: Corresponding directions, with ``None`` for inactive inputs.

        Returns:
            Required generalized effort and its direction, or ``None`` when the model's
            inertia/state layout requires the general differentiation path.
        """
        if not (
            self._supports_analytical_inertia_derivatives()
            and self._uses_gvs_passive_forces()
            and self._inherits_gvs_methods("_inverse_dynamics")
        ):
            return None
        return _derivatives.inverse_dynamics_jvp(primals, tangents)

    def _inherits_gvs_methods(self, *names: str) -> bool:
        """Check the equations that a specialized implementation would bypass."""
        return all(getattr(type(self), name) is getattr(GVS, name) for name in names)

    def _uses_gvs_inertia(self) -> bool:
        """Check that spatial elimination and the inertia recurrence use the same terms."""
        return self._inherits_gvs_methods(
            "dynamics_terms",
            "_assemble_dynamics_terms",
            "_assemble_floating_dynamics_terms",
            "inertia_matrix",
            "coriolis_matrix",
            "gravitational_force",
            "_gravitational_force",
            "_floating_base_body_kinematics",
            "split_configuration",
            "split_velocity",
        )

    def _uses_gvs_forward_dynamics(self) -> bool:
        """Check the equations shared by the dense and spatial forward solves."""
        return self._uses_gvs_inertia() and self._inherits_gvs_methods(
            "pack_state",
            "split_state",
            "_forward_dynamics",
            "_dense_forward_dynamics",
            "_solve_inertia",
            "_applied_force",
            "actuation_force",
        )

    def _uses_gvs_passive_forces(self) -> bool:
        """Check the laws represented by the material and passive element tangents."""
        return self._inherits_gvs_methods(
            "passive_force",
            "_passive_force",
            "elastic_force",
            "_elastic_force",
            "damping_matrix",
            "passive_elastic_force",
            "passive_damping_matrix",
        )

    @property
    def _auto_inertia_solver(self) -> InertiaSolver:
        """Keep spatial elimination opt-in for subclasses on every device."""
        return "auto" if type(self) is GVS else "dense"

    def _supports_spatial_inertia_solver(self) -> bool:
        """Report spatial inertia solver support, independently of AD mode."""
        return self._uses_gvs_forward_dynamics()

    def _passive_force_jacobians(self, q, v, *, damping_only):
        """Compose material tangents and attachment derivatives in velocity coordinates.

        Args:
            q: Configuration coordinates in the ordering expected by this operation.
            v: Generalized velocities corresponding to the configuration.
            damping_only: Whether to omit the elastic contribution and differentiate
                viscous effort only.

        Returns:
            Configuration and velocity derivatives of positive resisting passive effort.
        """
        if (
            self._uses_fixed_strain_basis
            or not custom_jvp_enabled()
            or not self._uses_gvs_passive_forces()
        ):
            return super()._passive_force_jacobians(q, v, damping_only=damping_only)
        if self.floating_base:
            _, internal = self.split_configuration(q)
            nbq, nbv = self.num_base_coordinates, self.num_base_velocities
            dq, dv = self._fixed_base_robot_at_pose()._passive_force_jacobians(
                internal, v[nbv:], damping_only=damping_only
            )
            return jnp.pad(dq, ((nbv, 0), (nbq, 0))), jnp.pad(dv, ((nbv, 0), (nbv, 0)))
        dq, dv = _constitutive.force_jacobians(self, q, v, damping_only=damping_only)
        for element in self.passive_elements:
            derivative = (
                element.damping_force_jacobians
                if damping_only
                else element.force_jacobians
            )
            eq, ev = derivative(self, q, v)
            dq, dv = dq + eq, dv + ev
        return dq, dv

    def _supports_analytical_inertia_derivatives(self) -> bool:
        """Check whether the recurrence can differentiate mass, bias and gravity.

        Returns:
            Whether the model uses the standard spatial state and inertia layout.
        """
        return self._uses_gvs_inertia()

    def _supports_analytical_dynamics_derivatives(self) -> bool:
        """Check whether inertia and force Jacobians can be combined for dynamics.

        Returns:
            Whether the model has the standard configuration/velocity state layout.
            Each physical term selects its own derivative implementation.
        """
        return (
            self.num_auxiliary_states == 0
            and self._uses_gvs_forward_dynamics()
            and self._uses_gvs_passive_forces()
            # Without constant matrices the fixed-basis fallback differentiates
            # passive_force, which would enter this same custom rule again.
            and self._inherits_gvs_methods("_intrinsic_stiffness_and_damping")
        )

    @eqx.filter_jit
    def _dynamics_terms_with_state_pushforward(
        self, q: Array, v: Array, q_direction: Array, v_direction: Array
    ) -> tuple[Array, Array, Array, Array, Array, Array]:
        """Return dynamics terms and their state directional derivatives.

        Args:
            q: Configuration, shape ``(num_coordinates,)``.
            v: Generalized velocity, shape ``(num_velocities,)``.
            q_direction: Configuration direction, shape ``(num_coordinates,)``.
            v_direction: Velocity direction, shape ``(num_velocities,)``.

        Returns:
            ``M, Cv, G, dM, dCv, dG``. Inertia and its direction have shape
            ``(nv, nv)``; the remaining effort vectors have shape ``(nv,)``.
        """
        if not self._supports_analytical_inertia_derivatives():
            values, directions = jax.jvp(
                self._assemble_dynamics_terms, (q, v), (q_direction, v_direction)
            )
            return (*values, *directions)
        values, directions = self._recursive_dynamics_state_pushforward(
            q, v, q_direction, v_direction
        )
        return (
            values[:, :-2],
            values[:, -2],
            values[:, -1],
            directions[:, :-2],
            directions[:, -2],
            directions[:, -1],
        )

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

        def effort(position, velocity):
            mass, bias, gravity = self._assemble_dynamics_terms(position, velocity)
            return mass @ a + bias + gravity

        def direction(dq, dv):
            return jax.jvp(effort, (q, v), (dq, dv))[1]

        return vmap(direction, in_axes=(1, 1), out_axes=1)(q_directions, v_directions)

    @eqx.filter_jit
    def _inertial_force_jacobians(
        self,
        q: Array,
        v: Array,
        a: Array,
    ) -> tuple[Array, Array]:
        """Return state Jacobians of inertial effort at fixed acceleration.

        Args:
            q: Configuration, shape ``(num_coordinates,)``.
            v: Generalized velocity, shape ``(num_velocities,)``.
            a: Fixed generalized acceleration, shape ``(num_velocities,)``.

        Returns:
            Configuration and velocity blocks of ``M @ a + Cv + G``, with
            shapes ``(nv, nq)`` and ``(nv, nv)``. The acceleration block is ``M``.
        """
        if not self._supports_analytical_inertia_derivatives():
            return super()._inertial_force_jacobians(q, v, a)
        return _inertia_derivatives.inertial_force_jacobians(self, q, v, a)

    def _recursive_dynamics_state_pushforward(
        self, q: Array, v: Array, dq: Array, dv: Array, a: Array | None = None
    ) -> tuple[Array, Array]:
        """Apply the shared motion/wrench recurrence to state directions.

        Args:
            q: Configuration, shape ``(nq,)``.
            v: Velocity, shape ``(nv,)``.
            dq: Configuration direction, shape ``(nq,)``.
            dv: Velocity direction, shape ``(nv,)``.
            a: Optional fixed acceleration, shape ``(nv,)``.

        Returns:
            Inertial terms and directions as columns, or one inertial-effort
            column when acceleration is supplied.
        """
        return _inertia_derivatives.dynamics_pushforward(self, q, v, dq, dv, a)

    def _recursive_state_pushforward_nodes(
        self, q: Array, v: Array, dq: Array, dv: Array
    ):
        """Prepare body-frame node operators and their state directions.

        Args:
            q: Configuration, shape ``(num_coordinates,)``.
            v: Generalized velocity, shape ``(num_velocities,)``.
            dq: Configuration direction, shape ``(num_coordinates,)``.
            dv: Velocity direction, shape ``(num_velocities,)``.

        Returns:
            Stacked inverse adjoints, body pose variations, and paired local
            motion operators/directions; node coordinate indices of shape
            ``(nodes, max_dof)``, and distributed/tip spatial inertias. Nodes
            follow the joint/cell traversal used by the primal dynamics.
        """
        if not self._uses_fixed_strain_basis:
            return _derivatives.pushforward_nodes(self, q, v, dq, dv)
        qb, vb, dqb, dvb = (
            self._min_size_gathered(value)
            for value in (
                self.split_configuration(q)[1],
                self.split_velocity(v)[1],
                self.split_configuration(dq)[1],
                self.split_velocity(dv)[1],
            )
        )
        ji, ci, ck, order, indices, inertias = _gvs_dynamics._node_layout(self, q.dtype)

        def joint(i):
            basis = self.B_joint[i]
            zero = jnp.zeros_like(basis)
            return _inertia_derivatives.local_operators_pushforward(
                self,
                basis @ qb[i, 0] + self.xi_ref_joint[i],
                basis,
                zero,
                basis @ dqb[i, 0],
                zero,
                zero,
                vb[i, 0],
                dvb[i, 0],
            )

        def cell(i, k):
            return self._magnus_id_state_pushforward_kinematics(
                self.segment_lengths[i],
                self.integration_points[i, k + 1] - self.integration_points[i, k],
                qb[i, 1],
                vb[i, 1],
                dqb[i, 1],
                dvb[i, 1],
                self.B_Z1[i, k],
                self.B_Z2[i, k],
                self.xi_ref_Z1[i, k],
                self.xi_ref_Z2[i, k],
            )

        joints = vmap(joint)(ji)
        cells = vmap(cell)(ci, ck)
        terms = jax.tree.map(
            lambda a, b: jnp.concatenate((a, b), axis=0)[order], joints, cells
        )
        return terms, indices, inertias

    @property
    def _general_inertial_projection_directions(self):
        """Optional changing-basis projection for the shared column recurrence.

        Returns:
            Callable for directional changes of local wrench projections, or None for
            fixed bases.
        """
        if self._uses_fixed_strain_basis:
            return None
        return lambda q, v, local, totals, dq, local_dq: (
            _derivatives.projection_directions(self, q, v, totals, dq)
        )

    def _inertial_derivative_nodes(self, q, v, a):
        """Prepare joint and Magnus-cell operators for shared inertia derivatives.

        Args:
            q: Configuration, shape ``(num_coordinates,)``.
            v: Generalized velocity, shape ``(num_velocities,)``.
            a: Fixed acceleration, shape ``(num_velocities,)``.

        Returns:
            Stacked local motion/derivative operators, padded global velocity
            indices ``(nodes, max_dof)``, and weighted spatial inertias.
            Padding uses the out-of-range index ``num_velocities``.
        """
        if not self._uses_fixed_strain_basis:
            return _derivatives.derivative_nodes(self, q, v, a)
        _, internal_q = self.split_configuration(q)
        _, internal_v = self.split_velocity(v)
        _, internal_a = self.split_velocity(a)
        qb, vb, ab = (
            self._min_size_gathered(value)
            for value in (internal_q, internal_v, internal_a)
        )
        ji, ci, ck, order, indices, inertias = _gvs_dynamics._node_layout(self, q.dtype)

        def operators(omega, basis, b1, b2, coefficient, v, a):
            return _inertia_derivatives.local_operators(
                omega,
                basis,
                b1,
                b2,
                coefficient,
                v,
                a,
                eps=self.global_eps,
                tangent_eps=self.tangent_eps,
            )

        def joint(i):
            basis = self.B_joint[i]
            zero = jnp.zeros_like(basis)
            return operators(
                basis @ qb[i, 0] + self.xi_ref_joint[i],
                basis,
                zero,
                zero,
                jnp.array(0.0, dtype=q.dtype),
                vb[i, 0],
                ab[i, 0],
            )

        def cell(i, k):
            length = self.segment_lengths[i]
            h = self.integration_points[i, k + 1] - self.integration_points[i, k]
            b1, b2 = self._scaled_link_basis_pair(
                length, self.B_Z1[i, k], self.B_Z2[i, k]
            )
            omega, basis, coefficient = self._magnus_and_basis_from_strains(
                length,
                h,
                b1 @ qb[i, 1] + self.xi_ref_Z1[i, k],
                b2 @ qb[i, 1] + self.xi_ref_Z2[i, k],
                b1,
                b2,
            )
            return operators(omega, basis, b1, b2, coefficient, vb[i, 1], ab[i, 1])

        joints, cells = vmap(joint)(ji), vmap(cell)(ci, ck)
        local = jax.tree.map(lambda a, b: jnp.concatenate((a, b))[order], joints, cells)
        return local, indices, inertias

    def _magnus_id_state_pushforward_kinematics(
        self,
        length: Array,
        H: Array,
        q_i: Array,
        v_i: Array,
        q_direction_i: Array,
        v_direction_i: Array,
        B_Z1: Array,
        B_Z2: Array,
        xi_ref_Z1: Array,
        xi_ref_Z2: Array,
    ) -> tuple[Array, ...]:
        """Evaluate motion operators for one Magnus integration cell.

        Args:
            length: Physical segment length.
            H: Cell length in normalized segment coordinates.
            q_i: Local configuration, shape ``(max_dof,)``.
            v_i: Local velocity, shape ``(max_dof,)``.
            q_direction_i: Local configuration direction, shape ``(max_dof,)``.
            v_direction_i: Local velocity direction, shape ``(max_dof,)``.
            B_Z1: Strain basis at the first integration station, shape ``(6, max_dof)``.
            B_Z2: Strain basis at the second station, same shape.
            xi_ref_Z1: Reference strain at the first station, shape ``(6,)``.
            xi_ref_Z2: Reference strain at the second station, shape ``(6,)``.

        Returns:
            Inverse adjoint and body pose variation, followed by subspace,
            local velocity, and convective acceleration paired with their
            directions, as in the local kinematics helper.
        """
        B_Z1, B_Z2 = self._scaled_link_basis_pair(length, B_Z1, B_Z2)
        xi_Z1 = B_Z1 @ q_i + xi_ref_Z1
        xi_Z2 = B_Z2 @ q_i + xi_ref_Z2
        Magnus, B_Magnus, comm_coeff = self._magnus_and_basis_from_strains(
            length, H, xi_Z1, xi_Z2, B_Z1, B_Z2
        )

        def basis_derivative(direction):
            return comm_coeff * (
                se3.small_adjoint(B_Z1 @ direction) @ B_Z2
                - se3.small_adjoint(B_Z2 @ direction) @ B_Z1
            )

        # The integrated twist is quadratic in q. Its basis is affine in q,
        # so the variation of its time derivative depends only on dv.
        return _inertia_derivatives.local_operators_pushforward(
            self,
            Magnus,
            B_Magnus,
            basis_derivative(v_i),
            B_Magnus @ q_direction_i,
            basis_derivative(q_direction_i),
            basis_derivative(v_direction_i),
            v_i,
            v_direction_i,
        )

    def _project_inertial_wrenches(self, subspaces, totals, root, base_j, indices):
        """Project composite wrenches with the primal shared-coordinate layout.

        Args:
            subspaces: Local subspaces in the wrench frames, shape ``(nodes, 6, max_dof)``.
            totals: Composite wrenches, shape ``(nodes, 6, columns)``.
            root: Composite root wrench, shape ``(6, columns)``.
            base_j: Root motion map, shape ``(6, nv)``.
            indices: Global velocity indices, supplied by the shared recurrence.

        Returns:
            Generalized effort columns, shape ``(nv, columns)``. Cell
            contributions sharing coordinates are summed before assembly.
        """
        return _gvs_dynamics._project_wrenches(self, subspaces, totals, root, base_j)

    @eqx.filter_jit
    def inertia_matrix(self, q: Array) -> Array:
        """Compute the generalized inertia matrix.

        Args:
            q: Configuration, shape ``(num_coordinates,)``.

        Returns:
            Inertia matrix, shape ``(num_velocities, num_velocities)``.
        """
        return evaluate_dynamics_terms(
            self, q, jnp.zeros((self.num_velocities,), dtype=q.dtype)
        )[0]

    @eqx.filter_jit
    def coriolis_matrix(self, q: Array, v: Array) -> Array:
        """Compute the generalized Coriolis matrix.

        Args:
            q: Configuration, shape ``(num_coordinates,)``.
            v: Generalized velocity, shape ``(num_velocities,)``.

        Returns:
            Coriolis matrix, shape ``(num_velocities, num_velocities)``.
        """
        return _gvs_dynamics.coriolis_matrix(self, q, v)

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
        weighted_masses = self.inner_weighted_mass_diagonals[..., 3]
        if not with_jacobians:
            poses = self._forward_kinematics_gauss(self._min_size_gathered(q_internal))[
                :, 1 : self.max_num_integration_points - 1
            ]
            return poses[..., :3, 3], weighted_masses, None

        _, poses, jacobians_body = self._integration_pose_jacobians(q_internal)
        linear_jacobians = jnp.einsum(
            "...ij,...jk->...ik",
            poses[..., :3, :3],
            jacobians_body[..., 3:, :],
        )
        return poses[..., :3, 3], weighted_masses, linear_jacobians

    @eqx.filter_jit
    def _gravitational_force(self, q: Array) -> Array:
        """
        Compute the gravitational force vector of the robot.

        Args:
            q (Array): generalized coordinates of shape (num_dofs,).

        Returns:
            G (Array): Gravitational force in generalized-velocity coordinates.
        """
        return self._assemble_dynamics_terms(
            q, jnp.zeros(self.num_velocities, dtype=q.dtype)
        )[2]

    @eqx.filter_jit
    def _stiffness_full_matrix(self, packed=None) -> Array:
        """Assemble interleaved canonical joint/link stiffness blocks.

        Args:
            packed: Parameters already packed during preparation or an update.

        Returns:
            Prepared fixed-basis generalized stiffness matrix.
        """
        if packed is None:
            packed = self.params._pack(self.structure)
        blocks = jnp.stack(
            [packed.joint.stiffness, packed.link.stiffness],
            axis=1,
        ).reshape(-1, self.max_dof, self.max_dof)
        return jax.scipy.linalg.block_diag(
            *[blocks[index] for index in range(blocks.shape[0])]
        )

    @eqx.filter_jit
    def stiffness_matrix(self) -> Array:
        """
        Compute the stiffness matrix of the robot.

        Returns:
            K (Array): Stiffness matrix, shape (num_dofs, num_dofs)
        """
        if not self._uses_fixed_strain_basis:
            raise NotImplementedError(
                "Use elastic_force_derivative_q(q) for configuration-dependent stiffness."
            )
        if self.floating_base:
            return jnp.pad(
                self.K,
                ((self.num_base_velocities, 0), (self.num_base_velocities, 0)),
            )
        return self.K

    @eqx.filter_jit
    def _elastic_force(self, q: Array) -> Array:
        """
        Compute the elastic forces of the robot.

        Args:
            q (Array): generalized coordinates of shape (num_dofs,).

        Returns:
            tau_el (Array): Elastic force of shape (num_dofs,).
        """
        if not self._uses_fixed_strain_basis:
            return _constitutive.material_response(
                self, q, kind="force"
            ) + self.passive_elastic_force(q)
        if self.floating_base:
            _, q_internal = self.split_configuration(q)
            internal = self.K @ q_internal + self.passive_elastic_force(q_internal)
            return jnp.pad(internal, (self.num_base_velocities, 0))
        return self.K @ q + self.passive_elastic_force(q)

    def _passive_force(self, q: Array, v: Array) -> Array:
        """Project combined material stress directly for general JAX strain fields.

        Args:
            q: Configuration coordinates in the ordering expected by this operation.
            v: Generalized velocities corresponding to the configuration.

        Returns:
            Combined positive resisting elastic and viscous generalized effort.
        """
        if (
            self._uses_fixed_strain_basis
            or _constitutive.uses_warp_material(self)
            or not self._uses_gvs_passive_forces()
        ):
            return super()._passive_force(q, v)
        return (
            _constitutive._material_response_jax(self, q, kind="passive", v=v)
            + self.passive_elastic_force(q)
            + self.passive_damping_matrix(q) @ v
        )

    @eqx.filter_jit
    def _damping_full_matrix(self, packed=None) -> Array:
        """Assemble interleaved canonical joint/link damping blocks.

        Args:
            packed: Parameters already packed during preparation or an update.

        Returns:
            Prepared fixed-basis generalized damping matrix.
        """
        if packed is None:
            packed = self.params._pack(self.structure)
        blocks = jnp.stack(
            [packed.joint.damping, packed.link.damping],
            axis=1,
        ).reshape(-1, self.max_dof, self.max_dof)
        return jax.scipy.linalg.block_diag(
            *[blocks[index] for index in range(blocks.shape[0])]
        )

    @eqx.filter_jit
    def damping_matrix(self, q: Array) -> Array:
        """
        Compute the damping matrix of the robot.

        Args:
            q (Array): generalized coordinates of shape (num_dofs,).

        Returns:
            D (Array): Damping matrix, shape (num_dofs, num_dofs)
        """
        if not self._uses_fixed_strain_basis:
            return _constitutive.material_response(
                self, q, kind="damping"
            ) + self.passive_damping_matrix(q)
        if self.floating_base:
            _, q_internal = self.split_configuration(q)
            internal = self.D_active + self.passive_damping_matrix(q_internal)
            return jnp.pad(
                internal,
                ((self.num_base_velocities, 0), (self.num_base_velocities, 0)),
            )
        return self.D_active + self.passive_damping_matrix(q)

    def _intrinsic_stiffness_and_damping(self):
        """Return constant intrinsic stiffness and damping matrices.

        Returns:
            Internal-coordinate stiffness and damping, or ``None`` when the
            model uses a general constitutive law or a floating state layout.
        """
        if not self._uses_fixed_strain_basis:
            return None
        if self.floating_base or not self._uses_gvs_passive_forces():
            return None
        return self.K, self.D_active

    def _elastic_energy(self, q: Array) -> Array:
        """Return body strain energy plus installed passive-element energy.

        Args:
            q: Configuration coordinates in the ordering expected by this operation.

        Returns:
            Scalar elastic potential energy, including passive attachments.
        """
        if not self._uses_fixed_strain_basis:
            model = self._fixed_base_robot_at_pose() if self.floating_base else self
            return _constitutive.material_response(
                model, q, kind="energy"
            ) + model.passive_elastic_energy(q)
        return 0.5 * q @ self.K @ q + self.passive_elastic_energy(q)

    @eqx.filter_jit
    def _gravitational_energy(self, q: Array) -> Array:
        """
        Compute the gravitational potential energy by Gauss quadrature.

        This evaluates
        ``U_g = -sum_i integral rho_i(s) A_i(s) g_linear.dot(p_i(s)) ds``
        over the link centerlines. The mass density per arclength is recovered
        from the translational block of the local mass matrix stored in
        ``mass_matrices``. The implementation uses the same cached Gauss nodes and
        forward-kinematics integration path as the gravitational force, and does
        not use runtime autodiff.

        Args:
            q (Array): Fixed-base generalized coordinates or total floating-base
                configuration.

        Returns:
            U_g (Array): Gravitational potential energy as a scalar array.
        """
        if not self._uses_fixed_strain_basis:
            return _gvs_dynamics.gravitational_energy(self, q)
        if self._has_custom_inertia:
            model = self
            if self.floating_base:
                _, internal = self.split_configuration(q)
                model = self._fixed_base_robot_at_pose(self.split_configuration(q)[0])
                q = internal
            _, poses, _ = model._integration_pose_jacobians(q, include_tip=True)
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

    def _actuation_execution_capabilities(self, backend):
        """Keep the measured linear gates; permit explicit native field execution.

        Args:
            backend: Execution backend selection: ``"auto"``, ``"jax"``, or ``"warp"``.

        Returns:
            Capabilities supported by the chosen backend for this strain layout.
        """
        requested = self.backend if backend is None else backend
        if (
            not self._uses_fixed_strain_basis
            and self._supports_warp_strain
            and requested == "warp"
        ):
            return replace(
                GVS_ACTUATION,
                matrix_enabled=True,
                force_enabled=True,
                warp_cpu_supported=True,
            )
        return GVS_ACTUATION

    def actuation_matrix(
        self, q: Array, *, backend: ExecutionBackend | None = None
    ) -> Array:
        """Return the actuator matrix through the selected execution backend.

        Args:
            q: Configuration coordinates in the ordering expected by this operation.
            backend: Execution backend selection: ``"auto"``, ``"jax"``, or ``"warp"``.

        Returns:
            Generalized force-to-control matrix, shape ``(num_velocities, num_inputs)``.
        """
        if not self._supports_warp_strain:
            _gvs_dynamics.validate_strain_backend(self, backend)
            return self._actuation_matrix(q)

        if self.floating_base:
            _, q_internal = self.split_configuration(q)
            internal = self._fixed_base_robot_at_pose().actuation_matrix(
                q_internal, backend=backend
            )
            return jnp.pad(internal, ((self.num_base_velocities, 0), (0, 0)))
        return dispatch_actuation_matrix(
            self,
            q,
            backend=backend,
            capabilities=self._actuation_execution_capabilities(backend),
        )

    def actuation_force(
        self,
        q: Array,
        u: Array,
        v: Array | None = None,
        *,
        backend: ExecutionBackend | None = None,
    ) -> Array:
        """Return generalized actuator force through the selected backend.

        Args:
            q: Configuration coordinates in the ordering expected by this operation.
            u: Actuator control vector.
            v: Generalized velocities corresponding to the configuration.
            backend: Execution backend selection: ``"auto"``, ``"jax"``, or ``"warp"``.

        Returns:
            Applied generalized force, shape ``(num_velocities,)``.
        """
        if not self._supports_warp_strain:
            _gvs_dynamics.validate_strain_backend(self, backend)
            return self._actuation_force(q, u, v)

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
            self,
            q,
            u,
            v,
            backend=backend,
            capabilities=self._actuation_execution_capabilities(backend),
        )

    def _threadlike_local_geometry(
        self,
        routing: ThreadlikeRouting,
        path_params: BaseThreadlikeRoutingParams,
        start_segment_index: Array,
        end_segment_index: Array,
        q_link: Array,
        s: Array,
        segment_index: Array,
        point_index: Array,
    ) -> tuple[Array, Array, Array]:
        """Return one GVS routed-path offset, unit tangent, and activity.

        Args:
            routing: Routed-path family.
            path_params: Parameters of one path.
            start_segment_index: Scalar index of the path's first segment.
            end_segment_index: Scalar index of the path's last segment.
            q_link: Padded generalized link coordinates with shape
                ``(self.max_dof,)``.
            s: Scalar backbone abscissa.
            segment_index: Scalar index of the segment containing ``s``.
            point_index: Scalar host quadrature-point index.

        Returns:
            offset: Material-frame routing offset with shape ``(3,)``.
            unit_tangent: Material-frame unit tangent with shape ``(3,)``.
            active: Scalar indicating whether the path traverses the segment.
        """
        active = (start_segment_index <= segment_index) & (
            segment_index <= end_segment_index
        )
        basis = self.B_Xs[segment_index, point_index]
        length = self.segment_lengths[segment_index]
        if self._uses_fixed_strain_basis:
            strain, _ = self._link_strain_and_basis(
                q_link, basis, self.xi_ref_Xs[segment_index, point_index], length
            )
        else:
            strain = self._sample_strain_and_basis(
                q_link, segment_index, jnp.asarray(s)[None]
            )[0][0]
        offset = routing.offset(path_params, s)
        offset_derivative = routing.derivative(path_params, s)
        tangent = threadlike_tangent(strain[:3], strain[3:], offset, offset_derivative)
        return offset, safe_normalize(tangent, eps=self.global_eps), active

    def _threadlike_local_length_gradient(
        self, offset: Array, unit_tangent: Array, active: Array
    ) -> Array:
        """Return one routed-path length gradient density in the GVS basis.

        Args:
            offset: Material-frame routing offset with shape ``(3,)``.
            unit_tangent: Material-frame unit tangent with shape ``(3,)``.
            active: Scalar indicating whether the path traverses the segment.

        Returns:
            length_gradient_density: Routed-length gradient density with shape
                ``(6,)``.
        """
        local = jnp.hstack([so3.skew(offset) @ unit_tangent, unit_tangent])
        return active * local

    def _uses_gvs_routing_strain(self) -> bool:
        """Both quadrature rules reconstruct the path directly from segment strains."""
        return self._inherits_gvs_methods(
            "strain",
            "strain_and_basis",
            "_min_size_gathered",
            "_sample_strain_and_basis",
            "_link_strain_and_basis",
            "_threadlike_path_lengths",
            "_threadlike_path_length_jacobian",
            "_threadlike_actuation_matrix",
            "_threadlike_local_geometry",
            "_threadlike_local_length_gradient",
        )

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
        if not self._uses_fixed_strain_basis:
            return None
        if self.floating_base or not self._uses_gvs_routing_strain():
            return None
        points = (
            self.segment_end_positions[:-1, None]
            + self.segment_lengths[:, None] * self.integration_points[:, 1:-1]
        )
        weights = self.segment_lengths[:, None] * self.integration_weights[:, 1:-1]
        segments = jnp.broadcast_to(
            jnp.arange(self.num_segments)[:, None], points.shape
        ).reshape(-1)
        basis = self.B_Xs[:, 1:-1]
        if self.scale_rotational_basis_by_length:
            basis = basis.at[:, :, :3, :].divide(
                self.segment_lengths[:, None, None, None]
            )
        basis = jnp.einsum("spij,sjk->spik", basis, self.active_dof_map_blocks[:, 1])
        strains = jnp.einsum("spij,j->spi", basis, q) + self.xi_ref_Xs[:, 1:-1]
        return (
            segments,
            points.reshape(-1),
            weights.reshape(-1),
            strains.reshape(-1, 6),
            basis.reshape(-1, 6, q.size),
        )

    def _general_path_length_derivatives(self, q, routing):
        """Material-frame routing Hessians for general strain parameterizations.

        Args:
            q: Configuration coordinates in the ordering expected by this operation.
            routing: Threadlike paths and their active segment ranges.

        Returns:
            Path lengths, coordinate Jacobians, and Hessians for the current strain
            layout.
        """
        # Shared force blocks operate on internal coordinates. Custom paths
        # must also bypass the general quadrature, which assumes GVS geometry.
        if self.floating_base or not self._uses_gvs_routing_strain():
            return None
        return _derivatives.path_length_derivatives(self, q, routing)

    def strain_and_basis(
        self, configuration: Array, segment_indices: Array, points: Array
    ) -> tuple[Array, Array]:
        """Evaluate material strains and their analytical configuration basis.

        Args:
            configuration: Configuration with shape ``(num_coordinates,)``.
            segment_indices: Sample segment indices with shape ``(num_points,)``.
            points: Global reference backbone coordinates, shape ``(num_points,)``.

        Returns:
            Strains with shape ``(num_points, 6)`` and their analytical basis
            with shape ``(num_points, 6, num_coordinates)``. Joint and floating
            base columns vanish because these motions preserve link strain.
        """
        if not self._uses_fixed_strain_basis:
            return vmap(
                lambda index, position: general_kinematics.strain_query(
                    self, configuration, position, segment_index=index, linearize=True
                )
            )(segment_indices, points)
        _, internal = self.split_configuration(configuration)
        gathered = self._min_size_gathered(internal)

        def evaluate(segment, position):
            """Return strain and active basis at one segment abscissa.

            Args:
                segment: Scalar segment index.
                position: Global backbone coordinate in metres.

            Returns:
                Strain with shape ``(6,)`` and basis with shape
                ``(6, num_internal_dofs)``.
            """
            strains, bases = self._sample_strain_and_basis(
                gathered[segment, 1], segment, position[None]
            )
            return strains[0], bases[0] @ self.active_dof_map_blocks[segment, 1]

        strains, basis = vmap(evaluate)(segment_indices, points)
        return strains, jnp.pad(basis, ((0, 0), (0, 0), (self.num_base_coordinates, 0)))

    @property
    def moving_joint_indices(self) -> tuple[int, ...]:
        """Return static indices of segments preceded by moving joints.

        Returns:
            Segment indices in backbone order, including the root if it moves.
        """
        return tuple(
            index
            for index, segment in enumerate(self.structure.segments)
            if segment.joint.type != "fixed"
        )

    def relative_segment_kinematics(self, configuration):
        """Integrate each GVS link once with a local body Jacobian.

        Uses the host's Magnus cells and scaled strain bases. Only the current
        link's coordinate block is propagated inside the integration scan.

        Args:
            configuration (Array): Configuration, shape ``(num_coordinates,)``.

        Returns:
            result (tuple[Array, Array, Array]): Local link transforms, body
                Jacobians, and preceding joint transforms with shapes
                ``(num_segments, 4, 4)``,
                ``(num_segments, 6, num_coordinates)``, and
                ``(num_segments, 4, 4)``. Base and joint Jacobian columns are zero.
        """
        if not self._uses_fixed_strain_basis:
            return general_kinematics.relative_segments(self, configuration)
        _, internal = self.split_configuration(configuration)
        gathered = self._min_size_gathered(internal)

        def integrate(segment, coordinates):
            """Return one full link transform and its local body Jacobian."""

            def advance(carry, cell):
                """Advance a local transform and Jacobian through one Magnus cell."""
                transform, derivative = carry
                step, tangent, adjoint, basis = self._magnus_jacobian_step_terms(
                    self.segment_lengths[segment],
                    self.integration_points[segment, cell + 1]
                    - self.integration_points[segment, cell],
                    coordinates,
                    self.B_Z1[segment, cell],
                    self.B_Z2[segment, cell],
                    self.xi_ref_Z1[segment, cell],
                    self.xi_ref_Z2[segment, cell],
                )
                return (
                    transform @ step,
                    adjoint @ (derivative + tangent @ basis),
                ), None

            initial = (jnp.eye(4), jnp.zeros((6, self.max_dof)))
            (transform, derivative), _ = lax.scan(
                advance, initial, jnp.arange(self.integration_points.shape[1] - 1)
            )
            return transform, derivative @ self.active_dof_map_blocks[segment, 1]

        links, jacobians = vmap(integrate)(
            jnp.arange(self.num_segments), gathered[:, 1]
        )
        joints = vmap(
            lambda basis, reference, coordinates: self._joint_jacobian_step_terms(
                basis, reference, coordinates
            )[0]
        )(self.B_joint, self.xi_ref_joint, gathered[:, 0])
        return (
            links,
            jnp.pad(jacobians, ((0, 0), (0, 0), (self.num_base_coordinates, 0))),
            joints,
        )

    def _routing_motion_increments(self, q):
        """Prepare joint and Magnus increments for analytical guide geometry.

        Args:
            q: Configuration, shape ``(num_coordinates,)``.

        Returns:
            Per-link increment sequences and preceding joint increments, or
            ``None`` for unsupported hosts. Each increment contains the twist,
            its coordinate basis, two quadratic-term bases, and their coefficient.
        """
        if not self._uses_fixed_strain_basis:
            return None
        if self.floating_base or not self._inherits_gvs_methods(
            "relative_segment_kinematics",
            "_min_size_gathered",
            "_joint_jacobian_step_terms",
            "_magnus_jacobian_step_terms",
        ):
            return None
        links, joints = [], []
        zero = jnp.zeros((6, q.size), dtype=q.dtype)
        for i, segment in enumerate(self.structure.segments):
            joint_basis = self.B_joint[i] @ self.active_dof_map_blocks[i, 0]
            joints.append(
                (joint_basis @ q + self.xi_ref_joint[i], joint_basis, zero, zero, 0.0)
            )
            cells = []
            for k in range(segment.num_gauss_points + 1):
                b1, b2 = self._scaled_link_basis_pair(
                    self.segment_lengths[i], self.B_Z1[i, k], self.B_Z2[i, k]
                )
                b1 = b1 @ self.active_dof_map_blocks[i, 1]
                b2 = b2 @ self.active_dof_map_blocks[i, 1]
                omega, basis, coefficient = self._magnus_and_basis_from_strains(
                    self.segment_lengths[i],
                    self.integration_points[i, k + 1] - self.integration_points[i, k],
                    b1 @ q + self.xi_ref_Z1[i, k],
                    b2 @ q + self.xi_ref_Z2[i, k],
                    b1,
                    b2,
                )
                cells.append((omega, basis, b1, b2, coefficient))
            links.append(tuple(cells))
        return tuple(links), tuple(joints)

    def joint_kinematics(
        self, configuration: Array, segment: int
    ) -> tuple[Array, Array, Array]:
        """Evaluate a GVS joint transform, spatial Jacobian, and generators.

        Args:
            configuration: Configuration, shape ``(num_coordinates,)``.
            segment: Static index of the segment following the joint.

        Returns:
            result (tuple[Array, Array, Array]): Transform, shape ``(4, 4)``;
                spatial twist Jacobian in the upstream frame, shape
                ``(6, num_coordinates)``; and constant motion generators, shape
                ``(6, max_dof + 1)``. Generators include the reference twist.
                Base and link columns in the Jacobian are zero.
        """
        _, internal = self.split_configuration(configuration)
        joint_coordinates = self._min_size_gathered(internal)[segment, 0]
        basis = self.B_joint[segment]
        reference = self.xi_ref_joint[segment]
        transform, _, spatial_basis = self._joint_jacobian_step_terms(
            basis, reference, joint_coordinates
        )
        jacobian = spatial_basis @ self.active_dof_map_blocks[segment, 0]
        jacobian = jnp.pad(jacobian, ((0, 0), (self.num_base_coordinates, 0)))
        return transform, jacobian, jnp.column_stack((basis, reference))

    def _link_strain_and_basis(self, q_link, basis, reference, length):
        """Evaluate link strain from a supplied basis, including cached samples.

        Args:
            q_link (Array): Padded link coordinates, shape ``(max_dof,)``.
            basis (Array): Unscaled basis, shape ``(..., 6, max_dof)``.
            reference (Array): Reference strain, shape ``(..., 6)``.
            length (Array): Scalar reference link length.

        Returns:
            result (tuple[Array, Array]): Strains, shape ``(..., 6)``, and scaled
                local bases, shape ``(..., 6, max_dof)``. Cached quadrature bases
                pass directly through this operation without resampling.
        """
        if self.scale_rotational_basis_by_length:
            basis = basis.at[..., :3, :].divide(length)
        return basis @ q_link + reference, basis

    def _sample_strain_and_basis(self, q_link, segment_index, points):
        """Sample material strains and local bases at specified abscissae.

        Args:
            q_link: Padded link coordinates, shape ``(max_dof,)``.
            segment_index: Scalar link index.
            points: Global backbone abscissae, shape ``(num_points,)``.

        Returns:
            Strains and local bases with shapes ``(num_points, 6)`` and
            ``(num_points, 6, max_dof)``. No global basis or spatial derivative
            is assembled unless the caller needs it.
        """
        if not self._uses_fixed_strain_basis:
            branches = []
            for i, segment in enumerate(self.params.segments):

                def evaluate(_, i=i, segment=segment):
                    """Evaluate evaluate.

                    Args:
                        _: Unused scan input or conditional-branch operand.
                        i: Row or segment index selected by the surrounding operation.
                        segment: Segment index or resolved segment parameters for this
                            operation.

                    Returns:
                        Sampled physical strain and its coordinate Jacobian for the
                        selected segment.
                    """
                    n = segment.strain_parameterization.num_coordinates
                    local = q_link[:n]
                    xs = (
                        points - self.segment_end_positions[i]
                    ) / self.segment_lengths[i]
                    values, gradients = vmap(
                        lambda x: general_kinematics.sample(
                            self, i, x, local, linearize=True
                        )
                    )(xs)
                    return values, jnp.pad(
                        gradients, ((0, 0), (0, 0), (0, self.max_dof - n))
                    )

                branches.append(evaluate)
            return lax.switch(segment_index, tuple(branches), None)
        length = self.segment_lengths[segment_index]
        normalized = (points - self.segment_end_positions[segment_index]) / length
        basis = self._eval_B_segment(segment_index, normalized)
        reference = self.xi_ref_Xs[segment_index, 0]
        return self._link_strain_and_basis(q_link, basis, reference, length)

    def _threadlike_strain_and_derivative(
        self,
        q_link: Array,
        segment_index: Array,
        s_ps: Array,
    ) -> tuple[Array, Array]:
        """Evaluate GVS strain and its backbone-abscissa derivative.

        Args:
            q_link: Padded generalized link coordinates with shape
                ``(self.max_dof,)``.
            segment_index: Segment containing every supplied abscissa.
            s_ps: Backbone abscissae with shape ``(num_points,)``.

        Returns:
            xi_ps: Strains with shape ``(num_points, 6)``.
            dxi_ds_ps: Backbone-abscissa strain derivatives with shape
                ``(num_points, 6)``.
        """
        if not self._uses_fixed_strain_basis:
            return jax.jvp(
                lambda points: self._sample_strain_and_basis(
                    q_link, segment_index, points
                )[0],
                (s_ps,),
                (jnp.ones_like(s_ps),),
            )
        length = self.segment_lengths[segment_index]
        normalized = (s_ps - self.segment_end_positions[segment_index]) / length
        xi_ps, _ = self._sample_strain_and_basis(q_link, segment_index, s_ps)
        basis_derivative = self._eval_dB_segment(segment_index, normalized)
        if self.scale_rotational_basis_by_length:
            basis_derivative = basis_derivative.at[:, :3, :].divide(length)
        dxi_ds_ps = jnp.einsum("pij,j->pi", basis_derivative, q_link) / length
        return xi_ps, dxi_ds_ps

    def _threadlike_turn_rates(
        self,
        q_gathered: Array,
        routing: ThreadlikeRouting,
        segment_index: Array,
        s_ps: Array,
    ) -> Array:
        """Evaluate analytical GVS path-turn rates at backbone abscissae.

        Args:
            q_gathered: Padded generalized coordinates with shape
                ``(self.num_segments, 2, self.max_dof)``.
            routing: Routed-path family.
            segment_index: Segment containing every supplied abscissa.
            s_ps: Backbone abscissae with shape ``(num_points,)``.

        Returns:
            Turn rates shaped ``(num_points, num_paths)``.
        """
        xi_ps, dxi_ds_ps = self._threadlike_strain_and_derivative(
            q_gathered[segment_index, 1], segment_index, s_ps
        )

        def point_rates(s: Array, xi: Array, dxi_ds: Array) -> Array:
            """Return all path-turn rates at one backbone abscissa."""

            def path_rate(path_params: BaseThreadlikeRoutingParams) -> Array:
                """Return one routed path's turn rate at the abscissa."""
                return threadlike_turn_rate(
                    xi[:3],
                    xi[3:],
                    dxi_ds[:3],
                    dxi_ds[3:],
                    routing.offset(path_params, s),
                    routing.derivative(path_params, s),
                    routing.second_derivative(path_params, s),
                    eps=self.global_eps,
                )

            return vmap(path_rate)(routing.params)

        return vmap(point_rates)(s_ps, xi_ps, dxi_ds_ps)

    def _threadlike_boundary_turn(
        self,
        q_gathered: Array,
        routing: ThreadlikeRouting,
        left_segment_index: Array,
    ) -> Array:
        """Return one-sided path-turn angles at a fixed GVS link interface.

        Args:
            q_gathered: Padded generalized coordinates with shape
                ``(self.num_segments, 2, self.max_dof)``.
            routing: Routed-path family.
            left_segment_index: Scalar index of the segment immediately before
                the interface.

        Returns:
            Unsigned tangent angles with shape ``(routing.num_paths,)``.
        """
        s = self.segment_end_positions[left_segment_index + 1]
        left_strain, _ = self._threadlike_strain_and_derivative(
            q_gathered[left_segment_index, 1],
            left_segment_index,
            jnp.ones((1,)) * s,
        )
        right_strain, _ = self._threadlike_strain_and_derivative(
            q_gathered[left_segment_index + 1, 1],
            left_segment_index + 1,
            jnp.ones((1,)) * s,
        )

        def path_angle(path_params: BaseThreadlikeRoutingParams) -> Array:
            """Return one routed path's tangent jump at the interface."""
            offset = routing.offset(path_params, s)
            offset_derivative = routing.derivative(path_params, s)

            def unit_tangent(strain: Array) -> Array:
                """Return the path unit tangent for one-sided link strain."""
                tangent = threadlike_tangent(
                    strain[:3], strain[3:], offset, offset_derivative
                )
                return safe_normalize(tangent, eps=self.global_eps)

            return threadlike_turning_angle(
                unit_tangent(left_strain[0]), unit_tangent(right_strain[0])
            )

        return vmap(path_angle)(routing.params)

    def _threadlike_accumulated_turn(
        self,
        q_gathered: Array,
        routing: ThreadlikeRouting,
        s: Array,
    ) -> Array:
        """Integrate unsigned routed-path turn from each anchor through ``s``.

        Args:
            q_gathered: Padded generalized coordinates with shape
                ``(self.num_segments, 2, self.max_dof)``.
            routing: Routed-path family.
            s: Scalar backbone abscissa.

        Returns:
            Accumulated turn in radians with shape ``(routing.num_paths,)``.
        """
        return integrate_accumulated_turn(
            lambda segment_index, s_ps: self._threadlike_turn_rates(
                q_gathered, routing, segment_index, s_ps
            ),
            lambda left_segment_index: self._threadlike_boundary_turn(
                q_gathered, routing, left_segment_index
            ),
            s,
            self.segment_end_positions[:-1],
            self.segment_lengths,
            self.integration_points,
            self.integration_weights,
            routing.params.start_segment_index_array,
            routing.params.end_segment_index_array,
        )

    def _threadlike_actuation_matrix(
        self,
        q: Array,
        routing: ThreadlikeRouting,
        friction: ThreadlikeFriction | None = None,
    ) -> Array:
        """Integrate the threadlike anchor-effort map in the GVS basis.

        Args:
            q: Generalized coordinates with shape
                ``(self.num_internal_dofs,)``.
            routing: Routed-path family.
            friction: Optional effort-loss model.

        Returns:
            A: Effort-to-generalized-force matrix with shape
                ``(self.num_internal_dofs, routing.num_paths)``.
        """
        params = routing.params
        count = params.num_paths
        if count == 0:
            return jnp.zeros((self.num_internal_dofs, 0), dtype=q.dtype)
        has_friction = friction is not None and not friction.is_frictionless
        q_gathered = self._min_size_gathered(q)
        accumulated_turn = None
        if has_friction:
            s_ps = self.segment_end_positions[:-1, None] + (
                self.segment_lengths[:, None] * self.integration_points
            )
            accumulated_turn = vmap(
                lambda segment_s_ps: vmap(
                    lambda s: self._threadlike_accumulated_turn(q_gathered, routing, s)
                )(segment_s_ps)
            )(s_ps)

        def segment_matrix(segment_index: Array) -> Array:
            """Integrate the effort map over one GVS body segment.

            Args:
                segment_index: Static zero-based segment index; omitted queries use the
                    proximal boundary convention.

            Returns:
                Integrated actuation matrix contribution from one segment.
            """
            length = self.segment_lengths[segment_index]
            q_link = q_gathered[segment_index, 1]
            joint = jnp.zeros((self.max_dof, count), dtype=q.dtype)

            def point_matrix(point_index: Array) -> Array:
                """Return one quadrature node's weighted effort-map density.

                Args:
                    point_index: Zero-based integration-point index within the segment.

                Returns:
                    Quadrature-weighted actuation matrix contribution from one sampling
                    point.
                """
                s = (
                    self.segment_end_positions[segment_index]
                    + self.integration_points[segment_index, point_index] * length
                )
                offset, unit_tangent, active = vmap(
                    self._threadlike_local_geometry,
                    in_axes=(None, 0, 0, 0, None, None, None, None),
                    out_axes=0,
                )(
                    routing,
                    params,
                    params.start_segment_index_array,
                    params.end_segment_index_array,
                    q_link,
                    s,
                    segment_index,
                    point_index,
                )
                local = vmap(self._threadlike_local_length_gradient, out_axes=1)(
                    offset, unit_tangent, active
                )
                if has_friction:
                    assert accumulated_turn is not None
                    local = (
                        local
                        * friction.effort_ratio(
                            accumulated_turn[segment_index, point_index]
                        )[None, :]
                    )
                if self._uses_fixed_strain_basis:
                    basis = self.B_Xs[segment_index, point_index]
                    if self.scale_rotational_basis_by_length:
                        basis = basis.at[:3, :].divide(length)
                else:
                    basis = self._sample_strain_and_basis(
                        q_link, segment_index, jnp.asarray(s)[None]
                    )[1][0]
                return self.integration_weights[segment_index, point_index] * (
                    basis.T @ local
                )

            link = length * jnp.sum(
                vmap(point_matrix)(jnp.arange(1, self.max_num_integration_points - 1)),
                axis=0,
            )
            return jnp.stack((joint, link), axis=0)

        full = vmap(segment_matrix)(jnp.arange(self.num_segments)).reshape(
            self.num_padded_dofs, count
        )
        return self.active_dof_map.T @ full

    def _threadlike_path_length_jacobian(
        self, q: Array, routing: ThreadlikeRouting
    ) -> Array:
        """Return the Jacobian of unscaled GVS routed-path lengths.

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
        """Integrate raw threadlike path lengths over the GVS quadrature.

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
        q_gathered = self._min_size_gathered(q)

        def segment_lengths(segment_index: Array) -> Array:
            """Routed path-length contributions from one segment.

            Args:
                segment_index: Static zero-based segment index; omitted queries use the
                    proximal boundary convention.

            Returns:
                Routed path-length contributions from one segment.
            """
            length = self.segment_lengths[segment_index]
            q_link = q_gathered[segment_index, 1]

            def point_density(point_index: Array) -> Array:
                """Path-length density at the selected quadrature point.

                Args:
                    point_index: Zero-based integration-point index within the segment.

                Returns:
                    Path-length density at the selected quadrature point.
                """
                s = (
                    self.segment_end_positions[segment_index]
                    + self.integration_points[segment_index, point_index] * length
                )
                basis = self.B_Xs[segment_index, point_index]
                if self._uses_fixed_strain_basis:
                    strain, _ = self._link_strain_and_basis(
                        q_link,
                        basis,
                        self.xi_ref_Xs[segment_index, point_index],
                        length,
                    )
                else:
                    strain = self._sample_strain_and_basis(
                        q_link, segment_index, jnp.asarray(s)[None]
                    )[0][0]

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
                    tangent = (derivative + se3.hat(strain) @ offset)[:-1]
                    return active * safe_norm(tangent)

                density = vmap(path_density)(
                    params,
                    params.start_segment_index_array,
                    params.end_segment_index_array,
                )
                return self.integration_weights[segment_index, point_index] * density

            return length * jnp.sum(
                vmap(point_density)(jnp.arange(1, self.max_num_integration_points - 1)),
                axis=0,
            )

        return jnp.sum(vmap(segment_lengths)(jnp.arange(self.num_segments)), axis=0)

    @eqx.filter_jit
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
            start = self.segment_end_positions[start_segment_index]
            end = self.segment_end_positions[end_segment_index + 1]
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

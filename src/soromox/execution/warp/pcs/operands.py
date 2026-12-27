"""Explicit runtime data contract for PlanarPCS and PCS Warp execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Protocol

import equinox as eqx
import numpy as np
from jax import Array

from soromox.execution.config import PCSBackendParams
from soromox.execution.warp.rod.operands import (
    RodKinematicsOperands,
    SpatialCellOperands,
)


class PCSOperandSource(Protocol):
    """Structural source of precomputed PCS Warp operands.

    Both PlanarPCS and PCS satisfy this contract. Keeping the contract in the execution
    package avoids importing either concrete class and lets their constant-strain
    pipelines share orchestration without circular imports.

    Attributes:
        is_planar: Whether the rod moves in the XY plane.
        floating_base: Whether the state includes a moving base.
        num_segments: Number of constant strain segments.
        num_internal_dofs: Number of internal strain coordinates.
        num_velocities: Total generalized velocity count.
        num_dofs: Number of degrees of freedom.
        num_gauss_points: Quadrature points per segment.
        backend_params: Warp launch settings.
        active_strain_indices: Internal coordinate for each strain component, or a
            negative index if inactive.
        active_strain_scales: Multiplier for each active strain component.
        xi_ref: Reference strain of each segment.
        dynamics_local_points: Local quadrature distances followed by each segment
            length.
        integration_weights: Quadrature weights for link dynamics.
        active_dof_ends: Cumulative active coordinate counts at segment ends.
        inertia_upper_rows: Rows of the packed upper inertia triangle.
        inertia_upper_columns: Columns of the packed upper inertia triangle.
        weighted_inertias: Quadrature weighted inertias and any tip inertia.
        gravity_base: Gravity in mount axes.
        g: Gravity in world axes.
        global_eps: Small angle threshold for the exponential map.
        tangent_eps: Small angle threshold for the tangent map.
        L: Segment lengths.
        scale_rotational_basis_by_length: Whether angular basis values are normalized by
            link length.
        L_cum: Cumulative length along the rod.
        fixed_base_pose: Planar mount pose, if supplied.
        g0: Base transform in world coordinates.
    """

    is_planar: bool
    floating_base: bool
    num_segments: int
    num_internal_dofs: int
    num_velocities: int
    num_dofs: int
    num_gauss_points: int
    backend_params: PCSBackendParams
    active_strain_indices: Array
    active_strain_scales: Array
    xi_ref: Array
    dynamics_local_points: Array
    integration_weights: Array
    active_dof_ends: Array
    inertia_upper_rows: Array
    inertia_upper_columns: Array
    weighted_inertias: Array
    gravity_base: Array
    g: Array
    global_eps: float
    tangent_eps: float
    L: Array
    scale_rotational_basis_by_length: bool
    L_cum: Array
    fixed_base_pose: Array | None
    g0: Array


class PCSOperands(eqx.Module):
    """Minimal constant-strain data passed to a PCS Warp executor.

    Static fields select planar versus spatial kernels and determine launch
    shapes. Array fields are runtime model data shared with JAX, allowing one
    executor interface to cover PlanarPCS and PCS without embedding a model
    object in the Warp layer.

    External Warp-native integrations may convert the array fields to zero-copy
    Warp views with :func:`warp.from_jax` during solver construction and retain
    them for steady-state stepping. The object itself performs no allocation or
    device transfer.

    Attributes:
        floating: False for a rod with a fixed mount.
        is_planar: Whether the operands describe PlanarPCS (SE(2)) rather than
            spatial PCS (SE(3)).
        num_segments: Number of serial constant-strain segments.
        num_dofs: Number of active generalized coordinates.
        num_gauss_points: Quadrature points per segment.
        block_dim: Cooperative lanes per persistent chain block.
        active_strain_indices: Active-coordinate index of every full strain
            component, with negative entries for inactive components.
        active_strain_scales: Length-normalization scale of each strain row.
        reference_strain: Reference strain of every segment.
        local_points: Segment-local operator and quadrature coordinates.
        active_dof_ends: Cumulative active coordinate count after each segment.
        inertia_upper_rows: Row indices for packed upper inertia assembly.
        inertia_upper_columns: Columns matching ``inertia_upper_rows``.
        weighted_inertias: Weighted diagonal inertia, or row-major full
            matrices with an additional unit-weight link-tip slot.
        gravity_base: Gravity acceleration expressed in the base frame.
        global_eps: Small-angle threshold used by planar exponential operators.
        tangent_eps: Small-angle derivative threshold used by planar operators.
    """

    is_planar: bool = eqx.field(static=True)
    num_segments: int = eqx.field(static=True)
    num_dofs: int = eqx.field(static=True)
    num_gauss_points: int = eqx.field(static=True)
    block_dim: int = eqx.field(static=True)
    active_strain_indices: Array
    active_strain_scales: Array
    reference_strain: Array
    local_points: Array
    active_dof_ends: Array
    inertia_upper_rows: Array
    inertia_upper_columns: Array
    weighted_inertias: Array
    gravity_base: Array
    global_eps: float
    tangent_eps: float

    floating: ClassVar[bool] = False

    @property
    def num_velocities(self) -> int:
        """Count the velocity columns for point evaluation.

        Returns:
            One column per active strain coordinate.
        """
        return self.num_dofs

    @property
    def gravity(self) -> Array:
        """Express gravity in the fixed mount frame.

        Returns:
            Gravity in mount axes.
        """
        return self.gravity_base

    @classmethod
    def from_model(cls, model: PCSOperandSource) -> PCSOperands:
        """Build an operand view over a precomputed PCS-compatible model.

        Args:
            model: Planar or spatial PCS model satisfying
                :class:`PCSOperandSource`.

        Returns:
            Operand bundle referencing the model's existing arrays. No
            numerical preprocessing or array copy is performed here.
        """

        if model.floating_base:
            raise ValueError("Fixed PCS Warp operands require a fixed-base model.")
        return cls(
            is_planar=model.is_planar,
            num_segments=model.num_segments,
            num_dofs=model.num_internal_dofs,
            num_gauss_points=model.num_gauss_points,
            block_dim=model.backend_params.warp_block_dim,
            active_strain_indices=model.active_strain_indices,
            active_strain_scales=model.active_strain_scales,
            reference_strain=model.xi_ref,
            local_points=model.dynamics_local_points,
            active_dof_ends=model.active_dof_ends,
            inertia_upper_rows=model.inertia_upper_rows,
            inertia_upper_columns=model.inertia_upper_columns,
            weighted_inertias=model.weighted_inertias,
            gravity_base=model.gravity_base,
            global_eps=model.global_eps,
            tangent_eps=model.tangent_eps,
        )


class PCSFloatingOperands(eqx.Module):
    """Runtime data for augmented floating PlanarPCS and PCS dynamics.

    The local constant-strain arrays are identical to the fixed-base operand
    contract. Separate static dimensions and world gravity allow the floating
    entry kernels to prepend root columns without adding base operands or
    branches to the fixed kernel signature.

    Attributes:
        floating: True when the state includes the moving base.
        is_planar: Whether to use the SE(2) rather than SE(3) kernels.
        num_segments: Number of serial constant-strain segments.
        num_internal_dofs: Number of material generalized coordinates.
        num_velocities: Total augmented generalized-velocity dimension.
        num_gauss_points: Quadrature points per segment.
        block_dim: Cooperative lanes per persistent chain block.
        active_strain_indices: Internal-coordinate index of every strain row.
        active_strain_scales: Scale applied to every active strain row.
        reference_strain: Reference strain of every segment.
        local_points: Segment-local operator and quadrature coordinates.
        active_dof_ends: Cumulative internal-coordinate count by segment.
        inertia_upper_rows: Row indices for augmented upper-inertia assembly.
        inertia_upper_columns: Columns matching ``inertia_upper_rows``.
        weighted_inertias: Quadrature-weighted local inertia diagonals.
        gravity_world: Spatial gravity acceleration in the inertial frame.
        global_eps: Small-angle threshold for planar exponential operators.
        tangent_eps: Small-angle derivative threshold for planar operators.
    """

    is_planar: bool = eqx.field(static=True)
    num_segments: int = eqx.field(static=True)
    num_internal_dofs: int = eqx.field(static=True)
    num_velocities: int = eqx.field(static=True)
    num_gauss_points: int = eqx.field(static=True)
    block_dim: int = eqx.field(static=True)
    active_strain_indices: Array
    active_strain_scales: Array
    reference_strain: Array
    local_points: Array
    active_dof_ends: Array
    inertia_upper_rows: Array
    inertia_upper_columns: Array
    weighted_inertias: Array
    gravity_world: Array
    global_eps: float
    tangent_eps: float

    floating: ClassVar[bool] = True

    @property
    def gravity(self) -> Array:
        """Supply gravity before the runtime base rotation.

        Returns:
            Gravity in world axes.
        """
        return self.gravity_world

    @classmethod
    def from_model(cls, model: PCSOperandSource) -> PCSFloatingOperands:
        """Build floating operands over a precomputed PCS-compatible model.

        Args:
            model: Floating PlanarPCS or PCS model satisfying
                :class:`PCSOperandSource`.

        Returns:
            Operand bundle referencing the model's existing arrays without
            numerical preprocessing or copies.

        Raises:
            ValueError: If ``model`` is fixed-base.
        """
        if not model.floating_base:
            raise ValueError("Floating PCS Warp operands require a floating model.")
        return cls(
            is_planar=model.is_planar,
            num_segments=model.num_segments,
            num_internal_dofs=model.num_internal_dofs,
            num_velocities=model.num_velocities,
            num_gauss_points=model.num_gauss_points,
            block_dim=model.backend_params.warp_block_dim,
            active_strain_indices=model.active_strain_indices,
            active_strain_scales=model.active_strain_scales,
            reference_strain=model.xi_ref,
            local_points=model.dynamics_local_points,
            active_dof_ends=model.active_dof_ends,
            inertia_upper_rows=model.inertia_upper_rows,
            inertia_upper_columns=model.inertia_upper_columns,
            weighted_inertias=model.weighted_inertias,
            gravity_world=model.g,
            global_eps=model.global_eps,
            tangent_eps=model.tangent_eps,
        )


@dataclass(frozen=True)
class PCSPipelineShapes:
    """Describe preallocated arrays for a planar or spatial PCS Warp pipeline.

    Attributes:
        batch_size: Number of independent environments.
        num_segments: Number of serial PCS segments.
        num_dofs: Number of active generalized coordinates.
        num_gauss_points: Quadrature points per segment.
        spatial_dim: Three for PlanarPCS and six for spatial PCS.
    """

    batch_size: int
    num_segments: int
    num_dofs: int
    num_gauss_points: int
    spatial_dim: int

    @classmethod
    def from_operands(
        cls, operands: PCSOperands, *, batch_size: int
    ) -> PCSPipelineShapes:
        """Construct pipeline shapes from public runtime operands.

        Args:
            operands: Runtime dimensions and model data prepared by
                :meth:`PCSOperands.from_model`.
            batch_size: Positive number of independent environments.

        Returns:
            Immutable planar or spatial PCS allocation contract.

        Raises:
            TypeError: If ``batch_size`` is not an integer or is a boolean.
            ValueError: If ``batch_size`` is not positive.
        """

        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise TypeError("batch_size must be an integer.")
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        return cls(
            batch_size=batch_size,
            num_segments=operands.num_segments,
            num_dofs=operands.num_dofs,
            num_gauss_points=operands.num_gauss_points,
            spatial_dim=3 if operands.is_planar else 6,
        )

    def operator_outputs(self) -> dict[str, tuple[int, ...]]:
        """Return output shapes for the dimension-specific operator launch.

        Returns:
            Mapping from local-operator output names to Warp array shapes.
        """

        rows = (
            self.batch_size
            * self.num_segments
            * (self.num_gauss_points + 1)
            * self.spatial_dim
        )
        return {
            "adjoint_inverse": (rows, self.spatial_dim),
            "transported_tangent": (rows, self.spatial_dim),
            "local_velocity": (rows, 1),
            "transported_tangent_dot_velocity": (rows, 1),
        }

    def chain_outputs(self) -> dict[str, tuple[int, ...]]:
        """Return workspace and result shapes for the persistent chain.

        Returns:
            Mapping from dimension-specific chain output names to Warp array
            shapes. Ping-pong state arrays precede final dynamics outputs.
        """

        rows = self.batch_size * self.spatial_dim
        outputs = {
            "jacobian_first": (rows, self.num_dofs),
            "derivative_first": (rows, 1),
            "gravity_first": (rows, 1),
            "jacobian_second": (rows, self.num_dofs),
            "derivative_second": (rows, 1),
            "gravity_second": (rows, 1),
        }
        if self.spatial_dim == 6:
            outputs = {
                "jacobian_first": (rows, self.num_dofs),
                "derivative_first": (rows, 1),
                "velocity_first": (rows, 1),
                "gravity_first": (rows, 1),
                "jacobian_second": (rows, self.num_dofs),
                "derivative_second": (rows, 1),
                "velocity_second": (rows, 1),
                "gravity_second": (rows, 1),
            }
        outputs.update(
            {
                "inertia": (self.batch_size, self.num_dofs, self.num_dofs),
                "coriolis_v": (self.batch_size, self.num_dofs),
                "gravity_force": (self.batch_size, self.num_dofs),
            }
        )
        return outputs


@dataclass(frozen=True)
class PCSFloatingPipelineShapes(PCSPipelineShapes):
    """Preallocated array shapes for an augmented floating PCS pipeline."""

    @classmethod
    def from_operands(
        cls, operands: PCSFloatingOperands, *, batch_size: int
    ) -> PCSFloatingPipelineShapes:
        """Construct augmented pipeline shapes from floating operands.

        Args:
            operands: Runtime dimensions and data prepared by
                :meth:`PCSFloatingOperands.from_model`.
            batch_size: Positive number of independent environments.

        Returns:
            Immutable allocation contract using the total velocity dimension.

        Raises:
            TypeError: If ``batch_size`` is not an integer or is a boolean.
            ValueError: If ``batch_size`` is not positive.
        """
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise TypeError("batch_size must be an integer.")
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        return cls(
            batch_size=batch_size,
            num_segments=operands.num_segments,
            num_dofs=operands.num_velocities,
            num_gauss_points=operands.num_gauss_points,
            spatial_dim=3 if operands.is_planar else 6,
        )


class PCSKinematicsOperands(eqx.Module):
    """Runtime model data required by public PCS kinematics launchers.

    Attributes:
        is_planar: Select PlanarPCS or spatial PCS storage and kernels.
        num_segments: Number of constant-strain segments.
        num_dofs: Number of active generalized strains.
        block_dim: Preferred Warp block size.
        active_strain_indices: Active-coordinate index for each full strain row.
        active_strain_scales: Scale matching every active strain row.
        reference_strain: Model reference strain.
        segment_lengths: Physical segment lengths.
        segment_starts: Cumulative segment-start coordinates.
        base_pose: Planar base pose or spatial base transform.
        global_eps: Exponential-map threshold.
        tangent_eps: Tangent-map threshold.
    """

    is_planar: bool = eqx.field(static=True)
    num_segments: int = eqx.field(static=True)
    num_dofs: int = eqx.field(static=True)
    block_dim: int = eqx.field(static=True)
    active_strain_indices: Array
    active_strain_scales: Array
    reference_strain: Array
    segment_lengths: Array
    segment_starts: Array
    base_pose: Array
    global_eps: float
    tangent_eps: float

    @classmethod
    def from_model(cls, model: PCSOperandSource) -> PCSKinematicsOperands:
        """Create an allocation-free view of PlanarPCS or PCS model arrays.

        Args:
            model: Object satisfying :class:`PCSOperandSource`.

        Returns:
            Operand bundle referencing the model's existing JAX arrays.
        """

        base_pose = model.fixed_base_pose if model.is_planar else model.g0
        if base_pose is None:
            raise ValueError("Fixed PCS Warp operands require fixed_base_pose.")
        return cls(
            is_planar=model.is_planar,
            num_segments=model.num_segments,
            num_dofs=model.num_internal_dofs,
            block_dim=model.backend_params.warp_block_dim,
            active_strain_indices=model.active_strain_indices,
            active_strain_scales=model.active_strain_scales,
            reference_strain=model.xi_ref,
            segment_lengths=model.L,
            segment_starts=model.L_cum,
            base_pose=base_pose,
            global_eps=model.global_eps,
            tangent_eps=model.tangent_eps,
        )


class PCSFloatingKinematicsOperands(eqx.Module):
    """Evaluate PCS kinematics in the base frame before composing the world pose.

    The internal recurrence uses an identity mount. A separate kernel applies the
    floating base pose and adds the base velocity columns to the Jacobian.

    Attributes:
        is_planar: Whether the rod moves in the XY plane.
        num_base_coordinates: Number of configuration entries for the base.
        num_base_velocities: Number of base twist components.
        num_velocities: Total Jacobian width, including base velocities.
        base_relative_kinematics: Operands for the internal coordinates in the base frame.
    """

    is_planar: bool = eqx.field(static=True)
    num_base_coordinates: int = eqx.field(static=True)
    num_base_velocities: int = eqx.field(static=True)
    num_velocities: int = eqx.field(static=True)
    base_relative_kinematics: PCSKinematicsOperands

    @classmethod
    def from_model(cls, model: PCSOperandSource) -> PCSFloatingKinematicsOperands:
        """Build floating kinematics operands without copying model arrays.

        Args:
            model: Floating PlanarPCS or PCS model.

        Returns:
            Floating specialization with kinematics in the base frame.

        Raises:
            ValueError: If the supplied model is fixed-base.
        """
        if not model.floating_base:
            raise ValueError(
                "Floating PCS kinematics operands require a floating model."
            )
        fixed_base_model = model._fixed_base_robot_at_pose()
        return cls(
            is_planar=model.is_planar,
            num_base_coordinates=3 if model.is_planar else 7,
            num_base_velocities=3 if model.is_planar else 6,
            num_velocities=model.num_velocities,
            base_relative_kinematics=PCSKinematicsOperands.from_model(fixed_base_model),
        )


@dataclass(frozen=True)
class PCSKinematicsShapes:
    """Allocation contract for fused PCS pose/Jacobian execution.

    Attributes:
        batch_size: Number of independent environments.
        num_samples: Number of backbone samples per environment.
        num_segments: Number of constant-strain segments.
        num_dofs: Number of active generalized strains.
        spatial_dim: Three for PlanarPCS and six for spatial PCS.
        is_planar: Select planar or spatial output storage.
    """

    batch_size: int
    num_samples: int
    num_segments: int
    num_dofs: int
    spatial_dim: int
    is_planar: bool

    @classmethod
    def from_operands(
        cls,
        operands: PCSKinematicsOperands,
        *,
        batch_size: int,
        num_samples: int,
    ) -> PCSKinematicsShapes:
        """Construct kinematics shapes from runtime operands.

        Args:
            operands: Public PCS kinematics operand bundle.
            batch_size: Positive number of independent environments.
            num_samples: Positive number of samples per environment.

        Returns:
            Immutable kinematics workspace and output dimensions.

        Raises:
            TypeError: If either requested dimension is not an integer.
            ValueError: If either requested dimension is not positive.
        """

        for name, value in (("batch_size", batch_size), ("num_samples", num_samples)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
            if value < 1:
                raise ValueError(f"{name} must be positive.")
        return cls(
            batch_size=batch_size,
            num_samples=num_samples,
            num_segments=operands.num_segments,
            num_dofs=operands.num_dofs,
            spatial_dim=3 if operands.is_planar else 6,
            is_planar=operands.is_planar,
        )

    def workspace(self) -> dict[str, tuple[int, ...]]:
        """Return caller-owned fused segment-boundary workspace shapes.

        Returns:
            Mapping from fused launcher workspace names to array shapes.
        """

        pose_shape = (3,) if self.is_planar else (4, 4)
        return {
            "segment_strain": (
                self.batch_size,
                self.num_segments,
                self.spatial_dim,
            ),
            "segment_pose": (
                self.batch_size,
                self.num_segments + 1,
                *pose_shape,
            ),
            "segment_jacobian": (
                self.batch_size,
                self.num_segments + 1,
                self.spatial_dim,
                self.num_dofs,
            ),
        }

    def pose_workspace(self) -> dict[str, tuple[int, ...]]:
        """Return the reduced pose-only workspace shapes.

        Returns:
            Mapping containing only segment strains and boundary poses.
        """

        workspace = self.workspace()
        return {
            "segment_strain": workspace["segment_strain"],
            "segment_pose": workspace["segment_pose"],
        }

    def jacobian_workspace(self) -> dict[str, tuple[int, ...]]:
        """Return the Jacobian-only workspace shapes.

        Returns:
            Mapping containing the fused recurrence workspaces required to
            rotate body Jacobians into the inertial frame.
        """

        return self.workspace()

    def jvp_workspace(self) -> dict[str, tuple[int, ...]]:
        """Return caller-owned workspace for one Jacobian direction.

        Returns:
            Segment strains, boundary poses, and one spatial-vector JVP per
            environment and segment boundary.
        """

        workspace = self.pose_workspace()
        return {
            **workspace,
            "segment_twist": (
                self.batch_size,
                self.num_segments + 1,
                self.spatial_dim,
            ),
        }

    def vjp_workspace(self) -> dict[str, tuple[int, ...]]:
        """Return caller-owned workspace for a Jacobian-transpose product.

        Returns:
            Segment strains, boundary poses, and one spatial cotangent per
            environment and segment boundary.
        """

        workspace = self.pose_workspace()
        return {
            **workspace,
            "segment_wrench": (
                self.batch_size,
                self.num_segments + 1,
                self.spatial_dim,
            ),
        }

    def pose_output(self) -> tuple[int, ...]:
        """Return the native PlanarPCS or PCS pose output shape.

        Returns:
            Shape ``(E, N, 3)`` for PlanarPCS or ``(E, N, 4, 4)`` for PCS.
        """

        tail = (3,) if self.is_planar else (4, 4)
        return self.batch_size, self.num_samples, *tail

    def jacobian_output(self) -> tuple[int, ...]:
        """Return the inertial-frame Jacobian output shape.

        Returns:
            Shape ``(E, N, spatial_dim, num_dofs)``.
        """

        return (
            self.batch_size,
            self.num_samples,
            self.spatial_dim,
            self.num_dofs,
        )

    def twist_output(self) -> tuple[int, ...]:
        """Return the inertial-Jacobian JVP output shape.

        Returns:
            Shape ``(batch_size, num_samples, spatial_dim)``.
        """

        return self.batch_size, self.num_samples, self.spatial_dim

    def generalized_force_output(self) -> tuple[int, ...]:
        """Return the inertial-Jacobian VJP output shape.

        Returns:
            Shape ``(batch_size, num_dofs)``.
        """

        return self.batch_size, self.num_dofs


def dynamics_operands(model, device) -> PCSOperands | PCSFloatingOperands:
    """Prepare the native forward dynamics arrays for a PCS model.

    Args:
        model: Fixed or floating PlanarPCS or PCS model.
        device: Target Warp device. PCS stores the same arrays on CPU and CUDA.

    Returns:
        Native PCS operands in the model's coordinates.
    """
    return (PCSFloatingOperands if model.floating_base else PCSOperands).from_model(
        model
    )


def _spatial(values):
    """Embed planar components in spatial rows two through four.

    Args:
        values: Planar arrays with final dimension three.

    Returns:
        Array with zero entries for the omitted spatial components.
    """
    return np.pad(values, [(0, 0)] * (values.ndim - 1) + [(2, 1)])


def point_fractions(model):
    """Normalize quadrature and tip distances in each segment.

    Args:
        model: PCS model with segment lengths and quadrature nodes.

    Returns:
        Normalized quadrature and tip positions, one row per segment.
    """
    return np.asarray(model.dynamics_local_points) / np.asarray(model.L)[:, None]


def recorded_dynamics_operands(model, device) -> SpatialCellOperands:
    """Build the shared spatial recording operands from the PCS quadrature grid.

    Args:
        model: Planar or spatial PCS model with a fixed or floating base.
        device: Target Warp device. The constant strain grid is device independent.

    Returns:
        Spatial cell operands with one constant basis per active strain.
    """
    count, dofs = model.num_segments, model.num_internal_dofs
    lengths = np.asarray(model.L)
    points = point_fractions(model)
    cells = points.shape[1]
    indices = np.asarray(model.active_strain_indices)
    scales = np.asarray(model.active_strain_scales)
    reference = np.asarray(model.xi_ref).reshape(count, -1)
    # Spatial recording can reuse the existing device arrays. Only the
    # planar embedding needs a host copy to change the component layout.
    masses = model.weighted_inertias
    gravity = model.g if model.floating_base else model.gravity_base
    if model.is_planar:
        masses = np.asarray(masses)
        reference, gravity = _spatial(reference), _spatial(gravity)
        if masses.shape[-1] == 3:
            masses = _spatial(masses)
        else:
            full = masses.reshape(count, -1, 3, 3)
            masses = np.pad(full, ((0, 0), (0, 0), (2, 1), (2, 1))).reshape(
                count, -1, 36
            )

    # Pack active rows in spatial order, including segments without coordinates.
    active = indices >= 0
    width = max(1, int(active.sum(axis=1).max()))
    mapping = np.full((count, width), -1, dtype=np.int32)
    inverse = np.full((count, dofs), -1, dtype=np.int32)
    rows = np.full_like(mapping, -1)
    basis = np.zeros((count, width))
    segment, component = np.nonzero(active)
    local = (np.cumsum(active, axis=1) - 1)[active]
    mapping[segment, local] = indices[active]
    inverse[segment, indices[active]] = local
    rows[segment, local] = component + (2 if model.is_planar else 0)
    basis[segment, local] = scales[active]
    values = np.repeat(basis[:, None, :], cells, axis=1)
    strains = np.repeat(reference[:, None, :], cells, axis=1)
    # Recording embeds planar rods in SE(3), including all six base velocities.
    return SpatialCellOperands(
        floating=model.floating_base,
        num_segments=count,
        num_cells=cells,
        num_internal_dofs=dofs,
        num_velocities=dofs + (6 if model.floating_base else 0),
        max_dof=width,
        block_dim=1,
        segment_lengths=lengths,
        cell_widths=np.diff(points, axis=1, prepend=0.0),
        joint_local_to_global=np.full_like(mapping, -1),
        joint_global_to_local=np.full_like(inverse, -1),
        link_local_to_global=mapping,
        link_global_to_local=inverse,
        active_dofs_per_segment=model.active_dof_ends,
        joint_basis=np.zeros((count, 6, width)),
        joint_reference=np.zeros((count, 6)),
        link_basis_rows=rows,
        link_basis_z1_values=values,
        link_basis_z2_values=values,
        link_constant_strain=np.ones(count, dtype=np.int32),
        link_reference_z1=strains,
        link_reference_z2=strains,
        weighted_inertias=masses,
        gravity=gravity,
    )


def recorded_kinematics_operands(model) -> RodKinematicsOperands:
    """Represent the PCS basis as constant strain between retained nodes.

    Args:
        model: Fixed or floating PlanarPCS or PCS model.

    Returns:
        Spatial sampling constants with an order zero basis per active strain.
    """
    from ..rod.basis import BASIS_FAMILY_LEGENDRE

    base = np.eye(4)
    if not model.floating_base:
        if model.is_planar:
            angle, x, y = np.asarray(model.fixed_base_pose)
            c, s = np.cos(angle), np.sin(angle)
            base[:2, :2] = [[c, -s], [s, c]]
            base[:2, 3] = (x, y)
        else:
            base = np.asarray(model.g0)
    active = np.asarray(model.active_strain_indices) >= 0
    if model.is_planar:
        active = _spatial(active)
    grid = point_fractions(model)
    return RodKinematicsOperands(
        base_transform=base,
        integration_points=np.pad(grid, ((0, 0), (1, 0))),
        basis_type_index=np.full(model.num_segments, BASIS_FAMILY_LEGENDRE),
        basis_active_params=active,
        basis_order_params=np.zeros_like(active),
        # Both Magnus samples see exactly the same constant strain.
        magnus_points=(0.5, 0.5),
        scale_rotational_basis_by_length=model.scale_rotational_basis_by_length,
        global_eps=model.global_eps,
        tangent_eps=model.tangent_eps,
    )


__all__ = [
    "PCSFloatingKinematicsOperands",
    "PCSKinematicsOperands",
    "PCSKinematicsShapes",
    "PCSOperandSource",
    "PCSFloatingOperands",
    "PCSFloatingPipelineShapes",
    "PCSOperands",
    "PCSPipelineShapes",
    "dynamics_operands",
    "recorded_dynamics_operands",
    "recorded_kinematics_operands",
]

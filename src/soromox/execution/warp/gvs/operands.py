"""Explicit runtime data contract for the GVS Warp executor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import equinox as eqx
import jax.numpy as jnp
from jax import Array

from soromox.execution.types import GVSStrainOperands
from soromox.execution.warp.config import gvs_block_dim
from soromox.execution.warp.rod.operands import (
    PlanarCellOperands,
    RodKinematicsOperands,
    SpatialCellOperands,
)

from .planar import PlanarGVS


class GVSOperandSource(Protocol):
    """Structural source of precomputed GVS Warp operands.

    The protocol lists only data used by the executor. It deliberately avoids importing
    the concrete :class:`GVS` model and therefore keeps the execution package acyclic.

    Attributes:
        _uses_fixed_strain_basis: Whether the strain basis is independent of the
            configuration.
        num_segments: Number of joint and link pairs.
        floating_base: Whether the state includes a moving base.
        num_internal_dofs: Number of coordinates excluding the base.
        num_velocities: Total generalized velocity count.
        max_dof: Padded width of a local basis.
        max_num_integration_points: Maximum number of integration points per segment.
        B_Xs: Link basis sampled at integration points.
        xi_ref_Xs: Reference strain at integration points.
        inner_integration_weights: Weights for integration within each link.
        B_joint: Joint basis in local coordinates.
        xi_ref_joint: Reference joint strains.
        joint_local_to_global: Joint columns mapped to internal coordinates.
        joint_global_to_local: Internal coordinates mapped to joint columns.
        link_local_to_global: Link columns mapped to internal coordinates.
        link_global_to_local: Internal coordinates mapped to link columns.
        active_dofs_per_segment: Number of active coordinates per segment.
        scaled_B_Z1_values: Scaled link basis values at the first Magnus node.
        scaled_B_Z2_values: Scaled link basis values at the second Magnus node.
        link_basis_rows: Twist component associated with each local link column.
        xi_ref_Z1: Reference strain at the first Magnus node.
        xi_ref_Z2: Reference strain at the second Magnus node.
        segment_lengths: Physical lengths of the links.
        cell_widths: Normalized widths of the integration cells.
        weighted_inertias: Quadrature weighted inertias and any tip inertia.
        gravity_base: Gravity in mount axes.
        g: Gravity in world axes.
        g0: Mount transform in world coordinates.
        integration_points: Normalized integration locations per link.
        segment_end_positions: Cumulative distances to the ends of the links.
        basis_type_index: Basis family for each segment.
        basis_active_params: Active components of each basis.
        basis_order_params: Orders for the active basis components.
        scale_rotational_basis_by_length: Whether angular basis values are normalized by
            link length.
        Z1: First normalized Magnus node.
        Z2: Second normalized Magnus node.
        global_eps: Small angle threshold for the exponential map.
        tangent_eps: Small angle threshold for the tangent map.
    """

    def _warp_strain_operands(self) -> GVSStrainOperands:
        """Serialize strain functions without importing model classes here.

        Returns:
            Native descriptors with one padded row per segment.
        """
        ...

    _uses_fixed_strain_basis: bool
    num_segments: int
    floating_base: bool
    num_internal_dofs: int
    num_velocities: int
    max_dof: int
    max_num_integration_points: int
    B_Xs: Array
    xi_ref_Xs: Array
    inner_integration_weights: Array
    B_joint: Array
    xi_ref_joint: Array
    joint_local_to_global: Array
    joint_global_to_local: Array
    link_local_to_global: Array
    link_global_to_local: Array
    active_dofs_per_segment: Array
    scaled_B_Z1_values: Array
    scaled_B_Z2_values: Array
    link_basis_rows: Array
    xi_ref_Z1: Array
    xi_ref_Z2: Array
    segment_lengths: Array
    cell_widths: Array
    weighted_inertias: Array
    gravity_base: Array
    g: Array
    g0: Array
    integration_points: Array
    segment_end_positions: Array
    basis_type_index: Array
    basis_active_params: Array
    basis_order_params: Array
    scale_rotational_basis_by_length: bool
    Z1: float
    Z2: float
    global_eps: float
    tangent_eps: float


def _link_constant_strain(model: GVSOperandSource) -> Array:
    """Identify GVS segments with a spatially constant strain and tangent basis.

    Args:
        model: GVS model with one reference strain vector per segment.

    Returns:
        One INT32 flag per segment. Every active fixed basis row must have
        order zero. General strain fields use their own derivative kernels.
    """
    if not model._uses_fixed_strain_basis:
        return jnp.zeros(model.num_segments, dtype=jnp.int32)
    active = model.basis_active_params != 0
    return jnp.all(~active | (model.basis_order_params == 0), axis=1).astype(jnp.int32)


class GVSOperands(SpatialCellOperands):
    """Minimal shape-generic data passed to the GVS Warp executor.

    Static fields determine launch and output shapes and therefore participate
    in JAX/Warp compilation caching. Array fields remain runtime operands, so
    changing physical parameters does not generate new Warp source. The bundle
    contains no concrete model reference.

    External Warp-native integrations may use this object as the authoritative
    bridge from a Soromox :class:`GVS` model to the public GVS launch functions.
    Its JAX arrays include the per-segment integration flags. Obtain Warp views
    with :func:`warp.from_jax` once during solver construction, then retain the
    views and caller-owned output buffers for steady-state stepping.

    Attributes:
        floating: Whether the base moves.
        num_segments: Number of serial joint-link segments.
        num_cells: Integration cells per padded segment.
        num_internal_dofs: Number of joint and link coordinates.
        num_velocities: Total velocity width, including any base velocities.
        max_dof: Padded local coordinate width shared by joints and links.
        block_dim: Cooperative lanes used by the persistent chain launch.
        segment_lengths: Physical length of every segment.
        cell_widths: Width of every padded integration cell.
        joint_local_to_global: Padded joint-local to active-coordinate map.
        joint_global_to_local: Active-coordinate to joint-local map.
        link_local_to_global: Padded link-local to active-coordinate map.
        link_global_to_local: Active-coordinate to link-local map.
        active_dofs_per_segment: Cumulative active coordinate count after each
            segment.
        joint_basis: Flattened joint basis matrices.
        joint_reference: Reference joint strains.
        link_basis_rows: Spatial row occupied by every sparse basis column.
        link_basis_z1_values: Sparse link basis values at first Magnus nodes.
        link_basis_z2_values: Sparse link basis values at second Magnus nodes.
        link_constant_strain: Whether each link has spatially constant strain.
        link_reference_z1: Reference strains at first Magnus nodes.
        link_reference_z2: Reference strains at second Magnus nodes.
        weighted_inertias: Weighted diagonal inertia, or row-major full
            matrices with an additional unit-weight link-tip slot.
        gravity: Spatial gravity in world axes for floating bases and mount axes otherwise.
        strain_parameterization: Native GVS strain operands or None for a fixed basis.
    """

    strain_parameterization: GVSStrainOperands | None = None

    @classmethod
    def from_model(cls, model: GVSOperandSource, *, block_dim: int) -> GVSOperands:
        """Build an operand view over a precomputed GVS-compatible model.

        Args:
            model: Object satisfying :class:`GVSOperandSource`.
            block_dim: Cooperative threads per persistent chain block, or one
                lane for Warp CPU execution.

        Returns:
            Model arrays and the per-segment integration flags.
        """
        return cls(
            floating=model.floating_base,
            num_segments=model.num_segments,
            num_cells=model.max_num_integration_points - 1,
            num_internal_dofs=model.num_internal_dofs,
            num_velocities=model.num_velocities,
            max_dof=model.max_dof,
            block_dim=block_dim,
            segment_lengths=model.segment_lengths,
            cell_widths=model.cell_widths,
            joint_local_to_global=model.joint_local_to_global,
            joint_global_to_local=model.joint_global_to_local,
            link_local_to_global=model.link_local_to_global,
            link_global_to_local=model.link_global_to_local,
            active_dofs_per_segment=model.active_dofs_per_segment,
            joint_basis=model.B_joint,
            joint_reference=model.xi_ref_joint,
            link_basis_rows=model.link_basis_rows,
            link_basis_z1_values=model.scaled_B_Z1_values,
            link_basis_z2_values=model.scaled_B_Z2_values,
            link_constant_strain=_link_constant_strain(model),
            link_reference_z1=model.xi_ref_Z1,
            link_reference_z2=model.xi_ref_Z2,
            weighted_inertias=model.weighted_inertias,
            gravity=model.g if model.floating_base else model.gravity_base,
            strain_parameterization=None
            if model._uses_fixed_strain_basis
            else GVSStrainOperands.from_model(model),
        )


@dataclass(frozen=True)
class GVSPipelineShapes:
    """Describe every array shape in the public GVS Warp pipeline.

    External integrators can construct this object once for their fixed batch
    size, allocate Warp arrays for each returned output mapping, and reuse those
    buffers for every step and CUDA graph replay. The joint and cell stages
    operate on internal coordinates. Chain outputs include all velocities,
    including the six root velocities of a floating base.

    Attributes:
        batch_size: Number of independent environments.
        num_segments: Number of serial joint-link segments.
        num_velocities: Number of generalized velocities, including any base motion.
        max_dof: Padded local coordinate width.
        num_cells: Integration cells per segment.
    """

    batch_size: int
    num_segments: int
    num_velocities: int
    max_dof: int
    num_cells: int

    @classmethod
    def from_operands(
        cls, operands: GVSOperands, *, batch_size: int
    ) -> GVSPipelineShapes:
        """Construct pipeline shapes from public runtime operands.

        Args:
            operands: Runtime dimensions and model data prepared by
                :meth:`GVSOperands.from_model`.
            batch_size: Positive number of independent environments.

        Returns:
            Immutable collection of pipeline dimensions and output mappings.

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
            num_velocities=operands.num_velocities,
            max_dof=operands.max_dof,
            num_cells=operands.num_cells,
        )

    @property
    def local_state(self) -> tuple[int, int]:
        """Return the shape of padded link-state workspace arrays.

        Returns:
            Shape ``(batch_size * num_segments, max_dof)`` used by ``q_link``
            and ``v_link``.
        """

        return self.batch_size * self.num_segments, self.max_dof

    def joint_outputs(self) -> dict[str, tuple[int, ...]]:
        """Return output shapes for a joint-terms launch.

        Returns:
            Mapping from public joint output argument names to array shapes.
        """

        rows = self.batch_size * self.num_segments * 6
        return {
            "adjoint": (rows, 6),
            "adjoint_dot": (rows, 6),
            "tangent_local": (rows, self.max_dof),
            "tangent_dot_v": (rows, 1),
            "joint_velocity": (rows, 1),
        }

    def cell_outputs(self) -> dict[str, tuple[int, ...]]:
        """Return output shapes for a link-cell terms launch.

        Returns:
            Mapping from public cell output argument names to array shapes.
        """

        return cell_output_shapes(
            self.batch_size, self.num_segments, self.num_cells, self.max_dof
        )

    def chain_outputs(self) -> dict[str, tuple[int, ...]]:
        """Return scratch and final output shapes for a persistent-chain launch.

        Returns:
            Mapping from public persistent-chain output argument names to array
            shapes: three wrench histories followed by ``inertia``,
            ``coriolis_v`` and ``gravity_force``.
        """

        rows = self.batch_size * 6
        history_rows = rows * (self.num_segments * (self.num_cells + 1) + 1)
        return {
            "mass_wrenches": (history_rows, self.num_velocities),
            "velocity_wrenches": (history_rows, 1),
            "gravity_wrenches": (history_rows, 1),
            "inertia": (self.batch_size, self.num_velocities, self.num_velocities),
            "coriolis_v": (self.batch_size, self.num_velocities),
            "gravity_force": (self.batch_size, self.num_velocities),
        }


def cell_output_shapes(
    batch_size: int, num_segments: int, num_cells: int, max_dof: int
) -> dict[str, tuple[int, ...]]:
    """Size the local cell maps shared by kinematics and dynamics.

    Args:
        batch_size: Number of independent rods.
        num_segments: Segments per rod.
        num_cells: Integration cells per segment.
        max_dof: Padded local coordinate width.

    Returns:
        Output shapes for the five spatial cell quantities.
    """
    rows = batch_size * num_segments * num_cells * 6
    return {
        "adjoint": (rows, 6),
        "tangent_local": (rows, max_dof),
        "link_velocity": (rows, 1),
        "step_velocity": (rows, 1),
        "tangent_velocity_dot": (rows, 1),
    }


class GVSKinematicsOperands(eqx.Module):
    """Runtime model data required by public GVS kinematics launchers.

    Static dimensions determine output and workspace shapes. Array fields are
    runtime operands so physical parameters and configurations remain reusable
    with compiled Warp kernels and captured CUDA graphs.

    Attributes:
        num_segments: Number of serial joint-link segments.
        num_dofs: Number of active generalized coordinates.
        max_dof: Padded local coordinate width.
        num_cells: Padded integration cells per segment.
        block_dim: Preferred cooperative block size.
        scale_rotational_basis_by_length: Whether angular basis rows are scaled.
        base_transform: Absolute robot base transform.
        joint_basis: Padded joint basis matrices.
        joint_reference: Reference joint strains.
        joint_local_to_global: Joint-local to active-coordinate map.
        joint_global_to_local: Active-coordinate to joint-local map.
        link_local_to_global: Link-local to active-coordinate map.
        link_global_to_local: Active-coordinate to link-local map.
        link_basis_z1_values: Sparse full-cell basis at first Magnus nodes.
        link_basis_z2_values: Sparse full-cell basis at second Magnus nodes.
        link_basis_rows: Spatial row occupied by every local basis column.
        link_constant_strain: Whether each link has spatially constant strain.
        link_reference_z1: Reference strain at first Magnus nodes.
        link_reference_z2: Reference strain at second Magnus nodes.
        segment_lengths: Physical link lengths.
        segment_starts: Cumulative link-start coordinates.
        integration_points: Normalized cell-boundary coordinates.
        cell_widths: Normalized full-cell widths.
        basis_type_index: Basis-family index for every segment.
        basis_active_params: Per-row basis activation parameters.
        basis_order_params: Per-row basis-order parameters.
        magnus_points: Normalized two-point Magnus quadrature coordinates.
        global_eps: Exponential-map threshold.
        tangent_eps: Tangent-map threshold.
        strain_parameterization: Strain descriptors, or None for a fixed basis.
    """

    num_segments: int = eqx.field(static=True)
    num_dofs: int = eqx.field(static=True)
    max_dof: int = eqx.field(static=True)
    num_cells: int = eqx.field(static=True)
    block_dim: int = eqx.field(static=True)
    scale_rotational_basis_by_length: bool = eqx.field(static=True)
    base_transform: Array
    joint_basis: Array
    joint_reference: Array
    joint_local_to_global: Array
    joint_global_to_local: Array
    link_local_to_global: Array
    link_global_to_local: Array
    link_basis_z1_values: Array
    link_basis_z2_values: Array
    link_basis_rows: Array
    link_constant_strain: Array
    link_reference_z1: Array
    link_reference_z2: Array
    segment_lengths: Array
    segment_starts: Array
    integration_points: Array
    cell_widths: Array
    basis_type_index: Array
    basis_active_params: Array
    basis_order_params: Array
    magnus_points: Array
    global_eps: float
    tangent_eps: float

    strain_parameterization: GVSStrainOperands | None = None

    @classmethod
    def from_model(
        cls, model: GVSOperandSource, *, block_dim: int
    ) -> GVSKinematicsOperands:
        """Create an allocation-free view of a GVS model's kinematics arrays.

        Args:
            model: Object satisfying :class:`GVSOperandSource`.
            block_dim: Cooperative lanes per environment, or one on Warp CPU.

        Returns:
            Operand bundle referencing the model's existing JAX arrays.
        """
        return cls(
            strain_parameterization=None
            if model._uses_fixed_strain_basis
            else GVSStrainOperands.from_model(model),
            num_segments=model.num_segments,
            num_dofs=model.num_internal_dofs,
            max_dof=model.max_dof,
            num_cells=model.max_num_integration_points - 1,
            block_dim=block_dim,
            scale_rotational_basis_by_length=model.scale_rotational_basis_by_length,
            base_transform=model.g0,
            joint_basis=model.B_joint,
            joint_reference=model.xi_ref_joint,
            joint_local_to_global=model.joint_local_to_global,
            joint_global_to_local=model.joint_global_to_local,
            link_local_to_global=model.link_local_to_global,
            link_global_to_local=model.link_global_to_local,
            link_basis_z1_values=model.scaled_B_Z1_values,
            link_basis_z2_values=model.scaled_B_Z2_values,
            link_basis_rows=model.link_basis_rows,
            link_constant_strain=_link_constant_strain(model),
            link_reference_z1=model.xi_ref_Z1,
            link_reference_z2=model.xi_ref_Z2,
            segment_lengths=model.segment_lengths,
            segment_starts=model.segment_end_positions,
            integration_points=model.integration_points,
            cell_widths=model.cell_widths,
            basis_type_index=model.basis_type_index,
            basis_active_params=model.basis_active_params,
            basis_order_params=model.basis_order_params,
            magnus_points=jnp.asarray([model.Z1, model.Z2]),
            global_eps=model.global_eps,
            tangent_eps=model.tangent_eps,
        )


class GVSFloatingKinematicsOperands(eqx.Module):
    """Evaluate GVS kinematics in the base frame before composing the world pose.

    The internal recurrence uses an identity mount. A separate kernel applies the
    floating base pose and adds the base velocity columns to the Jacobian.

    Attributes:
        num_base_coordinates: Number of configuration entries for the base.
        num_base_velocities: Number of base twist components.
        num_velocities: Total Jacobian width, including base velocities.
        base_relative_kinematics: Operands for the internal coordinates in the base frame.
    """

    num_base_coordinates: int = eqx.field(static=True)
    num_base_velocities: int = eqx.field(static=True)
    num_velocities: int = eqx.field(static=True)
    base_relative_kinematics: GVSKinematicsOperands

    @classmethod
    def from_model(
        cls, model: GVSOperandSource, *, block_dim: int
    ) -> GVSFloatingKinematicsOperands:
        """Prepare base frame kinematics for a floating GVS model.

        Args:
            model: Floating GVS model.
            block_dim: Cooperative lanes per environment, or one on Warp CPU.

        Returns:
            Floating specialization referencing the model's existing arrays.

        Raises:
            ValueError: If the supplied model is fixed-base.
        """
        if not model.floating_base:
            raise ValueError(
                "Floating GVS kinematics operands require a floating model."
            )
        fixed_base_model = model._fixed_base_robot_at_pose()
        return cls(
            num_base_coordinates=7,
            num_base_velocities=6,
            num_velocities=model.num_velocities,
            base_relative_kinematics=GVSKinematicsOperands.from_model(
                fixed_base_model, block_dim=block_dim
            ),
        )


@dataclass(frozen=True)
class GVSKinematicsShapes:
    """Allocation contract for fused GVS pose/Jacobian execution.

    Attributes:
        batch_size: Number of independent environments.
        num_samples: Number of backbone samples per environment.
        num_segments: Number of serial joint-link segments.
        num_cells: Padded integration cells per segment.
        num_dofs: Number of active generalized coordinates.
    """

    batch_size: int
    num_samples: int
    num_segments: int
    num_cells: int
    num_dofs: int

    @classmethod
    def from_operands(
        cls,
        operands: GVSKinematicsOperands,
        *,
        batch_size: int,
        num_samples: int,
    ) -> GVSKinematicsShapes:
        """Construct kinematics shapes from runtime operands.

        Args:
            operands: Public GVS kinematics operand bundle.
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
            num_cells=operands.num_cells,
            num_dofs=operands.num_dofs,
        )

    def workspace(self) -> dict[str, tuple[int, ...]]:
        """Return caller-owned fused cell-boundary workspace shapes.

        Returns:
            Mapping from fused launcher workspace names to array shapes.
        """

        node_count = self.batch_size * self.num_segments * (self.num_cells + 1)
        return {
            "node_pose": (node_count * 4, 4),
            "node_jacobian": (node_count * 6, self.num_dofs),
        }

    def pose_workspace(self) -> dict[str, tuple[int, ...]]:
        """Return the reduced pose-only workspace shapes.

        Returns:
            Mapping containing only the flattened node-pose workspace.
        """

        return {"node_pose": self.workspace()["node_pose"]}

    def jvp_workspace(self) -> dict[str, tuple[int, ...]]:
        """Return caller-owned workspace for one Jacobian direction.

        Returns:
            Node poses and one six-vector node twist per environment and node.
        """

        node_count = self.batch_size * self.num_segments * (self.num_cells + 1)
        return {
            "node_pose": self.workspace()["node_pose"],
            "node_twist": (node_count, 6),
        }

    def vjp_workspace(self) -> dict[str, tuple[int, ...]]:
        """Return caller-owned workspace for a Jacobian-transpose product.

        Returns:
            Node poses, one six-vector cotangent per node, and one six-vector
            cooperative edge scratch per environment.
        """

        node_count = self.batch_size * self.num_segments * (self.num_cells + 1)
        return {
            "node_pose": self.workspace()["node_pose"],
            "node_wrench": (node_count, 6),
            "edge_wrench": (self.batch_size, 6),
        }

    def pose_output(self) -> tuple[int, ...]:
        """Return the native GVS pose output shape.

        Returns:
            Shape ``(batch_size, num_samples, 4, 4)``.
        """

        return self.batch_size, self.num_samples, 4, 4

    def jacobian_output(self) -> tuple[int, ...]:
        """Return the native GVS inertial-Jacobian output shape.

        Returns:
            Shape ``(batch_size, num_samples, 6, num_dofs)``.
        """

        return self.batch_size, self.num_samples, 6, self.num_dofs

    def twist_output(self) -> tuple[int, ...]:
        """Return the inertial-Jacobian JVP output shape.

        Returns:
            Shape ``(batch_size, num_samples, 6)``.
        """

        return self.batch_size, self.num_samples, 6

    def generalized_force_output(self) -> tuple[int, ...]:
        """Return the inertial-Jacobian VJP output shape.

        Returns:
            Shape ``(batch_size, num_dofs)``.
        """

        return self.batch_size, self.num_dofs


def planar_operands(source: GVSOperands) -> PlanarCellOperands:
    """Project a validated XY model onto the (wz, vx, vy) twist components.

    Args:
        source: Spatial GVS operands validated for motion in the XY plane.

    Returns:
        Planar cell operands with in-plane gravity, inertias and basis rows.
    """
    inertia = source.weighted_inertias
    if inertia.shape[-1] == 36:
        matrix = inertia.reshape(*inertia.shape[:-1], 6, 6)
        inertia = matrix[..., 2:5, 2:5].reshape(*inertia.shape[:-1], 9)
    else:
        inertia = inertia[..., 2:5]
    rows = jnp.where(source.link_local_to_global >= 0, source.link_basis_rows - 2, -1)
    return PlanarCellOperands(
        floating=source.floating,
        num_segments=source.num_segments,
        num_cells=source.num_cells,
        num_internal_dofs=source.num_internal_dofs,
        num_velocities=source.num_internal_dofs + 3 * int(source.floating),
        max_dof=source.max_dof,
        block_dim=source.block_dim,
        segment_lengths=source.segment_lengths,
        cell_widths=source.cell_widths,
        joint_local_to_global=source.joint_local_to_global,
        joint_global_to_local=source.joint_global_to_local,
        link_local_to_global=source.link_local_to_global,
        link_global_to_local=source.link_global_to_local,
        active_dofs_per_segment=source.active_dofs_per_segment,
        joint_basis=source.joint_basis[:, 2:5, :],
        joint_reference=source.joint_reference[..., 2:5],
        link_basis_rows=rows,
        link_basis_z1_values=source.link_basis_z1_values,
        link_basis_z2_values=source.link_basis_z2_values,
        link_constant_strain=source.link_constant_strain,
        link_reference_z1=source.link_reference_z1[..., 2:5],
        link_reference_z2=source.link_reference_z2[..., 2:5],
        weighted_inertias=inertia,
        gravity=source.gravity[2:5],
    )


def dynamics_operands(model, device) -> GVSOperands | PlanarCellOperands:
    """Prepare GVS dynamics operands for either base type.

    Args:
        model: GVS model.
        device: Target Warp device.

    Returns:
        Runtime model operands with a device-specific lane count.
    """
    source = recorded_dynamics_operands(model, device)
    return planar_operands(source) if isinstance(model, PlanarGVS) else source


def recorded_dynamics_operands(model, device) -> GVSOperands:
    """Prepare the same GVS geometry and strain fields as the forward sweep.

    Args:
        model: Fixed or floating GVS model.
        device: Target Warp device.

    Returns:
        Spatial dynamics operands with the model's strain parameterization.
    """
    block_dim = gvs_block_dim(model.num_velocities, gpu=device.is_cuda)
    source = model.spatial if isinstance(model, PlanarGVS) else model
    return GVSOperands.from_model(source, block_dim=block_dim)


def recorded_kinematics_operands(model) -> RodKinematicsOperands:
    """Prepare the relative sampling frame and the GVS basis.

    Args:
        model: Fixed or floating GVS model.

    Returns:
        Spatial sampling constants for the recorded segment grid.
    """
    operands = (
        GVSFloatingKinematicsOperands.from_model(
            model, block_dim=1
        ).base_relative_kinematics
        if model.floating_base
        else GVSKinematicsOperands.from_model(model, block_dim=1)
    )
    return RodKinematicsOperands(
        base_transform=operands.base_transform,
        integration_points=operands.integration_points,
        basis_type_index=operands.basis_type_index,
        basis_active_params=operands.basis_active_params,
        basis_order_params=operands.basis_order_params,
        magnus_points=operands.magnus_points,
        scale_rotational_basis_by_length=operands.scale_rotational_basis_by_length,
        global_eps=operands.global_eps,
        tangent_eps=operands.tangent_eps,
    )


__all__ = [
    "GVSFloatingKinematicsOperands",
    "GVSKinematicsOperands",
    "GVSKinematicsShapes",
    "GVSOperandSource",
    "GVSOperands",
    "GVSPipelineShapes",
    "dynamics_operands",
    "recorded_dynamics_operands",
    "recorded_kinematics_operands",
]

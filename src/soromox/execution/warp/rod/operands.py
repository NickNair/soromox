"""Rod arrays shared by the forward and derivative Warp paths."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import equinox as eqx
from jax import Array
from numpy.typing import ArrayLike

if TYPE_CHECKING:
    import warp as wp


@dataclass(frozen=True, slots=True)
class PlanarPointOperands:
    """Device arrays for the constant-strain SE(2) recurrence.

    Each segment has one strain sample in angular, x, y order. Indices cover
    each internal velocity column exactly once, starting at 3 for a floating
    base and 0 otherwise. Inactive components use -1. Points include the segment tip.
    Gravity uses world axes for floating rods and mount axes for fixed rods.
    """

    num_velocities: int
    floating: bool
    indices: wp.array2d[wp.int32]
    scales: wp.array2d[wp.float64]
    reference: wp.array[wp.vec3d]
    points: wp.array2d[wp.float64]
    masses: wp.array2d[wp.mat33d]
    gravity: wp.array[wp.vec3d]
    eps: wp.array[wp.float64]


@dataclass(frozen=True, slots=True)
class SpatialPointOperands:
    """Device arrays shared by spatial PCS forward dynamics and its point JVP.

    Indices cover each internal velocity column exactly once, starting at 0
    for either base. Inactive components use -1. Floating configurations have
    seven base entries and velocities have six. Each segment's last point is its
    tip, with an optional inertia. Mass rows hold six diagonal or 36 dense
    entries. Distances are measured in metres from the segment entrance.
    """

    num_velocities: int
    floating: bool
    indices: wp.array2d[wp.int32]
    scales: wp.array2d[wp.float64]
    reference: wp.array2d[wp.float64]
    points: wp.array2d[wp.float64]
    masses: wp.array2d[wp.float64]
    gravity: wp.array[wp.float64]


@dataclass(frozen=True, slots=True)
class PlanarCellOperands:
    """Sampled affine SE(2) strain field for ordered GVS cells.

    Sample each cell at fractions ``0.5 ± sqrt(3)/6`` of its length, in order
    from base to tip. The strain is the reference plus the basis applied to
    the internal coordinates. Columns may span several cells. Use zero
    inertia for an interval that only transports motion.

    Attributes:
        num_velocities: Total velocity count, including any base coordinates.
        floating: Whether angle and world x and y precede the internal coordinates.
        lengths: Physical cell lengths in metres, shape (cells,).
        reference: Reference strains in angular, x, y order, shape (cells, 2).
        basis: Strain columns at each sample, shape (cells, 2, internal DOFs).
        weighted_inertias: Inertia at each cell exit, including quadrature
            weights, with three diagonal or nine row-major entries per row.
        gravity: One gravity vector in world axes for a floating base, or
            mount axes for a fixed base.
    """

    num_velocities: int
    floating: bool
    lengths: wp.array[wp.float64]
    reference: wp.array2d[wp.vec3d]
    basis: wp.array3d[wp.vec3d]
    weighted_inertias: wp.array2d[wp.float64]
    gravity: wp.array[wp.vec3d]


class SpatialCellOperands(eqx.Module):
    """SE(3) cells and joints for a fixed base with gravity in the mount frame."""

    num_segments: int = eqx.field(static=True)
    num_cells: int = eqx.field(static=True)
    num_dofs: int = eqx.field(static=True)
    max_dof: int = eqx.field(static=True)
    block_dim: int = eqx.field(static=True)

    segment_lengths: Array
    cell_widths: Array

    joint_local_to_global: Array
    joint_global_to_local: Array
    link_local_to_global: Array
    link_global_to_local: Array
    active_dofs_per_segment: Array

    joint_basis: Array
    joint_reference: Array
    link_basis_rows: Array
    link_basis_z1_values: Array
    link_basis_z2_values: Array
    link_constant_strain: Array
    link_reference_z1: Array
    link_reference_z2: Array

    weighted_inertias: Array
    gravity_base: Array


class FloatingSpatialCellOperands(eqx.Module):
    """SE(3) cells and joints with floating base velocities and world gravity."""

    num_segments: int = eqx.field(static=True)
    num_cells: int = eqx.field(static=True)
    num_internal_dofs: int = eqx.field(static=True)
    num_velocities: int = eqx.field(static=True)
    max_dof: int = eqx.field(static=True)
    block_dim: int = eqx.field(static=True)

    segment_lengths: Array
    cell_widths: Array

    joint_local_to_global: Array
    joint_global_to_local: Array
    link_local_to_global: Array
    link_global_to_local: Array
    active_dofs_per_segment: Array

    joint_basis: Array
    joint_reference: Array
    link_basis_rows: Array
    link_basis_z1_values: Array
    link_basis_z2_values: Array
    link_constant_strain: Array
    link_reference_z1: Array
    link_reference_z2: Array

    weighted_inertias: Array
    gravity_world: Array


@dataclass(frozen=True, slots=True)
class RodKinematicsOperands:
    """Model constants for sampling a recorded spatial rod.

    Attributes:
        base_transform: Initial homogeneous transform in the sampling frame.
        integration_points: Normalized cell boundaries per segment, including zero.
        basis_type_index: Basis family identifier for each segment.
        basis_active_params: Active basis rows for each segment.
        basis_order_params: Polynomial or harmonic order for each strain row.
        magnus_points: Two normalized quadrature locations within a cell.
        scale_rotational_basis_by_length: Whether to divide angular basis values by segment length.
        global_eps: Threshold for the exponential map near zero rotation.
        tangent_eps: Threshold for the tangent operator near zero rotation.
    """

    base_transform: ArrayLike
    integration_points: ArrayLike
    basis_type_index: ArrayLike
    basis_active_params: ArrayLike
    basis_order_params: ArrayLike
    magnus_points: ArrayLike
    scale_rotational_basis_by_length: bool
    global_eps: float
    tangent_eps: float

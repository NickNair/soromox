"""Prepare planar and spatial rod cell data for dynamics, kinematics and derivatives."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import warp as wp

from ...common.buffers import array
from ..operands import PlanarCellOperands, SpatialCellOperands
from .topology import active_nodes, coordinate_maps


@wp.struct
class PlanarCellData:
    """Packed joints and cells shared by planar dynamics and its derivatives.

    Attributes:
        floating: Whether the first three coordinates describe base motion.
        sources: Original chain node and inertia index for each packed node.
        columns: State column for each local basis vector at each node.
        ranges: First node, node count and local column per internal coordinate.
        lengths: Physical cell lengths or unit scale for integrated joint twists.
        reference: Reference strains at the two Gauss samples of each node.
        basis: Planar basis vectors by node, sample and local column.
        weighted_inertias: Diagonal or flattened full inertia at each exit.
        gravity: Gravity in world axes for a floating base or mount axes otherwise.
    """

    floating: bool
    sources: wp.array[wp.vec2i]
    columns: wp.array2d[wp.int32]
    ranges: wp.array[wp.vec3i]
    lengths: wp.array[wp.float64]
    reference: wp.array2d[wp.vec3d]
    basis: wp.array3d[wp.vec3d]
    weighted_inertias: wp.array2d[wp.float64]
    gravity: wp.array[wp.vec3d]


def planar_cell_data(op, device):
    """Pack the shared joint and link layout into planar node arrays.

    Args:
        op: Planar cell operands in segment order.
        device: Target Warp device.

    Returns:
        Complete node arrays and coordinate ranges through the tip.
    """
    data = PlanarCellData()
    data.floating = op.floating
    segments, cells, width = op.num_segments, op.num_cells, op.max_dof
    internal = op.num_internal_dofs
    joints, links = coordinate_maps(op, planar=True)

    def field(name, shape, *, index=False):
        """Validate a field before packing the node arrays.

        Args:
            name: Attribute to read from the cell operands.
            shape: Required dimensions before padding.
            index: Require integer values for a column or component map.

        Returns:
            The validated field as a NumPy array.
        """
        values = np.asarray(getattr(op, name))
        if values.shape != shape or (index and values.dtype.kind not in "iu"):
            raise ValueError(f"Expected {name} with shape {shape}")
        return values

    lengths = field("segment_lengths", (segments,))
    widths = field("cell_widths", (segments, cells))
    if not (np.isfinite(lengths) & (lengths > 0)).all():
        raise ValueError("Segment lengths must be finite and positive")
    if np.any(widths < 0) or not np.allclose(widths.sum(axis=1), 1.0):
        raise ValueError(
            "Normalized cell_widths must be nonnegative and sum to one per segment"
        )
    masses = np.asarray(op.weighted_inertias, dtype=np.float64)
    if (
        masses.ndim != 3
        or masses.shape[0] != segments
        or not 1 <= masses.shape[1] <= cells
        or masses.shape[2] not in (3, 9)
    ):
        raise ValueError(
            "Expected weighted_inertias with shape (segments, points, 3 or 9)"
        )
    points = masses.shape[1]

    # The joint exponential is exactly the constant sample rule with unit
    # scale. Its twist is already integrated and carries no inertia.
    stride = cells + 1
    distances = np.ones((segments, stride))
    distances[:, 1:] = lengths[:, None] * widths
    reference = np.empty((segments, stride, 2, 3))
    reference[:, 0] = field("joint_reference", (segments, 3))[:, None]
    reference[:, 1:, 0] = field("link_reference_z1", (segments, cells, 3))
    reference[:, 1:, 1] = field("link_reference_z2", (segments, cells, 3))
    basis = np.empty((segments, stride, 2, width, 3))
    basis[:, 0] = field("joint_basis", (segments, 3, width)).transpose(0, 2, 1)[:, None]
    components = None
    if op.link_basis_rows is not None:
        rows = field("link_basis_rows", (segments, width), index=True)
        if ((rows < 0) | (rows >= 3))[links >= 0].any():
            raise ValueError(
                "Active link_basis_rows must index a planar strain component"
            )
        components = rows[:, None, :, None] == np.arange(3)
    for sample, name in enumerate(("link_basis_z1_values", "link_basis_z2_values")):
        if components is None:
            basis[:, 1:, sample] = field(name, (segments, cells, width, 3))
        else:
            values = field(name, (segments, cells, width))
            basis[:, 1:, sample] = values[..., None] * components
    constant = field("link_constant_strain", (segments,)).astype(bool)
    reference[constant, 1:, 1] = reference[constant, 1:, 0]
    basis[constant, 1:, 1] = basis[constant, 1:, 0]

    columns = np.empty((segments, stride, width), dtype=np.int32)
    columns[:, 0] = joints
    columns[:, 1:] = links[:, None]
    # Bind padded columns to a valid index with a zero basis. This keeps
    # the inner sampling loop independent of padding and base type.
    padding = columns < 0
    basis.transpose(0, 1, 3, 2, 4)[padding] = 0.0
    columns += 3 if op.floating else 0
    columns[padding] = 0

    # Pack the active chain once so the device walks consecutive nodes.
    # A zero inertia transports motion through a joint or a massless cell.
    active, items = np.asarray(active_nodes(op, points, include_tail=True)).T
    data.sources = wp.array(
        np.column_stack((active, items)), dtype=wp.vec2i, device=device
    )
    inertias = np.zeros((len(active), masses.shape[-1]))
    inertias[items >= 0] = masses.reshape(-1, masses.shape[-1])[items[items >= 0]]
    # Sampling needs the full link even when dynamics skips its massless tail.
    ranges = np.empty((internal, 3), dtype=np.int32)
    indices = np.stack((joints, links), axis=1)
    segment, link, local = np.nonzero(indices >= 0)
    starts = np.searchsorted(active, segment * stride + link)
    ranges[indices[segment, link, local]] = np.column_stack(
        (starts, np.where(link, cells, 1), local)
    )
    nodes = segments * stride
    data.ranges = wp.array(ranges, dtype=wp.vec3i, device=device)
    data.columns = array(columns.reshape(nodes, width)[active], device)
    data.lengths = array(distances.ravel()[active], device)
    data.reference = wp.array(
        reference.reshape(nodes, 2, 3)[active], dtype=wp.vec3d, device=device
    )
    data.basis = wp.array(
        basis.reshape(nodes, 2, width, 3)[active], dtype=wp.vec3d, device=device
    )
    data.gravity = wp.array(field("gravity", (3,))[None], dtype=wp.vec3d, device=device)
    data.weighted_inertias = array(inertias, device)
    return data


class SpatialCellGeometry:
    """Bind spatial link and joint data for a dynamics or kinematics plan.

    Forward kernels index the internal state. Derivative kernels index the
    full state, so the floating offsets are applied only to their own maps.
    """

    def __init__(self, op, device):
        """Bind the joint maps, reference strains and basis samples.

        Args:
            op: Spatial segment and cell operands in chain order.
            device: Warp device that owns the arrays.
        """
        self.operands = op
        self.device = device
        segments, cells, width = op.num_segments, op.num_cells, op.max_dof
        items = segments * cells
        self.joint_local_to_global = array(op.joint_local_to_global, device)
        self.link_local_to_global = array(op.link_local_to_global, device)
        self.joint_global_to_local = array(op.joint_global_to_local, device)
        self.link_global_to_local = array(op.link_global_to_local, device)
        self.joint_basis = array(
            np.asarray(op.joint_basis).reshape(segments * 6, width), device
        )
        self.joint_reference = array(
            np.asarray(op.joint_reference).reshape(segments, 6), device
        )
        self.link_reference_z1 = array(
            np.asarray(op.link_reference_z1).reshape(items, 6), device
        )
        self.link_reference_z2 = array(
            np.asarray(op.link_reference_z2).reshape(items, 6), device
        )
        self.segment_lengths = array(op.segment_lengths, device)
        self.cell_widths = array(np.asarray(op.cell_widths).reshape(items), device)
        self.num_cells = array([cells], device)
        self.link_constant_strain = array(op.link_constant_strain, device)
        self.link_basis_rows = (
            None if op.link_basis_rows is None else array(op.link_basis_rows, device)
        )
        if getattr(op, "strain_parameterization", None) is not None:
            # Nonlinear fields bind their own native strain descriptors.
            return
        if self.link_basis_rows is None:
            shape = (segments, cells, width, 6)
            if any(
                np.shape(b) != shape
                for b in (op.link_basis_z1_values, op.link_basis_z2_values)
            ):
                raise ValueError(
                    f"Expected dense spatial basis samples with shape {shape}"
                )
            packed = (items * width, 6)
        else:
            packed = (items, width)
        self.link_basis_z1_values = array(
            np.asarray(op.link_basis_z1_values).reshape(packed), device
        )
        self.link_basis_z2_values = array(
            np.asarray(op.link_basis_z2_values).reshape(packed), device
        )


class SpatialCellData(SpatialCellGeometry):
    """Shared spatial dynamics arrays with lazily prepared derivative maps."""

    def __init__(self, op, device):
        """Add the physical arrays used by dynamics to the cell geometry.

        Args:
            op: Spatial cell operands including sectional inertias and gravity.
            device: Warp device that owns the arrays.
        """
        super().__init__(op, device)
        masses = np.asarray(op.weighted_inertias)
        self.weighted_inertias = array(masses.reshape(-1, masses.shape[-1]), device)
        self.gravity = array(op.gravity, device)
        self.active_dofs = array(op.active_dofs_per_segment, device)
        self.block_dim = array([op.block_dim], device)

    @cached_property
    def derivative_maps(self):
        """Build derivative indices once for this grid.

        Returns:
            Joint configuration indices, joint and link velocity indices, and the active
            node chain. Floating configurations add seven base entries and velocities
            add six.
        """
        op = self.operands
        joints, links = coordinate_maps(op, planar=False)
        points = self.weighted_inertias.shape[0] // op.num_segments
        chain = wp.array(active_nodes(op, points), dtype=wp.vec2i, device=self.device)
        if not op.floating:
            return (
                self.joint_local_to_global,
                self.joint_local_to_global,
                self.link_local_to_global,
                chain,
            )

        def shifted(indices, offset):
            """Offset active columns while preserving inactive entries.

            Args:
                indices: Internal column indices, with negative sentinels.
                offset: Number of base coordinates or velocities.

            Returns:
                Device indices for the full state.
            """
            return array(np.where(indices < 0, -1, indices + offset), self.device)

        return shifted(joints, 7), shifted(joints, 6), shifted(links, 6), chain


@dataclass(frozen=True, eq=False)
class RodCellGrid:
    """Share one rod's topology and immutable arrays across batch sizes.

    Each operation owns its workspace. A planar view projects the original operands once
    and binds spatial arrays only when needed.

    Attributes:
        source: Original planar or spatial operands in chain order.
        device: Warp device that owns the arrays.
        project: Optional conversion from spatial to planar operands.
        sampling_factory: Bind sampling geometry lazily for model-backed grids.
        operands: Operands used by the native forward and analytical kernels.
    """

    source: PlanarCellOperands | SpatialCellOperands
    device: wp.Device | str
    project: Callable[[SpatialCellOperands], PlanarCellOperands] | None = field(
        default=None, kw_only=True
    )
    sampling_factory: Callable | None = field(default=None, kw_only=True, repr=False)
    operands: PlanarCellOperands | SpatialCellOperands = field(init=False)

    def __post_init__(self):
        """Resolve the target device and apply the optional planar projection once."""
        object.__setattr__(self, "device", wp.get_device(self.device))
        operands = self.source if self.project is None else self.project(self.source)
        object.__setattr__(self, "operands", operands)

    @cached_property
    def data(self):
        """Bind the native geometry on first use.

        Returns:
            Planar node arrays or the shared spatial cell arrays.
        """
        if not self.is_planar:
            return self.spatial_data
        full = self.sampling_data
        tail = self.operands.num_cells - self.operands.weighted_inertias.shape[1]
        if not tail:
            return full
        # Dynamics stops at the final inertia. Slice the same device storage
        # so sampling can continue to the tip without another grid upload.
        data = PlanarCellData()
        data.floating, data.gravity, data.ranges = (
            full.floating,
            full.gravity,
            full.ranges,
        )
        end = full.sources.shape[0] - tail
        for name in (
            "sources",
            "columns",
            "lengths",
            "reference",
            "basis",
            "weighted_inertias",
        ):
            setattr(data, name, getattr(full, name)[:end])
        return data

    @cached_property
    def sampling(self):
        """Bind model-specific kinematics data once across sample plans.

        Returns:
            The sampling geometry prepared by the model adapter.

        Raises:
            ValueError: If the grid contains only dynamics operands.
        """
        if self.sampling_factory is None:
            raise ValueError("Sampling requires a grid prepared from a rod model")
        return self.sampling_factory(self)

    @cached_property
    def sampling_data(self):
        """Bind every node needed to reach the tip.

        Returns:
            Complete device arrays shared with the dynamics traversal.
        """
        if self.is_planar:
            return planar_cell_data(self.operands, self.device)
        return self.spatial_data

    @cached_property
    def spatial_data(self):
        """Bind the original spatial arrays for sampling, Jets and recording.

        Returns:
            Spatial data shared across plans.

        Raises:
            ValueError: If the grid was constructed from standalone planar operands.
        """
        if isinstance(self.source, PlanarCellOperands):
            raise ValueError("Standalone planar cells have no spatial source")
        return SpatialCellData(self.source, self.device)

    @property
    def is_planar(self):
        """Select the local motion geometry.

        Returns:
            True when the active operands use SE(2) coordinates.
        """
        return isinstance(self.operands, PlanarCellOperands)

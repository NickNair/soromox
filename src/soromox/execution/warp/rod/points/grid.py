"""Prepare planar and spatial rod point data for dynamics and derivatives."""

from collections.abc import Callable
from functools import cached_property
from typing import Protocol

import numpy as np
import warp as wp
from numpy.typing import ArrayLike

from ...common.buffers import array
from ..operands import PlanarPointOperands, SpatialPointOperands


class PointGridSource(Protocol):
    """Segment data for direct evaluation at quadrature points and link tips.

    Strain indices are relative to the internal coordinates for both base types. Gravity
    is in world axes for floating rods and mount axes otherwise.

    Attributes:
        is_planar: Whether the rod moves in the XY plane.
        num_segments: Number of segments.
        active_strain_indices: Internal coordinate for each strain component, or a
            negative index if inactive.
        active_strain_scales: Multiplier for each active strain component.
        reference_strain: Strain at zero internal coordinates.
        local_points: Local quadrature distances followed by each segment length.
        weighted_inertias: Quadrature weighted inertias and any tip inertia.
        global_eps: Small angle threshold for the exponential map.
        tangent_eps: Small angle threshold for the tangent map.
    """

    is_planar: bool
    num_segments: int
    active_strain_indices: ArrayLike
    active_strain_scales: ArrayLike
    reference_strain: ArrayLike
    local_points: ArrayLike
    weighted_inertias: ArrayLike
    global_eps: float
    tangent_eps: float

    @property
    def floating(self) -> bool:
        """Identify the base layout.

        Returns:
            True if the state includes the base pose and twist.
        """
        ...

    @property
    def num_velocities(self) -> int:
        """Count the columns of a point Jacobian.

        Returns:
            Total velocity width including any base motion.
        """
        ...

    @property
    def gravity(self) -> ArrayLike:
        """Supply gravity for the point recurrence.

        Returns:
            Gravity in world axes for a moving base and mount axes otherwise.
        """
        ...


def point_strain_data(op, device):
    """Copy active strain data and planar tolerances.

    Args:
        op: Segment strain data for dynamics or kinematics.
        device: Target Warp device.

    Returns:
        Common strain arrays and optional planar tolerances.
    """
    strain = (
        array(op.active_strain_indices, device),
        array(op.active_strain_scales, device),
        array(np.asarray(op.reference_strain).reshape(op.num_segments, -1), device),
    )
    eps = (array([op.global_eps, op.tangent_eps], device),) if op.is_planar else ()
    return strain, eps


class RodPointGrid:
    """Share a rod's point arrays across batch sizes and derivative plans."""

    def __init__(
        self,
        operands: PointGridSource,
        device,
        *,
        sampling_factory: Callable | None = None,
    ):
        """Prepare the forward arrays once, retaining the source for derivatives.

        Args:
            operands: Planar or spatial segment data in internal coordinates.
            device: Target Warp device or alias.
            sampling_factory: Optional callable that takes this grid and prepares
                sampling geometry on first use. Omit for dynamics only.

        Returns:
            None. The grid retains the device arrays for subsequent launches.
        """
        self.operands = operands
        self.sampling_factory = sampling_factory
        self.device = wp.get_device(device)
        self.strain, self.eps = point_strain_data(operands, self.device)
        self.points = array(operands.local_points, self.device)
        # Reshape the host view to avoid dispatching a JAX reshape.
        weighted = np.asarray(operands.weighted_inertias)
        self.masses = array(weighted.reshape(-1, weighted.shape[-1]), self.device)
        self.gravity = array(operands.gravity, self.device)

    @property
    def is_planar(self):
        """Whether the rod uses planar kinematics."""
        return self.operands.is_planar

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
    def derivative_operands(self) -> PlanarPointOperands | SpatialPointOperands:
        """Prepare the derivative layout on first use.

        Returns:
            Planar or spatial point operands sharing the forward arrays where
            possible. Planar derivatives require dense inertias and velocity indices
            that include the base.
        """
        op = self.operands
        indices, scales, reference = self.strain
        if not op.is_planar:
            return SpatialPointOperands(
                op.num_velocities,
                op.floating,
                indices,
                scales,
                reference,
                self.points,
                self.masses,
                self.gravity,
            )

        # Planar derivatives address all velocity columns and read dense
        # inertias. Allocate extra storage only for the two differing layouts.
        if op.floating:
            internal = np.asarray(op.active_strain_indices)
            indices = array(
                np.where(internal >= 0, internal + 3, internal), self.device
            )
        weighted = op.weighted_inertias
        shape = np.shape(weighted)
        if shape[-1] == 3:
            dense = np.asarray(weighted)[..., None] * np.eye(3)
            masses = wp.array(dense, dtype=wp.mat33d, device=self.device)
        else:
            masses = self.masses.reshape((*shape[:2], 3, 3)).view(wp.mat33d)
        return PlanarPointOperands(
            op.num_velocities,
            op.floating,
            indices,
            scales,
            reference.view(wp.vec3d),
            self.points,
            masses,
            self.gravity.reshape((1, 3)).view(wp.vec3d),
            self.eps[0],
        )

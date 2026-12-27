"""Inverse dynamics derivatives for planar and spatial rods."""

from collections.abc import Callable

from ..operands import (
    FloatingSpatialCellOperands,
    PlanarCellOperands,
    PlanarPointOperands,
    SpatialCellOperands,
    SpatialPointOperands,
)
from .gvs import planar as planar_cells
from .gvs import spatial as spatial_cells
from .jvp import (
    AnalyticalInverseDynamicsJVP,
    JetInverseDynamicsJVP,
    prepare_inverse_dynamics_jvp,
)
from .pcs import planar as planar_points
from .pcs import spatial as spatial_points

__all__ = [
    "AnalyticalInverseDynamicsJVP",
    "JetInverseDynamicsJVP",
    "prepare_inertial_force_and_jvp",
    "prepare_inverse_dynamics_jvp",
]


def prepare_inertial_force_and_jvp(
    operands: PlanarPointOperands
    | SpatialPointOperands
    | PlanarCellOperands
    | SpatialCellOperands
    | FloatingSpatialCellOperands,
    batch_size: int,
    device,
    *,
    directions: int = 1,
) -> Callable[..., None]:
    """Select the point or cell recurrence and geometry once when preparing a launch.

    Args:
        operands: Planar or spatial point or cell data.
        batch_size: Number of states.
        device: Target Warp device.
        directions: Consecutive direction rows per state.

    Returns:
        Launch accepting q, v, a, dq, dv, da and a pair of output arrays.
    """
    if isinstance(operands, PlanarPointOperands):
        return planar_points.prepare_inertial_force_and_jvp(
            operands, batch_size, device, directions=directions
        )
    if isinstance(operands, SpatialPointOperands):
        return spatial_points.prepare_inertial_force_and_jvp(
            operands, batch_size, device, directions=directions
        )
    if isinstance(operands, PlanarCellOperands):
        return planar_cells.prepare_inertial_force_and_jvp(
            operands, batch_size, device, directions=directions
        )
    if isinstance(operands, (SpatialCellOperands, FloatingSpatialCellOperands)):
        return spatial_cells.prepare_inertial_force_and_jvp(
            operands, batch_size, device, directions=directions
        )
    raise TypeError("Expected planar or spatial rod operands")

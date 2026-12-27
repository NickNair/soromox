"""Inverse dynamics derivatives for planar and spatial rods."""

from collections.abc import Callable

from ..operands import (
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
    | SpatialCellOperands,
    batch_size: int,
    device,
    *,
    directions: int = 1,
) -> Callable[..., None]:
    """Prepare a launch for the inertial force and its analytical JVP.

    Args:
        operands: Planar or spatial point or cell data.
        batch_size: Number of states.
        device: Target Warp device.
        directions: Consecutive direction rows per state.

    Returns:
        A callable ``launch(q, v, a, dq, dv, da, (force, dforce))`` that writes
        one force row per state and one JVP row per direction into the supplied
        output arrays.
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
    if isinstance(operands, SpatialCellOperands):
        return spatial_cells.prepare_inertial_force_and_jvp(
            operands, batch_size, device, directions=directions
        )
    raise TypeError("Expected planar or spatial rod operands")

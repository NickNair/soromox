"""Inverse dynamics derivatives for planar and spatial rods."""

from collections.abc import Callable

from ..operands import (
    FloatingSpatialRodOperands,
    PlanarPointOperands,
    SpatialPointOperands,
    SpatialRodOperands,
)
from .gvs import spatial as spatial_cells
from .jvp import (
    AnalyticalInverseDynamicsJVP,
    JetInverseDynamicsJVP,
    prepare_inverse_dynamics_jvp,
)
from .pcs import planar, spatial

__all__ = [
    "AnalyticalInverseDynamicsJVP",
    "JetInverseDynamicsJVP",
    "prepare_inertial_force_and_jvp",
    "prepare_inverse_dynamics_jvp",
]


def prepare_inertial_force_and_jvp(
    operands: PlanarPointOperands
    | SpatialPointOperands
    | SpatialRodOperands
    | FloatingSpatialRodOperands,
    batch_size: int,
    device,
    *,
    directions: int = 1,
) -> Callable[..., None]:
    """Select the point or cell recurrence and geometry once when preparing a launch.

    Args:
        operands: Planar or spatial rod data supplied by the model adapter.
        batch_size: Number of states.
        device: Target Warp device.
        directions: Consecutive direction rows per state.

    Returns:
        Launch accepting q, v, a, dq, dv, da and a pair of output arrays.
    """
    if isinstance(operands, PlanarPointOperands):
        return planar.prepare_inertial_force_and_jvp(
            operands, batch_size, device, directions=directions
        )
    if isinstance(operands, SpatialPointOperands):
        return spatial.prepare_inertial_force_and_jvp(
            operands, batch_size, device, directions=directions
        )
    if isinstance(operands, (SpatialRodOperands, FloatingSpatialRodOperands)):
        return spatial_cells.prepare_inertial_force_and_jvp(
            operands, batch_size, device, directions=directions
        )
    raise TypeError("Expected planar or spatial rod operands")

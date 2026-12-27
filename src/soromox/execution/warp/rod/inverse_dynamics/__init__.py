"""Inverse dynamics derivatives for planar and spatial rods."""

from collections.abc import Callable

import warp as wp

from ..cells.grid import RodCellGrid
from ..operands import (
    PlanarCellOperands,
    PlanarPointOperands,
    SpatialCellOperands,
    SpatialPointOperands,
)
from ..points.grid import RodPointGrid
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
    | RodPointGrid
    | RodCellGrid,
    batch_size: int,
    device,
    *,
    directions: int = 1,
) -> Callable[..., None]:
    """Prepare a launch for the inertial force and its analytical JVP.

    Args:
        operands: Planar or spatial operands or a prepared point or cell grid.
        batch_size: Number of states.
        device: Target Warp device.
        directions: Consecutive direction rows per state.

    Returns:
        A callable ``launch(q, v, a, dq, dv, da, (force, dforce))`` that writes
        one force row per state and one JVP row per direction into the supplied
        output arrays.
    """
    if isinstance(
        operands, (RodPointGrid, RodCellGrid)
    ) and operands.device != wp.get_device(device):
        raise ValueError("Rod grid belongs to a different device")
    if isinstance(operands, RodPointGrid):
        operands = operands.derivative_operands
    if isinstance(operands, PlanarPointOperands):
        return planar_points.prepare_inertial_force_and_jvp(
            operands, batch_size, device, directions=directions
        )
    if isinstance(operands, SpatialPointOperands):
        return spatial_points.prepare_inertial_force_and_jvp(
            operands, batch_size, device, directions=directions
        )
    if isinstance(operands, RodCellGrid):
        grid = operands
    elif isinstance(operands, (PlanarCellOperands, SpatialCellOperands)):
        grid = RodCellGrid(operands, device)
    else:
        raise TypeError("Expected planar or spatial rod operands")
    if getattr(grid.operands, "strain_parameterization", None) is not None:
        raise NotImplementedError(
            "The analytical inertial force JVP requires a fixed strain basis"
        )
    cells = planar_cells if grid.is_planar else spatial_cells
    return cells.prepare_inertial_force_and_jvp(grid, batch_size, directions=directions)

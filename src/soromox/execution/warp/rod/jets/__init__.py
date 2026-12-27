"""Forward derivatives for planar and spatial rods.

The evaluator uses the same prepared calls for both geometries. Packed Warp
integrations can also compose the spatial operators directly.
"""

from functools import partial

from ..cells.grid import RodCellGrid
from ..points.grid import RodPointGrid
from .cells import planar as planar_cells
from .cells import spatial as spatial_cells
from .cells.spatial import (
    propagate_column,
    strain_pair,
    transform_cell,
)
from .common import DynamicsJVP, J, physical_operand, seed_rows, seeded
from .motion.spatial import SpatialVectorJet, accumulate, component
from .points import planar as planar_points
from .points import spatial as spatial_points
from .projection.spatial import project_entry
from .spatial import SpatialRodJetData, model_data

__all__ = [
    "DynamicsJVP",
    "J",
    "SpatialRodJetData",
    "SpatialVectorJet",
    "accumulate",
    "component",
    "model_data",
    "physical_operand",
    "prepare_dynamics_jvp",
    "project_entry",
    "propagate_column",
    "seed_rows",
    "seeded",
    "strain_pair",
    "transform_cell",
]


def prepare_dynamics_jvp(
    recorder,
    grid: RodPointGrid | RodCellGrid,
    q_shape,
    v_shape,
    results,
    *,
    derivative_method,
    action_only,
    action,
    primal,
):
    """Bind the descriptor and recurrence before recording any launches.

    Args:
        recorder: Recorder owning the physical inputs for one rod.
        grid: Prepared quadrature points or integration cells.
        q_shape: Configuration shape before broadcasting directions.
        v_shape: Velocity shape before broadcasting directions.
        results: Buffers for values and directional derivatives.
        derivative_method: Rule for local motion derivatives.
        action_only: Project only the inertia product.
        action: Optional inertia product inputs.
        primal: Optional primal outputs and acceleration solve.

    Returns:
        Prepared Jet evaluation with private workspaces.
    """
    state_data = None
    if isinstance(grid, RodPointGrid) and grid.is_planar:
        bind = planar_points.model_data
        state_data = partial(
            planar_points.state_data, derivative_method=derivative_method
        )
        schedule = planar_points.schedule
    elif isinstance(grid, RodCellGrid) and grid.is_planar:
        bind = planar_cells.model_data
        schedule = partial(planar_cells.schedule, grid=grid)
    else:
        bind = model_data
        schedule = (
            spatial_points.schedule
            if isinstance(grid, RodPointGrid)
            else spatial_cells.schedule
        )
    return DynamicsJVP(
        recorder,
        q_shape,
        v_shape,
        results,
        action_only=action_only,
        model_data=partial(bind, derivative_method=derivative_method),
        state_data=state_data,
        schedule=schedule,
        action=action,
        primal=primal,
    )

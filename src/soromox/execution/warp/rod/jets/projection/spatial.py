"""Generalized forces and inertia shared by spatial points and cells."""

from typing import Any

import warp as wp

from ....common.spatial import spatial_momentum_components
from ..common import (
    InertiaAction,
    J,
    action_entry,
    model_at,
    write_projection,
)
from ..motion.spatial import (
    SpatialVectorJet,
    accumulate,
    add,
    component,
    scale,
)
from ..spatial import SpatialRodJetData

wp.set_module_options({"enable_backward": False, "max_unroll": 1})


@wp.func
def apply_sectional_inertia(
    model: SpatialRodJetData, item: int, vector: SpatialVectorJet
):
    """Apply weighted sectional inertia.

    Args:
        model: Rod data with diagonal or full inertia.
        item: Flattened mass sample index.
        vector: Motion or acceleration in body coordinates.

    Returns:
        Weighted spatial momentum or wrench.
    """
    inertia = model.weighted_masses
    if inertia.shape[1] == 6:
        # Each diagonal entry scales one component. Keep the two vector
        # blocks intact instead of gathering and scattering six scalar Jets.
        return SpatialVectorJet(
            J.make_vec3(
                vector.w[0] * inertia[item, 0],
                vector.w[1] * inertia[item, 1],
                vector.w[2] * inertia[item, 2],
            ),
            J.make_vec3(
                vector.u[0] * inertia[item, 3],
                vector.u[1] * inertia[item, 4],
                vector.u[2] * inertia[item, 5],
            ),
        )
    result = SpatialVectorJet()
    for i in range(6):
        value = J.constant(wp.float64(0.0))
        for j in range(6):
            value += component(vector, j) * inertia[item, i * 6 + j]
        result = accumulate(result, i, value)
    return result


@wp.func
def _local_wrench(
    model: SpatialRodJetData,
    history: wp.array3d[SpatialVectorJet],
    environment: int,
    point: int,
    column: int,
):
    """Apply inertia and add the convective wrench for the velocity column.

    Args:
        model: Spatial rod data with weighted inertias.
        history: Body Jacobian, velocity, gravity and bias acceleration.
        environment: Row of the state and direction batch.
        point: Flattened mass point index.
        column: Inertia column, or Nv for bias and Nv + 1 for gravity.

    Returns:
        Body wrench and its direction before projection.
    """
    n = history.shape[2] - 3
    v = history[environment, point, column]
    force = apply_sectional_inertia(model, point, v)
    if column == n:
        moment, linear = spatial_momentum_components(v.w, v.u, force.w, force.u)
        convective = SpatialVectorJet(moment, linear)
        force = add(
            apply_sectional_inertia(model, point, history[environment, point, n + 2]),
            convective,
        )
    return force


@wp.func
def _inertia_column(
    history: wp.array3d[SpatialVectorJet],
    action: InertiaAction,
    row: int,
    point: int,
    include_gravity: bool,
):
    """Contract a body Jacobian with a generalized vector at a mass point.

    Args:
        history: Body columns by direction and mass point.
        action: Generalized vector and its optional directions.
        row: State and direction row.
        point: Mass point index.
        include_gravity: Start from the local gravity column.

    Returns:
        Gravity minus J a, or just minus J a for a pure inertia product.
    """
    state = row // (history.shape[0] // action.vector.shape[0])
    n = action.vector.shape[1]
    value = SpatialVectorJet()
    if include_gravity:
        value = history[row, point, n + 1]
    for i in range(n):
        value = add(
            value, scale(history[row, point, i], -action_entry(action, state, row, i))
        )
    return value


@wp.kernel
def _apply_inertia_action(
    models: Any,
    history: wp.array3d[SpatialVectorJet],
    action: InertiaAction,
    include_gravity: bool,
):
    """Prepare the signed inertia column before local wrench evaluation.

    Args:
        models: Shared or per-direction rod data for this projection.
        history: Body columns by direction and mass point.
        action: Generalized vector and its optional directions.
        include_gravity: Add gravity for inverse dynamics.

    Returns:
        None. Updates the gravity column for projection with a minus sign.
    """
    row, point = wp.tid()
    history[row, point, action.vector.shape[1] + 1] = _inertia_column(
        history, action, row, point, include_gravity
    )


@wp.kernel
def _acceleration_wrench(
    models: Any,
    history: wp.array3d[SpatialVectorJet],
    action: InertiaAction,
):
    """Combine bias, gravity and solved acceleration before projection.

    Args:
        models: Shared or per-direction spatial rod data and weighted sectional inertias.
        history: Body columns by direction and mass point.
        action: Solved acceleration held fixed during differentiation.

    Returns:
        None. Stores the total local wrench in the bias column.
    """
    row, point = wp.tid()
    model = model_at(models, row)
    n = action.vector.shape[1]
    value = _inertia_column(history, action, row, point, True)
    bias = history[row, point, n + 2]
    history[row, point, n + 2] = SpatialVectorJet(bias.w - value.w, bias.u - value.u)
    history[row, point, n] = _local_wrench(model, history, row, point, n)


@wp.kernel
def _prepare_forces(models: Any, history: wp.array3d[SpatialVectorJet], columns: int):
    """Replace velocity and gravity at each mass point with their local wrenches.

    Transport has finished. Each thread reads only its own column and, for
    bias, the separate acceleration column. The Jacobian stays intact.

    Args:
        models: Spatial rod data with weighted inertias.
        history: Body quantities indexed by row, mass point and column.
        columns: One for inertia action alone, two to include velocity bias.

    Returns:
        None. Stores the two wrenches for reuse by every projection row.
    """
    component, environment, point = wp.tid()
    model = model_at(models, environment)
    column = history.shape[2] - 1 - columns + component
    history[environment, point, column] = _local_wrench(
        model, history, environment, point, column
    )


@wp.func
def project_entry(
    model: SpatialRodJetData,
    history: wp.array3d[SpatialVectorJet],
    environment: int,
    i: int,
    j: int,
    forces_ready: bool = False,
):
    """Project one spatial inertia or force column onto a body Jacobian row.

    Args:
        model: Spatial rod data with weighted inertias.
        history: Jacobian columns and either motion or prepared wrenches.
        environment: Row of the state and direction batch.
        i: Generalized velocity row for projection.
        j: Mass matrix column, or Nv for bias and Nv + 1 for gravity.
        forces_ready: Whether the selected column already holds local wrenches.

    Returns:
        Projected scalar Jet before applying the gravity sign.
    """
    total = J.constant(wp.float64(0.0))
    for k in range(history.shape[1]):
        y = history[environment, k, i]
        force = history[environment, k, j]
        if not forces_ready:
            force = _local_wrench(model, history, environment, k, j)
        total += wp.dot(y.w, force.w) + wp.dot(y.u, force.u)
    return total


@wp.kernel
def _primal_terms(
    models: Any,
    history: wp.array3d[SpatialVectorJet],
    inertia: wp.array3d[wp.float64],
    bias: wp.array2d[wp.float64],
    gravity: wp.array2d[wp.float64],
):
    """Project one primal mass matrix and force pair per state.

    Args:
        models: Shared or per-direction spatial rod data.
        history: Propagated columns shared with the directional projection.
        inertia: Mass matrices by state.
        bias: Convective forces by state.
        gravity: Gravity terms by state.

    Returns:
        None. Writes the lower triangle read by Cholesky and both force vectors.
    """
    state, i, j = wp.tid()
    n = bias.shape[1]
    if i < j and j < n:
        return
    row = state * (history.shape[0] // inertia.shape[0])
    model = model_at(models, row)
    value = project_entry(model, history, row, i, j)
    if j < n:
        inertia[state, i, j] = value.value
    elif j == n:
        bias[state, i] = value.value
    else:
        gravity[state, i] = -value.value


@wp.kernel
def project(
    models: Any,
    history: wp.array3d[SpatialVectorJet],
    inertia: wp.array3d[wp.float64],
    bias: wp.array2d[wp.float64],
    gravity: wp.array2d[wp.float64],
    dinertia: wp.array3d[wp.float64],
    dbias: wp.array2d[wp.float64],
    dgravity: wp.array2d[wp.float64],
):
    """Project inertia, convective wrench and signed gravity onto each column.

    Args:
        models: Weighted inertias and geometry.
        history: Body columns and prepared bias and gravity wrenches.
        inertia: Destination mass matrices.
        bias: Destination velocity bias vectors.
        gravity: Destination gravity vectors.
        dinertia: Directional mass matrices.
        dbias: Directional velocity bias vectors.
        dgravity: Directional gravity vectors.

    Returns:
        None. Writes each value and its directional derivative.
    """
    environment, i, j = wp.tid()
    model = model_at(models, environment)
    velocity_count = gravity.shape[1]
    if not bias:
        j = velocity_count + 1
    elif not inertia:
        j += velocity_count
    total = project_entry(model, history, environment, i, j, j >= velocity_count)
    write_projection(
        environment, i, j, total, inertia, bias, gravity, dinertia, dbias, dgravity
    )


def project_history(record, history, outputs, states, *, action, primal):
    """Project spatial point or cell histories with a common force and solve schedule.

    Args:
        record: Launch recorder.
        history: Body Jacobians and motion at the mass points.
        outputs: Requested values and directions.
        states: Number of independent configurations.
        action: Optional inertia product.
        primal: Optional forward solve and terms.

    Returns:
        Body history retained by the projection kernels.
    """
    batch, _, width = history.shape
    n = width - 3
    action_only = outputs.bias is None
    forces = 1 if action_only else 2
    if primal is not None:
        terms, solve = primal
        record(
            _primal_terms,
            (states, n, n + 2),
            history,
            terms.inertia,
            terms.bias,
            terms.gravity,
        )
        record(solve)
        record(_acceleration_wrench, (batch, history.shape[1]), history, action)
    else:
        if action is not None:
            record(
                _apply_inertia_action,
                (batch, history.shape[1]),
                history,
                action,
                not action_only,
            )
        record(_prepare_forces, (forces, batch, history.shape[1]), history, forces)
    record(
        project,
        (batch, n, 1 if primal is not None else outputs.columns),
        history,
        *outputs,
    )
    return history

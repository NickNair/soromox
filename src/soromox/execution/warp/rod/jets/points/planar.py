"""Direct SE(2) Jets for fixed and floating planar constant strain rods.

Each direction shares one set of local operators across the inertia columns,
velocity bias and gravity. Force projections use a sweep back to the mount,
so a force-only evaluation needs no generalized Jacobian or mass matrix.
"""

from typing import Any

import warp as wp

from ....derivative_method import (
    DERIVATIVE_METHOD_AUTODIFF,
    DerivativeMethod,
    derivative_method_code,
)
from ..common import (
    InertiaAction,
    J,
    ProjectionOutputs,
    RotationJacobianCoefficients,
    action_entry,
    as_jet,
    model_at,
    write_projection,
)
from ..motion.planar import (
    PlanarMotionJet,
    initial_column,
    motion_operator,
    propagate_motion,
    rotate,
    rotation_coefficients,
)
from ..projection.planar import point_force, project_segment, segment_forces

wp.set_module_options({"enable_backward": False, "max_unroll": 1})


@wp.struct
class PlanarPointJetData:
    """Planar constants shared by dynamics and material point derivatives.

    Attributes:
        floating: Whether the first three coordinates describe the base.
        indices: Velocity index per strain component, or minus one if inactive.
        scales: Basis scale for each segment and strain component.
        points: Local quadrature distances followed by each segment length.
        masses: Weighted planar inertias, including any tip inertia.
        reference: Reference curvature and linear strain per segment.
        gravity: Gravity in the mount frame, or world frame for a floating base.
        base: Fixed mount pose in angle, x, y order, or None for a floating base.
        eps: Tolerances for the exponential map and its tangent.
        derivative_method: Warp method code for the SE(2) convective acceleration.
    """

    floating: bool
    indices: wp.array2d[wp.int32]
    scales: wp.array2d[J.scalar]
    points: wp.array2d[J.scalar]
    masses: wp.array2d[J.mat33]
    reference: wp.array[wp.vec3d]
    gravity: wp.array[wp.vec3d]
    base: wp.array[wp.vec3d]
    eps: wp.array[wp.float64]
    derivative_method: int


@wp.struct
class _PlanarConstants:
    """Store planar geometry for state derivatives without physical seeds.

    Attributes:
        floating: Whether the state includes a moving base.
        indices: Velocity index per strain component, or minus one if inactive.
        scales: Multiplier for each active strain component.
        points: Local quadrature distances followed by each segment length.
        masses: Quadrature weighted inertias and any tip inertia.
        reference: Reference curvature and linear strain per segment.
        gravity: Gravity in mount axes or world axes for a floating base.
        base: Mount pose in yaw, x, y order, or None for a floating base.
        eps: Exponential and tangent map tolerances.
        derivative_method: Method code for differentiating planar convective
            acceleration.
    """

    floating: bool
    indices: wp.array2d[wp.int32]
    scales: wp.array2d[wp.float64]
    points: wp.array2d[wp.float64]
    masses: wp.array2d[wp.mat33d]
    reference: wp.array[wp.vec3d]
    gravity: wp.array[wp.vec3d]
    base: wp.array[wp.vec3d]
    eps: wp.array[wp.float64]
    derivative_method: int


def state_data(recorder, *, derivative_method=DerivativeMethod.AUTODIFF):
    """Bind primal geometry directly when differentiating only the state.

    Args:
        recorder: Planar recording constants.
        derivative_method: Rule for the planar convective acceleration.

    Returns:
        A descriptor sharing all existing physical arrays.
    """
    rod = _PlanarConstants()
    for name in _PlanarConstants.vars:
        if name != "derivative_method":
            setattr(rod, name, getattr(recorder, name))
    rod.derivative_method = derivative_method_code(derivative_method)
    return rod


def model_data(
    recorder, parameters, *, bindings=None, derivative_method=DerivativeMethod.AUTODIFF
):
    """Bind the same segment geometry and masses used by the planar recorder.

    Args:
        recorder: Planar recorder that owns the constant arrays.
        parameters: Optional physical lengths and mass operands.
        bindings: Optional list collecting deferred planar conversions.
        derivative_method: Rule for the planar convective acceleration.

    Returns:
        Planar rod data referencing the existing device arrays.
    """
    rod = PlanarPointJetData()
    for name in PlanarPointJetData.vars:
        if name not in ("scales", "points", "masses", "derivative_method"):
            setattr(rod, name, getattr(recorder, name))
    rod.scales, rod.points, rod.masses = recorder.prepare_physical_operands(
        parameters, jets=True, bindings=bindings
    )
    rod.derivative_method = derivative_method_code(derivative_method)
    return rod


@wp.func
def segment_strain(
    model: Any,
    values: wp.array2d[J.scalar],
    environment: int,
    segment: int,
):
    """Gather the active components of a segment strain or strain rate.

    Args:
        model: Planar coordinate maps and segment constants.
        values: Configuration or velocity Jets.
        environment: Row of the state and direction batch.
        segment: Segment index.

    Returns:
        Strain relative to the reference, or strain rate, in angular, x, y order.
    """
    result = J.vec3()
    for k in range(3):
        col = model.indices[segment, k]
        if col >= 0:
            result[k] = model.scales[segment, k] * values[environment, col]
    return result


@wp.kernel
def _cache_rotation_coefficients(
    models: Any,
    q: wp.array2d[J.scalar],
    cache: wp.array3d[RotationJacobianCoefficients],
):
    """Evaluate rotation coefficients once per state and sample.

    Args:
        models: Planar coordinate maps and constants.
        q: Seeded configurations grouped by state.
        cache: Coefficients by state, segment and sample.

    Returns:
        None. Writes geometry for all directions of a state.
    """
    state, i, p = wp.tid()
    row = state * (q.shape[0] // cache.shape[0])
    model = model_at(models, row)
    length = as_jet(model.points[i, p]).value
    z = length * (segment_strain(model, q, row, i)[0].value + model.reference[i][0])
    cache[state, i, p] = rotation_coefficients(
        z,
        length * wp.max(model.eps[0], model.eps[1]),
        model.derivative_method == DERIVATIVE_METHOD_AUTODIFF,
    )


@wp.kernel
def _segment_motion(
    models: Any,
    q: wp.array2d[J.scalar],
    v: wp.array2d[J.scalar],
    cache: wp.array3d[RotationJacobianCoefficients],
    out: wp.array3d[PlanarMotionJet],
):
    """Evaluate each quadrature point and segment tip once per direction.

    Args:
        models: Planar coordinate maps and segment constants.
        q: Configuration Jets, one row per state and direction.
        v: Generalized velocity Jets in the same row order.
        cache: Optional rotation coefficients shared over directions.
        out: Motion operators indexed by row, segment and point.

    Returns:
        None. Writes the local transform, tangent and acceleration.
    """
    environment, i, p = wp.tid()
    model = model_at(models, environment)
    length = model.points[i, p]
    cutoff = as_jet(length).value * wp.max(model.eps[0], model.eps[1])
    x = length * (
        segment_strain(model, q, environment, i) + J.constant_vec3(model.reference[i])
    )
    rate = length * segment_strain(model, v, environment, i)
    z = x[0]
    coeff = RotationJacobianCoefficients()
    if cache:
        coeff = cache[environment // (q.shape[0] // cache.shape[0]), i, p]
    else:
        coeff = rotation_coefficients(
            z.value, cutoff, model.derivative_method == DERIVATIVE_METHOD_AUTODIFF
        )
    out[environment, i, p] = motion_operator(
        x, rate, length, coeff, model.derivative_method
    )


@wp.struct
class _SegmentEntranceMotion:
    """Inputs shared by all quadrature points of a segment.

    Attributes:
        value: Incoming column.
        acceleration: Incoming acceleration.
        rate: Local source.
    """

    value: J.vec3
    acceleration: J.vec3
    rate: J.vec3


@wp.func
def _outward_sweep(
    slot: int,
    environment: int,
    model: Any,
    q: wp.array2d[J.scalar],
    v: wp.array2d[J.scalar],
    action: InertiaAction,
    operators: wp.array3d[PlanarMotionJet],
    entrances: wp.array3d[_SegmentEntranceMotion],
    parent: wp.array3d[J.vec3],
    local: wp.array3d[J.vec3],
):
    """Propagate tips and optionally accumulate quadrature forces in place.

    Args:
        slot: Projection index, with motion and gravity last.
        environment: State and direction row.
        model: Planar rod constants.
        action: Optional vector for the inertia product and its directions.
        q: Configuration Jets.
        v: Velocity Jets.
        operators: Motion maps by segment and point.
        entrances: Optional inputs for parallel quadrature.
        parent: Reactions at segment entrances.
        local: Reactions in segment strain coordinates.

    Returns:
        None. Writes either segment inputs or accumulated reactions.
    """
    row = environment * (q.shape[0] // parent.shape[0])
    velocity_count = v.shape[1]
    column = slot + velocity_count + 2 - parent.shape[2]
    is_motion = column == velocity_count
    entrance, entrance_acceleration = initial_column(model, q, v, row, column)
    # Gravity enters the projection with a minus sign. Subtract J a
    # along the chain to obtain gravity + M a in this same column.
    state = wp.int32(-1)
    if action.vector and column > velocity_count:
        state = row // (q.shape[0] // action.vector.shape[0])
        if parent.shape[2] == 1:
            entrance = J.vec3()
        if model.floating:
            angle = q[row, 0]
            base = J.make_vec3(
                action_entry(action, state, row, 0),
                action_entry(action, state, row, 1),
                action_entry(action, state, row, 2),
            )
            entrance = entrance - rotate(wp.cos(angle), -wp.sin(angle), base)
    last = model.points.shape[1] - 1
    for segment in range(model.indices.shape[0]):
        rate = J.vec3()
        if is_motion:
            rate = segment_strain(model, v, row, segment)
        elif state >= 0:
            for k in range(3):
                i = model.indices[segment, k]
                if i >= 0:
                    rate[k] = -model.scales[segment, k] * action_entry(
                        action, state, row, i
                    )
        elif column < velocity_count:
            for k in range(3):
                if model.indices[segment, k] == column:
                    rate[k] = as_jet(model.scales[segment, k])
        if entrances:
            entrances[environment, segment, slot] = _SegmentEntranceMotion(
                entrance, entrance_acceleration, rate
            )
            entrance, entrance_acceleration = propagate_motion(
                operators[row, segment, last],
                entrance,
                entrance_acceleration,
                rate,
                is_motion,
            )
        else:
            base_force, segment_force = J.vec3(), J.vec3()
            for point in range(model.points.shape[1]):
                operator = operators[row, segment, point]
                velocity, acceleration = propagate_motion(
                    operator, entrance, entrance_acceleration, rate, is_motion
                )
                if point < model.masses.shape[1]:
                    f, g = point_force(
                        operator,
                        model.masses[segment, point],
                        velocity,
                        acceleration,
                        is_motion,
                    )
                    base_force += f
                    segment_force += g
                if point == last:
                    entrance, entrance_acceleration = velocity, acceleration
            parent[environment, segment, slot] = base_force
            local[environment, segment, slot] = segment_force


@wp.func
def _projection_row(index: int, remaining: int):
    """Map a projection to the corresponding row of seeded motion.

    Args:
        index: Consecutive projection index.
        remaining: Directions per state after the first, or zero for all rows.

    Returns:
        Row in the original state-major layout, skipping already projected seeds.
    """
    if remaining > 0:
        return index + index // remaining + 1
    return index


@wp.kernel
def _propagate_segment_entrances(
    models: Any,
    remaining: int,
    q: wp.array2d[J.scalar],
    v: wp.array2d[J.scalar],
    action: InertiaAction,
    operators: wp.array3d[PlanarMotionJet],
    entrances: wp.array3d[_SegmentEntranceMotion],
    parent: wp.array3d[J.vec3],
    local: wp.array3d[J.vec3],
):
    """Compute the entrance states needed for independent quadrature.

    Args:
        models: Planar rod constants.
        remaining: Directions per state to project after the first, or zero for all rows.
        action: Optional vector for the inertia product and its directions.
        q: Configuration Jets.
        v: Velocity Jets.
        operators: Local motion maps.
        entrances: Incoming columns per segment.
        parent: Projection workspace defining the column layout.
        local: Local projection workspace.

    Returns:
        None. Writes columns at segment entrances.
    """
    slot, environment = wp.tid()
    environment = _projection_row(environment, remaining)
    # Primal projections run per state, while models may vary by seeded row.
    model = model_at(models, environment * (q.shape[0] // parent.shape[0]))
    _outward_sweep(
        slot, environment, model, q, v, action, operators, entrances, parent, local
    )


@wp.kernel
def _quadrature_forces(
    models: Any,
    remaining: int,
    operators: wp.array3d[PlanarMotionJet],
    entrances: wp.array3d[_SegmentEntranceMotion],
    parent: wp.array3d[J.vec3],
    local: wp.array3d[J.vec3],
):
    """Evaluate all mass points independently between the two sweeps.

    Args:
        models: Planar rod constants.
        remaining: Directions per state to project after the first, or zero for all rows.
        operators: Motion maps by segment and point.
        entrances: Column inputs at each segment entrance.
        parent: Reactions at segment entrances.
        local: Reactions in strain coordinates.

    Returns:
        None. Writes a pair of reactions per point and column.
    """
    slot, environment, index = wp.tid()
    environment = _projection_row(environment, remaining)
    row = environment * (operators.shape[0] // parent.shape[0])
    model = model_at(models, row)
    segment = index // model.masses.shape[1]
    p = index % model.masses.shape[1]
    motion = slot == parent.shape[2] - 2
    op = operators[row, segment, p]
    start = entrances[environment, segment, slot]
    velocity, acceleration = propagate_motion(
        op, start.value, start.acceleration, start.rate, motion
    )
    f, g = point_force(op, model.masses[segment, p], velocity, acceleration, motion)
    parent[environment, index, slot] = f
    local[environment, index, slot] = g


@wp.kernel
def _project(
    models: Any,
    remaining: int,
    q: wp.array2d[J.scalar],
    v: wp.array2d[J.scalar],
    action: InertiaAction,
    entrances: wp.array3d[_SegmentEntranceMotion],
    operators: wp.array3d[PlanarMotionJet],
    parent: wp.array3d[J.vec3],
    local: wp.array3d[J.vec3],
    inertia: wp.array3d[wp.float64],
    bias: wp.array2d[wp.float64],
    gravity: wp.array2d[wp.float64],
    dinertia: wp.array3d[wp.float64],
    dbias: wp.array2d[wp.float64],
    dgravity: wp.array2d[wp.float64],
):
    """Sum point contributions and propagate forces toward the base.

    Args:
        models: Planar coordinate maps and segment constants.
        remaining: Directions per state to project after the first, or zero for all rows.
        action: Optional vector for the inertia product and its directions.
        q: Configuration Jets, one row per state and direction.
        v: Generalized velocity Jets in the same row order.
        entrances: Optional workspace for independent quadrature.
        operators: Local motion operators by row, segment and point.
        parent: Scratch for forces in segment entrance coordinates.
        local: Scratch for forces in segment strain coordinates.
        inertia: Output mass matrices, or None when omitted.
        bias: Output velocity bias forces.
        gravity: Output gravity forces.
        dinertia: Directional mass matrices, or None when omitted.
        dbias: Directional velocity bias forces.
        dgravity: Directional gravity forces.

    Returns:
        None. Writes the requested dynamics terms and their derivatives.
    """
    slot, environment = wp.tid()
    environment = _projection_row(environment, remaining)
    model = model_at(models, environment * (q.shape[0] // parent.shape[0]))
    if not entrances:
        _outward_sweep(
            slot, environment, model, q, v, action, operators, entrances, parent, local
        )
    row = environment * (q.shape[0] // parent.shape[0])
    column = slot + v.shape[1] + 2 - parent.shape[2]
    count = model.indices.shape[0]
    last = model.points.shape[1] - 1
    samples = parent.shape[1] // count
    child = J.vec3()
    for r in range(count):
        segment = count - r - 1
        tip = operators[row, segment, last]
        parent_force, local_force = segment_forces(
            parent, local, samples, environment, segment, slot
        )
        wrench, child = project_segment(tip, child, parent_force, local_force)
        for k in range(3):
            index = model.indices[segment, k]
            if index >= 0:
                write_projection(
                    environment,
                    index,
                    column,
                    model.scales[segment, k] * wrench[k],
                    inertia,
                    bias,
                    gravity,
                    dinertia,
                    dbias,
                    dgravity,
                )
    if model.floating:
        angle = q[row, 0]
        world = rotate(wp.cos(angle), wp.sin(angle), child)
        for k in range(3):
            write_projection(
                environment,
                k,
                column,
                world[k],
                inertia,
                bias,
                gravity,
                dinertia,
                dbias,
                dgravity,
            )


def schedule(record, model, q, v, outputs, states, *, action, primal=None):
    """Prepare the planar dynamics kernels for a batch of directions.

    Args:
        record: Append a kernel launch with its bound model.
        model: Rod constants and coordinate maps.
        q: Configuration Jets, one row per state and direction.
        v: Generalized velocity Jets in the same row order.
        outputs: Inertia, bias and gravity buffers followed by their derivatives.
        states: Number of distinct state rows before broadcasting directions.
        action: Optional vector for the inertia product and its directions.
        primal: Optional terms and solve for implicit derivatives.

    Returns:
        Planar motion and force buffers used for projection, if available.
    """
    batch, n = v.shape
    operators = wp.empty(
        (batch, *model.points.shape), dtype=PlanarMotionJet, device=v.device
    )
    cache = None
    if batch >= 4 * states:
        cache = wp.empty(
            (states, *model.points.shape),
            dtype=RotationJacobianCoefficients,
            device=v.device,
        )
        record(_cache_rotation_coefficients, cache.shape, q, cache)
    record(_segment_motion, operators.shape, q, v, cache, operators)
    remaining = 0
    if primal is not None:
        # The planar sweep transports Jets even for the primal columns. Keep
        # the first direction it already computed, one matrix per state.
        terms, solve = primal
        directions = batch // states
        first_inertia = wp.empty_like(terms.inertia)
        first_gravity = outputs.dgravity_inertia[::directions]
        solve.set_param_by_name("first_inertia", first_inertia)
        solve.set_param_by_name("first_gravity", first_gravity)
        values = ProjectionOutputs(
            terms.inertia,
            terms.bias,
            terms.gravity,
            first_inertia,
            outputs.dbias[::directions],
            first_gravity,
        )
        _projection(record, model, q, v, operators, values, InertiaAction())
        record(solve)
        remaining = directions - 1
        if not remaining:
            return
    return _projection(
        record,
        model,
        q,
        v,
        operators,
        outputs,
        action if action is not None else InertiaAction(),
        remaining,
    )


def _projection(record, model, q, v, operators, outputs, action, remaining=0):
    """Schedule the same planar sweeps for primal states or directional rows.

    Args:
        record: Append a prepared Warp command.
        model: Planar coordinate maps and constants.
        q: Seeded configurations.
        v: Seeded velocities.
        operators: Local motion shared between the sweeps.
        outputs: Primal and optional directional terms.
        action: Vector for the inertia product, empty for ordinary terms.
        remaining: Number of directions after the first, or zero for all rows.

    Returns:
        Motion operators and the two segment force buffers.
    """
    batch = outputs.bias.shape[0] if outputs.bias is not None else q.shape[0]
    rows = batch - action.vector.shape[0] if remaining else batch
    columns = outputs.columns
    segments = model.indices.shape[0]
    entrances = None
    samples = 1
    if v.device.is_cuda and segments > 1:
        entrances = wp.empty(
            (batch, segments, columns), dtype=_SegmentEntranceMotion, device=v.device
        )
        samples = model.masses.shape[1]
    scratch = [
        wp.empty((batch, segments * samples, columns), dtype=J.vec3, device=v.device)
        for _ in range(2)
    ]
    # Keep each kind of column together, especially motion and gravity.
    if entrances is not None:
        record(
            _propagate_segment_entrances,
            (columns, rows),
            remaining,
            q,
            v,
            action,
            operators,
            entrances,
            *scratch,
        )
        record(
            _quadrature_forces,
            (columns, rows, segments * samples),
            remaining,
            operators,
            entrances,
            *scratch,
        )
    record(
        _project,
        (columns, rows),
        remaining,
        q,
        v,
        action,
        entrances,
        operators,
        *scratch,
        *outputs,
    )
    return operators, *scratch

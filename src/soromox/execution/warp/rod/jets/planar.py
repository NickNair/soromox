"""SE(2) forward derivatives for fixed and floating planar constant strain rods.

Each direction shares one set of local operators across the inertia columns,
velocity bias and gravity. Force projections use a sweep back to the mount,
so a force-only evaluation needs no generalized Jacobian or mass matrix.
"""

from typing import Any

import warp as wp

from ...common.lie_algebra.jacobian_coefficients import (
    planar_left_jacobian_coefficients,
    planar_left_jacobian_derivatives,
    planar_left_jacobian_second_derivatives,
)
from ...common.planar_inertia import planar_momentum_components
from ...common.se2 import (
    planar_bracket_linear,
)
from .common import (
    InertiaAction,
    J,
    ProjectionOutputs,
    RotationJacobianCoefficients,
    action_entry,
    as_jet,
    model_at,
    rotation_coefficient_jets,
    rotation_slope_jets,
    write_projection,
)

wp.set_module_options({"enable_backward": False, "max_unroll": 1})


@wp.struct
class PlanarRodJetData:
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
        analytical_motion: Differentiate the convective acceleration of every
            sample with the analytical SE(2) rule instead of Jet arithmetic.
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
    analytical_motion: bool


@wp.struct
class _PlanarConstants:
    """Authored geometry for state derivatives, with no physical tangent storage.

    Attributes match ``PlanarRodJetData`` with plain physical values.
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
    analytical_motion: bool


def state_data(recorder, *, analytical_motion=False):
    """Bind primal geometry directly when differentiating only the state.

    Args:
        recorder: Planar recording constants.
        analytical_motion: Use the analytical SE(2) rule for local motion.

    Returns:
        A descriptor sharing all existing physical arrays.
    """
    rod = _PlanarConstants()
    for name in _PlanarConstants.vars:
        if name != "analytical_motion":
            setattr(rod, name, getattr(recorder, name))
    rod.analytical_motion = analytical_motion
    return rod


def model_data(recorder, parameters, *, bindings=None, analytical_motion=False):
    """Bind the same segment geometry and masses used by the planar recorder.

    Args:
        recorder: Planar recorder that owns the constant arrays.
        parameters: Optional physical lengths and mass operands.
        bindings: Optional list collecting deferred planar conversions.
        analytical_motion: Use the analytical SE(2) rule for local motion.

    Returns:
        Planar rod data referencing the existing device arrays.
    """
    rod = PlanarRodJetData()
    for name in PlanarRodJetData.vars:
        if name not in ("scales", "points", "masses", "analytical_motion"):
            setattr(rod, name, getattr(recorder, name))
    rod.scales, rod.points, rod.masses = recorder.prepare_physical_operands(
        parameters, jets=True, bindings=bindings
    )
    rod.analytical_motion = analytical_motion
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


@wp.func
def rotate(c: J.scalar, s: J.scalar, x: J.vec3):
    """Rotate the last two entries of a planar vector.

    Args:
        c: Cosine of the rotation angle.
        s: Sine of the rotation angle.
        x: Planar vector in angular, x, y order.

    Returns:
        Rotated vector with the angular component preserved.
    """
    return J.make_vec3(x[0], c * x[1] - s * x[2], s * x[1] + c * x[2])


@wp.func
def segment_step(x: J.vec3, length: Any, coefficients: RotationJacobianCoefficients):
    """Return the relative pose and body tangent for the integrated strain x.

    The SE(2) right Jacobian is I - cosc ad(x) + tanc ad(x)^2. Keep the
    coefficient slopes for the convective acceleration at the same point.

    Args:
        x: Strain integrated over the requested distance.
        length: Distance from the segment entrance.
        coefficients: Jacobian coefficients at the integrated angle.

    Returns:
        Relative pose, body tangent and the tanc Jet.
    """
    z = x[0]
    dx = wp.float64(2.0) * z.value * z.grad[0]
    sinc, cosc, tanc = rotation_coefficient_jets(dx, coefficients)
    b = z * cosc
    zero = J.scalar()
    pose = J.make_vec3(z, sinc * x[1] - b * x[2], b * x[1] + sinc * x[2])
    tangent = (
        J.make_mat33(
            J.make_vec3(
                J.constant(wp.float64(1.0)),
                z * tanc * x[1] - cosc * x[2],
                cosc * x[1] + z * tanc * x[2],
            ),
            J.make_vec3(zero, sinc, -b),
            J.make_vec3(zero, b, sinc),
        )
        * length
    )
    return pose, tangent, tanc


@wp.func
def _bracket(a: J.vec3, b: J.vec3):
    """Evaluate the planar twist bracket.

    Args:
        a: First planar twist.
        b: Second planar twist.

    Returns:
        Lie bracket of the two twists in body coordinates.
    """
    x, y = planar_bracket_linear(a, b)
    return J.make_vec3(J.scalar(), x, y)


@wp.func
def _planar_parts(vector: J.vec3):
    """Split a planar Jet into its value and direction.

    Args:
        vector: Planar quantity and its direction.

    Returns:
        Value and direction in angular, x, y order.
    """
    value, direction = wp.vec3d(), wp.vec3d()
    for row in range(3):
        entry = vector[row]
        value[row] = entry.value
        direction[row] = entry.grad[0]
    return value, direction


@wp.func
def _bracket_value(a: wp.vec3d, b: wp.vec3d) -> wp.vec3d:
    """Evaluate the planar twist bracket of two FP64 twists.

    Args:
        a: First planar twist.
        b: Second planar twist.

    Returns:
        Lie bracket with a zero angular component.
    """
    x, y = planar_bracket_linear(a, b)
    return wp.vec3d(wp.float64(0.0), x, y)


@wp.func
def convective_motion_jet(
    x: J.vec3, rate: J.vec3, tanc: J.scalar, coeff: RotationJacobianCoefficients
):
    """Evaluate the convective acceleration with the analytical SE(2) rule.

    In the sample frame, the convective acceleration is the time derivative of
    the right Jacobian applied to the rate, ``dt [x, [x, r]] - dc [x, r] +
    tanc [r, [x, r]]``, where ``dc`` and ``dt`` are the time derivatives of cosc
    and tanc and ``ad(r) r = 0``. The rule differentiates each term along the
    direction of ``x`` and ``r`` and reuses the rotation coefficients shared by
    all directions of a state, so it needs no frame transport.

    Args:
        x: Integrated twist.
        rate: Time derivative of the twist.
        tanc: Tanc coefficient of the right Jacobian and its direction.
        coeff: Rotation coefficients, slopes and second derivatives at ``x``.

    Returns:
        Convective acceleration in the sample frame.
    """
    omega, omega_direction = _planar_parts(x)
    r, r_direction = _planar_parts(rate)
    two = wp.float64(2.0)
    z = omega[0]
    angle_sq_direction = two * z * omega_direction[0]
    speed = two * z * r[0]
    speed_direction = two * (omega_direction[0] * r[0] + z * r_direction[0])
    slopes = coeff.slopes
    second = coeff.second_derivatives
    dc = slopes[0] * speed
    dt = slopes[1] * speed
    dc_direction = second[0] * angle_sq_direction * speed + slopes[0] * speed_direction
    dt_direction = second[1] * angle_sq_direction * speed + slopes[1] * speed_direction
    cross = _bracket_value(omega, r)
    cross_direction = _bracket_value(omega_direction, r) + _bracket_value(
        omega, r_direction
    )
    first = _bracket_value(omega, cross)
    first_direction = _bracket_value(omega_direction, cross) + _bracket_value(
        omega, cross_direction
    )
    last = _bracket_value(r, cross)
    last_direction = _bracket_value(r_direction, cross) + _bracket_value(
        r, cross_direction
    )
    value = dt * first - dc * cross + tanc.value * last
    direction = (
        dt_direction * first
        + dt * first_direction
        - dc_direction * cross
        - dc * cross_direction
        + tanc.grad[0] * last
        + tanc.value * last_direction
    )
    return J.make_vec3(
        J.directional(value[0], direction[0]),
        J.directional(value[1], direction[1]),
        J.directional(value[2], direction[2]),
    )


@wp.struct
class PlanarMotionJet:
    """Motion at a planar quadrature point or segment tip.

    Attributes:
        transform: Inverse adjoint from the segment entrance to the sample.
        tangent: Body twist per unit strain rate.
        bias: Convective acceleration due to local deformation.
    """

    transform: J.mat33
    tangent: J.mat33
    bias: J.vec3


@wp.func
def rotation_coefficients(angle: wp.float64, cutoff: wp.float64, with_rates: bool):
    """Evaluate the rotational Jacobian at a signed planar angle.

    Args:
        angle: Integrated planar rotation.
        cutoff: Small angle threshold.
        with_rates: Include second derivatives for convective acceleration.
            Pose and body tangent evaluation only require the first derivatives.

    Returns:
        Rotation coefficients and derivatives with respect to squared angle.
    """
    values = planar_left_jacobian_coefficients(angle, cutoff)
    slopes = planar_left_jacobian_derivatives(angle, values)
    second = wp.vec2d()
    if with_rates:
        second = planar_left_jacobian_second_derivatives(angle, values, slopes, cutoff)
    return RotationJacobianCoefficients(values, slopes, second)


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
        z, length * wp.max(model.eps[0], model.eps[1]), True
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
        coeff = rotation_coefficients(z.value, cutoff, True)
    pose, tangent, tanc = segment_step(x, length, coeff)
    # Recover the signed planar rotation from the same sinc and cosc.
    sine = z.value * coeff.values[0]
    cosine = wp.float64(1.0) - z.value * z.value * coeff.values[1]
    c = J.directional(cosine, -sine * z.grad[0])
    s = J.directional(sine, cosine * z.grad[0])
    zero = J.scalar()
    transform = J.make_mat33(
        J.make_vec3(
            J.constant(wp.float64(1.0)),
            s * pose[1] - c * pose[2],
            c * pose[1] + s * pose[2],
        ),
        J.make_vec3(zero, c, -s),
        J.make_vec3(zero, s, c),
    )
    bias = J.vec3()
    if model.analytical_motion:
        bias = convective_motion_jet(x, rate, tanc, coeff)
    else:
        # Time derivative of the right Jacobian applied to rate. ad(rate) rate = 0.
        dz2 = wp.float64(2.0) * z.value * z.grad[0]
        speed = wp.float64(2.0) * z * rate[0]
        dc, dt = rotation_slope_jets(dz2, coeff)
        dc = dc * speed
        dt = dt * speed
        cross = _bracket(x, rate)
        bias = dt * _bracket(x, cross) - dc * cross + tanc * _bracket(rate, cross)
    out[environment, i, p] = PlanarMotionJet(transform, tangent, bias)


@wp.func
def initial_column(
    model: Any,
    q: wp.array2d[J.scalar],
    v: wp.array2d[J.scalar],
    environment: int,
    column: int,
):
    """Express a base velocity column, motion or gravity in the planar body frame.

    Args:
        model: Planar rod constants including the base and gravity.
        q: Configuration Jets, one row per state and direction.
        v: Generalized velocity Jets in the same row order.
        environment: Row of the state and direction batch.
        column: Velocity column, or Nv for motion and Nv + 1 for gravity.

    Returns:
        Base column and its convective acceleration in body coordinates.
    """
    n = v.shape[1]
    motion = column == n
    value, acceleration = J.vec3(), J.vec3()
    if column > n:
        value = J.constant_vec3(model.gravity[0])
    if model.floating:
        if motion:
            value = J.make_vec3(v[environment, 0], v[environment, 1], v[environment, 2])
        elif column < 3:
            value[column] = J.constant(wp.float64(1.0))
        angle = q[environment, 0]
        value = rotate(wp.cos(angle), -wp.sin(angle), value)
        if motion:
            acceleration = J.make_vec3(
                J.scalar(), value[0] * value[2], -value[0] * value[1]
            )
    return value, acceleration


@wp.func
def _point_motion(
    operator: PlanarMotionJet,
    entrance: J.vec3,
    acceleration: J.vec3,
    rate: J.vec3,
    motion: bool,
):
    """Propagate a column to a quadrature point or segment tip.

    Args:
        operator: Local motion map.
        entrance: Incoming body column.
        acceleration: Incoming acceleration for the motion column.
        rate: Segment strain rate or basis column.
        motion: Whether to include convective acceleration.

    Returns:
        Transported column and its acceleration.
    """
    transported = operator.transform * entrance
    relative = operator.tangent * rate
    result = J.vec3()
    if motion:
        result = (
            operator.transform * acceleration
            + operator.bias
            + _bracket(transported, relative)
        )
    return transported + relative, result


@wp.func
def _point_force(
    operator: PlanarMotionJet,
    mass: Any,
    velocity: J.vec3,
    acceleration: J.vec3,
    motion: bool,
):
    """Project the wrench of one mass point.

    Args:
        operator: Local motion map.
        mass: Weighted sectional inertia.
        velocity: Body column at the point.
        acceleration: Convective acceleration at the point.
        motion: Whether to compute the bias force.

    Returns:
        Reactions at the segment entrance and in strain coordinates.
    """
    force = mass * velocity
    if motion:
        moment, x, y = planar_momentum_components(velocity, force)
        force = mass * acceleration + J.make_vec3(moment, x, y)
    return wp.transpose(operator.transform) * force, wp.transpose(
        operator.tangent
    ) * force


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
            entrance, entrance_acceleration = _point_motion(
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
                velocity, acceleration = _point_motion(
                    operator, entrance, entrance_acceleration, rate, is_motion
                )
                if point < model.masses.shape[1]:
                    f, g = _point_force(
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
    model = model_at(models, environment)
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
    model = model_at(models, environment)
    row = environment * (operators.shape[0] // parent.shape[0])
    segment = index // model.masses.shape[1]
    p = index % model.masses.shape[1]
    motion = slot == parent.shape[2] - 2
    op = operators[row, segment, p]
    start = entrances[environment, segment, slot]
    velocity, acceleration = _point_motion(
        op, start.value, start.acceleration, start.rate, motion
    )
    f, g = _point_force(op, model.masses[segment, p], velocity, acceleration, motion)
    parent[environment, index, slot] = f
    local[environment, index, slot] = g


@wp.func
def segment_forces(
    parent: wp.array3d[J.vec3],
    local: wp.array3d[J.vec3],
    samples: int,
    environment: int,
    segment: int,
    slot: int,
):
    """Sum a single column of the quadrature forces for one segment.

    Args:
        parent: Forces in entrance coordinates.
        local: Forces in strain coordinates.
        samples: Number of quadrature points per segment.
        environment: Batch row.
        segment: Segment index.
        slot: Velocity or force column.

    Returns:
        Entrance and strain forces in the same order as the input arrays.
    """
    parent_force, local_force = J.vec3(), J.vec3()
    for p in range(samples):
        index = segment * samples + p
        parent_force += parent[environment, index, slot]
        local_force += local[environment, index, slot]
    return parent_force, local_force


@wp.func
def project_segment(
    tip: PlanarMotionJet,
    child: J.vec3,
    parent_force: J.vec3,
    local_force: J.vec3,
):
    """Project a downstream wrench and add the segment's own forces.

    Args:
        tip: Segment tip motion map.
        child: Wrench transmitted by downstream segments.
        parent_force: Integrated force in entrance coordinates.
        local_force: Integrated force in strain coordinates.

    Returns:
        Generalized wrench and reaction at the segment entrance.
    """
    wrench = local_force + wp.transpose(tip.tangent) * child
    reaction = parent_force + wp.transpose(tip.transform) * child
    return wrench, reaction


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
    model = model_at(models, environment)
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


for _stage in (
    _cache_rotation_coefficients,
    _segment_motion,
    _propagate_segment_entrances,
    _quadrature_forces,
    _project,
):
    wp.overload(_stage, {"models": _PlanarConstants})
    wp.overload(_stage, {"models": wp.array[PlanarRodJetData]})

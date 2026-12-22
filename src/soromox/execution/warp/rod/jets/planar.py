"""SE(2) forward derivatives for fixed and floating planar constant strain rods.

Each direction shares one set of local operators across the inertia columns,
velocity bias and gravity. Force projections use a sweep back to the mount,
so a force-only evaluation needs no generalized Jacobian or mass matrix.
"""

import warp as wp

from ...common.lie_algebra.jacobian_coefficients import (
    planar_left_jacobian_coefficients,
    planar_left_jacobian_derivatives,
    planar_left_jacobian_second_derivatives,
)
from ...common.planar_inertia import planar_momentum_components
from ...common.se2 import planar_bracket_linear
from .common import J, write_projection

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


def model_data(recorder, parameters):
    """Bind the same segment geometry and masses used by the planar recorder.

    Args:
        recorder: Planar recorder that owns the constant arrays.
        parameters: Must be None because planar rods support state directions only.

    Returns:
        Planar rod data referencing the existing device arrays.
    """
    if parameters is not None:
        raise NotImplementedError("PlanarPCS supports state directions only")
    rod = PlanarRodJetData()
    for name in PlanarRodJetData.vars:
        setattr(rod, name, getattr(recorder, name))
    return rod


@wp.func
def segment_strain(
    model: PlanarRodJetData,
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
def segment_step(x: J.vec3, length: wp.float64, cutoff: wp.float64):
    """Return the relative pose and body tangent for the integrated strain x.

    The SE(2) right Jacobian is I - cosc ad(x) + tanc ad(x)^2. Keep the
    coefficient slopes for the convective acceleration at the same point.

    Args:
        x: Strain integrated over the requested distance.
        length: Distance from the segment entrance.
        cutoff: Small angle threshold for evaluating the coefficients.

    Returns:
        Relative pose, body tangent, Jacobian coefficients, their derivatives with
        respect to squared angle and the tanc Jet.
    """
    z = x[0]
    a = planar_left_jacobian_coefficients(z.value, cutoff)
    da = planar_left_jacobian_derivatives(z.value, a)
    dx = wp.float64(2.0) * z.value * z.grad[0]
    sinc = J.directional(a[0], wp.float64(0.5) * (a[2] - a[1]) * dx)
    cosc = J.directional(a[1], da[0] * dx)
    tanc = J.directional(a[2], da[1] * dx)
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
    return pose, tangent, a, da, tanc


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


@wp.kernel
def _segment_motion(
    model: PlanarRodJetData,
    q: wp.array2d[J.scalar],
    v: wp.array2d[J.scalar],
    out: wp.array3d[PlanarMotionJet],
):
    """Evaluate each quadrature point and segment tip once per direction.

    Args:
        model: Planar coordinate maps and segment constants.
        q: Configuration Jets, one row per state and direction.
        v: Generalized velocity Jets in the same row order.
        out: Motion operators indexed by row, segment and point.

    Returns:
        None. Writes the local transform, tangent and acceleration.
    """
    environment, i, p = wp.tid()
    length = model.points[i, p]
    cutoff = length * wp.max(model.eps[0], model.eps[1])
    x = length * (
        segment_strain(model, q, environment, i) + J.constant_vec3(model.reference[i])
    )
    rate = length * segment_strain(model, v, environment, i)
    pose, tangent, a, da, tanc = segment_step(x, length, cutoff)
    z = x[0]
    c, s = wp.cos(z), wp.sin(z)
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
    # Time derivative of the right Jacobian applied to rate. ad(rate) rate = 0.
    second = planar_left_jacobian_second_derivatives(z.value, a, da, cutoff)
    dz2 = wp.float64(2.0) * z.value * z.grad[0]
    speed = wp.float64(2.0) * z * rate[0]
    dc = J.directional(da[0], second[0] * dz2) * speed
    dt = J.directional(da[1], second[1] * dz2) * speed
    cross = _bracket(x, rate)
    bias = dt * _bracket(x, cross) - dc * cross + tanc * _bracket(rate, cross)
    out[environment, i, p] = PlanarMotionJet(transform, tangent, bias)


@wp.func
def initial_column(
    model: PlanarRodJetData,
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


@wp.kernel
def _project(
    model: PlanarRodJetData,
    q: wp.array2d[J.scalar],
    v: wp.array2d[J.scalar],
    operators: wp.array3d[PlanarMotionJet],
    parent: wp.array3d[J.vec3],
    local: wp.array3d[J.vec3],
    inertia: wp.array3d[wp.float64],
    bias: wp.array2d[wp.float64],
    gravity: wp.array2d[wp.float64],
    d_inertia: wp.array3d[wp.float64],
    d_bias: wp.array2d[wp.float64],
    d_gravity: wp.array2d[wp.float64],
):
    """Transport each velocity column outward, then project its forces inward.

    Args:
        model: Planar coordinate maps and segment constants.
        q: Configuration Jets, one row per state and direction.
        v: Generalized velocity Jets in the same row order.
        operators: Local motion operators by row, segment and point.
        parent: Scratch for forces in segment entrance coordinates.
        local: Scratch for forces in segment strain coordinates.
        inertia: Output mass matrices, or None when omitted.
        bias: Output velocity bias forces.
        gravity: Output gravity forces.
        d_inertia: Directional mass matrices, or None when omitted.
        d_bias: Directional velocity bias forces.
        d_gravity: Directional gravity forces.

    Returns:
        None. Writes the requested dynamics terms and their derivatives.
    """
    environment, slot = wp.tid()
    velocity_count = v.shape[1]
    column = slot
    if not inertia:
        column += velocity_count
    is_motion = column == velocity_count
    entrance, entrance_acceleration = initial_column(model, q, v, environment, column)

    count = model.indices.shape[0]
    last = model.points.shape[1] - 1
    for segment in range(count):
        rate = J.vec3()
        if is_motion:
            rate = segment_strain(model, v, environment, segment)
        elif column < velocity_count:
            for k in range(3):
                index = model.indices[segment, k]
                if index == column:
                    rate[k] = J.constant(model.scales[segment, k])
        base_force, segment_force = J.vec3(), J.vec3()
        for point in range(model.points.shape[1]):
            operator = operators[environment, segment, point]
            transported = operator.transform * entrance
            relative = operator.tangent * rate
            velocity = transported + relative
            acceleration = J.vec3()
            if is_motion:
                acceleration = (
                    operator.transform * entrance_acceleration
                    + operator.bias
                    + _bracket(transported, relative)
                )
            if point < model.masses.shape[1]:
                mass = model.masses[segment, point]
                force = mass * velocity
                if is_motion:
                    moment, x, y = planar_momentum_components(velocity, force)
                    force = mass * acceleration + J.make_vec3(moment, x, y)
                base_force += wp.transpose(operator.transform) * force
                segment_force += wp.transpose(operator.tangent) * force
            if point == last:
                entrance, entrance_acceleration = velocity, acceleration
        parent[environment, segment, slot] = base_force
        local[environment, segment, slot] = segment_force

    child = J.vec3()
    for r in range(count):
        segment = count - r - 1
        tip = operators[environment, segment, last]
        wrench = local[environment, segment, slot] + wp.transpose(tip.tangent) * child
        child = parent[environment, segment, slot] + wp.transpose(tip.transform) * child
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
                    d_inertia,
                    d_bias,
                    d_gravity,
                )
    if model.floating:
        angle = q[environment, 0]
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
                d_inertia,
                d_bias,
                d_gravity,
            )


def schedule(record, model, q, v, outputs):
    """Prepare the planar dynamics kernels for a batch of directions.

    Args:
        record: Append a kernel launch with its bound model.
        model: Rod constants and coordinate maps.
        q: Configuration Jets, one row per state and direction.
        v: Generalized velocity Jets in the same row order.
        outputs: Inertia, bias and gravity buffers followed by their derivatives.

    Returns:
        None. Binds the workspaces to the prepared launches.
    """
    batch, n = v.shape
    columns = n + 2 if outputs[0] is not None else 2
    operators = wp.empty(
        (batch, *model.points.shape), dtype=PlanarMotionJet, device=v.device
    )
    scratch = [
        wp.empty(
            (batch, model.indices.shape[0], columns), dtype=J.vec3, device=v.device
        )
        for _ in range(2)
    ]
    record(_segment_motion, operators.shape, q, v, operators)
    record(_project, (batch, columns), q, v, operators, *scratch, *outputs)

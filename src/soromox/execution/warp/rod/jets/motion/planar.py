"""Local SE(2) motion Jets shared by point and cell recurrences."""

from typing import Any

import warp as wp

from ....common.lie_algebra.jacobian_coefficients import (
    planar_left_jacobian_coefficients,
    planar_left_jacobian_derivatives,
    planar_left_jacobian_second_derivatives,
)
from ....common.motion_subspace.se2 import body_bias_and_direction
from ....common.se2 import planar_bracket_linear
from ....derivative_method import (
    DERIVATIVE_METHOD_ANALYTICAL,
)
from ..common import (
    J,
    RotationJacobianCoefficients,
    rotation_coefficient_jets,
    rotation_slope_jets,
)

wp.set_module_options({"enable_backward": False, "max_unroll": 1})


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
def bracket(a: J.vec3, b: J.vec3):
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
    return (
        wp.vec3d(vector[0].value, vector[1].value, vector[2].value),
        wp.vec3d(vector[0].grad[0], vector[1].grad[0], vector[2].grad[0]),
    )


@wp.func
def convective_motion_jet(
    x: J.vec3, rate: J.vec3, coefficients: RotationJacobianCoefficients
):
    """Wrap the analytical SE(2) body bias in the incoming Jet direction.

    Args:
        x: Integrated planar twist.
        rate: Time derivative of the twist.
        coefficients: Rotation values and slopes shared with the tangent.

    Returns:
        Convective acceleration in the sample frame.
    """
    omega, omega_direction = _planar_parts(x)
    omega_dot, omega_dot_direction = _planar_parts(rate)
    value, direction = body_bias_and_direction(
        omega,
        omega_dot,
        omega_direction,
        omega_dot_direction,
        coefficients.values,
        coefficients.slopes,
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
        with_rates: Include second derivatives for the Jet bias calculation.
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


@wp.func
def integrated_step(x: J.vec3, length: Any, coeff: RotationJacobianCoefficients):
    """Form the planar exponential, adjoint and tangent for one integrated twist.

    Args:
        x: Integrated twist.
        length: Scale of the tangent with respect to strain.
        coeff: Rotation coefficients for the angular component.

    Returns:
        Relative pose, inverse adjoint, body tangent and tanc coefficient.
    """
    z = x[0]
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
    return pose, transform, tangent, tanc


@wp.func
def motion_operator(
    x: J.vec3,
    rate: J.vec3,
    length: Any,
    coeff: RotationJacobianCoefficients,
    derivative_method: int,
):
    """Build the SE(2) motion map for an integrated point or Magnus step.

    Args:
        x: Integrated twist.
        rate: Rate of the integrated twist.
        length: Scale for the local tangent.
        coeff: Rotation coefficients at the integrated angle.
        derivative_method: Choice of Jet or analytical motion derivatives.

    Returns:
        Adjoint, tangent and their local motion terms.
    """
    z = x[0]
    _, transform, tangent, tanc = integrated_step(x, length, coeff)
    bias = J.vec3()
    if derivative_method == DERIVATIVE_METHOD_ANALYTICAL:
        bias = convective_motion_jet(x, rate, coeff)
    else:
        # Time derivative of the right Jacobian applied to rate. ad(rate) rate = 0.
        dz2 = wp.float64(2.0) * z.value * z.grad[0]
        speed = wp.float64(2.0) * z * rate[0]
        dc, dt = rotation_slope_jets(dz2, coeff)
        dc = dc * speed
        dt = dt * speed
        cross = bracket(x, rate)
        bias = dt * bracket(x, cross) - dc * cross + tanc * bracket(rate, cross)
    return PlanarMotionJet(transform, tangent, bias)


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
def propagate_motion(
    operator: PlanarMotionJet,
    entrance: J.vec3,
    acceleration: J.vec3,
    rate: J.vec3,
    motion: bool,
):
    """Propagate a body column through a local SE(2) motion.

    Args:
        operator: Local motion map.
        entrance: Incoming body column.
        acceleration: Incoming acceleration for the motion column.
        rate: Local twist rate or basis column.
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
            + bracket(transported, relative)
        )
    return transported + relative, result

# ruff: noqa: UP018
"""Stable scalar coefficients of planar and spatial left Jacobians."""

import warp as wp

from soromox.execution.warp.common.fixed_coefficients import polynomial_function
from soromox.utils.lie_algebra import _jacobian_series as series

_SHORT_SQ = wp.constant(wp.float64(series.SHORT_ANGLE**2))
_SERIES_SQ = wp.constant(wp.float64(series.SERIES_ANGLE**2))
_MIN_ANGLE = wp.constant(wp.float64(series.SERIES_ANGLE))
_MAX_ANGLE = wp.constant(wp.float64(series.MAX_SERIES_ANGLE))

# Keep the frequent small segment rotations on short, unrolled polynomials.
_short_sinc, _short_cosc, _short_tanc = (
    polynomial_function(row[:5]) for row in series.FORWARD
)
_short_dcosc, _short_dtanc = (
    polynomial_function(row[:5]) for row in series.FORWARD_D1[1:]
)
_short_c1, _short_c2, _short_c3, _short_c4 = (
    polynomial_function(row[:5]) for row in series.SPATIAL
)
_short_dc3, _short_dc4 = (polynomial_function(row[:5]) for row in series.SPATIAL_D1[2:])

# Ten terms suffice for the values and slopes at one radian.
_mid_cosc, _mid_tanc = (polynomial_function(row[:10]) for row in series.FORWARD[1:])
_mid_dcosc, _mid_dtanc = (
    polynomial_function(row[:10]) for row in series.FORWARD_D1[1:]
)
_cosc, _tanc = map(polynomial_function, series.FORWARD[1:])
_c1, _c2, _c3, _c4 = (polynomial_function(row[:13]) for row in series.SPATIAL)
_dc3, _dc4 = (polynomial_function(row[:11]) for row in series.SPATIAL_D1[2:])


_ddcosc, _ddtanc = map(polynomial_function, series.FORWARD_D2[1:])
_ddc3, _ddc4 = (polynomial_function(row[:11]) for row in series.SPATIAL_D2[2:])


@wp.func
def forward_coefficient_series(angle_sq: wp.float64) -> wp.vec3d:
    """Evaluate sinc, cosc and tanc at a small squared angle.

    Args:
        angle_sq: Square of the rotation angle measured in radians.

    Returns:
        The short Taylor approximations of sinc, cosc and tanc, in that order.
    """
    return wp.vec3d(_short_sinc(angle_sq), _short_cosc(angle_sq), _short_tanc(angle_sq))


@wp.func
def _planar_cutoff(cutoff: wp.float64) -> wp.float64:
    """Keep the requested planar series inside its validity interval.

    Args:
        cutoff: Requested series cutoff in radians.

    Returns:
        Cutoff in radians clamped to the interval [2, 3].
    """
    return wp.clamp(cutoff, _MIN_ANGLE, _MAX_ANGLE)


@wp.func
def planar_left_jacobian_coefficients(
    theta: wp.float64, cutoff: wp.float64
) -> wp.vec3d:
    """Evaluate stable scalar coefficients for planar exponential operators.

    Args:
        theta: Integrated planar rotation.
        cutoff: Requested Taylor cutoff in radians, bounded to [2, 3].

    Returns:
        Stable ``(sinc, cosc, tanc)`` coefficients.
    """
    angle_sq = theta * theta
    if angle_sq <= _SHORT_SQ:
        return forward_coefficient_series(angle_sq)
    if angle_sq <= wp.float64(1.0):
        tanc = _mid_tanc(angle_sq)
        return wp.vec3d(wp.float64(1.0) - angle_sq * tanc, _mid_cosc(angle_sq), tanc)
    if wp.abs(theta) <= _planar_cutoff(cutoff):
        tanc = _tanc(angle_sq)
        return wp.vec3d(wp.float64(1.0) - angle_sq * tanc, _cosc(angle_sq), tanc)
    sine = wp.sin(theta)
    cosine = wp.cos(theta)
    return wp.vec3d(
        sine / theta,
        (wp.float64(1.0) - cosine) / angle_sq,
        (theta - sine) / (angle_sq * theta),
    )


@wp.func
def planar_left_jacobian_derivatives(theta: wp.float64, values: wp.vec3d) -> wp.vec2d:
    """Differentiate planar exponential coefficients with respect to ``theta**2``.

    Args:
        theta: Integrated planar rotation.
        values: Previously computed (sinc, cosc, tanc) at theta.

    Returns:
        Derivatives of ``(cosc, tanc)`` in ``theta**2``. The remaining derivative
        follows from ``sinc_x = (tanc - cosc)/2``.
    """
    angle_sq = theta * theta
    if angle_sq <= _SHORT_SQ:
        return wp.vec2d(_short_dcosc(angle_sq), _short_dtanc(angle_sq))
    if angle_sq <= wp.float64(1.0):
        return wp.vec2d(_mid_dcosc(angle_sq), _mid_dtanc(angle_sq))
    # Above one radian these identities are well conditioned. Reusing
    # the values avoids another long series or trigonometric evaluation.
    return wp.vec2d(
        values[0] - wp.float64(2.0) * values[1],
        values[1] - wp.float64(3.0) * values[2],
    ) / (wp.float64(2.0) * angle_sq)


@wp.func
def planar_left_jacobian_second_derivatives(
    theta: wp.float64, values: wp.vec3d, derivatives: wp.vec2d, cutoff: wp.float64
) -> wp.vec2d:
    """Differentiate the planar coefficients twice in the squared angle.

    Args:
        theta: Signed planar rotation in radians.
        values: The sinc, cosc and tanc values at this rotation.
        derivatives: First derivatives of cosc and tanc in the squared angle.
        cutoff: Requested Taylor cutoff in radians, bounded to [2, 3].

    Returns:
        The second derivatives of cosc and tanc, in that order.
    """
    angle_sq = theta * theta
    if wp.abs(theta) <= _planar_cutoff(cutoff):
        return wp.vec2d(_ddcosc(angle_sq), _ddtanc(angle_sq))
    dsinc = wp.float64(0.5) * (values[2] - values[1])
    return wp.vec2d(
        dsinc - wp.float64(4.0) * derivatives[0],
        derivatives[0] - wp.float64(5.0) * derivatives[1],
    ) / (wp.float64(2.0) * angle_sq)


@wp.func
def spatial_left_jacobian_coefficients(angle_sq: wp.float64) -> wp.vec4d:
    """Evaluate stable coefficients for the SE(3) left tangent polynomial.

    Args:
        angle_sq: Squared norm of the rotational exponential coordinate.

    Returns:
        Four coefficients multiplying the first through fourth powers of the
        spatial adjoint operator.
    """
    if angle_sq <= _SHORT_SQ:
        return wp.vec4d(
            _short_c1(angle_sq),
            _short_c2(angle_sq),
            _short_c3(angle_sq),
            _short_c4(angle_sq),
        )
    if angle_sq <= _SERIES_SQ:
        return wp.vec4d(_c1(angle_sq), _c2(angle_sq), _c3(angle_sq), _c4(angle_sq))
    theta = wp.sqrt(angle_sq)
    sine = wp.sin(theta)
    cosine = wp.cos(theta)
    theta2 = theta * theta
    theta3 = theta2 * theta
    theta4 = theta2 * theta2
    theta5 = theta4 * theta
    c1 = (wp.float64(4.0) - wp.float64(4.0) * cosine - theta * sine) / (
        wp.float64(2.0) * theta2
    )
    c2 = (wp.float64(4.0) * theta - wp.float64(5.0) * sine + theta * cosine) / (
        wp.float64(2.0) * theta3
    )
    c3 = (wp.float64(2.0) - wp.float64(2.0) * cosine - theta * sine) / (
        wp.float64(2.0) * theta4
    )
    c4 = (wp.float64(2.0) * theta - wp.float64(3.0) * sine + theta * cosine) / (
        wp.float64(2.0) * theta5
    )
    return wp.vec4d(c1, c2, c3, c4)


@wp.func
def spatial_left_jacobian_derivatives(angle_sq: wp.float64) -> wp.vec4d:
    """Differentiate left-tangent coefficients with respect to angle squared.

    Args:
        angle_sq: Squared norm of the rotational exponential coordinate.

    Returns:
        Derivatives of the four left-tangent coefficients.
    """
    d3 = wp.float64(0.0)
    d4 = wp.float64(0.0)
    if angle_sq <= _SHORT_SQ:
        d3 = _short_dc3(angle_sq)
        d4 = _short_dc4(angle_sq)
    elif angle_sq <= _SERIES_SQ:
        d3 = _dc3(angle_sq)
        d4 = _dc4(angle_sq)
    else:
        theta = wp.sqrt(angle_sq)
        sine = wp.sin(theta)
        cosine = wp.cos(theta)
        theta2 = theta * theta
        theta3 = theta2 * theta
        theta6 = theta3 * theta3
        theta7 = theta6 * theta
        common = (
            -wp.float64(8.0)
            + (wp.float64(8.0) - theta2) * cosine
            + wp.float64(5.0) * theta * sine
        )
        alternate = (
            -wp.float64(8.0) * theta
            + (wp.float64(15.0) - theta2) * sine
            - wp.float64(7.0) * theta * cosine
        )
        d3 = common / (wp.float64(4.0) * theta6)
        d4 = alternate / (wp.float64(4.0) * theta7)
    return wp.vec4d(angle_sq * d3, angle_sq * d4, d3, d4)


@wp.func
def spatial_left_jacobian_second_derivatives(
    angle_sq: wp.float64, derivatives: wp.vec4d
) -> wp.vec4d:
    """Evaluate d²c/dx² using dc/dx at the same squared rotation angle x.

    Only c3 and c4 require independent series. The remaining two follow
    from differentiating c1' = x c3' and c2' = x c4'.

    Args:
        angle_sq: Squared norm of the rotation vector.
        derivatives: First derivatives of the four factors in the squared angle.

    Returns:
        Second derivatives with respect to the squared angle, in order of increasing
        adjoint power.
    """
    d3 = derivatives[2]
    d4 = derivatives[3]
    e3 = wp.float64(0.0)
    e4 = wp.float64(0.0)
    if angle_sq <= _SERIES_SQ:
        e3 = _ddc3(angle_sq)
        e4 = _ddc4(angle_sq)
    else:
        # The theta derivative of the numerator of c4' is the numerator of c3'.
        theta = wp.sqrt(angle_sq)
        theta3 = theta * angle_sq
        numerator_rate = (angle_sq - wp.float64(3.0)) * wp.sin(theta) + wp.float64(
            3.0
        ) * theta * wp.cos(theta)
        e3 = (
            numerator_rate / (wp.float64(8.0) * theta3 * theta3 * theta)
            - wp.float64(3.0) * d3 / angle_sq
        )
        e4 = (d3 - wp.float64(7.0) * d4) / (wp.float64(2.0) * angle_sq)
    return wp.vec4d(d3 + angle_sq * e3, d4 + angle_sq * e4, e3, e4)

# ruff: noqa: I001, UP018
"""Forward-only Warp Lie-algebra preparation kernels for GVS dynamics.

The implementation applies ``ad`` polynomials directly to spatial vectors
instead of materializing dense ``ad``, tangent, or tangent-derivative
matrices.
"""

from __future__ import annotations

import warp as wp

from soromox.execution.warp.common.so3 import _rotation_entry
from soromox.utils.lie_algebra.se3 import (
    _LEFT_JACOBIAN_DERIVATIVE_SERIES,
    _LEFT_JACOBIAN_DERIVATIVE_SERIES_ANGLE,
)


Vec6d = wp.types.vector(length=6, dtype=wp.float64)
SPATIAL_DIM = 6

_SERIES_LENGTH = len(_LEFT_JACOBIAN_DERIVATIVE_SERIES[0])
_SeriesVector = wp.types.vector(length=_SERIES_LENGTH, dtype=wp.float64)
_DERIVATIVE_SERIES_ANGLE_SQ = wp.constant(
    wp.float64(_LEFT_JACOBIAN_DERIVATIVE_SERIES_ANGLE**2)
)
_DC3_SERIES = wp.constant(_SeriesVector(*_LEFT_JACOBIAN_DERIVATIVE_SERIES[0]))
_DC4_SERIES = wp.constant(_SeriesVector(*_LEFT_JACOBIAN_DERIVATIVE_SERIES[1]))
_D2C3_SERIES = wp.constant(_SeriesVector(*_LEFT_JACOBIAN_DERIVATIVE_SERIES[2]))
_D2C4_SERIES = wp.constant(_SeriesVector(*_LEFT_JACOBIAN_DERIVATIVE_SERIES[3]))

wp.set_module_options({"enable_backward": False})


@wp.func
def _ad_action(left: Vec6d, right: Vec6d) -> Vec6d:
    """Apply the SE(3) Lie bracket without forming a dense matrix.

    Args:
        left: Left spatial twist in angular-linear ordering.
        right: Right spatial twist in angular-linear ordering.

    Returns:
        The six-dimensional bracket ``ad(left) @ right``.
    """
    left_omega = wp.vec3d(left[0], left[1], left[2])
    left_linear = wp.vec3d(left[3], left[4], left[5])
    right_omega = wp.vec3d(right[0], right[1], right[2])
    right_linear = wp.vec3d(right[3], right[4], right[5])
    angular = wp.cross(left_omega, right_omega)
    linear = wp.cross(left_linear, right_omega) + wp.cross(left_omega, right_linear)
    return Vec6d(
        angular[0],
        angular[1],
        angular[2],
        linear[0],
        linear[1],
        linear[2],
    )


@wp.func
def _left_coefficients(angle_sq: wp.float64) -> wp.vec4d:
    """Evaluate stable coefficients for the SE(3) left tangent polynomial.

    Args:
        angle_sq: Squared norm of the rotational exponential coordinate.

    Returns:
        Four coefficients multiplying the first through fourth powers of the
        spatial adjoint operator.
    """
    c1 = wp.float64(0.0)
    c2 = wp.float64(0.0)
    c3 = wp.float64(0.0)
    c4 = wp.float64(0.0)
    if angle_sq <= wp.float64(0.00580466633864119):
        x = angle_sq
        c1 = wp.float64(0.5) + x * x * (
            -wp.float64(0.001388888888888889)
            + x
            * (wp.float64(4.96031746031746e-05) - x * wp.float64(8.267195767195768e-07))
        )
        c2 = wp.float64(0.16666666666666666) + x * x * (
            -wp.float64(0.0001984126984126984)
            + x
            * (
                wp.float64(5.5114638447971785e-06)
                - x * wp.float64(7.515632515632516e-08)
            )
        )
        c3 = wp.float64(0.041666666666666664) + x * (
            -wp.float64(0.002777777777777778)
            + x
            * (
                wp.float64(7.440476190476191e-05)
                + x
                * (
                    -wp.float64(1.1022927689594355e-06)
                    + x * wp.float64(1.043837849393405e-08)
                )
            )
        )
        c4 = wp.float64(0.008333333333333333) + x * (
            -wp.float64(0.0003968253968253968)
            + x
            * (
                wp.float64(8.267195767195768e-06)
                + x
                * (
                    -wp.float64(1.0020843354176688e-07)
                    + x * wp.float64(8.029521918410807e-10)
                )
            )
        )
    else:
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
def _polynomial(x: wp.float64, coefficients: _SeriesVector) -> wp.float64:
    """Evaluate ``sum_k coefficients[k] * x**k`` by Horner's rule.

    Args:
        x: Polynomial argument.
        coefficients: Coefficients in increasing powers of ``x``.

    Returns:
        Polynomial value.
    """
    value = wp.float64(0.0)
    for i in range(_SERIES_LENGTH):
        value = value * x + coefficients[_SERIES_LENGTH - 1 - i]
    return value


@wp.func
def _left_coefficient_x_derivatives(angle_sq: wp.float64) -> wp.vec4d:
    """Differentiate left-tangent coefficients with respect to angle squared.

    Args:
        angle_sq: Squared norm of the rotational exponential coordinate.

    Returns:
        Derivatives of the four left-tangent coefficients.
    """
    d1 = wp.float64(0.0)
    d2 = wp.float64(0.0)
    d3 = wp.float64(0.0)
    d4 = wp.float64(0.0)
    if angle_sq <= _DERIVATIVE_SERIES_ANGLE_SQ:
        d3 = _polynomial(angle_sq, _DC3_SERIES)
        d4 = _polynomial(angle_sq, _DC4_SERIES)
        d1 = angle_sq * d3
        d2 = angle_sq * d4
    else:
        theta = wp.sqrt(angle_sq)
        sine = wp.sin(theta)
        cosine = wp.cos(theta)
        theta2 = theta * theta
        theta3 = theta2 * theta
        theta4 = theta2 * theta2
        theta5 = theta4 * theta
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
        d1 = common / (wp.float64(4.0) * theta4)
        d2 = alternate / (wp.float64(4.0) * theta5)
        d3 = common / (wp.float64(4.0) * theta6)
        d4 = alternate / (wp.float64(4.0) * theta7)
    return wp.vec4d(d1, d2, d3, d4)


@wp.func
def _left_coefficient_x_second_derivatives(angle_sq: wp.float64) -> wp.vec4d:
    """Differentiate left-tangent coefficients twice with respect to angle squared.

    Args:
        angle_sq: Squared norm of the rotational exponential coordinate.

    Returns:
        Second derivatives of the four left-tangent coefficients.
    """
    e1 = wp.float64(0.0)
    e2 = wp.float64(0.0)
    e3 = wp.float64(0.0)
    e4 = wp.float64(0.0)
    if angle_sq <= _DERIVATIVE_SERIES_ANGLE_SQ:
        e3 = _polynomial(angle_sq, _D2C3_SERIES)
        e4 = _polynomial(angle_sq, _D2C4_SERIES)
        e1 = _polynomial(angle_sq, _DC3_SERIES) + angle_sq * e3
        e2 = _polynomial(angle_sq, _DC4_SERIES) + angle_sq * e4
    else:
        theta = wp.sqrt(angle_sq)
        sine = wp.sin(theta)
        cosine = wp.cos(theta)
        theta2 = theta * theta
        theta6 = theta2 * theta2 * theta2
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
        # Derivatives of common and alternate with respect to theta.
        common_rate = (theta2 - wp.float64(3.0)) * sine + wp.float64(
            3.0
        ) * theta * cosine
        alternate_rate = (
            -wp.float64(8.0)
            + wp.float64(5.0) * theta * sine
            + (wp.float64(8.0) - theta2) * cosine
        )
        e1 = (theta * common_rate - wp.float64(4.0) * common) / (
            wp.float64(8.0) * theta6
        )
        e2 = (theta * alternate_rate - wp.float64(5.0) * alternate) / (
            wp.float64(8.0) * theta6 * theta
        )
        e3 = (theta * common_rate - wp.float64(6.0) * common) / (
            wp.float64(8.0) * theta6 * theta2
        )
        e4 = (theta * alternate_rate - wp.float64(7.0) * alternate) / (
            wp.float64(8.0) * theta6 * theta2 * theta
        )
    return wp.vec4d(e1, e2, e3, e4)


@wp.func
def _left_action(xi: Vec6d, value: Vec6d, coefficients: wp.vec4d) -> Vec6d:
    """Apply the SE(3) left tangent to a spatial vector.

    Args:
        xi: Spatial exponential coordinate.
        value: Spatial vector to transform.
        coefficients: Polynomial coefficients from :func:`_left_coefficients`.

    Returns:
        Left-tangent action on ``value``.
    """
    result = value
    power = value
    for order in range(4):
        power = _ad_action(xi, power)
        result += coefficients[order] * power
    return result


@wp.func
def _left_total_derivative_action(
    xi: Vec6d,
    xi_dot: Vec6d,
    value: Vec6d,
    value_dot: Vec6d,
    coefficients: wp.vec4d,
    coefficient_directions: wp.vec4d,
) -> Vec6d:
    """Evaluate the total derivative of a left-tangent action.

    Args:
        xi: Spatial exponential coordinate.
        xi_dot: Directional derivative of ``xi``.
        value: Spatial vector acted on by the tangent.
        value_dot: Directional derivative of ``value``.
        coefficients: Left-tangent polynomial coefficients.
        coefficient_directions: Directional derivatives of the coefficients.

    Returns:
        Directional derivative of ``J_l(xi) @ value``.
    """
    result = value_dot
    power = value
    power_dot = value_dot
    for order in range(4):
        power_previous = power
        power = _ad_action(xi, power_previous)
        power_dot = _ad_action(xi_dot, power_previous) + _ad_action(xi, power_dot)
        result += coefficient_directions[order] * power
        result += coefficients[order] * power_dot
    return result


@wp.func
def _forward_coefficients(angle_sq: wp.float64) -> wp.vec3d:
    """Evaluate stable coefficients for the SE(3) exponential map.

    Args:
        angle_sq: Squared norm of the rotational exponential coordinate.

    Returns:
        ``(sinc, cosc, tanc)`` coefficients used by rotation and translation.
    """
    sinc = wp.float64(0.0)
    cosc = wp.float64(0.0)
    tanc = wp.float64(0.0)
    if angle_sq <= wp.float64(0.0024607823917256556):
        x = angle_sq
        sinc = wp.float64(1.0) + x * (
            -wp.float64(0.16666666666666666)
            + x
            * (
                wp.float64(0.008333333333333333)
                + x
                * (
                    -wp.float64(0.0001984126984126984)
                    + x * wp.float64(2.7557319223985893e-06)
                )
            )
        )
        cosc = wp.float64(0.5) + x * (
            -wp.float64(0.041666666666666664)
            + x
            * (
                wp.float64(0.001388888888888889)
                + x
                * (
                    -wp.float64(2.48015873015873e-05)
                    + x * wp.float64(2.755731922398589e-07)
                )
            )
        )
        tanc = wp.float64(0.16666666666666666) + x * (
            -wp.float64(0.008333333333333333)
            + x
            * (
                wp.float64(0.0001984126984126984)
                + x
                * (
                    -wp.float64(2.7557319223985893e-06)
                    + x * wp.float64(2.505210838544172e-08)
                )
            )
        )
    else:
        theta = wp.sqrt(angle_sq)
        sinc = wp.sin(theta) / theta
        cosc = (wp.float64(1.0) - wp.cos(theta)) / angle_sq
        tanc = (theta - wp.sin(theta)) / (angle_sq * theta)
    return wp.vec3d(sinc, cosc, tanc)


@wp.func
def _translation(
    omega: wp.vec3d,
    linear: wp.vec3d,
    exponential_coefficients: wp.vec3d,
) -> wp.vec3d:
    """Evaluate the translational component of an SE(3) exponential.

    Args:
        omega: Rotational exponential coordinate.
        linear: Translational exponential coordinate.
        exponential_coefficients: Stable ``(sinc, cosc, tanc)`` coefficients.

    Returns:
        Translation of the resulting homogeneous transformation.
    """
    omega_cross_linear = wp.cross(omega, linear)
    omega_cross_squared_linear = wp.cross(omega, omega_cross_linear)
    return (
        linear
        + exponential_coefficients[1] * omega_cross_linear
        + exponential_coefficients[2] * omega_cross_squared_linear
    )


@wp.func
def _exponential_transform(xi: Vec6d) -> wp.mat44d:
    """Evaluate the homogeneous SE(3) exponential of a spatial coordinate.

    The final three entries are twist coordinates integrated through the
    ``SE(3)`` left Jacobian, not direct pose-translation coordinates.

    Args:
        xi: Angular-linear exponential coordinate.

    Returns:
        Homogeneous transform ``exp(xi)``.
    """
    omega = wp.vec3d(xi[0], xi[1], xi[2])
    linear = wp.vec3d(xi[3], xi[4], xi[5])
    angle_sq = wp.dot(omega, omega)
    exponential_coefficients = _forward_coefficients(angle_sq)
    translation = _translation(omega, linear, exponential_coefficients)
    transform = wp.mat44d()
    for row in range(3):
        for column in range(3):
            transform[row, column] = _rotation_entry(
                omega,
                angle_sq,
                exponential_coefficients,
                row,
                column,
            )
        transform[row, 3] = translation[row]
    transform[3, 3] = wp.float64(1.0)
    return transform


@wp.func
def _adjoint_inverse_entry(
    omega: wp.vec3d,
    translation: wp.vec3d,
    angle_sq: wp.float64,
    exponential_coefficients: wp.vec3d,
    row: int,
    column: int,
) -> wp.float64:
    """Evaluate one entry of an inverse SE(3) adjoint matrix.

    Args:
        omega: Rotational exponential coordinate.
        translation: Translation of the SE(3) transformation.
        angle_sq: Squared norm of ``omega``.
        exponential_coefficients: Stable ``(sinc, cosc, tanc)`` coefficients.
        row: Adjoint row index.
        column: Adjoint column index.

    Returns:
        The selected inverse-adjoint entry.
    """
    value = wp.float64(0.0)
    if row < 3 and column < 3:
        value = _rotation_entry(omega, angle_sq, exponential_coefficients, column, row)
    elif row >= 3 and column >= 3:
        value = _rotation_entry(
            omega,
            angle_sq,
            exponential_coefficients,
            column - 3,
            row - 3,
        )
    elif row >= 3 and column < 3:
        local_row = row - 3
        for k in range(3):
            skew = wp.float64(0.0)
            if k == 0 and column == 1:
                skew = -translation[2]
            elif k == 0 and column == 2:
                skew = translation[1]
            elif k == 1 and column == 0:
                skew = translation[2]
            elif k == 1 and column == 2:
                skew = -translation[0]
            elif k == 2 and column == 0:
                skew = -translation[1]
            elif k == 2 and column == 1:
                skew = translation[0]
            value -= (
                _rotation_entry(
                    omega,
                    angle_sq,
                    exponential_coefficients,
                    k,
                    local_row,
                )
                * skew
            )
    return value


@wp.func
def _adjoint_inverse_action(
    omega: wp.vec3d,
    translation: wp.vec3d,
    angle_sq: wp.float64,
    exponential_coefficients: wp.vec3d,
    value: Vec6d,
) -> Vec6d:
    """Apply an inverse SE(3) adjoint without materializing the matrix.

    Args:
        omega: Rotational exponential coordinate.
        translation: Translation of the SE(3) transformation.
        angle_sq: Squared norm of ``omega``.
        exponential_coefficients: Stable ``(sinc, cosc, tanc)`` coefficients.
        value: Spatial vector to transform.

    Returns:
        Inverse-adjoint action on ``value``.
    """
    result = Vec6d()
    for row in range(SPATIAL_DIM):
        row_value = wp.float64(0.0)
        for column in range(SPATIAL_DIM):
            row_value += (
                _adjoint_inverse_entry(
                    omega,
                    translation,
                    angle_sq,
                    exponential_coefficients,
                    row,
                    column,
                )
                * value[column]
            )
        result[row] = row_value
    return result


@wp.func
def _adjoint_inverse_transpose_action(
    omega: wp.vec3d,
    translation: wp.vec3d,
    angle_sq: wp.float64,
    exponential_coefficients: wp.vec3d,
    value: Vec6d,
) -> Vec6d:
    """Apply a transposed inverse SE(3) adjoint without a matrix.

    This is the cotangent counterpart of :func:`_adjoint_inverse_action` and
    is shared by matrix-free spatial VJPs.

    Args:
        omega: Rotational exponential coordinate.
        translation: Translation of the SE(3) transformation.
        angle_sq: Squared norm of ``omega``.
        exponential_coefficients: Stable ``(sinc, cosc, tanc)`` coefficients.
        value: Spatial cotangent to transform.

    Returns:
        Transposed inverse-adjoint action on ``value``.
    """

    result = Vec6d()
    for column in range(SPATIAL_DIM):
        column_value = wp.float64(0.0)
        for row in range(SPATIAL_DIM):
            column_value += (
                _adjoint_inverse_entry(
                    omega,
                    translation,
                    angle_sq,
                    exponential_coefficients,
                    row,
                    column,
                )
                * value[row]
            )
        result[column] = column_value
    return result

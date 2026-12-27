# ruff: noqa: I001, UP018
"""Spatial Lie algebra operations shared by Warp dynamics and kinematics.

The implementation applies ``ad`` polynomials directly to spatial vectors
instead of materializing dense ``ad``, tangent, or tangent-derivative
matrices.
"""

from __future__ import annotations

import warp as wp

from soromox.execution.warp.common.lie_algebra.jacobian_coefficients import (
    forward_coefficient_series,
)
from soromox.execution.warp.common.so3 import _rotation_entry


SPATIAL_DIM = 6

wp.set_module_options({"enable_backward": False})


@wp.func
def _ad_action(
    left: wp.spatial_vectord, right: wp.spatial_vectord
) -> wp.spatial_vectord:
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
    return wp.spatial_vectord(
        angular[0],
        angular[1],
        angular[2],
        linear[0],
        linear[1],
        linear[2],
    )


@wp.struct
class SpatialMotion:
    """Relative body motion from a rod section's entrance to a sample.

    The caller handles transport using a PCS pose or a GVS inverse adjoint.

    Attributes:
        velocity: Relative twist in the sample frame.
        bias: Relative acceleration at zero generalized acceleration in the
            sample frame, before adding the entrance velocity product.
    """

    velocity: wp.spatial_vectord
    bias: wp.spatial_vectord


@wp.func
def compose_spatial_motion(
    step: SpatialMotion, velocity: wp.spatial_vectord, bias: wp.spatial_vectord
) -> tuple[wp.spatial_vectord, wp.spatial_vectord]:
    """Combine transported entrance motion with a PCS point or GVS cell step.

    Args:
        step: Local motion from the entrance to the sample.
        velocity: Entrance twist transported to the sample frame.
        bias: Entrance bias acceleration transported to the sample frame.

    Returns:
        Body twist and bias acceleration in the sample frame, including
        the Lie bracket of the transported and relative twists.
    """
    return velocity + step.velocity, bias + step.bias + _ad_action(
        velocity, step.velocity
    )


@wp.func
def _angular_dot(a: wp.spatial_vectord, b: wp.spatial_vectord) -> wp.float64:
    """Dot product of the angular components of two twists.

    Args:
        a: First spatial twist in angular then linear order.
        b: Second twist in the same order.

    Returns:
        Dot product of the two angular parts.
    """
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@wp.func
def _angular_linear_dot(a: wp.spatial_vectord, b: wp.spatial_vectord) -> wp.float64:
    """Dot the angular part of a with the linear part of b.

    Args:
        a: Twist supplying the angular part.
        b: Twist supplying the linear part.

    Returns:
        Dot product of the first three components of ``a`` and last three of ``b``.
    """
    return a[0] * b[3] + a[1] * b[4] + a[2] * b[5]


@wp.func
def _reduced_action(
    first_power: wp.spatial_vectord, second_power: wp.spatial_vectord, weights: wp.vec4d
) -> wp.spatial_vectord:
    """Combine two adjoint powers and the lower block correction.

    Args:
        first_power: First adjoint action on a vector, or its derivative.
        second_power: Second adjoint action on the same vector, or its derivative.
        weights: Two action weights followed by two linear block corrections.

    Returns:
        Weighted spatial vector with the correction applied to its linear part.
    """
    result = weights[0] * first_power + weights[1] * second_power
    for i in range(3):
        result[i + 3] += weights[2] * first_power[i] + weights[3] * second_power[i]
    return result


@wp.func
def _reduced_weights(
    angle_sq: wp.float64, twice_angular_linear_dot: wp.float64, coefficients: wp.vec4d
) -> wp.vec4d:
    """Reduce the third and fourth powers of the spatial adjoint.

    For A = ad(xi), x = omega · omega and k = 2 omega · v, the identity
    A³ = -x A - k L A also gives A⁴ by multiplication with A. The matrix
    L copies the angular block into the linear block and zeros the rest.

    Args:
        angle_sq: Square of the rotation angle measured in radians.
        twice_angular_linear_dot: Twice the dot product of the angular and linear parts
            of the twist.
        coefficients: Factors of A through A⁴ in the left Jacobian or its derivative.

    Returns:
        Weights for A, A², L A and L A², in that order.
    """
    return wp.vec4d(
        coefficients[0] - angle_sq * coefficients[2],
        coefficients[1] - angle_sq * coefficients[3],
        -twice_angular_linear_dot * coefficients[2],
        -twice_angular_linear_dot * coefficients[3],
    )


@wp.func
def _left_action(
    xi: wp.spatial_vectord, value: wp.spatial_vectord, coefficients: wp.vec4d
) -> wp.spatial_vectord:
    """Apply the SE(3) left tangent to a spatial vector.

    Args:
        xi: Spatial exponential coordinate.
        value: Spatial vector to transform.
        coefficients: Polynomial coefficients from the spatial left Jacobian.

    Returns:
        Left-tangent action on ``value``.
    """
    x = _angular_dot(xi, xi)
    k = wp.float64(2.0) * _angular_linear_dot(xi, xi)
    p = _ad_action(xi, value)
    q = _ad_action(xi, p)
    return value + _reduced_action(p, q, _reduced_weights(x, k, coefficients))


@wp.func
def _left_total_derivative_action(
    xi: wp.spatial_vectord,
    xi_dot: wp.spatial_vectord,
    value: wp.spatial_vectord,
    value_dot: wp.spatial_vectord,
    coefficients: wp.vec4d,
    coefficient_directions: wp.vec4d,
) -> wp.spatial_vectord:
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
    x = _angular_dot(xi, xi)
    k = wp.float64(2.0) * _angular_linear_dot(xi, xi)
    dx = wp.float64(2.0) * _angular_dot(xi, xi_dot)
    dk = wp.float64(2.0) * (
        _angular_linear_dot(xi_dot, xi) + _angular_linear_dot(xi, xi_dot)
    )
    weights = _reduced_weights(x, k, coefficients)
    dweights = _reduced_weights(x, k, coefficient_directions) - wp.vec4d(
        dx * coefficients[2],
        dx * coefficients[3],
        dk * coefficients[2],
        dk * coefficients[3],
    )
    p = _ad_action(xi, value)
    q = _ad_action(xi, p)
    dp = _ad_action(xi_dot, value) + _ad_action(xi, value_dot)
    dq = _ad_action(xi_dot, p) + _ad_action(xi, dp)
    return (
        value_dot + _reduced_action(dp, dq, weights) + _reduced_action(p, q, dweights)
    )


@wp.func
def _forward_coefficients(angle_sq: wp.float64) -> wp.vec3d:
    """Evaluate stable coefficients for the SE(3) exponential map.

    Args:
        angle_sq: Squared norm of the rotational exponential coordinate.

    Returns:
        ``(sinc, cosc, tanc)`` coefficients used by rotation and translation.
    """
    if angle_sq <= wp.float64(0.0024607823917256556):
        return forward_coefficient_series(angle_sq)
    theta = wp.sqrt(angle_sq)
    sine = wp.sin(theta)
    return wp.vec3d(
        sine / theta,
        (wp.float64(1.0) - wp.cos(theta)) / angle_sq,
        (theta - sine) / (angle_sq * theta),
    )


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
def _exponential_blocks(xi: wp.spatial_vectord):
    """Compute the two blocks needed for motion and wrench transport.

    Args:
        xi: Integrated twist.

    Returns:
        Rotation and translation of exp(xi) in proximal axes.
    """
    rotation = wp.vec3d(xi[0], xi[1], xi[2])
    angle_sq = wp.dot(rotation, rotation)
    coefficients = _forward_coefficients(angle_sq)
    translation = _translation(rotation, wp.vec3d(xi[3], xi[4], xi[5]), coefficients)
    matrix = wp.mat33d()
    for row in range(3):
        for column in range(3):
            matrix[row, column] = _rotation_entry(
                rotation, angle_sq, coefficients, row, column
            )
    return matrix, translation


@wp.func
def _transport_motion(
    rotation: wp.mat33d, translation: wp.vec3d, x: wp.spatial_vectord
) -> wp.spatial_vectord:
    """Map motion to child axes using the inverse rotation and parent-frame offset."""
    w = wp.vec3d(x[0], x[1], x[2])
    u = wp.vec3d(x[3], x[4], x[5])
    linear = rotation * (u - wp.cross(translation, w))
    angular = rotation * w
    return wp.spatial_vectord(
        angular[0], angular[1], angular[2], linear[0], linear[1], linear[2]
    )


@wp.func
def _transport_wrench(
    rotation: wp.mat33d, translation: wp.vec3d, x: wp.spatial_vectord
) -> wp.spatial_vectord:
    """Map a child wrench to its parent using the same blocks as _transport_motion."""
    forward = wp.transpose(rotation)
    force = forward * wp.vec3d(x[3], x[4], x[5])
    moment = forward * wp.vec3d(x[0], x[1], x[2]) + wp.cross(translation, force)
    return wp.spatial_vectord(
        moment[0], moment[1], moment[2], force[0], force[1], force[2]
    )


@wp.func
def _exponential_transform(xi: wp.spatial_vectord) -> wp.mat44d:
    """Evaluate the homogeneous SE(3) exponential of a spatial coordinate.

    The final three entries are twist coordinates integrated through the
    ``SE(3)`` left Jacobian, not direct pose-translation coordinates.

    Args:
        xi: Angular-linear exponential coordinate.

    Returns:
        Homogeneous transform ``exp(xi)``.
    """
    rotation, translation = _exponential_blocks(xi)
    transform = wp.mat44d()
    for row in range(3):
        for column in range(3):
            transform[row, column] = rotation[row, column]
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
    value: wp.spatial_vectord,
) -> wp.spatial_vectord:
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
    result = wp.spatial_vectord()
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
    value: wp.spatial_vectord,
) -> wp.spatial_vectord:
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

    result = wp.spatial_vectord()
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

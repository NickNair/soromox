# ruff: noqa: UP018
"""Directional derivatives of planar motion and wrench projection.

The planar tangent J = I + cosc A + tanc A² has just two powers.
Use explicit 3 by 3 matrices for each supplied direction.
"""

import warp as wp

from soromox.execution.warp.common.lie_algebra.jacobian_coefficients import (
    planar_left_jacobian_coefficients,
    planar_left_jacobian_derivatives,
    planar_left_jacobian_second_derivatives,
)
from soromox.execution.warp.common.se2 import (
    _left_jacobian_directional_derivative,
    _small_adjoint,
)

wp.set_module_options({"enable_backward": False})


@wp.func
def integrated_twist_directional_derivatives(
    omega: wp.vec3d, omega_dot: wp.vec3d, omega_ddot: wp.vec3d, direction: wp.vec3d
) -> tuple[wp.vec3d, wp.vec3d, wp.vec3d]:
    """Differentiate the planar motion terms while holding twist rates fixed.

    Args:
        omega: Integrated planar twist in angular, x and y order.
        omega_dot: Integrated twist velocity.
        omega_ddot: Integrated twist acceleration.
        direction: Change in the integrated twist.

    Returns:
        Directional derivatives of velocity, acceleration without bias and convective
        acceleration, in that order.
    """
    z = omega[0]
    cutoff = wp.float64(0.0)
    values = planar_left_jacobian_coefficients(z, cutoff)
    slopes = planar_left_jacobian_derivatives(z, values)
    second = planar_left_jacobian_second_derivatives(z, values, slopes, cutoff)
    A = _small_adjoint(omega)
    A2 = A * A
    B = _small_adjoint(omega_dot)
    D = _small_adjoint(direction)
    dx = wp.float64(2.0) * z * direction[0]
    x_dot = wp.float64(2.0) * z * omega_dot[0]
    dx_dot = wp.float64(2.0) * direction[0] * omega_dot[0]
    dT = _left_jacobian_directional_derivative(A, A2, D, dx, values, slopes)
    mixed = second * (x_dot * dx) + slopes * dx_dot
    dTd = (
        mixed[0] * A
        + mixed[1] * A2
        + x_dot * (slopes[0] * D + slopes[1] * (D * A + A * D))
        + dx * (slopes[0] * B + slopes[1] * (B * A + A * B))
        + values[2] * (D * B + B * D)
    )
    return dT * omega_dot, dT * omega_ddot, dTd * omega_dot


@wp.func
def convective_acceleration_and_direction(
    omega: wp.vec3d,
    omega_dot: wp.vec3d,
    omega_direction: wp.vec3d,
    omega_dot_direction: wp.vec3d,
) -> tuple[wp.vec3d, wp.vec3d]:
    """Evaluate the convective acceleration and its variation together.

    With ``T`` the SE(2) left Jacobian, the convective acceleration is
    ``Td @ omega_dot``. This is the acceleration of
    ``local_motion_directional_derivatives`` with zero twist acceleration,
    sharing one evaluation of the tangent coefficients between the value and
    its direction and skipping the pose and velocity directions.

    Args:
        omega: Integrated planar twist in angular, x and y order.
        omega_dot: Integrated twist velocity.
        omega_direction: Variation of ``omega``.
        omega_dot_direction: Variation of ``omega_dot``.

    Returns:
        ``Td @ omega_dot`` and its variation in the proximal frame.
    """
    z = omega[0]
    cutoff = wp.float64(0.0)
    values = planar_left_jacobian_coefficients(z, cutoff)
    slopes = planar_left_jacobian_derivatives(z, values)
    second = planar_left_jacobian_second_derivatives(z, values, slopes, cutoff)
    A = _small_adjoint(omega)
    A2 = A * A
    B = _small_adjoint(omega_dot)
    D = _small_adjoint(omega_direction)
    x_dot = wp.float64(2.0) * z * omega_dot[0]
    dx = wp.float64(2.0) * z * omega_direction[0]
    dx_dot = wp.float64(2.0) * omega_direction[0] * omega_dot[0]
    Td = _left_jacobian_directional_derivative(A, A2, B, x_dot, values, slopes)
    # Td is linear in the rate, so its rate variation reuses the same form.
    dT_rate = _left_jacobian_directional_derivative(
        A,
        A2,
        _small_adjoint(omega_dot_direction),
        wp.float64(2.0) * z * omega_dot_direction[0],
        values,
        slopes,
    )
    mixed = second * (x_dot * dx) + slopes * dx_dot
    dTd = (
        mixed[0] * A
        + mixed[1] * A2
        + x_dot * (slopes[0] * D + slopes[1] * (D * A + A * D))
        + dx * (slopes[0] * B + slopes[1] * (B * A + A * B))
        + values[2] * (D * B + B * D)
    )
    value = Td * omega_dot
    direction = (dTd + dT_rate) * omega_dot + Td * omega_dot_direction
    return value, direction


@wp.func
def wrench_projection_directional_derivative(
    omega: wp.vec3d, wrench: wp.vec3d, direction: wp.vec3d
) -> wp.vec3d:
    """Differentiate J.T @ wrench with the planar wrench held fixed.

    Args:
        omega: Integrated planar twist in angular, x and y order.
        wrench: Fixed wrench in moment, x force and y force order.
        direction: Change in the integrated twist.

    Returns:
        Directional derivative of the transposed tangent action on the wrench.
    """
    z = omega[0]
    values = planar_left_jacobian_coefficients(z, wp.float64(0.0))
    slopes = planar_left_jacobian_derivatives(z, values)
    dx = wp.float64(2.0) * z * direction[0]
    A = _small_adjoint(omega)
    dT = _left_jacobian_directional_derivative(
        A, A * A, _small_adjoint(direction), dx, values, slopes
    )
    return wp.transpose(dT) * wrench


@wp.func
def local_motion_directional_derivatives(
    omega: wp.vec3d,
    omega_dot: wp.vec3d,
    omega_ddot: wp.vec3d,
    omega_direction: wp.vec3d,
    omega_dot_direction: wp.vec3d,
    omega_ddot_direction: wp.vec3d,
) -> tuple[wp.vec3d, wp.vec3d, wp.vec3d]:
    """Differentiate the local motion of one planar node along a twist variation.

    With ``T`` the SE(2) left Jacobian, velocity is ``T @ omega_dot`` and
    acceleration is ``T @ omega_ddot + Td @ omega_dot``. As in the SE(3) helper,
    the caller supplies complete variations of the integrated twist and its
    time derivatives, including any terms from a changing coordinate basis.

    Args:
        omega: Integrated planar twist in angular, x and y order.
        omega_dot: Integrated twist velocity.
        omega_ddot: Integrated twist acceleration.
        omega_direction: Variation of ``omega``.
        omega_dot_direction: Variation of ``omega_dot``.
        omega_ddot_direction: Variation of ``omega_ddot``.

    Returns:
        Pose direction ``T @ omega_direction`` and the variations of local
        velocity and acceleration in the proximal frame.
    """
    velocity_q, acceleration_q, convective_q = integrated_twist_directional_derivatives(
        omega, omega_dot, omega_ddot, omega_direction
    )
    z = omega[0]
    values = planar_left_jacobian_coefficients(z, wp.float64(0.0))
    slopes = planar_left_jacobian_derivatives(z, values)
    A = _small_adjoint(omega)
    A2 = A * A
    T = wp.identity(n=3, dtype=wp.float64) + values[1] * A + values[2] * A2
    Td = _left_jacobian_directional_derivative(
        A,
        A2,
        _small_adjoint(omega_dot),
        wp.float64(2.0) * z * omega_dot[0],
        values,
        slopes,
    )
    # The rate enters both Td and the vector it acts on in Td @ omega_dot.
    dT_rate = _left_jacobian_directional_derivative(
        A,
        A2,
        _small_adjoint(omega_dot_direction),
        wp.float64(2.0) * z * omega_dot_direction[0],
        values,
        slopes,
    )
    pose = T * omega_direction
    velocity = velocity_q + T * omega_dot_direction
    acceleration = (
        acceleration_q
        + convective_q
        + dT_rate * omega_dot
        + Td * omega_dot_direction
        + T * omega_ddot_direction
    )
    return pose, velocity, acceleration

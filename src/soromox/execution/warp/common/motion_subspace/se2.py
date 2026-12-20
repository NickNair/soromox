# ruff: noqa: UP018
"""Planar motion and wrench derivatives with fixed twist rates.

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

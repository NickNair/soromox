"""Directional derivatives of SE(3) tangent maps for analytical Warp dynamics.

These functions are the matrix-free Warp counterparts of the derivative
blocks in :mod:`soromox.utils.motion_subspace`. Each call differentiates
along one integrated-twist direction, so a caller handling several
configuration directions evaluates one call per direction instead of forming
``6 x n`` Jacobian blocks.

All spatial vectors use angular-first ordering. ``T = J_l(omega)`` denotes the
SE(3) left tangent map ``I + c1 A + c2 A^2 + c3 A^3 + c4 A^4`` with
``A = ad(omega)``, and the coefficients depend on ``x = |omega[:3]|^2``.
"""

from __future__ import annotations

import warp as wp

from soromox.execution.warp.common.se3 import (
    Vec6d,
    _ad_action,
    _left_coefficient_x_derivatives,
    _left_coefficient_x_second_derivatives,
    _left_coefficients,
)
from soromox.execution.warp.common.spatial import momentum_wrench

wp.set_module_options({"enable_backward": False})


@wp.func
def _rotation_dot(left: Vec6d, right: Vec6d) -> wp.float64:
    """Return the dot product of the rotational parts of two spatial vectors.

    Args:
        left: First spatial vector.
        right: Second spatial vector.

    Returns:
        ``left[:3] @ right[:3]``.
    """
    return left[0] * right[0] + left[1] * right[1] + left[2] * right[2]


@wp.func
def _tangent_directions(
    omega: Vec6d,
    omega_dot: Vec6d,
    omega_ddot: Vec6d,
    direction: Vec6d,
):
    """Differentiate tangent-map motion terms along one twist direction.

    Matrix-free counterpart of ``_integrated_twist_derivative_blocks`` in
    :mod:`soromox.utils.motion_subspace`, with an identity coordinate map and
    one direction. The twist rates ``omega_dot`` and ``omega_ddot`` are held
    fixed; only ``omega`` moves.

    Args:
        omega: Integrated twist.
        omega_dot: Integrated-twist velocity.
        omega_ddot: Integrated-twist acceleration.
        direction: Direction ``d(omega)`` of the integrated twist.

    Returns:
        Tuple ``(velocity, acceleration, convective)``: the derivatives of
        ``T @ omega_dot``, ``T @ omega_ddot`` and ``Td @ omega_dot`` along
        ``direction``, where ``Td`` is the time derivative of ``T``.
    """
    angle_sq = _rotation_dot(omega, omega)
    angle_sq_rate = wp.float64(2.0) * _rotation_dot(omega, omega_dot)
    angle_sq_direction = wp.float64(2.0) * _rotation_dot(omega, direction)
    angle_sq_rate_direction = wp.float64(2.0) * _rotation_dot(omega_dot, direction)
    c = _left_coefficients(angle_sq)
    cx = _left_coefficient_x_derivatives(angle_sq)
    cxx = _left_coefficient_x_second_derivatives(angle_sq)

    # Differentiate A**r @ w recursively: D(A @ z) = -ad(z) @ Z + A @ Dz. The
    # rate terms propagate the time derivative of the same recurrence.
    velocity_power = omega_dot
    acceleration_power = omega_ddot
    rate_power = Vec6d()
    velocity_q = Vec6d()
    acceleration_q = Vec6d()
    rate_q = Vec6d()
    velocity = Vec6d()
    acceleration = Vec6d()
    convective = Vec6d()
    for r in range(4):
        rate_q = (
            _ad_action(omega_dot, velocity_q)
            - _ad_action(rate_power, direction)
            + _ad_action(omega, rate_q)
        )
        rate_power = _ad_action(omega_dot, velocity_power) + _ad_action(
            omega, rate_power
        )
        velocity_q = _ad_action(omega, velocity_q) - _ad_action(
            velocity_power, direction
        )
        acceleration_q = _ad_action(omega, acceleration_q) - _ad_action(
            acceleration_power, direction
        )
        velocity_power = _ad_action(omega, velocity_power)
        acceleration_power = _ad_action(omega, acceleration_power)
        velocity += cx[r] * angle_sq_direction * velocity_power + c[r] * velocity_q
        acceleration += (
            cx[r] * angle_sq_direction * acceleration_power + c[r] * acceleration_q
        )
        convective += (
            angle_sq_direction
            * (cxx[r] * angle_sq_rate * velocity_power + cx[r] * rate_power)
            + cx[r] * angle_sq_rate_direction * velocity_power
            + cx[r] * angle_sq_rate * velocity_q
            + c[r] * rate_q
        )
    return velocity, acceleration, convective


@wp.func
def _tangent_transpose_direction(
    omega: Vec6d, wrench: Vec6d, direction: Vec6d
) -> Vec6d:
    """Differentiate the transposed tangent action on a fixed wrench.

    Matrix-free counterpart of ``_integrated_wrench_projection_jacobian`` in
    :mod:`soromox.utils.motion_subspace`, with an identity coordinate map and
    one direction. The caller applies the transposed coordinate basis.

    Args:
        omega: Integrated twist.
        wrench: Spatial wrench ``[moment, force]``, held fixed.
        direction: Direction ``d(omega)`` of the integrated twist.

    Returns:
        Derivative of ``T.T @ wrench`` along ``direction``.
    """
    angle_sq = _rotation_dot(omega, omega)
    angle_sq_direction = wp.float64(2.0) * _rotation_dot(omega, direction)
    c = _left_coefficients(angle_sq)
    cx = _left_coefficient_x_derivatives(angle_sq)

    # momentum_wrench(xi, w) = -ad(xi).T @ w, so the transposed powers are
    # A.T @ p = -momentum_wrench(omega, p) and D(A.T)[d] @ p = -momentum_wrench(d, p).
    power = wrench
    power_direction = Vec6d()
    result = Vec6d()
    for r in range(4):
        power_direction = -momentum_wrench(omega, power_direction) - momentum_wrench(
            direction, power
        )
        power = -momentum_wrench(omega, power)
        result += c[r] * power_direction + cx[r] * angle_sq_direction * power
    return result

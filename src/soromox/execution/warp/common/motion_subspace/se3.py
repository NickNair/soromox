"""Directional derivatives of SE(3) tangent maps for analytical Warp dynamics.

These functions are the matrix-free Warp counterparts of the derivative
blocks in :mod:`soromox.utils.motion_subspace.se3`. Each call differentiates
along one integrated-twist direction, so a caller handling several
configuration directions evaluates one call per direction instead of forming
``6 x n`` Jacobian blocks.

All spatial vectors use angular-first ordering. ``T = J_l(omega)`` denotes the
SE(3) left tangent map ``I + c1 A + c2 A^2 + c3 A^3 + c4 A^4`` with
``A = ad(omega)``, and the coefficients depend on ``x = |omega[:3]|^2``.
"""

from __future__ import annotations

import warp as wp

from soromox.execution.warp.common.lie_algebra.jacobian_coefficients import (
    spatial_left_jacobian_coefficients,
    spatial_left_jacobian_derivatives,
    spatial_left_jacobian_second_derivatives,
)
from soromox.execution.warp.common.se3 import (
    Vec6d,
    _ad_action,
    _angular_dot,
    _left_action,
    _left_total_derivative_action,
)
from soromox.execution.warp.common.spatial import momentum_wrench

wp.set_module_options({"enable_backward": False})


@wp.func
def integrated_twist_directional_derivatives(
    omega: Vec6d,
    omega_dot: Vec6d,
    omega_ddot: Vec6d,
    direction: Vec6d,
) -> tuple[Vec6d, Vec6d, Vec6d]:
    """Differentiate tangent-map motion terms along one twist direction.

    Matrix-free counterpart of ``integrated_twist_derivative_blocks`` in
    :mod:`soromox.utils.motion_subspace.se3`, with an identity coordinate map and
    one direction. The twist rates ``omega_dot`` and ``omega_ddot`` are held
    fixed. Only ``omega`` moves.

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
    angle_sq = _angular_dot(omega, omega)
    angle_sq_rate = wp.float64(2.0) * _angular_dot(omega, omega_dot)
    angle_sq_direction = wp.float64(2.0) * _angular_dot(omega, direction)
    angle_sq_rate_direction = wp.float64(2.0) * _angular_dot(omega_dot, direction)
    c = spatial_left_jacobian_coefficients(angle_sq)
    cx = spatial_left_jacobian_derivatives(angle_sq)
    cxx = spatial_left_jacobian_second_derivatives(angle_sq, cx)

    # Differentiate A**r @ w recursively: D(A @ z) = -ad(z) @ direction + A @ Dz. The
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
def wrench_projection_directional_derivative(
    omega: Vec6d, wrench: Vec6d, direction: Vec6d
) -> Vec6d:
    """Differentiate the transposed tangent action on a fixed wrench.

    Matrix-free counterpart of ``integrated_wrench_projection_jacobian`` in
    :mod:`soromox.utils.motion_subspace.se3`, with an identity coordinate map and
    one direction. The caller applies the transposed coordinate basis.

    Args:
        omega: Integrated twist.
        wrench: Spatial wrench ``[moment, force]``, held fixed.
        direction: Direction ``d(omega)`` of the integrated twist.

    Returns:
        Derivative of ``T.T @ wrench`` along ``direction``.
    """
    angle_sq = _angular_dot(omega, omega)
    angle_sq_direction = wp.float64(2.0) * _angular_dot(omega, direction)
    c = spatial_left_jacobian_coefficients(angle_sq)
    cx = spatial_left_jacobian_derivatives(angle_sq)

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


@wp.func
def motion_subspace_directional_derivatives(
    omega: Vec6d,
    omega_dot: Vec6d,
    omega_ddot: Vec6d,
    direction_q: Vec6d,
    basis_dot_q: Vec6d,
    basis_acceleration_q: Vec6d,
    direction_v: Vec6d,
    basis_dot_v: Vec6d,
    direction_a: Vec6d,
) -> tuple[Vec6d, Vec6d, Vec6d]:
    """Differentiate the local motion of one node along paired state directions.

    Matrix-free counterpart of ``motion_subspace_with_derivatives`` in
    :mod:`soromox.utils.motion_subspace`, contracted with one direction of each
    state. With ``S = T @ basis``, the local velocity is ``S @ v`` and the local
    acceleration ``S @ a + Sd @ v``.

    Args:
        omega: Integrated twist.
        omega_dot: Integrated-twist velocity ``basis @ v``.
        omega_ddot: Integrated-twist acceleration ``basis @ a + D(basis)[v] @ v``.
        direction_q: Direction ``d(omega)`` along ``dq``, ``basis @ dq``.
        basis_dot_q: ``D(basis)[v] @ dq``; zero for a constant basis.
        basis_acceleration_q: ``D(basis)[a] @ dq``; zero for a constant basis.
        direction_v: Direction ``d(omega)`` along ``dv``, ``basis @ dv``.
        basis_dot_v: ``D(basis)[v] @ dv``; zero for a constant basis.
        direction_a: Direction ``d(omega)`` along ``da``, ``basis @ da``.

    Returns:
        Tuple ``(pose, velocity, acceleration)``: ``S @ dq`` and the
        derivatives of the local velocity and acceleration along
        ``(dq, dv, da)``.
    """
    angle_sq = _angular_dot(omega, omega)
    angle_sq_rate = wp.float64(2.0) * _angular_dot(omega, omega_dot)
    c = spatial_left_jacobian_coefficients(angle_sq)
    c_rate = angle_sq_rate * spatial_left_jacobian_derivatives(angle_sq)
    velocity_q, acceleration_q, convective_q = integrated_twist_directional_derivatives(
        omega, omega_dot, omega_ddot, direction_q
    )
    # The configuration directions of the basis rate and the velocity
    # direction of the twist enter the velocity and acceleration together.
    rate = basis_dot_q + direction_v
    velocity_rate, _, _ = integrated_twist_directional_derivatives(
        omega, omega_dot, omega_ddot, rate
    )
    # S @ da, the velocity-direction basis rate from both Sd @ dv and the
    # velocity Jacobian, and the basis acceleration act through T alone.
    tangent_only = basis_acceleration_q + wp.float64(2.0) * basis_dot_v + direction_a
    pose = _left_action(omega, direction_q, c)
    velocity = velocity_q + _left_action(omega, rate, c)
    acceleration = (
        acceleration_q
        + convective_q
        + velocity_rate
        + _left_total_derivative_action(omega, omega_dot, rate, Vec6d(), c, c_rate)
        + _left_action(omega, tangent_only, c)
    )
    return pose, velocity, acceleration

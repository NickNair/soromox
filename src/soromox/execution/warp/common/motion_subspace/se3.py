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
    _angular_linear_dot,
    _left_action,
    _left_total_derivative_action,
    _reduced_action,
    _reduced_weights,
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
def local_motion_directional_derivatives(
    omega: Vec6d,
    omega_dot: Vec6d,
    omega_ddot: Vec6d,
    omega_direction: Vec6d,
    omega_dot_direction: Vec6d,
    omega_ddot_direction: Vec6d,
) -> tuple[Vec6d, Vec6d, Vec6d]:
    """Differentiate the local motion of one node along a twist variation.

    Matrix-free counterpart of ``motion_subspace_with_derivatives`` in
    :mod:`soromox.utils.motion_subspace`. With ``T`` the tangent map of
    ``omega``, the local velocity is ``T @ omega_dot`` and the local
    acceleration ``T @ omega_ddot + Td @ omega_dot``. The caller assembles the
    variations from its coordinate map. For a coordinate Jacobian ``B`` and
    state directions ``(dq, dv, da)``, they are ``B @ dq``,
    ``B @ dv + D(B)[v] @ dq`` and
    ``B @ da + D(B)[a] @ dq + 2 D(B)[v] @ dv + D²(B)[v, v] @ dq``.

    Args:
        omega: Integrated twist.
        omega_dot: Integrated-twist velocity.
        omega_ddot: Integrated-twist acceleration.
        omega_direction: Variation of ``omega``.
        omega_dot_direction: Variation of ``omega_dot``.
        omega_ddot_direction: Variation of ``omega_ddot``.

    Returns:
        Tuple ``(pose, velocity, acceleration)``: ``T @ omega_direction`` and
        the variations of the local velocity and acceleration in the proximal
        frame.
    """
    angle_sq = _angular_dot(omega, omega)
    angle_sq_rate = wp.float64(2.0) * _angular_dot(omega, omega_dot)
    c = spatial_left_jacobian_coefficients(angle_sq)
    c_rate = angle_sq_rate * spatial_left_jacobian_derivatives(angle_sq)
    velocity_q, acceleration_q, convective_q = integrated_twist_directional_derivatives(
        omega, omega_dot, omega_ddot, omega_direction
    )
    velocity_rate, _, _ = integrated_twist_directional_derivatives(
        omega, omega_dot, omega_ddot, omega_dot_direction
    )
    pose = _left_action(omega, omega_direction, c)
    velocity = velocity_q + _left_action(omega, omega_dot_direction, c)
    acceleration = (
        acceleration_q
        + convective_q
        + velocity_rate
        + _left_total_derivative_action(
            omega, omega_dot, omega_dot_direction, Vec6d(), c, c_rate
        )
        + _left_action(omega, omega_ddot_direction, c)
    )
    return pose, velocity, acceleration


@wp.func
def _reduced_weight_direction(
    angle_sq: wp.float64,
    twice_angular_linear_dot: wp.float64,
    coefficients: wp.vec4d,
    coefficient_direction: wp.vec4d,
    angle_sq_direction: wp.float64,
    twice_angular_linear_dot_direction: wp.float64,
) -> wp.vec4d:
    """Differentiate ``_reduced_weights`` along one direction.

    Args:
        angle_sq: Squared rotation angle ``x``.
        twice_angular_linear_dot: ``k``, twice the angular-linear dot product.
        coefficients: Tangent coefficients at ``x``.
        coefficient_direction: Their variation.
        angle_sq_direction: Variation of ``x``.
        twice_angular_linear_dot_direction: Variation of ``k``.

    Returns:
        Variation of the weights of A, A², L A and L A².
    """
    return _reduced_weights(
        angle_sq, twice_angular_linear_dot, coefficient_direction
    ) - wp.vec4d(
        angle_sq_direction * coefficients[2],
        angle_sq_direction * coefficients[3],
        twice_angular_linear_dot_direction * coefficients[2],
        twice_angular_linear_dot_direction * coefficients[3],
    )


@wp.func
def local_motion_and_directions(
    omega: Vec6d,
    omega_dot: Vec6d,
    omega_ddot: Vec6d,
    omega_direction: Vec6d,
    omega_dot_direction: Vec6d,
    omega_ddot_direction: Vec6d,
    with_acceleration: bool,
) -> tuple[Vec6d, Vec6d, Vec6d, Vec6d]:
    """Evaluate the local motion of one node and its variation together.

    Same velocity and acceleration as ``local_motion_directional_derivatives``,
    written with the reduced tangent ``T = I + w0 A + w1 A² + w2 L A + w3 L A²``
    used by ``_left_action``. All terms share the coefficients of one squared
    angle and the brackets ``ad(omega) omega_dot`` and its square. With
    ``with_acceleration`` false, only the velocity and its variation are
    evaluated.

    Args:
        omega: Integrated twist.
        omega_dot: Integrated-twist velocity.
        omega_ddot: Integrated-twist acceleration.
        omega_direction: Variation of ``omega``.
        omega_dot_direction: Variation of ``omega_dot``.
        omega_ddot_direction: Variation of ``omega_ddot``.
        with_acceleration: Whether to evaluate the acceleration terms.

    Returns:
        Velocity ``T omega_dot``, its variation, the acceleration
        ``T omega_ddot + Td omega_dot`` and its variation, in the proximal
        frame. The acceleration terms are zero unless requested.
    """
    two = wp.float64(2.0)
    x = _angular_dot(omega, omega)
    k = two * _angular_linear_dot(omega, omega)
    c = spatial_left_jacobian_coefficients(x)
    cx = spatial_left_jacobian_derivatives(x)
    weights = _reduced_weights(x, k, c)

    # Variation along the twist direction.
    x_d = two * _angular_dot(omega, omega_direction)
    k_d = two * (
        _angular_linear_dot(omega_direction, omega)
        + _angular_linear_dot(omega, omega_direction)
    )
    c_d = x_d * cx
    weights_d = _reduced_weight_direction(x, k, c, c_d, x_d, k_d)

    p = _ad_action(omega, omega_dot)
    q = _ad_action(omega, p)
    dp = _ad_action(omega_direction, omega_dot) + _ad_action(omega, omega_dot_direction)
    dq = _ad_action(omega_direction, p) + _ad_action(omega, dp)
    velocity = omega_dot + _reduced_action(p, q, weights)
    velocity_direction = (
        omega_dot_direction
        + _reduced_action(dp, dq, weights)
        + _reduced_action(p, q, weights_d)
    )
    acceleration = Vec6d()
    acceleration_direction = Vec6d()
    if with_acceleration:
        # Time derivative along omega_dot. ad(omega_dot) omega_dot vanishes.
        x_t = two * _angular_dot(omega, omega_dot)
        k_t = two * (
            _angular_linear_dot(omega_dot, omega)
            + _angular_linear_dot(omega, omega_dot)
        )
        c_t = x_t * cx
        weights_t = _reduced_weight_direction(x, k, c, c_t, x_t, k_t)
        tp = _ad_action(omega, omega_ddot)
        tq = _ad_action(omega_dot, p) + _ad_action(omega, tp)
        acceleration = (
            omega_ddot
            + _reduced_action(tp, tq, weights)
            + _reduced_action(p, q, weights_t)
        )

        # Variation of the time derivative. The bracket of omega_dot with
        # itself stays zero, so tp varies only through omega and omega_ddot.
        x_td = two * (
            _angular_dot(omega_direction, omega_dot)
            + _angular_dot(omega, omega_dot_direction)
        )
        k_td = two * (
            _angular_linear_dot(omega_dot_direction, omega)
            + _angular_linear_dot(omega_dot, omega_direction)
            + _angular_linear_dot(omega_direction, omega_dot)
            + _angular_linear_dot(omega, omega_dot_direction)
        )
        cxx = spatial_left_jacobian_second_derivatives(x, cx)
        c_td = x_td * cx + (x_t * x_d) * cxx
        weights_td = (
            _reduced_weight_direction(x, k, c_t, c_td, x_d, k_d)
            - wp.vec4d(x_td * c[2], x_td * c[3], k_td * c[2], k_td * c[3])
            - wp.vec4d(x_t * c_d[2], x_t * c_d[3], k_t * c_d[2], k_t * c_d[3])
        )
        dtp = _ad_action(omega_direction, omega_ddot) + _ad_action(
            omega, omega_ddot_direction
        )
        dtq = (
            _ad_action(omega_dot_direction, p)
            + _ad_action(omega_dot, dp)
            + _ad_action(omega_direction, tp)
            + _ad_action(omega, dtp)
        )
        acceleration_direction = (
            omega_ddot_direction
            + _reduced_action(dtp, dtq, weights)
            + _reduced_action(tp, tq, weights_d)
            + _reduced_action(dp, dq, weights_t)
            + _reduced_action(p, q, weights_td)
        )
    return velocity, velocity_direction, acceleration, acceleration_direction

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
    _ad_action,
    _angular_dot,
    _angular_linear_dot,
    _left_action,
    _reduced_action,
    _reduced_weights,
)
from soromox.execution.warp.common.spatial import momentum_wrench

wp.set_module_options({"enable_backward": False})


@wp.func
def integrated_twist_directional_derivatives(
    omega: wp.spatial_vectord,
    omega_dot: wp.spatial_vectord,
    omega_ddot: wp.spatial_vectord,
    direction: wp.spatial_vectord,
) -> tuple[wp.spatial_vectord, wp.spatial_vectord, wp.spatial_vectord]:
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
    rate_power = wp.spatial_vectord()
    velocity_q = wp.spatial_vectord()
    acceleration_q = wp.spatial_vectord()
    rate_q = wp.spatial_vectord()
    velocity = wp.spatial_vectord()
    acceleration = wp.spatial_vectord()
    convective = wp.spatial_vectord()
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
    omega: wp.spatial_vectord, wrench: wp.spatial_vectord, direction: wp.spatial_vectord
) -> wp.spatial_vectord:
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
    power_direction = wp.spatial_vectord()
    result = wp.spatial_vectord()
    for r in range(4):
        power_direction = -momentum_wrench(omega, power_direction) - momentum_wrench(
            direction, power
        )
        power = -momentum_wrench(omega, power)
        result += c[r] * power_direction + cx[r] * angle_sq_direction * power
    return result


@wp.func
def motion_and_directions(
    omega: wp.spatial_vectord,
    omega_dot: wp.spatial_vectord,
    omega_ddot: wp.spatial_vectord,
    weights: wp.vec4d,
    weights_dot: wp.vec4d,
    omega_direction: wp.spatial_vectord,
    omega_dot_direction: wp.spatial_vectord,
    omega_ddot_direction: wp.spatial_vectord,
    weights_direction: wp.vec4d,
    weights_dot_direction: wp.vec4d,
    with_acceleration: bool,
) -> tuple[
    wp.spatial_vectord, wp.spatial_vectord, wp.spatial_vectord, wp.spatial_vectord
]:
    """Evaluate motion and variations with reduced left or right tangent weights.

    The tangent is I + w0 A + w1 A² + w2 L A + w3 L A², where
    A = ad(omega) and L copies the angular block to the linear block.
    Its time derivative acts on omega_dot. The first bracket's time
    derivative simplifies because ad(omega_dot) omega_dot is zero.

    Args:
        omega: Integrated twist in angular, linear order.
        omega_dot: Time derivative of the twist.
        omega_ddot: Second time derivative of the twist.
        weights: Reduced tangent weights in the chosen frame.
        weights_dot: Time derivative of the weights.
        omega_direction: Variation of the twist.
        omega_dot_direction: Variation of its time derivative.
        omega_ddot_direction: Variation of its second time derivative.
        weights_direction: Variation of the weights.
        weights_dot_direction: Variation of the weight rates.
        with_acceleration: Evaluate acceleration for the motion column.

    Returns:
        Local velocity and acceleration, then their variations in matching
        order. Both acceleration terms are zero for an axis column.
    """
    p = _ad_action(omega, omega_dot)
    q = _ad_action(omega, p)
    dp = _ad_action(omega_direction, omega_dot) + _ad_action(omega, omega_dot_direction)
    dq = _ad_action(omega_direction, p) + _ad_action(omega, dp)
    velocity = omega_dot + _reduced_action(p, q, weights)
    velocity_direction = (
        omega_dot_direction
        + _reduced_action(dp, dq, weights)
        + _reduced_action(p, q, weights_direction)
    )
    acceleration = wp.spatial_vectord()
    acceleration_direction = wp.spatial_vectord()
    if with_acceleration:
        tp = _ad_action(omega, omega_ddot)
        tq = _ad_action(omega_dot, p) + _ad_action(omega, tp)
        acceleration = (
            omega_ddot
            + _reduced_action(tp, tq, weights)
            + _reduced_action(p, q, weights_dot)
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
            + _reduced_action(tp, tq, weights_direction)
            + _reduced_action(dp, dq, weights_dot)
            + _reduced_action(p, q, weights_dot_direction)
        )
    return velocity, acceleration, velocity_direction, acceleration_direction


@wp.func
def _weight_correction(x: wp.float64, k: wp.float64, c: wp.vec4d) -> wp.vec4d:
    """Return the part of the reduced weights linear in the two invariants.

    Args:
        x: Variation of squared angle.
        k: Variation of twice the angular and linear dot product.
        c: Tangent coefficients or their variations.

    Returns:
        Contributions from the varying reduction of A³ and A⁴.
    """
    return wp.vec4d(-x * c[2], -x * c[3], -k * c[2], -k * c[3])


@wp.func
def local_motion_directional_derivatives(
    omega: wp.spatial_vectord,
    omega_dot: wp.spatial_vectord,
    omega_ddot: wp.spatial_vectord,
    omega_direction: wp.spatial_vectord,
    omega_dot_direction: wp.spatial_vectord,
    omega_ddot_direction: wp.spatial_vectord,
) -> tuple[wp.spatial_vectord, wp.spatial_vectord, wp.spatial_vectord]:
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
    # Reduce A³ and A⁴ once. The mixed derivative differentiates both the
    # coefficients and the two invariants in the reduction.
    two = wp.float64(2.0)
    x = _angular_dot(omega, omega)
    xt = two * _angular_dot(omega, omega_dot)
    dx = two * _angular_dot(omega, omega_direction)
    dxt = two * (
        _angular_dot(omega_dot, omega_direction)
        + _angular_dot(omega, omega_dot_direction)
    )
    k = two * _angular_linear_dot(omega, omega)
    kt = two * (
        _angular_linear_dot(omega_dot, omega) + _angular_linear_dot(omega, omega_dot)
    )
    dk = two * (
        _angular_linear_dot(omega_direction, omega)
        + _angular_linear_dot(omega, omega_direction)
    )
    dkt = two * (
        _angular_linear_dot(omega_dot_direction, omega)
        + _angular_linear_dot(omega, omega_dot_direction)
        + _angular_linear_dot(omega_dot, omega_direction)
        + _angular_linear_dot(omega_direction, omega_dot)
    )
    c = spatial_left_jacobian_coefficients(x)
    cx = spatial_left_jacobian_derivatives(x)
    cxx = spatial_left_jacobian_second_derivatives(x, cx)
    weights = _reduced_weights(x, k, c)
    slope = _reduced_weights(x, k, cx)
    rate = xt * slope + _weight_correction(xt, kt, c)
    direction = dx * slope + _weight_correction(dx, dk, c)
    rate_direction = (
        dxt * slope
        + (dx * xt) * _reduced_weights(x, k, cxx)
        + _weight_correction(dxt, dkt, c)
        + _weight_correction(two * dx * xt, dk * xt + kt * dx, cx)
    )
    _, _, velocity, acceleration = motion_and_directions(
        omega,
        omega_dot,
        omega_ddot,
        weights,
        rate,
        omega_direction,
        omega_dot_direction,
        omega_ddot_direction,
        direction,
        rate_direction,
        True,
    )
    return _left_action(omega, omega_direction, c), velocity, acceleration

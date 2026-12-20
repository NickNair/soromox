"""Spatial motion subspace operations for fixed integrated twist rates."""

import jax
import jax.numpy as jnp
from jax import Array

from soromox.utils.lie_algebra import se3 as algebra


def _adjoint_product(adjoint: Array, columns: Array) -> Array:
    """Apply a spatial adjoint or its transpose to a set of columns.

    Args:
        adjoint: Lie algebra adjoint matrix or its transpose, shape (6, 6).
        columns: Vectors to transform, shape (6, k).

    Returns:
        The matrix product ``adjoint @ columns``, shape (6, k).
    """

    def contract(matrix: Array, vectors: Array) -> Array:
        """Sum each six-term product directly.

        Args:
            matrix: Spatial operator of shape (6, 6).
            vectors: Input columns of shape (6, k).

        Returns:
            Transformed columns of shape (6, k).
        """
        return jnp.sum(matrix[:, :, None] * vectors[None, :, :], axis=1)

    # The reduction fuses with the recurrence and its reverse pass on CUDA.
    # It also speeds up float32 directions on CPU, where native matmul is
    # faster for double precision.
    if adjoint.dtype == columns.dtype == jnp.float32:
        return contract(adjoint, columns)
    return jax.lax.platform_dependent(
        adjoint, columns, cuda=contract, default=jnp.matmul
    )


@jax.default_matmul_precision("highest")
def integrated_twist_derivative_blocks(
    omega: Array,
    basis: Array,
    omega_dot: Array,
    omega_ddot: Array,
    twist_directions: Array,
    *,
    pose_eps: float | Array,
    tangent_eps: float | Array,
) -> tuple[Array, ...]:
    """Evaluate spatial motion derivatives with the basis and twist rates fixed.

    Args:
        omega: Integrated spatial twist of shape (6,).
        basis: Fixed coordinate basis of shape (6, n).
        omega_dot: Integrated twist velocity of shape (6,).
        omega_ddot: Integrated twist acceleration of shape (6,).
        twist_directions: Integrated twist directions of shape (6, k). Use the basis for
            all coordinate directions.
        pose_eps: Small-angle threshold in radians for the exponential map.
        tangent_eps: Requested Jacobian series cutoff in radians, bounded to [2, 3].

    Returns:
        The pose of shape (4, 4), the subspace and its rate of shape (6, n), then the
        directional derivatives of velocity, acceleration without bias and convective
        acceleration, each of shape (6, k).
    """

    # Coefficient derivatives are with respect to x = ||omega[:3]||**2.
    # Using x avoids divisions by the rotation angle, including at zero.
    angle_sq = jnp.dot(omega[:3], omega[:3])
    angle_sq_rate = 2.0 * jnp.dot(omega[:3], omega_dot[:3])
    coefficients, coefficient_x_derivatives, coefficient_x_second_derivatives = (
        algebra._left_jacobian_coefficients_with_x_derivatives(angle_sq, tangent_eps)
    )

    powers, power_rates = algebra._left_jacobian_powers(omega, omega_dot)
    ad_omega, ad_omega_dot = powers[1], power_rates[1]
    g = algebra.exp(omega, eps=pose_eps)
    T = algebra._left_jacobian_from_powers(powers, coefficients)
    Td = algebra._left_jacobian_directional_derivative_from_powers(
        powers, power_rates, coefficients, coefficient_x_derivatives, angle_sq_rate
    )
    S = T @ basis
    Sd = Td @ basis
    angle_sq_directions = 2.0 * (omega[:3] @ twist_directions[:3])
    angle_sq_rate_directions = 2.0 * (omega_dot[:3] @ twist_directions[:3])

    # Differentiate A**r @ w recursively: D(A @ z) = -ad(z) @ Z + A @ Dz.
    # The mixed block also propagates the time derivative of this recurrence.
    velocity_power, acceleration_power = omega_dot, omega_ddot
    rate_power = jnp.zeros_like(omega_dot)
    velocity_q = jnp.zeros_like(twist_directions)
    acceleration_q = jnp.zeros_like(twist_directions)
    rate_q = jnp.zeros_like(twist_directions)
    deta = jnp.zeros_like(twist_directions)
    dacceleration = jnp.zeros_like(twist_directions)
    dconvective = jnp.zeros_like(twist_directions)
    for r in range(4):
        rate_q = (
            _adjoint_product(ad_omega_dot, velocity_q)
            - _adjoint_product(algebra.small_adjoint(rate_power), twist_directions)
            + _adjoint_product(ad_omega, rate_q)
        )
        rate_power = ad_omega_dot @ velocity_power + ad_omega @ rate_power
        velocity_q = -_adjoint_product(
            algebra.small_adjoint(velocity_power), twist_directions
        ) + _adjoint_product(ad_omega, velocity_q)
        acceleration_q = -_adjoint_product(
            algebra.small_adjoint(acceleration_power), twist_directions
        ) + _adjoint_product(ad_omega, acceleration_q)
        velocity_power = ad_omega @ velocity_power
        acceleration_power = ad_omega @ acceleration_power
        c, cx, cxx = (
            coefficients[r],
            coefficient_x_derivatives[r],
            coefficient_x_second_derivatives[r],
        )
        deta = (
            deta + cx * jnp.outer(velocity_power, angle_sq_directions) + c * velocity_q
        )
        dacceleration = (
            dacceleration
            + cx * jnp.outer(acceleration_power, angle_sq_directions)
            + c * acceleration_q
        )
        dconvective = dconvective + (
            jnp.outer(
                cxx * angle_sq_rate * velocity_power + cx * rate_power,
                angle_sq_directions,
            )
            + cx * jnp.outer(velocity_power, angle_sq_rate_directions)
            + cx * angle_sq_rate * velocity_q
            + c * rate_q
        )
    return g, S, Sd, deta, dacceleration, dconvective


@jax.default_matmul_precision("highest")
def integrated_wrench_projection_jacobian(
    omega: Array,
    basis: Array,
    wrench: Array,
    twist_directions: Array,
    *,
    eps: float | Array,
) -> Array:
    """Differentiate the projected spatial wrench with the basis held fixed.

    Args:
        omega: Integrated spatial twist of shape (6,).
        basis: Fixed coordinate basis of shape (6, n).
        wrench: Fixed spatial wrench of shape (6,) in moment then force order.
        twist_directions: Integrated twist directions of shape (6, k). Use the basis for
            all coordinate directions.
        eps: Requested Taylor cutoff in radians, bounded to [2, 3].

    Returns:
        Directional derivatives of the projected wrench, shape (n, k).
        Each column differentiates ``(J_l(omega) @ basis).T @ wrench``.
    """
    angle_sq = jnp.dot(omega[:3], omega[:3])
    coefficients, coefficient_x_derivatives = (
        algebra._left_jacobian_coefficients_and_x_derivatives(angle_sq, eps)
    )

    # Differentiate transposed polynomial powers acting on the wrench. The
    # six-column twist derivative is independent of the requested seed count.
    transpose_adjoint = algebra.small_adjoint(omega).T
    power = wrench
    power_derivative = jnp.zeros((6, 6), dtype=omega.dtype)
    derivative = jnp.zeros_like(power_derivative)
    angle_gradient = jnp.concatenate((2 * omega[:3], jnp.zeros(3, dtype=omega.dtype)))
    for c, cx in zip(coefficients, coefficient_x_derivatives, strict=True):
        power_derivative = _adjoint_product(
            transpose_adjoint, power_derivative
        ) - algebra.coadjoint_bar(power)
        power = transpose_adjoint @ power
        derivative = (
            derivative + c * power_derivative + cx * jnp.outer(power, angle_gradient)
        )
    return basis.T @ derivative @ twist_directions

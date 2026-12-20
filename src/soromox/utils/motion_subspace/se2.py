"""Planar motion subspace operations for fixed integrated twist rates.

The planar adjoint satisfies A³ = -theta² A, so J = I + cosc A + tanc A².
Only two scalar coefficients enter the directional and mixed derivatives.
"""

import jax
from jax import Array

from soromox.utils.lie_algebra import se2 as algebra
from soromox.utils.lie_algebra.jacobian_coefficients import _forward_second_derivatives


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
    """Evaluate planar motion derivatives with the basis and twist rates fixed.

    Args:
        omega: Integrated planar twist of shape (3,).
        basis: Fixed coordinate basis of shape (3, n).
        omega_dot: Integrated twist velocity of shape (3,).
        omega_ddot: Integrated twist acceleration of shape (3,).
        twist_directions: Integrated twist directions of shape (3, k). Use the basis for
            all coordinate directions.
        pose_eps: Small-angle threshold in radians for the exponential map.
        tangent_eps: Requested Jacobian series cutoff in radians, bounded to [2, 3].

    Returns:
        The pose of shape (3, 3), the subspace and its rate of shape (3, n), then the
        directional derivatives of velocity, acceleration without bias and convective
        acceleration, each of shape (3, k).
    """
    theta = omega[0]
    values, slopes = algebra._left_jacobian_coefficients_and_x_derivatives(
        theta, tangent_eps
    )
    _, _, t = values
    _, dc, dt = slopes
    _, ddc, ddt = _forward_second_derivatives(theta, slopes, eps=tangent_eps)
    A = algebra.small_adjoint(omega)
    A2 = A @ A
    B = algebra.small_adjoint(omega_dot)
    x_dot = 2 * theta * omega_dot[0]
    T = algebra._left_jacobian_from_coefficients(omega, theta, values)
    Td = algebra._left_jacobian_derivative_from_coefficients(
        omega, omega_dot, theta, values, slopes
    )

    def along(direction: Array) -> tuple[Array, Array, Array]:
        """Evaluate one column of each motion derivative.

        Args:
            direction: Planar twist direction of shape (3,).

        Returns:
            Velocity, acceleration without bias and convective derivatives.
        """
        D = algebra.small_adjoint(direction)
        dx = 2 * theta * direction[0]
        dx_dot = 2 * omega_dot[0] * direction[0]
        dT = algebra._left_jacobian_derivative_from_coefficients(
            omega, direction, theta, values, slopes
        )
        dTd = (
            (ddc * x_dot * dx + dc * dx_dot) * A
            + (ddt * x_dot * dx + dt * dx_dot) * A2
            + x_dot * (dc * D + dt * (D @ A + A @ D))
            + dx * (dc * B + dt * (B @ A + A @ B))
            + t * (D @ B + B @ D)
        )
        return dT @ omega_dot, dT @ omega_ddot, dTd @ omega_dot

    blocks = jax.vmap(along, in_axes=1, out_axes=1)(twist_directions)
    g = algebra.exp(omega, eps=pose_eps)
    return g, T @ basis, Td @ basis, *blocks


def integrated_wrench_projection_jacobian(
    omega: Array,
    basis: Array,
    wrench: Array,
    twist_directions: Array,
    *,
    eps: float | Array,
) -> Array:
    """Differentiate the projected planar wrench with the basis held fixed.

    Args:
        omega: Integrated planar twist of shape (3,).
        basis: Fixed coordinate basis of shape (3, n).
        wrench: Fixed planar wrench of shape (3,) in moment then force order.
        twist_directions: Integrated twist directions of shape (3, k). Use the basis for
            all coordinate directions.
        eps: Requested Taylor cutoff in radians, bounded to [2, 3].

    Returns:
        Directional derivatives of the projected wrench, shape (n, k).
        Each column differentiates ``(J_l(omega) @ basis).T @ wrench``.
    """
    values, slopes = algebra._left_jacobian_coefficients_and_x_derivatives(
        omega[0], eps
    )

    def along(direction: Array) -> Array:
        """Differentiate one transposed Jacobian action.

        Args:
            direction: Planar twist direction of shape (3,).

        Returns:
            The derivative of the transformed wrench before projection.
        """
        dT = algebra._left_jacobian_derivative_from_coefficients(
            omega, direction, omega[0], values, slopes
        )
        return dT.T @ wrench

    return basis.T @ jax.vmap(along, in_axes=1, out_axes=1)(twist_directions)

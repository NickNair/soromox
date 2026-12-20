"""Independent scalar and matrix series for Lie algebra tests."""

from fractions import Fraction
from math import factorial

import numpy as np
from scipy.linalg import expm

ANGLES = (
    0.0,
    1e-6,
    0.049,
    0.0761,
    0.0763,
    0.1,
    0.499,
    0.501,
    0.999,
    1.0,
    1.001,
    1.999,
    2.0,
    2.001,
    2.9,
    3.0,
    3.1,
)


def coefficient_reference(angle: float, order: int) -> np.ndarray:
    """Differentiate the unreduced sine and cosine expansions in x = angle².

    Args:
        angle: Signed rotation in radians.
        order: Derivative order with respect to the squared angle.

    Returns:
        The derivatives of sinc, cosc, tanc and the four spatial factors, in that order.
    """
    x = Fraction(angle) ** 2
    result = [Fraction(0)] * 7
    for k in range(order, 36):
        power = (-1) ** k * x ** (k - order) * factorial(k) / factorial(k - order)
        sinc, cosc, tanc, fourth, fifth = (
            power / factorial(2 * k + n) for n in range(1, 6)
        )
        terms = (
            sinc,
            cosc,
            tanc,
            (4 * cosc - sinc) / 2,
            (5 * tanc - cosc) / 2,
            (tanc - 2 * fourth) / 2,
            (fourth - 3 * fifth) / 2,
        )
        result = [a + b for a, b in zip(result, terms, strict=True)]
    return np.asarray(result, dtype=float)


def matrix_series_reference(
    h: float,
    basis: np.ndarray,
    reference: np.ndarray,
    q: np.ndarray,
    velocity: np.ndarray,
    acceleration: np.ndarray,
    wrench: np.ndarray,
) -> tuple[np.ndarray, ...]:
    """Differentiate an unreduced matrix series without scalar SE(3) coefficients.

    Args:
        h: Integration length.
        basis: Constant strain basis of shape (6, n).
        reference: Reference strain of shape (6,).
        q: Generalized coordinates of shape (n,).
        velocity: Generalized velocities of shape (n,).
        acceleration: Generalized accelerations of shape (n,).
        wrench: Fixed spatial wrench of shape (6,).

    Returns:
        Pose, motion subspace and its rate, followed by coordinate Jacobians of
        velocity, acceleration without bias, convective acceleration and projected
        wrench.
    """

    def skew(value: np.ndarray) -> np.ndarray:
        """Build the matrix for a cross product.

        Args:
            value: Three vector components, possibly complex.

        Returns:
            The 3 by 3 skew matrix.
        """
        x, y, z = value
        return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])

    def adjoint(value: np.ndarray) -> np.ndarray:
        """Build the spatial Lie bracket matrix.

        Args:
            value: Angular then linear components of a twist.

        Returns:
            The 6 by 6 adjoint matrix.
        """
        zero = np.zeros((3, 3))
        return np.block([[skew(value[:3]), zero], [skew(value[3:]), skew(value[:3])]])

    z = h * basis
    omega = h * (basis @ q + reference)
    omega_rate = z @ velocity
    k = adjoint(omega)
    rate_k = adjoint(omega_rate)
    direction_k = np.stack([adjoint(column) for column in z.T])
    # Preserve imaginary perturbations for independent complex step checks.
    dtype = np.result_type(k, rate_k, float)
    term = np.eye(6, dtype=dtype)
    rate = np.zeros_like(term)
    partial = np.zeros_like(direction_k, dtype=dtype)
    mixed = np.zeros_like(partial)
    tangent, tangent_rate = term.copy(), rate.copy()
    tangent_partial, tangent_mixed = partial.copy(), mixed.copy()
    # J_l = sum(ad_omega**degree / (degree + 1)!). Differentiate each
    # matrix product directly, independently of the reduced polynomial.
    for degree in range(1, 81):
        denominator = degree + 1
        term, rate, partial, mixed = (
            term @ k / denominator,
            (rate @ k + term @ rate_k) / denominator,
            (partial @ k + term @ direction_k) / denominator,
            (mixed @ k + partial @ rate_k + rate @ direction_k) / denominator,
        )
        tangent += term
        tangent_rate += rate
        tangent_partial += partial
        tangent_mixed += mixed
    hat = np.zeros((4, 4), dtype=dtype)
    hat[:3, :3] = skew(omega[:3])
    hat[:3, 3] = omega[3:]
    return (
        expm(hat),
        tangent @ z,
        tangent_rate @ z,
        np.einsum("nij,j->in", tangent_partial, omega_rate),
        np.einsum("nij,j->in", tangent_partial, z @ acceleration),
        np.einsum("nij,j->in", tangent_mixed, omega_rate),
        np.einsum("nij,jm,i->mn", tangent_partial, z, wrench),
    )


def tangent_reference(
    xi: np.ndarray, rate: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Extract planar or spatial tangent and rate from the unreduced matrix series.

    Args:
        xi: Planar or spatial twist, possibly complex.
        rate: Integrated twist rate with the same shape.

    Returns:
        The left Jacobian and its time derivative in the original twist dimension.
    """
    embed = np.eye(6)[:, [2, 3, 4]] if len(xi) == 3 else np.eye(6)
    zero = np.zeros(6)
    _, tangent, derivative, *_ = matrix_series_reference(
        1.0, np.eye(6), embed @ xi, zero, embed @ rate, zero, zero
    )
    return embed.T @ tangent @ embed, embed.T @ derivative @ embed


def motion_derivative_cases(dim: int) -> tuple[np.ndarray, ...]:
    """Build motion and wrench samples and their independent directional derivatives.

    Args:
        dim: Number of twist components, three for SE(2) or six for SE(3).

    Returns:
        Input rows of twist, rates, wrench and direction, input perturbations,
        output cotangents, expected motion and wrench derivatives, and the
        expected derivative of each seeded output along the perturbation.
    """
    rng = np.random.default_rng(325)
    angles = np.array(
        [0.0, 1e-7, 0.0761, 0.0763, -0.3, 0.999, -1.001, 1.999, 2.0, -2.001, 2.9, 6.0]
    )
    data = rng.normal(size=(len(angles), 5, dim))
    axes = data[:, 0, : dim // 2]
    axes *= (angles / np.linalg.norm(axes, axis=1))[:, None]
    perturbation = rng.normal(size=data.shape)
    seed = rng.normal(size=(len(angles), 4, dim))
    # The planar subgroup occupies [wz, vx, vy] in a spatial twist.
    embed = np.eye(6)[:, [2, 3, 4]] if dim == 3 else np.eye(6)
    expected = []
    # Perturb all five inputs. The imaginary part checks differentiation
    # through the analytical derivatives, including third derivatives of T.
    for twist, v, a, wrench, direction in data + 1e-20j * perturbation:
        ref = matrix_series_reference(
            1.0,
            np.eye(6),
            embed @ twist,
            np.zeros(6),
            embed @ v,
            embed @ a,
            embed @ wrench,
        )
        expected.append([embed.T @ block @ embed @ direction for block in ref[3:]])
    reference_blocks = np.asarray(expected)

    expected_slope = (seed * reference_blocks.imag).sum(axis=(1, 2)) / 1e-20
    return data, perturbation, seed, reference_blocks.real, expected_slope

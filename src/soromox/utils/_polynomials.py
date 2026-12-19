"""Scalar polynomials for JAX arrays."""

from functools import partial

import jax
import jax.numpy as jnp
from jax import Array


@partial(jax.custom_jvp, nondiff_argnums=(1,))
def horner(x: Array, coefficients: tuple[float, ...]) -> Array:
    """Evaluate a fixed polynomial by Horner’s rule.

    Args:
        x: Scalar or array of evaluation points.
        coefficients: Nonempty tuple of scalar coefficients in ascending degree order.

    Returns:
        Polynomial values with the shape of ``x``.

    Raises:
        ValueError: If the coefficient tuple is empty.
    """
    if not coefficients:
        raise ValueError("A polynomial requires at least one coefficient.")
    value = coefficients[-1]
    for coefficient in reversed(coefficients[:-1]):
        value = value * x + coefficient
    return value if len(coefficients) > 1 else jnp.full_like(x, value)


@horner.defjvp
def _horner_jvp(
    coefficients: tuple[float, ...], primals: tuple[Array], tangents: tuple[Array]
) -> tuple[Array, Array]:
    """Evaluate a polynomial and its directional derivative from its coefficients.

    Args:
        coefficients: Nonempty tuple of scalar coefficients in ascending degree order.
        primals: Tuple containing the evaluation points.
        tangents: Tuple containing the direction at each point.

    Returns:
        The polynomial values and their directional derivatives.
    """
    (x,), (dx,) = primals, tangents
    derivative = tuple(k * v for k, v in enumerate(coefficients) if k)
    slope = horner(x, derivative) if derivative else jnp.zeros_like(x)
    return horner(x, coefficients), slope * dx

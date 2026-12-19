__all__ = [
    "gauss_quadrature",
    "scale_gaussian_quadrature",
    "scale_interior_gaussian_quadrature",
]

from functools import lru_cache, partial

import numpy as np
from jax import Array, jit
from jax import numpy as jnp
from scipy.special import roots_legendre

# Strongly typed host scalars preserve mixed-precision bounds without starting JAX.
_DEFAULT_LOWER_BOUND = np.float64(0.0)
_DEFAULT_UPPER_BOUND = np.float64(1.0)


def gauss_quadrature(
    N_GQ: int,
    a: float | Array = _DEFAULT_LOWER_BOUND,
    b: float | Array = _DEFAULT_UPPER_BOUND,
) -> tuple[Array, Array, int]:
    """Compute Gauss–Legendre nodes and weights on ``[a, b]``.

    Args:
        N_GQ: Number of interior nodes.
        a: Lower bound of the interval. Defaults to 0.0.
        b: Upper bound of the interval. Defaults to 1.0.

    Returns:
        Nodes, weights and total count ``N_GQ + 2``, including both endpoints
        with zero weight.
    """

    nodes, weights = _gauss_quadrature_arrays(N_GQ, a, b)
    return nodes, weights, N_GQ + 2


@lru_cache(maxsize=32)
def _reference_rule(count: int):
    """Compute host constants once per order, independent of JAX device and dtype."""
    return roots_legendre(count)


@partial(jit, static_argnames=("N_GQ",))
def _gauss_quadrature_arrays(
    N_GQ: int, a: float | Array, b: float | Array
) -> tuple[Array, Array]:
    """Evaluate a Gauss rule using an executable reusable for each order.

    Args:
        N_GQ: Static number of interior Gauss nodes.
        a: Lower interval bound, retained as a dynamic scalar.
        b: Upper interval bound, retained as a dynamic scalar.

    Returns:
        Nodes and weights of shape ``(N_GQ + 2,)``, including zero-weight
        endpoints, on the input device and at the active JAX precision.
    """
    # Only the interval depends on dynamic parameters. Keeping root finding
    # outside the trace avoids unrolling a polynomial recurrence for each order.
    roots, weights = _reference_rule(N_GQ)
    nodes = jnp.asarray(roots, dtype=float)
    interior = (a * (1 - nodes) + b * (1 + nodes)) / 2
    return (
        jnp.concatenate((jnp.array([a]), interior, jnp.array([b]))),
        jnp.pad((b - a) * jnp.asarray(weights, dtype=float) / 2, (1, 1)),
    )


def scale_gaussian_quadrature(
    Xs: Array,
    Ws: Array,
    a: float | Array = _DEFAULT_LOWER_BOUND,
    b: float | Array = _DEFAULT_UPPER_BOUND,
) -> tuple[Array, Array]:
    """Scale the Gauss nodes and weights from ``[0, 1]`` to ``[a, b]``.

    Args:
        Xs: Gauss nodes on ``[0, 1]``.
        Ws: Gauss weights on ``[0, 1]``.
        a: Lower bound of the interval. Defaults to 0.0.
        b: Upper bound of the interval. Defaults to 1.0.

    Returns:
        Scaled nodes and weights on ``[a, b]``.
    """
    Xs_scaled = a + (b - a) * Xs
    Ws_scaled = Ws * (b - a)
    return Xs_scaled, Ws_scaled


def scale_interior_gaussian_quadrature(
    Xs: Array,
    Ws: Array,
    a: float | Array = _DEFAULT_LOWER_BOUND,
    b: float | Array = _DEFAULT_UPPER_BOUND,
) -> tuple[Array, Array]:
    """Scale the interior Gauss nodes and weights to ``[a, b]``.

    The PCS quadrature convention includes the interval endpoints with zero
    weights. Dynamics integrals do not need those nodes, so this helper drops
    them before scaling.

    Args:
        Xs: Gauss nodes on ``[0, 1]`` including both endpoints.
        Ws: Corresponding weights with zeros at both endpoints.
        a: Lower bound of the interval. Defaults to 0.0.
        b: Upper bound of the interval. Defaults to 1.0.

    Returns:
        Scaled interior nodes and weights on ``[a, b]``.
    """
    return scale_gaussian_quadrature(Xs[1:-1], Ws[1:-1], a, b)

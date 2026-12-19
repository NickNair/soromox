"""Gauss rules must retain the precision requested by JAX."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from soromox.utils.integration import (
    gauss_quadrature,
    scale_gaussian_quadrature,
    scale_interior_gaussian_quadrature,
)


@pytest.mark.parametrize("double", [False, True])
def test_default_bounds_preserve_quadrature_precision(double):
    """Keep the interval length accurate when one bound has lower precision."""
    with jax.enable_x64(double):
        a = jnp.float32(1e-8) if double else jnp.float16(1e-4)
        tolerance = 2e-13 if double else 3e-6
        nodes, weights, _ = gauss_quadrature(5)
        _, direct_weights, _ = gauss_quadrature(5, a=a)
        scaled_nodes, scaled_weights = scale_gaussian_quadrature(nodes, weights, a=a)
        _, interior_weights = scale_interior_gaussian_quadrature(nodes, weights, a=a)

        assert_allclose(scaled_nodes[-1], 1.0, rtol=tolerance)
        for w in (direct_weights, scaled_weights, interior_weights):
            assert_allclose(w.sum(), 1.0 - float(a), rtol=tolerance)


@pytest.mark.parametrize("double", [False, True])
def test_default_bounds_promote_lower_precision_rules(double):
    """Scale lower-precision inputs at the active JAX precision."""
    with jax.enable_x64(double):
        nodes = jnp.array([0.0, 0.5, 1.0], dtype=jnp.float16)
        weights = jnp.array([0.0, 1.0, 0.0], dtype=jnp.float16)
        dtype = jnp.float64 if double else jnp.float32
        for scale in (scale_gaussian_quadrature, scale_interior_gaussian_quadrature):
            x, w = scale(nodes, weights)
            assert x.dtype == w.dtype == dtype


@pytest.mark.parametrize("count", [1, 2, 5, 8, 12, 17])
@pytest.mark.parametrize("double", [False, True])
def test_gauss_polynomial_exactness(count, double):
    """Check quadrature accuracy at supported orders and both JAX precisions.

    Args:
        count: Number of interior quadrature nodes selected by pytest.
        double: Whether JAX should construct the rule in float64.

    Returns:
        None. Assertions check endpoints, weights, and polynomial integrals.
    """
    with jax.enable_x64(double):
        nodes, weights, size = gauss_quadrature(count)
        tolerance = 2e-13 if double else 3e-6
        assert size == count + 2
        assert_allclose(np.asarray(nodes)[[0, -1]], [0, 1])
        assert_allclose(np.asarray(weights)[[0, -1]], 0)
        for degree in range(2 * count):
            actual = np.sum(np.asarray(weights) * np.asarray(nodes) ** degree)
            assert_allclose(actual, 1 / (degree + 1), rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("double", [False, True])
def test_gauss_dynamic_interval_and_derivatives(double):
    """Keep bounds dynamic while retaining a Python integer node count.

    Args:
        double: Whether JAX should construct the rule in float64.

    Returns:
        None. Assertions check compiled affine scaling and bound derivatives.
    """
    with jax.enable_x64(double):
        nodes, weights, count = gauss_quadrature(5)
        assert isinstance(count, int)
        tolerance = 2e-13 if double else 3e-6

        def rule(bounds):
            """Evaluate nodes and weights for dynamic interval bounds.

            Args:
                bounds: Lower and upper interval bounds, shape ``(2,)``.

            Returns:
                Nodes and weights stacked into an array of shape ``(2, 7)``.
            """
            x, w, _ = gauss_quadrature(5, bounds[0], bounds[1])
            return jnp.stack([x, w])

        compiled = jax.jit(rule)
        for a, b in [(-0.2, 0.9), (0.1, 2.0)]:
            bounds = jnp.array([a, b])
            actual = compiled(bounds)
            assert_allclose(
                actual[0], a + (b - a) * nodes, rtol=tolerance, atol=tolerance
            )
            assert_allclose(
                actual[1], (b - a) * weights, rtol=tolerance, atol=tolerance
            )
            derivatives = jax.jacfwd(compiled)(bounds)
            assert_allclose(
                derivatives[0, :, 0], 1 - nodes, rtol=tolerance, atol=tolerance
            )
            assert_allclose(derivatives[0, :, 1], nodes, rtol=tolerance, atol=tolerance)
            assert_allclose(
                derivatives[1, :, 0], -weights, rtol=tolerance, atol=tolerance
            )
            assert_allclose(
                derivatives[1, :, 1], weights, rtol=tolerance, atol=tolerance
            )


@pytest.mark.parametrize("double", [False, True])
def test_large_gauss_rule(double):
    """Check a high order rule at both precisions, including a non-unit interval."""
    with jax.enable_x64(double):
        x, w, size = gauss_quadrature(1024, -1.0, 1.0)
        dtype = jnp.float64 if double else jnp.float32
        assert x.dtype == w.dtype == dtype
        assert x.size == w.size == size == 1026
        assert np.all(np.diff(x) > 0)
        assert np.all(np.asarray(w)[1:-1] > 0)
        assert_allclose(np.asarray(w)[[0, -1]], 0)
        assert_allclose(jnp.sum(w * x**12), 2 / 13, atol=1e-12 if double else 1e-6)

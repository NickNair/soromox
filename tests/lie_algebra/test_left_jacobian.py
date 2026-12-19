"""Left Jacobian contracts shared by SE(2) and SE(3)."""

from types import ModuleType

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from soromox.utils.lie_algebra import se2, se3
from tests.lie_algebra.references import (
    ANGLES,
    tangent_reference,
)


@pytest.mark.parametrize(
    "group,xi,xid",
    [
        (se2, [0.4, -0.7, 0.3], [-0.2, 0.1, 0.5]),
        (se3, [0.2, -0.3, 0.4, -0.7, 0.1, 0.3], [-0.1, 0.5, 0.2, 0.4, -0.2, 0.6]),
    ],
)
def test_left_jacobian_and_directional_derivative(
    group: ModuleType, xi: list[float], xid: list[float]
) -> None:
    """Compare separate and bundled evaluations with the full adjoint series.

    Args:
        group: Planar or spatial Lie algebra module.
        xi: Integrated twist.
        xid: Twist direction.

    Returns:
        None. Checks the Jacobian, its directional derivative and the JAX tangent.
    """
    expected, expected_rate = tangent_reference(np.asarray(xi), np.asarray(xid))
    with jax.enable_x64(True):
        twist, direction = jnp.asarray(xi), jnp.asarray(xid)
        eps = jnp.finfo(twist.dtype).eps
        value, rate = jax.jvp(
            lambda x: group.left_jacobian(x, eps), (twist,), (direction,)
        )
        bundled, bundled_rate = group.left_jacobian_and_directional_derivative(
            twist, direction, eps
        )
        separate_rate = group.left_jacobian_directional_derivative(
            twist, direction, eps
        )
    for result in (value, bundled):
        np.testing.assert_allclose(result, expected, atol=1e-14, rtol=1e-14)
    for result in (rate, bundled_rate, separate_rate):
        np.testing.assert_allclose(result, expected_rate, atol=1e-14, rtol=1e-14)


@pytest.mark.parametrize("group,n", [(se2, 3), (se3, 6)])
def test_requested_cutoff_preserves_derivatives(group: ModuleType, n: int) -> None:
    """An enlarged cutoff must also give the derivative of the public value.

    Args:
        group: Planar or spatial Lie algebra module.
        n: Number of components in a twist.

    Returns:
        None. Checks analytical derivatives against forward mode.
    """
    with jax.enable_x64(True):
        direction = jnp.linspace(1.0, 0.1, n)

        def check(t: jax.Array) -> tuple[jax.Array, jax.Array]:
            """Compare derivatives at the extended cutoff.

            Args:
                t: Signed rotation in radians.

            Returns:
                The analytical derivative and the JAX tangent.
            """
            xi = direction.at[0].set(t)
            if n == 6:
                xi = xi.at[1:3].set(0.0)
            expected = jax.jvp(
                lambda x: group.left_jacobian(x, 3.0), (xi,), (direction,)
            )[1]
            return group.left_jacobian_directional_derivative(
                xi, direction, 3.0
            ), expected

        actual, expected = jax.jit(jax.vmap(check))(jnp.asarray(ANGLES))
        np.testing.assert_allclose(actual, expected, atol=3e-14, rtol=3e-14)


@pytest.mark.parametrize("group,n", [(se2, 3), (se3, 6)])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_left_jacobian_reverse_and_mixed_autodiff(
    group: ModuleType, n: int, dtype: type
) -> None:
    """Check reverse mode and Hessian products against a complex step in the series.

    Args:
        group: Planar or spatial Lie algebra module.
        n: Number of components in a twist.
        dtype: Floating point type for the JAX calculation.

    Returns:
        None. Checks projected gradients and Hessian products.
    """
    rng = np.random.default_rng(307)
    twists = rng.normal(size=(len(ANGLES), n))
    axes = twists[:, : n // 2]
    axes *= (np.asarray(ANGLES) / np.linalg.norm(axes, axis=1))[:, None]
    rates, directions = rng.normal(size=(2, *twists.shape))
    weights = rng.normal(size=(n, n))

    def check(
        xi: jax.Array, rate: jax.Array, direction: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """Differentiate a weighted Jacobian.

        Args:
            xi: Twist at which to differentiate.
            rate: Direction for the Hessian product.
            direction: Direction used to project both results.

        Returns:
            Projected gradient and projected Hessian product.
        """

        def loss(x: jax.Array) -> jax.Array:
            """Contract the Jacobian with fixed weights.

            Args:
                x: Integrated twist.

            Returns:
                The scalar objective for reverse mode.
            """
            return jnp.sum(group.left_jacobian(x, 0.0) * jnp.asarray(weights, dtype))

        gradient, product = jax.jvp(jax.grad(loss), (xi,), (rate,))
        return gradient @ direction, product @ direction

    with jax.enable_x64(True):
        inputs = [jnp.asarray(x, dtype) for x in (twists, rates, directions)]
        actual = jax.jit(jax.vmap(check))(*inputs)
        expected = []
        for xi, rate, direction in zip(*map(np.asarray, inputs), strict=True):
            perturbed = xi.astype(float) + 1e-20j * direction.astype(float)
            terms = tangent_reference(perturbed, rate.astype(float))
            expected.append([np.sum(weights * term.imag) / 1e-20 for term in terms])
        tol = 1e-5 if dtype == jnp.float32 else 1e-12
        np.testing.assert_allclose(
            np.stack(actual, axis=1), expected, atol=tol, rtol=tol
        )

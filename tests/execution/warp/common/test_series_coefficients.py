# ruff: noqa: E402
"""Double-precision Warp SE(2) and SE(3) series coefficients.

Warp types float literals as ``wp.float32``, so ``wp.float64(1.0 / 6.0)``
divides in single precision. The series constants are therefore written as
double-precision literals. These tests compare every series branch, and the
left-tangent x-derivatives on both sides of their cutoff, with JAX float64.
"""

import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

wp = pytest.importorskip("warp")
jax.config.update("jax_enable_x64", True)

from soromox.execution.warp.common import se2, se3
from soromox.utils.lie_algebra import se3 as jax_se3
from soromox.utils.lie_algebra.jacobian_coefficients import (
    angle_minus_sine_over_angle_cubed,
    one_minus_cosine_over_angle_squared,
    sine_over_angle,
)

DEVICE = "cuda:0" if os.environ.get("SOROMOX_TEST_CUDA") == "1" else "cpu"
# Rotation angles inside every series branch: SE(3) exponential below 0.0496,
# SE(3) tangent below 0.0762, and SE(2) below the cutoff passed in.
ANGLES = np.array([0.0, 1e-5, 1e-3, 0.02, 0.049])
SE2_CUTOFF = 0.05


@wp.kernel
def _series_kernel(angle: wp.array[wp.float64], out: wp.array2d[wp.float64]):
    """Evaluate every Warp series-branch coefficient at one angle per thread.

    Args:
        angle: Rotation angles, shape ``(N,)``.
        out: Shape ``(N, 17)``: SE(3) exponential (3), tangent (4) and tangent
            x-derivative (4) coefficients, then SE(2) exponential (3) and its
            x-derivatives (3).

    Returns:
        None. Writes into out.
    """
    i = wp.tid()
    theta = angle[i]
    angle_sq = theta * theta
    forward = se3._forward_coefficients(angle_sq)
    left = se3._left_coefficients(angle_sq)
    left_x = se3._left_coefficient_x_derivatives(angle_sq)
    cutoff = wp.float64(0.05)
    planar = se2._forward_coefficients(theta, cutoff)
    planar_x = se2._forward_coefficient_x_derivatives(theta, cutoff)
    for k in range(3):
        out[i, k] = forward[k]
        out[i, 11 + k] = planar[k]
        out[i, 14 + k] = planar_x[k]
    for k in range(4):
        out[i, 3 + k] = left[k]
        out[i, 7 + k] = left_x[k]


def _planar_x_derivatives(theta):
    """Differentiate the JAX planar coefficients with respect to ``theta**2``.

    Args:
        theta: Rotation angle.

    Returns:
        Derivatives of ``(sinc, cosc, tanc)`` with respect to ``theta**2``.
    """
    functions = (
        sine_over_angle,
        one_minus_cosine_over_angle_squared,
        angle_minus_sine_over_angle_cubed,
    )
    if theta == 0.0:
        # d/dx at x = 0 equals the leading series term; use the limit of the
        # theta derivative divided by 2 theta.
        theta = 1e-9
    return [jax.grad(f)(jnp.asarray(theta)) / (2.0 * theta) for f in functions]


def test_series_coefficients_are_double_precision():
    """Every series coefficient matches the JAX float64 value to round-off.

    Returns:
        None. All coefficients agree to a relative 1e-14.
    """
    assert ANGLES.max() < SE2_CUTOFF
    out = wp.empty((ANGLES.size, 17), dtype=wp.float64, device=DEVICE)
    wp.launch(
        _series_kernel,
        dim=ANGLES.size,
        inputs=[wp.array(ANGLES, dtype=wp.float64, device=DEVICE), out],
        device=DEVICE,
    )
    expected = []
    for theta in ANGLES:
        exponential = [
            f(jnp.asarray(theta))
            for f in (
                sine_over_angle,
                one_minus_cosine_over_angle_squared,
                angle_minus_sine_over_angle_cubed,
            )
        ]
        left, left_x, _ = jax_se3._left_jacobian_coefficients_with_x_derivatives(
            jnp.asarray(theta**2), 0.0
        )
        expected.append(
            [
                *exponential,
                *left,
                *left_x,
                *exponential,
                *_planar_x_derivatives(theta),
            ]
        )
    np.testing.assert_allclose(
        out.numpy(), np.asarray(expected, dtype=np.float64), rtol=1e-14, atol=1e-17
    )


@wp.kernel
def _left_x_derivative_kernel(angle: wp.array[wp.float64], out: wp.array2d[wp.float64]):
    """Evaluate the left-tangent x-derivatives at one angle per thread.

    Args:
        angle: Rotation angles, shape ``(N,)``.
        out: Derivatives, shape ``(N, 4)``.

    Returns:
        None. Writes into out.
    """
    i = wp.tid()
    derivatives = se3._left_coefficient_x_derivatives(angle[i] * angle[i])
    for k in range(4):
        out[i, k] = derivatives[k]


def test_left_coefficient_x_derivatives_match_jax():
    """Both branches of the x-derivatives agree with JAX to round-off.

    Returns:
        None. All derivatives agree to a relative 1e-14.
    """
    angles = np.array([1e-4, 0.07, 0.077, 0.1, 0.3, 1.0, 1.999, 2.001, 2.5, 3.1])
    out = wp.empty((angles.size, 4), dtype=wp.float64, device=DEVICE)
    wp.launch(
        _left_x_derivative_kernel,
        dim=angles.size,
        inputs=[wp.array(angles, dtype=wp.float64, device=DEVICE), out],
        device=DEVICE,
    )
    expected = [
        jax_se3._left_jacobian_coefficients_with_x_derivatives(
            jnp.asarray(angle**2), 0.0
        )[1]
        for angle in angles
    ]
    np.testing.assert_allclose(out.numpy(), np.asarray(expected), rtol=1e-14)

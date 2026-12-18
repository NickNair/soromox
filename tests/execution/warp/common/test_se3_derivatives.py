# ruff: noqa: E402
"""Warp SE(3) tangent-map derivatives against the JAX reference blocks."""

import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

wp = pytest.importorskip("warp")
jax.config.update("jax_enable_x64", True)

from soromox.execution.warp.common.se3 import (
    Vec6d,
    _left_coefficient_x_second_derivatives,
)
from soromox.execution.warp.common.se3_derivatives import (
    _tangent_directions,
    _tangent_transpose_direction,
)
from soromox.utils.lie_algebra import se3
from soromox.utils.motion_subspace import (
    _integrated_twist_derivative_blocks,
    _integrated_wrench_projection_jacobian,
)

DEVICE = "cuda:0" if os.environ.get("SOROMOX_TEST_CUDA") == "1" else "cpu"
# Rotation angles covering zero, both sides of the coefficient series threshold
# (angle 0.0762) and of the derivative series threshold (angle 2), and large
# rotations.
ANGLES = (0.0, 1e-7, 1e-3, 0.05, 0.0761, 0.0763, 0.3, 1.2, 1.999, 2.001, 2.9)


@wp.kernel
def _second_derivatives_kernel(
    angle_sq: wp.array[wp.float64],
    out: wp.array2d[wp.float64],
):
    """Evaluate the left-tangent coefficient second x-derivatives.

    Args:
        angle_sq: Squared rotation angles, shape ``(N,)``.
        out: Second derivatives, shape ``(N, 4)``.

    Returns:
        None. Writes into out.
    """
    i = wp.tid()
    second = _left_coefficient_x_second_derivatives(angle_sq[i])
    for column in range(4):
        out[i, column] = second[column]


@wp.func
def _load(inputs: wp.array3d[wp.float64], i: int, row: int) -> Vec6d:
    """Load one spatial vector from the test inputs.

    Args:
        inputs: Input array of shape ``(N, rows, 6)``.
        i: Input set index.
        row: Row index within the set.

    Returns:
        The spatial vector ``inputs[i, row]``.
    """
    return Vec6d(
        inputs[i, row, 0],
        inputs[i, row, 1],
        inputs[i, row, 2],
        inputs[i, row, 3],
        inputs[i, row, 4],
        inputs[i, row, 5],
    )


@wp.kernel
def _directions_kernel(
    inputs: wp.array3d[wp.float64],
    out: wp.array3d[wp.float64],
):
    """Evaluate the directional tangent blocks for one input set per thread.

    Args:
        inputs: Shape ``(N, 5, 6)``: omega, omega_dot, omega_ddot, wrench and
            direction.
        out: Shape ``(N, 4, 6)``: velocity, acceleration, convective and
            transposed-wrench directions.

    Returns:
        None. Writes into out.
    """
    i = wp.tid()
    omega = _load(inputs, i, 0)
    direction = _load(inputs, i, 4)
    velocity, acceleration, convective = _tangent_directions(
        omega, _load(inputs, i, 1), _load(inputs, i, 2), direction
    )
    transposed = _tangent_transpose_direction(omega, _load(inputs, i, 3), direction)
    for column in range(6):
        out[i, 0, column] = velocity[column]
        out[i, 1, column] = acceleration[column]
        out[i, 2, column] = convective[column]
        out[i, 3, column] = transposed[column]


def _random_inputs(angle, rng):
    """Draw twists, rates, a wrench and a direction for one rotation angle.

    Args:
        angle: Rotation angle of the integrated twist.
        rng: NumPy random generator.

    Returns:
        Array of shape ``(5, 6)``.
    """
    values = rng.normal(size=(5, 6))
    axis = values[0, :3] / np.linalg.norm(values[0, :3])
    values[0, :3] = angle * axis
    return values


def test_left_coefficient_second_derivatives_match_jax():
    """The second x-derivatives agree with JAX on all branches.

    Returns:
        None. All four second derivatives agree for every angle.
    """
    angle_sq = np.square(ANGLES)
    out = wp.empty((len(ANGLES), 4), dtype=wp.float64, device=DEVICE)
    wp.launch(
        _second_derivatives_kernel,
        dim=len(ANGLES),
        inputs=[wp.array(angle_sq, dtype=wp.float64, device=DEVICE), out],
        device=DEVICE,
    )
    expected = [
        se3._left_jacobian_coefficients_with_x_derivatives(jnp.asarray(x), 0.0)[2]
        for x in angle_sq
    ]
    np.testing.assert_allclose(out.numpy(), np.asarray(expected), rtol=1e-13)


@pytest.mark.parametrize("seed", range(3))
def test_directional_blocks_match_jax(seed):
    """Directional tangent blocks agree with the JAX matrix blocks.

    Args:
        seed: Random seed for the twist, rates, wrench and direction.

    Returns:
        None. Each Warp direction equals the JAX block times the direction.
    """
    rng = np.random.default_rng(seed)
    inputs = np.stack([_random_inputs(angle, rng) for angle in ANGLES])
    out = wp.empty((len(ANGLES), 4, 6), dtype=wp.float64, device=DEVICE)
    wp.launch(
        _directions_kernel,
        dim=len(ANGLES),
        inputs=[wp.array(inputs, dtype=wp.float64, device=DEVICE), out],
        device=DEVICE,
    )
    eye = jnp.eye(6, dtype=jnp.float64)
    for index, (omega, omega_dot, omega_ddot, wrench, direction) in enumerate(
        jnp.asarray(inputs)
    ):
        *_, velocity, acceleration, convective = _integrated_twist_derivative_blocks(
            omega, eye, omega_dot, omega_ddot, 0.0, direction[:, None]
        )
        transposed = _integrated_wrench_projection_jacobian(
            omega, eye, wrench, 0.0, direction[:, None]
        )
        expected = np.stack(
            [velocity[:, 0], acceleration[:, 0], convective[:, 0], transposed[:, 0]]
        )
        scale = np.maximum(1.0, np.abs(expected).max(axis=1, keepdims=True))
        np.testing.assert_allclose(
            out.numpy()[index] / scale, expected / scale, rtol=0, atol=1e-11
        )

# ruff: noqa: E402
"""Compare directional actions to an independent series of adjoint matrices."""

import os

import numpy as np
import pytest

wp = pytest.importorskip("warp")

from soromox.execution.warp.common.motion_subspace import se2, se3
from soromox.execution.warp.common.se3 import Vec6d
from tests.lie_algebra.references import motion_derivative_cases

DEVICE = "cuda:0" if os.environ.get("SOROMOX_TEST_CUDA") == "1" else "cpu"


@wp.kernel
def _planar_motion_kernel(
    data: wp.array2d[wp.vec3d],
    # outputs
    out: wp.array2d[wp.vec3d],
):
    """Evaluate planar motion and wrench derivatives.

    Args:
        data: Rows of twist, velocity, acceleration, wrench and twist direction.
        out: Output rows containing velocity, acceleration, bias and wrench derivatives.

    Returns:
        None. Writes one row of ``out`` per thread.
    """
    i = wp.tid()
    v, a, c = se2.integrated_twist_directional_derivatives(
        data[i, 0], data[i, 1], data[i, 2], data[i, 4]
    )
    out[i, 0] = v
    out[i, 1] = a
    out[i, 2] = c
    out[i, 3] = se2.wrench_projection_directional_derivative(
        data[i, 0], data[i, 3], data[i, 4]
    )


@wp.kernel
def _spatial_motion_kernel(
    data: wp.array2d[Vec6d],
    # outputs
    out: wp.array2d[Vec6d],
):
    """Evaluate spatial motion and wrench derivatives.

    Args:
        data: Rows of twist, velocity, acceleration, wrench and twist direction.
        out: Output rows containing velocity, acceleration, bias and wrench derivatives.

    Returns:
        None. Writes one row of ``out`` per thread.
    """
    i = wp.tid()
    v, a, c = se3.integrated_twist_directional_derivatives(
        data[i, 0], data[i, 1], data[i, 2], data[i, 4]
    )
    out[i, 0] = v
    out[i, 1] = a
    out[i, 2] = c
    out[i, 3] = se3.wrench_projection_directional_derivative(
        data[i, 0], data[i, 3], data[i, 4]
    )


@pytest.mark.parametrize(
    "dim,kernel,vector",
    [
        (3, _planar_motion_kernel, wp.vec3d),
        (6, _spatial_motion_kernel, Vec6d),
    ],
)
def test_motion_directions(dim: int, kernel: wp.Kernel, vector: type) -> None:
    """Compare both groups, including pure translation and mixed branch inputs.

    Args:
        dim: Number of components in each twist.
        kernel: Warp kernel computing directional derivatives.
        vector: Warp vector type for one twist.

    Returns:
        None. Checks the motion and wrench derivatives and their reverse passes.
    """
    data, perturbation, seed, expected, expected_slope = motion_derivative_cases(dim)
    inputs = wp.array(data, dtype=vector, device=DEVICE, requires_grad=True)
    out = wp.empty((len(data), 4), dtype=vector, device=DEVICE, requires_grad=True)
    with wp.Tape() as tape:
        wp.launch(kernel, dim=len(data), inputs=[inputs], outputs=[out], device=DEVICE)
    tape.backward(grads={out: wp.array(seed, dtype=vector, device=DEVICE)})

    np.testing.assert_allclose(out.numpy(), expected, atol=2e-12, rtol=2e-12)
    slope = (inputs.grad.numpy() * perturbation).sum(axis=(1, 2))
    np.testing.assert_allclose(slope, expected_slope, atol=3e-12, rtol=3e-12)

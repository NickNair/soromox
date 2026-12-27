# ruff: noqa: E402
"""Check Warp coefficients against independent Taylor expansions."""

import os

import numpy as np
import pytest

wp = pytest.importorskip("warp")

from soromox.execution.warp.common import se2, se3
from soromox.execution.warp.common.lie_algebra import (
    jacobian_coefficients as coefficients,
)
from tests.lie_algebra.references import (
    ANGLES,
    coefficient_reference,
    tangent_reference,
)

DEVICE = "cuda:0" if os.environ.get("SOROMOX_TEST_CUDA") == "1" else "cpu"


@wp.kernel
def _evaluate_coefficients_kernel(
    angles: wp.array[wp.float64],
    # outputs
    out: wp.array2d[wp.float64],
):
    """Evaluate the planar and spatial coefficients at each angle.

    Args:
        angles: Signed rotations in radians, one per thread.
        out: Output with 17 columns for seven coefficients, seven derivatives and three
            spatial exponential factors.

    Returns:
        None. Writes one row of ``out`` per thread.
    """
    i = wp.tid()
    z = angles[i]
    x = z * z
    p = coefficients.planar_left_jacobian_coefficients(z, wp.float64(0.0))
    dp = coefficients.planar_left_jacobian_derivatives(z, p)
    c = coefficients.spatial_left_jacobian_coefficients(x)
    dc = coefficients.spatial_left_jacobian_derivatives(x)
    f = se3._forward_coefficients(x)
    for k in range(3):
        out[i, k] = p[k]
        out[i, 14 + k] = f[k]
    out[i, 7] = wp.float64(0.5) * (p[2] - p[1])
    out[i, 8] = dp[0]
    out[i, 9] = dp[1]
    for k in range(4):
        out[i, 3 + k] = c[k]
        out[i, 10 + k] = dc[k]


def test_warp_jacobian_coefficients() -> None:
    """Compare Warp values and slopes with rational series.

    Returns:
        None. Checks both signs and all series boundaries.
    """
    angles = np.array([*ANGLES, *(-a for a in ANGLES)])
    out = wp.empty((angles.size, 17), dtype=wp.float64, device=DEVICE)
    wp.launch(
        _evaluate_coefficients_kernel,
        dim=angles.size,
        inputs=[wp.array(angles, dtype=wp.float64, device=DEVICE)],
        outputs=[out],
        device=DEVICE,
    )
    values = out.numpy()
    for order in range(2):
        expected = np.stack([coefficient_reference(float(t), order) for t in angles])
        np.testing.assert_allclose(
            values[:, order * 7 : order * 7 + 7], expected, rtol=3e-13
        )
    small = np.abs(angles) < 0.0496
    np.testing.assert_allclose(values[small, 14:], values[small, :3], rtol=1e-15)


@wp.kernel
def _spatial_actions_kernel(
    data: wp.array2d[wp.spatial_vectord],
    # outputs
    out: wp.array2d[wp.spatial_vectord],
):
    """Apply the reduced tangent and its total derivative with both inputs moving.

    Args:
        data: Rows of spatial twist, twist rate, input vector and vector rate.
        out: Output pairs of tangent action and total derivative.

    Returns:
        None. Writes one row of ``out`` per thread.
    """
    i = wp.tid()
    xi = data[i, 0]
    rate = data[i, 1]
    v = data[i, 2]
    dv = data[i, 3]
    x = se3._angular_dot(xi, xi)
    dx = wp.float64(2.0) * se3._angular_dot(xi, rate)
    c = coefficients.spatial_left_jacobian_coefficients(x)
    dc = coefficients.spatial_left_jacobian_derivatives(x)
    out[i, 0] = se3._left_action(xi, v, c)
    out[i, 1] = se3._left_total_derivative_action(xi, rate, v, dv, c, dc * dx)


@wp.kernel
def _planar_actions_kernel(
    data: wp.array2d[wp.vec3d],
    # outputs
    out: wp.array2d[wp.vec3d],
):
    """Apply the transported planar operators over a unit interval.

    Args:
        data: Rows of planar twist and twist rate.
        out: Output pairs of local velocity and convective acceleration.

    Returns:
        None. Writes one row of ``out`` per thread.
    """
    i = wp.tid()
    _, _, velocity, bias = se2._constant_strain_operators(
        data[i, 0], data[i, 1], wp.float64(1.0), wp.float64(0.0), wp.float64(0.0)
    )
    out[i, 0] = velocity
    out[i, 1] = bias


@pytest.mark.parametrize(
    "n,kernel,vector",
    [
        (3, _planar_actions_kernel, wp.vec3d),
        (6, _spatial_actions_kernel, wp.spatial_vectord),
    ],
)
def test_actions_and_adjoint_match_matrix_series(
    n: int, kernel: wp.Kernel, vector: type
) -> None:
    """Check both outputs and reverse mode with independent complex perturbations.

    Args:
        n: Twist dimension.
        kernel: Planar or spatial Warp kernel.
        vector: Warp vector type for one twist.

    Returns:
        None. Checks the forward values and the adjoint projected along a random
        direction.
    """
    rng = np.random.default_rng(307)
    data = rng.normal(size=(len(ANGLES), 2 if n == 3 else 4, n))
    axes = data[:, 0, : n // 2]
    axes *= (np.array(ANGLES) / np.linalg.norm(axes, axis=1))[:, None]
    direction = rng.normal(size=data.shape)
    seed = rng.normal(size=(len(ANGLES), 2, n))
    inputs = wp.array(data, dtype=vector, device=DEVICE, requires_grad=True)
    out = wp.empty((len(data), 2), dtype=vector, device=DEVICE, requires_grad=True)
    with wp.Tape() as tape:
        wp.launch(kernel, dim=len(data), inputs=[inputs], outputs=[out], device=DEVICE)
    tape.backward(grads={out: wp.array(seed, dtype=vector, device=DEVICE)})

    def evaluate(row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate the reference action for a perturbed sample.

        Args:
            row: One row of complex kernel inputs.

        Returns:
            The reference velocity and bias or spatial action and total derivative.
        """
        if n == 3:
            # Transport gives J_l(-xi). Its time derivative acts on the same rate.
            xi, rate = row
            T, Td = tangent_reference(-xi, -rate)
            return T @ rate, Td @ rate
        xi, rate, v, dv = row
        T, Td = tangent_reference(xi, rate)
        return T @ v, Td @ v + T @ dv

    ref = np.stack([evaluate(row) for row in data + 1e-20j * direction])
    np.testing.assert_allclose(out.numpy(), ref.real, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        (inputs.grad.numpy() * direction).sum(axis=(1, 2)),
        (ref.imag * seed).sum(axis=(1, 2)) / 1e-20,
        rtol=2e-12,
        atol=2e-12,
    )


@wp.kernel
def _second_derivatives_kernel(
    angles: wp.array[wp.float64],
    # outputs
    out: wp.array2d[wp.float64],
):
    """Evaluate second derivatives in the squared angle.

    Args:
        angles: Signed rotation angles in radians.
        out: Output rows with two planar and four spatial second derivatives.

    Returns:
        None. Writes one row of ``out`` per thread.
    """
    i = wp.tid()
    z = angles[i]
    x = z * z
    cutoff = wp.float64(0.0)
    p = coefficients.planar_left_jacobian_coefficients(z, cutoff)
    slopes = coefficients.planar_left_jacobian_derivatives(z, p)
    ddp = coefficients.planar_left_jacobian_second_derivatives(z, p, slopes, cutoff)
    first = coefficients.spatial_left_jacobian_derivatives(x)
    second = coefficients.spatial_left_jacobian_second_derivatives(x, first)
    out[i, 0] = ddp[0]
    out[i, 1] = ddp[1]
    for k in range(4):
        out[i, k + 2] = second[k]


def test_second_derivatives() -> None:
    """Check the scalar factors even when contraction would hide an error.

    Returns:
        None. Compares second derivatives with the rational series.
    """
    out = wp.empty((len(ANGLES), 6), dtype=wp.float64, device=DEVICE)
    wp.launch(
        _second_derivatives_kernel,
        dim=len(ANGLES),
        inputs=[wp.array(np.array(ANGLES), dtype=wp.float64, device=DEVICE)],
        outputs=[out],
        device=DEVICE,
    )
    expected = np.stack([coefficient_reference(t, 2)[1:] for t in ANGLES])
    np.testing.assert_allclose(out.numpy(), expected, rtol=3e-13)

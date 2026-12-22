# ruff: noqa: E402
"""Compare directional actions to an independent series of adjoint matrices."""

import os

import jax.numpy as jnp
import numpy as np
import pytest

wp = pytest.importorskip("warp")

from soromox.execution.warp.common.magnus import (
    magnus_hessian_action,
    magnus_jacobian_action,
)
from soromox.execution.warp.common.motion_subspace import se2, se3
from soromox.execution.warp.common.se3 import Vec6d, _ad_action
from soromox.execution.warp.common.spatial import _load_spatial_vector3d
from soromox.systems._inertia_derivatives import local_operators
from soromox.utils.lie_algebra import se3 as lie_se3
from soromox.utils.motion_subspace import motion_subspace_with_derivatives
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


@wp.kernel
def _local_motion_kernel(
    strains: wp.array3d[wp.float64],
    scalars: wp.array2d[wp.float64],
    # outputs
    out: wp.array3d[wp.float64],
):
    """Evaluate local motion directions of a Magnus cell from strain samples.

    Args:
        strains: Shape ``(N, 12, 6)``: strains, rates, accelerations and the
            configuration, velocity and acceleration directions at both nodes,
            in node pairs.
        scalars: Shape ``(N, 2)``: half the cell length and the commutator
            coefficient.
        out: Shape ``(N, 3, 6)``: pose, velocity and acceleration directions.

    Returns:
        None. Writes into out.
    """
    i = wp.tid()
    alpha = scalars[i, 0]
    coefficient = scalars[i, 1]
    xi1 = _load_spatial_vector3d(strains, i, 0)
    xi2 = _load_spatial_vector3d(strains, i, 1)
    rate1 = _load_spatial_vector3d(strains, i, 2)
    rate2 = _load_spatial_vector3d(strains, i, 3)
    acceleration1 = _load_spatial_vector3d(strains, i, 4)
    acceleration2 = _load_spatial_vector3d(strains, i, 5)
    dq1 = _load_spatial_vector3d(strains, i, 6)
    dq2 = _load_spatial_vector3d(strains, i, 7)
    dv1 = _load_spatial_vector3d(strains, i, 8)
    dv2 = _load_spatial_vector3d(strains, i, 9)
    da1 = _load_spatial_vector3d(strains, i, 10)
    da2 = _load_spatial_vector3d(strains, i, 11)
    omega = alpha * (xi1 + xi2) + coefficient * _ad_action(xi1, xi2)
    omega_dot = magnus_jacobian_action(xi1, xi2, rate1, rate2, alpha, coefficient)
    omega_ddot = magnus_jacobian_action(
        xi1, xi2, acceleration1, acceleration2, alpha, coefficient
    ) + magnus_hessian_action(rate1, rate2, rate1, rate2, coefficient)
    omega_direction = magnus_jacobian_action(xi1, xi2, dq1, dq2, alpha, coefficient)
    omega_dot_direction = magnus_jacobian_action(
        xi1, xi2, dv1, dv2, alpha, coefficient
    ) + magnus_hessian_action(rate1, rate2, dq1, dq2, coefficient)
    omega_ddot_direction = (
        magnus_jacobian_action(xi1, xi2, da1, da2, alpha, coefficient)
        + magnus_hessian_action(acceleration1, acceleration2, dq1, dq2, coefficient)
        + wp.float64(2.0) * magnus_hessian_action(rate1, rate2, dv1, dv2, coefficient)
    )
    pose, velocity, acceleration = se3.local_motion_directional_derivatives(
        omega,
        omega_dot,
        omega_ddot,
        omega_direction,
        omega_dot_direction,
        omega_ddot_direction,
    )
    for column in range(6):
        out[i, 0, column] = pose[column]
        out[i, 1, column] = velocity[column]
        out[i, 2, column] = acceleration[column]


@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize("scale", [1e-4, 0.05, 1.0])
def test_local_motion_directions_match_jax(joint, scale):
    """Magnus-cell and joint motion directions agree with JAX local operators.

    Args:
        joint: Whether to use a constant joint basis instead of a Magnus cell.
        scale: Magnitude of the strains, which sets the rotation angle.

    Returns:
        None. Pose, velocity and acceleration directions match.
    """
    rng = np.random.default_rng(int(joint) * 10 + int(-np.log10(scale)))
    n = 3
    b1, b2 = rng.normal(size=(2, 6, n))
    reference1, reference2 = scale * rng.normal(size=(2, 6))
    q, v, a, dq, dv, da = rng.normal(size=(6, n))
    q = scale * q
    alpha, coefficient = 0.37, 0.021
    if joint:
        b2 = np.zeros_like(b2)
        reference2 = np.zeros(6)
        alpha, coefficient = 0.5, 0.0
    xi1, xi2 = b1 @ q + reference1, b2 @ q + reference2
    ad = lie_se3.small_adjoint
    omega = alpha * (xi1 + xi2) + coefficient * ad(xi1) @ xi2
    basis = alpha * (b1 + b2) + coefficient * (ad(xi1) @ b2 - ad(xi2) @ b1)
    _, s, sd, r, aq, *_ = local_operators(
        jnp.asarray(omega),
        jnp.asarray(basis),
        jnp.asarray(b1),
        jnp.asarray(b2),
        coefficient,
        jnp.asarray(v),
        jnp.asarray(a),
        eps=0.0,
        tangent_eps=0.0,
    )
    expected = np.stack([s @ dq, r @ dq + s @ dv, aq @ dq + (sd + r) @ dv + s @ da])
    strains = np.stack(
        [xi1, xi2, b1 @ v, b2 @ v, b1 @ a, b2 @ a]
        + [b1 @ dq, b2 @ dq, b1 @ dv, b2 @ dv, b1 @ da, b2 @ da]
    )[None]
    out = wp.empty((1, 3, 6), dtype=wp.float64, device=DEVICE)
    wp.launch(
        _local_motion_kernel,
        dim=1,
        inputs=[
            wp.array(strains, dtype=wp.float64, device=DEVICE),
            wp.array([[alpha, coefficient]], dtype=wp.float64, device=DEVICE),
        ],
        outputs=[out],
        device=DEVICE,
    )
    scale_rows = np.maximum(1.0, np.abs(expected).max(axis=1, keepdims=True))
    np.testing.assert_allclose(
        out.numpy()[0] / scale_rows, expected / scale_rows, rtol=0, atol=1e-11
    )


@wp.kernel
def _local_motion_from_variations_kernel(
    twists: wp.array[Vec6d],
    # outputs
    out: wp.array[Vec6d],
):
    """Evaluate local motion variations from complete twist variations.

    Args:
        twists: Twist, its two time derivatives and their three variations.
        out: Pose, velocity and acceleration variations.

    Returns:
        None. Writes into out.
    """
    pose, velocity, acceleration = se3.local_motion_directional_derivatives(
        twists[0], twists[1], twists[2], twists[3], twists[4], twists[5]
    )
    out[0] = pose
    out[1] = velocity
    out[2] = acceleration


@wp.kernel
def _planar_local_motion_kernel(
    twists: wp.array[wp.vec3d],
    # outputs
    out: wp.array[wp.vec3d],
):
    """Evaluate local planar motion from complete twist variations.

    Args:
        twists: Twist, its two time derivatives and their three variations.
        out: Pose, velocity and acceleration variations.

    Returns:
        None. Writes into out.
    """
    pose, velocity, acceleration = se2.local_motion_directional_derivatives(
        twists[0], twists[1], twists[2], twists[3], twists[4], twists[5]
    )
    out[0] = pose
    out[1] = velocity
    out[2] = acceleration


@pytest.mark.parametrize("angle", [0.0, 1e-4, 0.05, 1.0, -2.5])
def test_planar_local_motion_directions_match_jax(angle: float) -> None:
    """Compare a planar PCS segment with the JAX motion subspace.

    Args:
        angle: Integrated rotation in radians, including pure translation.

    Returns:
        None. Pose, velocity and acceleration directions match.
    """
    rng = np.random.default_rng(311)
    omega = jnp.array([angle, 0.37, -0.08])
    basis = jnp.diag(jnp.array([1.0, 0.37, 0.37]))
    v, a, dq, dv, da = jnp.asarray(rng.normal(size=(5, 3)))
    _, s, sd, r, aq = motion_subspace_with_derivatives(
        omega, basis, v, a, eps=0.0, tangent_eps=0.0
    )
    expected = np.stack([s @ dq, r @ dq + s @ dv, aq @ dq + (sd + r) @ dv + s @ da])
    twists = np.stack([omega, basis @ v, basis @ a, basis @ dq, basis @ dv, basis @ da])
    out = wp.empty(3, dtype=wp.vec3d, device=DEVICE)
    wp.launch(
        _planar_local_motion_kernel,
        dim=1,
        inputs=[wp.array(twists, dtype=wp.vec3d, device=DEVICE)],
        outputs=[out],
        device=DEVICE,
    )
    np.testing.assert_allclose(out.numpy(), expected, rtol=0, atol=1e-11)


@pytest.mark.parametrize(
    "kernel,vector,dim,translation",
    [
        (_planar_local_motion_kernel, wp.vec3d, 3, 1),
        (_local_motion_from_variations_kernel, Vec6d, 6, 3),
    ],
)
def test_local_motion_keeps_twist_curvature(
    kernel: wp.Kernel, vector: type, dim: int, translation: int
) -> None:
    """The acceleration variation retains the third derivative of a cubic twist.

    A pure translation ``q**3`` at ``q = a = dv = da = 0`` and ``v = dq = 1``
    has ``B = 3 q**2 = 0``, ``D(B) = 6 q = 0`` and ``D²(B) = 6``. Only
    ``D²(B)[v, v] @ dq`` enters ``omega_ddot_direction``.

    Args:
        kernel: Warp kernel evaluating the local motion variations.
        vector: Warp vector type for one twist.
        dim: Number of components in each twist.
        translation: Index of the first translation component.

    Returns:
        None. The acceleration variation is the translation ``6``.
    """
    twists = np.zeros((6, dim))
    twists[5, translation] = 6.0
    out = wp.empty(3, dtype=vector, device=DEVICE)
    wp.launch(
        kernel,
        dim=1,
        inputs=[wp.array(twists, dtype=vector, device=DEVICE)],
        outputs=[out],
        device=DEVICE,
    )
    expected = np.zeros((3, dim))
    expected[2, translation] = 6.0
    np.testing.assert_allclose(out.numpy(), expected, rtol=0, atol=1e-15)

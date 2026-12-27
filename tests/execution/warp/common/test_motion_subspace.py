# ruff: noqa: E402
"""Check motion derivatives against adjoint series, JAX and analytical references."""

import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

wp = pytest.importorskip("warp")

from soromox.execution.warp.common.magnus import (
    magnus_hessian_action,
    magnus_increment,
    magnus_jacobian_action,
    magnus_weights,
)
from soromox.execution.warp.common.motion_subspace import se2, se3
from soromox.execution.warp.common.se3 import _ad_action
from soromox.execution.warp.common.spatial import _load_spatial_vector3d
from soromox.execution.warp.rod.jets.motion import planar, spatial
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
    data: wp.array2d[wp.spatial_vectord],
    # outputs
    out: wp.array2d[wp.spatial_vectord],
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
        (6, _spatial_motion_kernel, wp.spatial_vectord),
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
    twists: wp.array[wp.spatial_vectord],
    # outputs
    out: wp.array[wp.spatial_vectord],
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
        (_local_motion_from_variations_kernel, wp.spatial_vectord, 6, 3),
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


@wp.kernel(enable_backward=False)
def _planar_body_bias(inputs: wp.array2d[wp.vec3d], out: wp.array2d[wp.vec3d]):
    """Compare the planar body rule with the left tangent at the negative twist.

    Args:
        inputs: Planar twists, rates and their variations.
        out: Computed and reference bias directions.

    Returns:
        None. Writes one pair per sample.
    """
    i = wp.tid()
    x, v, dx, dv = inputs[i, 0], inputs[i, 1], inputs[i, 2], inputs[i, 3]
    coefficients = planar.rotation_coefficients(x[0], wp.float64(0.0), False)
    _, direction = se2.body_bias_and_direction(
        x, v, dx, dv, coefficients.values, coefficients.slopes
    )
    # J_r(x) = J_l(-x). Negating the whole trajectory also negates its bias.
    _, _, reference = se2.local_motion_directional_derivatives(
        -x, -v, wp.vec3d(), -dx, -dv, wp.vec3d()
    )
    out[i, 0] = direction
    out[i, 1] = -reference


@wp.kernel(enable_backward=False)
def _spatial_body_motion(
    inputs: wp.array2d[wp.spatial_vectord], out: wp.array2d[wp.spatial_vectord]
):
    """Check motion and axis slots against the full proximal derivative.

    Args:
        inputs: Spatial twists, rates, accelerations and their variations.
        out: Computed and reference directions for each slot.

    Returns:
        None. Writes four pairs per sample.
    """
    i = wp.tid()
    x, v, a = inputs[i, 0], inputs[i, 1], inputs[i, 2]
    dx, dv, da = inputs[i, 3], inputs[i, 4], inputs[i, 5]
    twist = spatial._spatial_jet(x, dx)
    velocity = spatial._spatial_jet(v, dv)
    acceleration = spatial._spatial_jet(a, da)
    _inverse, tangent, rate = spatial.transport_weights(twist, velocity)
    motion, bias = spatial.local_motion_jets(
        twist, velocity, acceleration, tangent, rate, True
    )
    axis, unused = spatial.local_motion_jets(
        twist, velocity, acceleration, tangent, rate, False
    )
    _, velocity_direction = spatial._spatial_parts(motion)
    _, bias_direction = spatial._spatial_parts(bias)
    _, axis_direction = spatial._spatial_parts(axis)
    _, unused_direction = spatial._spatial_parts(unused)
    _, ref_velocity, ref_bias = se3.local_motion_directional_derivatives(
        -x, -v, -a, -dx, -dv, -da
    )
    out[i, 0] = velocity_direction
    out[i, 1] = -ref_velocity
    out[i, 2] = bias_direction
    out[i, 3] = -ref_bias
    out[i, 4] = axis_direction
    out[i, 5] = -ref_velocity
    out[i, 6] = unused_direction
    out[i, 7] = wp.spatial_vectord()


@pytest.mark.parametrize(
    "kernel,vector,width,columns",
    [
        (_planar_body_bias, wp.vec3d, 3, 2),
        (_spatial_body_motion, wp.spatial_vectord, 6, 8),
    ],
)
def test_body_motion_directions(kernel, vector, width, columns, native_warp_device):
    """Compare both optimized body rules with the original analytical derivatives.

    Args:
        kernel: Planar or spatial comparison kernel.
        vector: Warp twist type.
        width: Components per twist.
        columns: Number of columns in the paired outputs.
        native_warp_device: CPU or CUDA device.

    Returns:
        None. Every direction matches for translations, small and large rotations.
    """
    rng = np.random.default_rng(336)
    angles = np.repeat([0.0, 1e-8, 0.1, 1.0, 2.0, -2.5, np.pi, 2 * np.pi], 8)
    inputs = rng.normal(size=(angles.size, 6, width))
    rotation = inputs[:, 0, : 1 if width == 3 else 3]
    rotation *= (angles / np.linalg.norm(rotation, axis=1))[:, None]
    device = native_warp_device
    out = wp.empty((angles.size, columns), dtype=vector, device=device)
    wp.launch(
        kernel,
        angles.size,
        inputs=[wp.array(inputs, dtype=vector, device=device)],
        outputs=[out],
        device=device,
    )
    pairs = out.numpy()
    assert np.isfinite(pairs).all()
    np.testing.assert_allclose(pairs[:, ::2], pairs[:, 1::2], rtol=1e-11, atol=1e-12)


@wp.kernel
def _planar_magnus(data: wp.array[wp.vec3d], out: wp.array[wp.vec3d]):
    """Exercise the planar increment, first variation and mixed variation.

    Args:
        data: Two strain samples followed by two pairs of tangent vectors.
        out: Destination for the increment, first variation and mixed variation.

    Returns:
        None. Writes one planar vector per result.
    """
    half, weight = magnus_weights(wp.float64(0.37))
    out[0] = magnus_increment(data[0], data[1], half, weight)
    out[1] = magnus_jacobian_action(data[0], data[1], data[2], data[3], half, weight)
    out[2] = magnus_hessian_action(data[2], data[3], data[4], data[5], weight)


def test_planar_magnus_actions(native_warp_device):
    """Check the SE(2) commutator sign and both derivatives by differentiating matrices.

    Args:
        native_warp_device: Warp device for the SE(2) kernel.

    Returns:
        None. Checks the three results against nested JAX JVPs.
    """

    def hat(x):
        """Build the matrix representation of a planar twist.

        Args:
            x: Angular component followed by the two linear components.

        Returns:
            A 3 by 3 Lie algebra matrix.
        """
        w, u, v = x
        return jnp.array([[0, -w, u], [w, 0, v], [0, 0, 0]])

    def increment(pair):
        """Integrate the two Gauss samples using a matrix commutator.

        Args:
            pair: Two planar strains in node order.

        Returns:
            Angular and linear components of the integrated twist.
        """
        a, b = hat(pair[0]), hat(pair[1])
        matrix = 0.185 * (a + b) + jnp.sqrt(3.0) * 0.37**2 / 12 * (a @ b - b @ a)
        return matrix[jnp.array([1, 0, 1]), jnp.array([0, 2, 2])]

    samples, first, second = jnp.asarray(
        np.random.default_rng(21).normal(size=(3, 2, 3))
    )
    value, direction = jax.jvp(increment, (samples,), (first,))
    _, mixed = jax.jvp(
        lambda x: jax.jvp(increment, (x,), (first,))[1], (samples,), (second,)
    )
    inputs = wp.array(
        np.asarray([samples, first, second]).reshape(6, 3),
        dtype=wp.vec3d,
        device=native_warp_device,
    )
    out = wp.empty(3, dtype=wp.vec3d, device=native_warp_device)
    wp.launch(
        _planar_magnus, dim=1, inputs=[inputs], outputs=[out], device=native_warp_device
    )
    np.testing.assert_allclose(
        out.numpy(), np.asarray([value, direction, mixed]), atol=1e-14, rtol=1e-13
    )

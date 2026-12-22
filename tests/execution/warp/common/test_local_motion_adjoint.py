"""Reverse reference for the analytical local motion directions.

Production reverse mode records the local motion directly and does not use
these rules. Here ``wp.Tape`` differentiates the forward rule paired with an
output seed, ``<w, J d>``, with respect to the input directions ``d``. That
gives the transpose action ``J^T w``, which must satisfy the adjoint identity
and equal ordinary Warp autodiff of the local motion values.
"""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp
from numpy.testing import assert_allclose

from soromox.execution.warp.common.lie_algebra.jacobian_coefficients import (
    planar_left_jacobian_coefficients,
    planar_left_jacobian_derivatives,
    spatial_left_jacobian_coefficients,
    spatial_left_jacobian_derivatives,
)
from soromox.execution.warp.common.motion_subspace import se2, se3
from soromox.execution.warp.common.se2 import (
    _left_jacobian_directional_derivative,
    _small_adjoint,
)
from soromox.execution.warp.common.se3 import (
    Vec6d,
    _angular_dot,
    _left_action,
    _left_total_derivative_action,
)

Vec2d = wp.types.vector(2, wp.float64)
Vec4d = wp.types.vector(4, wp.float64)
Mat32d = wp.types.matrix((3, 2), wp.float64)
Mat64d = wp.types.matrix((6, 4), wp.float64)


@wp.kernel
def _spatial_pairing(
    basis: wp.array[Mat64d],
    coordinates: wp.array[Vec4d],
    directions: wp.array[Vec4d],
    seeds: wp.array[Vec6d],
    # outputs
    out: wp.array[wp.float64],
):
    """Pair the SE(3) velocity and acceleration directions with output seeds.

    Args:
        basis: Constant map from coordinates to the integrated twist.
        coordinates: Coordinates, their velocity and their acceleration.
        directions: Variations of the three coordinate rows.
        seeds: Seeds for the velocity and acceleration.
        out: ``<w, J d>``.

    Returns:
        None. Writes into out.
    """
    b = basis[0]
    _, velocity, acceleration = se3.local_motion_directional_derivatives(
        b * coordinates[0],
        b * coordinates[1],
        b * coordinates[2],
        b * directions[0],
        b * directions[1],
        b * directions[2],
    )
    out[0] = wp.dot(seeds[0], velocity) + wp.dot(seeds[1], acceleration)


@wp.kernel
def _spatial_loss(
    basis: wp.array[Mat64d],
    coordinates: wp.array[Vec4d],
    seeds: wp.array[Vec6d],
    # outputs
    out: wp.array[wp.float64],
):
    """Pair the SE(3) local velocity and acceleration with output seeds.

    Args:
        basis: Constant map from coordinates to the integrated twist.
        coordinates: Coordinates, their velocity and their acceleration.
        seeds: Seeds for the velocity and acceleration.
        out: Loss whose coordinate gradient is ``J^T w``.

    Returns:
        None. Writes into out.
    """
    b = basis[0]
    omega, omega_dot, omega_ddot = (
        b * coordinates[0],
        b * coordinates[1],
        b * coordinates[2],
    )
    angle_sq = _angular_dot(omega, omega)
    c = spatial_left_jacobian_coefficients(angle_sq)
    c_rate = (
        wp.float64(2.0)
        * _angular_dot(omega, omega_dot)
        * spatial_left_jacobian_derivatives(angle_sq)
    )
    velocity = _left_action(omega, omega_dot, c)
    acceleration = _left_total_derivative_action(
        omega, omega_dot, omega_dot, omega_ddot, c, c_rate
    )
    out[0] = wp.dot(seeds[0], velocity) + wp.dot(seeds[1], acceleration)


@wp.kernel
def _planar_pairing(
    basis: wp.array[Mat32d],
    coordinates: wp.array[Vec2d],
    directions: wp.array[Vec2d],
    seeds: wp.array[wp.vec3d],
    # outputs
    out: wp.array[wp.float64],
):
    """Pair the SE(2) velocity and acceleration directions with output seeds.

    Args:
        basis: Constant map from coordinates to the integrated twist.
        coordinates: Coordinates, their velocity and their acceleration.
        directions: Variations of the three coordinate rows.
        seeds: Seeds for the velocity and acceleration.
        out: ``<w, J d>``.

    Returns:
        None. Writes into out.
    """
    b = basis[0]
    _, velocity, acceleration = se2.local_motion_directional_derivatives(
        b * coordinates[0],
        b * coordinates[1],
        b * coordinates[2],
        b * directions[0],
        b * directions[1],
        b * directions[2],
    )
    out[0] = wp.dot(seeds[0], velocity) + wp.dot(seeds[1], acceleration)


@wp.kernel
def _planar_loss(
    basis: wp.array[Mat32d],
    coordinates: wp.array[Vec2d],
    seeds: wp.array[wp.vec3d],
    # outputs
    out: wp.array[wp.float64],
):
    """Pair the SE(2) local velocity and acceleration with output seeds.

    Args:
        basis: Constant map from coordinates to the integrated twist.
        coordinates: Coordinates, their velocity and their acceleration.
        seeds: Seeds for the velocity and acceleration.
        out: Loss whose coordinate gradient is ``J^T w``.

    Returns:
        None. Writes into out.
    """
    b = basis[0]
    omega, omega_dot, omega_ddot = (
        b * coordinates[0],
        b * coordinates[1],
        b * coordinates[2],
    )
    z = omega[0]
    values = planar_left_jacobian_coefficients(z, wp.float64(0.0))
    adjoint = _small_adjoint(omega)
    adjoint_sq = adjoint * adjoint
    tangent = (
        wp.identity(n=3, dtype=wp.float64)
        + values[1] * adjoint
        + values[2] * adjoint_sq
    )
    rate = _left_jacobian_directional_derivative(
        adjoint,
        adjoint_sq,
        _small_adjoint(omega_dot),
        wp.float64(2.0) * z * omega_dot[0],
        values,
        planar_left_jacobian_derivatives(z, values),
    )
    velocity = tangent * omega_dot
    acceleration = tangent * omega_ddot + rate * omega_dot
    out[0] = wp.dot(seeds[0], velocity) + wp.dot(seeds[1], acceleration)


_GEOMETRIES = {
    "se2": (_planar_pairing, _planar_loss, Mat32d, Vec2d, wp.vec3d, 3, 2),
    "se3": (_spatial_pairing, _spatial_loss, Mat64d, Vec4d, Vec6d, 6, 4),
}


def _gradient(
    kernel: wp.Kernel, inputs: list[wp.array], target: wp.array
) -> tuple[float, np.ndarray]:
    """Record one scalar kernel and return its value and one input gradient.

    Args:
        kernel: Kernel writing a scalar.
        inputs: Kernel inputs before the output.
        target: Input whose gradient is returned. Must require gradients.

    Returns:
        Scalar value and the gradient of ``target``.
    """
    out = wp.zeros(1, dtype=wp.float64, device=target.device, requires_grad=True)
    tape = wp.Tape()
    with tape:
        wp.launch(kernel, dim=1, inputs=inputs, outputs=[out], device=target.device)
    tape.backward(grads={out: wp.ones(1, dtype=wp.float64, device=target.device)})
    return float(out.numpy()[0]), target.grad.numpy().copy()


@pytest.mark.parametrize("scale", [0.0, 1e-4, 0.3, -2.5])
@pytest.mark.parametrize("geometry", ["se2", "se3"])
def test_local_motion_transpose_matches_reverse_autodiff(
    geometry: str, scale: float, native_warp_device: wp.context.Device
) -> None:
    """Differentiate the forward rule into a transpose action and check it.

    Args:
        geometry: Planar or spatial local motion.
        scale: Size of the coordinates, including zero rotation.
        native_warp_device: Warp device selected by the CPU or CUDA fixture.

    Returns:
        None. ``J^T w`` satisfies ``<w, J d> = <J^T w, d>`` and equals the
        reverse gradient of ``<w, motion(B q, B qd, B qdd)>`` in ``q, qd, qdd``.
    """
    pairing, loss, matrix, coordinate, twist, rows, cols = _GEOMETRIES[geometry]
    device = native_warp_device
    rng = np.random.default_rng(316)
    basis = wp.array(rng.normal(size=(1, rows, cols)), dtype=matrix, device=device)
    values = rng.normal(size=(3, cols))
    values[0] *= scale
    directions = rng.normal(size=(3, cols))
    seeds = wp.array(rng.normal(size=(2, rows)), dtype=twist, device=device)

    d = wp.array(directions, dtype=coordinate, device=device, requires_grad=True)
    q = wp.array(values, dtype=coordinate, device=device)
    paired, transpose = _gradient(pairing, [basis, q, d, seeds], d)
    q = wp.array(values, dtype=coordinate, device=device, requires_grad=True)
    _, gradient = _gradient(loss, [basis, q, seeds], q)

    assert np.abs(transpose).max() > 0
    assert_allclose(np.sum(transpose * directions), paired, rtol=1e-12, atol=1e-13)
    assert_allclose(transpose, gradient, rtol=1e-12, atol=1e-13)

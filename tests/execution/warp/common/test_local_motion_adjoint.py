"""Reverse reference for the analytical local motion directions.

Production reverse mode records the local motion directly and does not use
these rules. A test kernel pairs the forward rule with an output cotangent,
``<w, J d>``, and calls ``wp.grad`` on the pairing in the direction slots. That
gives the transpose action ``J^T w``, which must satisfy the adjoint identity
and reproduce ordinary Warp autodiff of a composed loss. The loss maps
coordinates to the twist through constant bases and applies a nonlinear
function to the local velocity and acceleration. With two bases, the same
coordinates enter the rule twice and their gradients must accumulate.
"""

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
    _angular_dot,
    _left_action,
    _left_total_derivative_action,
)

Vec2d = wp.types.vector(2, wp.float64)
Vec4d = wp.types.vector(4, wp.float64)
Mat32d = wp.types.matrix((3, 2), wp.float64)
Mat64d = wp.types.matrix((6, 4), wp.float64)


@wp.func
def _spatial_motion(basis: Mat64d, q: Vec4d, v: Vec4d, a: Vec4d):
    """Evaluate the SE(3) local velocity and acceleration of ``B q``.

    Args:
        basis: Constant map from coordinates to the integrated twist.
        q: Coordinates.
        v: Coordinate velocity.
        a: Coordinate acceleration.

    Returns:
        Local velocity and acceleration in the proximal frame.
    """
    omega, omega_dot, omega_ddot = basis * q, basis * v, basis * a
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
    return velocity, acceleration


@wp.func
def _spatial_paired_jvp(
    basis: Mat64d,
    q: Vec4d,
    v: Vec4d,
    a: Vec4d,
    dq: Vec4d,
    dv: Vec4d,
    da: Vec4d,
    bar_velocity: wp.spatial_vectord,
    bar_acceleration: wp.spatial_vectord,
):
    """Pair the analytical SE(3) directions with output cotangents.

    Args:
        basis: Constant map from coordinates to the integrated twist.
        q: Coordinates.
        v: Coordinate velocity.
        a: Coordinate acceleration.
        dq: Coordinate direction.
        dv: Coordinate velocity direction.
        da: Coordinate acceleration direction.
        bar_velocity: Cotangent of the local velocity.
        bar_acceleration: Cotangent of the local acceleration.

    Returns:
        ``<w, J d>``.
    """
    _, velocity, acceleration = se3.local_motion_directional_derivatives(
        basis * q, basis * v, basis * a, basis * dq, basis * dv, basis * da
    )
    return wp.dot(bar_velocity, velocity) + wp.dot(bar_acceleration, acceleration)


@wp.func
def _planar_motion(basis: Mat32d, q: Vec2d, v: Vec2d, a: Vec2d):
    """Evaluate the SE(2) local velocity and acceleration of ``B q``.

    Args:
        basis: Constant map from coordinates to the integrated twist.
        q: Coordinates.
        v: Coordinate velocity.
        a: Coordinate acceleration.

    Returns:
        Local velocity and acceleration in the proximal frame.
    """
    omega, omega_dot, omega_ddot = basis * q, basis * v, basis * a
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
    return tangent * omega_dot, tangent * omega_ddot + rate * omega_dot


@wp.func
def _planar_paired_jvp(
    basis: Mat32d,
    q: Vec2d,
    v: Vec2d,
    a: Vec2d,
    dq: Vec2d,
    dv: Vec2d,
    da: Vec2d,
    bar_velocity: wp.vec3d,
    bar_acceleration: wp.vec3d,
):
    """Pair the analytical SE(2) directions with output cotangents.

    Args:
        basis: Constant map from coordinates to the integrated twist.
        q: Coordinates.
        v: Coordinate velocity.
        a: Coordinate acceleration.
        dq: Coordinate direction.
        dv: Coordinate velocity direction.
        da: Coordinate acceleration direction.
        bar_velocity: Cotangent of the local velocity.
        bar_acceleration: Cotangent of the local acceleration.

    Returns:
        ``<w, J d>``.
    """
    _, velocity, acceleration = se2.local_motion_directional_derivatives(
        basis * q, basis * v, basis * a, basis * dq, basis * dv, basis * da
    )
    return wp.dot(bar_velocity, velocity) + wp.dot(bar_acceleration, acceleration)


def _kernels(motion, paired, coordinate, twist, rows: int):
    """Build the reference and loss kernels for one geometry.

    Args:
        motion: Local motion of the coordinates.
        paired: Pairing of the analytical directions with cotangents.
        coordinate: Coordinate vector type.
        twist: Twist vector type.
        rows: Twist dimension.

    Returns:
        Kernels evaluating ``J^T w`` with ``wp.grad`` and the composed loss.
    """
    matrix = wp.types.matrix((rows, coordinate._length_), wp.float64)

    @wp.func
    def loss(velocity: twist, acceleration: twist):
        total = wp.float64(0.5) * wp.dot(acceleration, acceleration)
        for i in range(rows):
            total += wp.sin(velocity[i])
        return total

    @wp.func
    def paired_twice(
        first: matrix,
        second: matrix,
        q: coordinate,
        v: coordinate,
        a: coordinate,
        dq: coordinate,
        dv: coordinate,
        da: coordinate,
        bar_first_velocity: twist,
        bar_first_acceleration: twist,
        bar_second_velocity: twist,
        bar_second_acceleration: twist,
    ):
        # The same coordinates and directions enter both maps.
        return paired(
            first, q, v, a, dq, dv, da, bar_first_velocity, bar_first_acceleration
        ) + paired(
            second, q, v, a, dq, dv, da, bar_second_velocity, bar_second_acceleration
        )

    @wp.func
    def cotangents(b: matrix, q: coordinate, v: coordinate, a: coordinate):
        velocity, acceleration = motion(b, q, v, a)
        # Cotangents of the loss: cos(velocity) and acceleration.
        bar_velocity = twist()
        for i in range(rows):
            bar_velocity[i] = wp.cos(velocity[i])
        return bar_velocity, acceleration

    @wp.kernel(enable_backward=False)
    def reference(
        basis: wp.array[matrix],
        x: wp.array[coordinate],
        d: wp.array[coordinate],
        # outputs
        transpose: wp.array[coordinate],
        paired_value: wp.array[wp.float64],
    ):
        b0, b1 = basis[0], basis[1]
        w0v, w0a = cotangents(b0, x[0], x[1], x[2])
        w1v, w1a = cotangents(b1, x[0], x[1], x[2])
        paired_value[0] = paired_twice(
            b0, b1, x[0], x[1], x[2], d[0], d[1], d[2], w0v, w0a, w1v, w1a
        )
        zero = coordinate()
        # Only the direction slots are used. The pairing is linear in them,
        # and each slot accumulates both uses.
        (
            bar_b0,
            bar_b1,
            bar_x,
            bar_xd,
            bar_xdd,
            bar_q,
            bar_v,
            bar_a,
            bar_w0v,
            bar_w0a,
            bar_w1v,
            bar_w1a,
        ) = wp.grad(paired_twice)(
            b0, b1, x[0], x[1], x[2], zero, zero, zero, w0v, w0a, w1v, w1a
        )
        transpose[0] = bar_q
        transpose[1] = bar_v
        transpose[2] = bar_a

    @wp.kernel
    def composed_loss(
        basis: wp.array[matrix],
        x: wp.array[coordinate],
        # outputs
        out: wp.array[wp.float64],
    ):
        velocity, acceleration = motion(basis[0], x[0], x[1], x[2])
        total = loss(velocity, acceleration)
        velocity, acceleration = motion(basis[1], x[0], x[1], x[2])
        out[0] = total + loss(velocity, acceleration)

    return matrix, reference, composed_loss


_GEOMETRIES = {
    "se2": (_planar_motion, _planar_paired_jvp, Vec2d, wp.vec3d, 3),
    "se3": (_spatial_motion, _spatial_paired_jvp, Vec4d, wp.spatial_vectord, 6),
}
_KERNELS = {name: _kernels(*args) for name, args in _GEOMETRIES.items()}


@pytest.mark.parametrize("uses", [1, 2])
@pytest.mark.parametrize("scale", [0.0, 1e-4, 0.3, -2.5])
@pytest.mark.parametrize("geometry", ["se2", "se3"])
def test_local_motion_transpose_matches_reverse_autodiff(
    geometry: str, scale: float, uses: int, native_warp_device: wp.Device
) -> None:
    """Derive ``J^T w`` with ``wp.grad`` and check it against Warp autodiff.

    Args:
        geometry: Planar or spatial local motion.
        scale: Size of the coordinates, including zero rotation.
        uses: Number of maps the coordinates enter. With two, the transpose
            must accumulate both contributions. With one, the second basis is
            zero and adds nothing.
        native_warp_device: Warp device selected by the CPU or CUDA fixture.

    Returns:
        None. With ``w`` the loss cotangent at the local motion, ``J^T w``
        satisfies ``<w, J d> = <J^T w, d>`` and equals the reverse gradient of
        ``sum_k loss(motion(B_k q, B_k qd, B_k qdd))`` in ``q, qd, qdd``.
    """
    matrix, reference, composed_loss = _KERNELS[geometry]
    coordinate, rows = _GEOMETRIES[geometry][2], _GEOMETRIES[geometry][4]
    cols = coordinate._length_
    device = native_warp_device
    rng = np.random.default_rng(316)
    bases = rng.normal(size=(2, rows, cols))
    bases[1] *= uses - 1
    basis = wp.array(bases, dtype=matrix, device=device)
    values = rng.normal(size=(3, cols))
    values[0] *= scale
    directions = rng.normal(size=(3, cols))

    x = wp.array(values, dtype=coordinate, device=device)
    d = wp.array(directions, dtype=coordinate, device=device)
    transpose = wp.empty(3, dtype=coordinate, device=device)
    paired = wp.empty(1, dtype=wp.float64, device=device)
    wp.launch(
        reference,
        dim=1,
        inputs=[basis, x, d],
        outputs=[transpose, paired],
        device=device,
    )

    x = wp.array(values, dtype=coordinate, device=device, requires_grad=True)
    out = wp.zeros(1, dtype=wp.float64, device=device, requires_grad=True)
    tape = wp.Tape()
    with tape:
        wp.launch(composed_loss, dim=1, inputs=[basis, x], outputs=[out], device=device)
    tape.backward(grads={out: wp.ones(1, dtype=wp.float64, device=device)})

    vjp = transpose.numpy()
    assert np.abs(vjp).max() > 0
    assert_allclose(np.sum(vjp * directions), paired.numpy()[0], rtol=1e-12, atol=1e-13)
    assert_allclose(vjp, x.grad.numpy(), rtol=1e-11, atol=1e-12)

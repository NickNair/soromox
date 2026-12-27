# ruff: noqa: UP018
"""SE(2) operations shared by point and cell inverse dynamics derivatives."""

from typing import Any

import warp as wp

from ...common.lie_algebra.jacobian_coefficients import (
    planar_left_jacobian_coefficients,
    planar_left_jacobian_derivatives,
)
from ...common.se2 import (
    _inverse_adjoint,
    _left_jacobian_directional_derivative,
    _load_planar_vector,
    _planar_spin,
    _rotate_planar_vector,
    _small_adjoint,
)

wp.set_module_options({"enable_backward": False})


@wp.func
def root_state(data: Any, state: int):
    """Express the base motion and gravity in the base frame.

    Args:
        data: Planar rod with its base pose, velocities, accelerations and gravity.
        state: Index of the primal state.

    Returns:
        Body velocity and acceleration including the rotating frame bias.
    """
    velocity = wp.vec3d()
    acceleration = -data.gravity[0]
    if data.floating:
        theta = data.q[state, 0]
        velocity = _rotate_planar_vector(-theta, _load_planar_vector(data.v, state))
        rotated = _rotate_planar_vector(
            -theta, _load_planar_vector(data.a, state) - data.gravity[0]
        )
        acceleration = rotated - _planar_spin(velocity[0], velocity)
    return velocity, acceleration


@wp.func
def root_state_direction(
    data: Any, state: int, row: int, velocity: wp.vec3d, acceleration: wp.vec3d
):
    """Differentiate the base motion in body axes.

    Args:
        data: Planar rod with its base pose and direction inputs.
        state: Index of the primal state.
        row: Direction row associated with the state.
        velocity: Base velocity returned by ``root_state``.
        acceleration: Base acceleration including gravity and bias.

    Returns:
        Variations of body velocity and acceleration, both zero for a fixed base.
    """
    velocity_direction = wp.vec3d()
    acceleration_direction = wp.vec3d()
    if data.floating:
        theta = data.q[state, 0]
        angle = data.dq[row, 0]
        rotated = acceleration + _planar_spin(velocity[0], velocity)
        velocity_direction = _rotate_planar_vector(
            -theta, _load_planar_vector(data.dv, row)
        ) - _planar_spin(angle, velocity)
        acceleration_direction = (
            _rotate_planar_vector(-theta, _load_planar_vector(data.da, row))
            - _planar_spin(angle, rotated)
            - _planar_spin(velocity_direction[0], velocity)
            - _planar_spin(velocity[0], velocity_direction)
        )
    return velocity_direction, acceleration_direction


@wp.func
def local_motion(omega: wp.vec3d, omega_dot: wp.vec3d, omega_ddot: wp.vec3d):
    """Evaluate the exponential and local motion for an integrated planar twist.

    Args:
        omega: Cell twist in angular, x and y order.
        omega_dot: First time derivative of the twist.
        omega_ddot: Second time derivative including Magnus curvature.

    Returns:
        Inverse adjoint, left Jacobian and local velocity and acceleration in
        the entrance frame.
    """
    z = omega[0]
    values = planar_left_jacobian_coefficients(z, wp.float64(0.0))
    slopes = planar_left_jacobian_derivatives(z, values)
    A = _small_adjoint(omega)
    A2 = A * A
    T = wp.identity(n=3, dtype=wp.float64) + values[1] * A + values[2] * A2
    Td = _left_jacobian_directional_derivative(
        A,
        A2,
        _small_adjoint(omega_dot),
        wp.float64(2.0) * z * omega_dot[0],
        values,
        slopes,
    )
    inverse = _inverse_adjoint(omega, wp.float64(1.0), values)
    return inverse, T, T * omega_dot, T * omega_ddot + Td * omega_dot

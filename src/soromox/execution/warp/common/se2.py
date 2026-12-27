# ruff: noqa: I001, UP018
"""Shared Warp operators for planar rigid motions."""

from __future__ import annotations

from typing import Any

import warp as wp

from soromox.execution.warp.common.lie_algebra.jacobian_coefficients import (
    planar_left_jacobian_coefficients,
    planar_left_jacobian_derivatives,
)
from soromox.execution.warp.common.so2 import _rotate_vector

wp.set_module_options({"enable_backward": False})


@wp.func
def _load_planar_vector(values: wp.array2d[wp.float64], row: int) -> wp.vec3d:
    """Read the angular and two linear components of a base vector."""
    return wp.vec3d(values[row, 0], values[row, 1], values[row, 2])


@wp.func
def _rotate_planar_vector(angle: wp.float64, x: wp.vec3d) -> wp.vec3d:
    """Rotate the linear components of a planar twist or wrench."""
    linear = _rotate_vector(angle, wp.vec2d(x[1], x[2]))
    return wp.vec3d(x[0], linear[0], linear[1])


@wp.func
def _planar_spin(rate: wp.float64, x: wp.vec3d) -> wp.vec3d:
    """Apply the infinitesimal rotation to the linear components."""
    return wp.vec3d(wp.float64(0.0), -rate * x[2], rate * x[1])


@wp.func
def planar_bracket_linear(left: Any, right: Any):
    """Compute the linear part of the planar Lie bracket.

    Args:
        left: First body twist, an FP64 vector or a vector Jet.
        right: Second body twist in the same representation.

    Returns:
        The x and y components of the bracket. Its angular component is zero.
    """
    return left[2] * right[0] - left[0] * right[2], left[0] * right[1] - left[
        1
    ] * right[0]


@wp.struct
class PlanarMotion:
    """Local body motion from a rod section's entrance to a sample.

    Attributes:
        transform: Inverse adjoint mapping entrance twists to the sample frame.
        velocity: Relative twist in the sample frame.
        bias: Relative acceleration at zero generalized acceleration, expressed
            in the sample frame before adding the entrance velocity product.
    """

    transform: wp.mat33d
    velocity: wp.vec3d
    bias: wp.vec3d


@wp.func
def compose_planar_motion(
    step: PlanarMotion, velocity: wp.vec3d, bias: wp.vec3d
) -> tuple[wp.vec3d, wp.vec3d]:
    """Combine transported entrance motion with a PCS point or GVS node step.

    Args:
        step: Local motion from the entrance to the sample.
        velocity: Entrance twist transported to the sample frame.
        bias: Entrance bias acceleration transported to the sample frame.

    Returns:
        Body twist and bias acceleration in the sample frame, including
        the Lie bracket of the transported and relative twists.
    """
    acceleration = bias + step.bias
    x, y = planar_bracket_linear(velocity, step.velocity)
    acceleration[1] += x
    acceleration[2] += y
    return velocity + step.velocity, acceleration


@wp.func
def _small_adjoint(xi: wp.vec3d) -> wp.mat33d:
    """Construct the planar Lie bracket matrix.

    Args:
        xi: Planar twist in angular, x and y order.

    Returns:
        Matrix mapping a second twist to its bracket with ``xi``.
    """
    A = wp.mat33d()
    A[1, 0] = xi[2]
    A[1, 2] = -xi[0]
    A[2, 0] = -xi[1]
    A[2, 1] = xi[0]
    return A


@wp.func
def _left_jacobian_directional_derivative(
    adjoint: wp.mat33d,
    adjoint_sq: wp.mat33d,
    adjoint_direction: wp.mat33d,
    angle_sq_direction: wp.float64,
    values: wp.vec3d,
    derivatives: wp.vec2d,
) -> wp.mat33d:
    """Differentiate the planar left Jacobian along one twist direction.

    Args:
        adjoint: Planar Lie bracket matrix.
        adjoint_sq: Square of the bracket matrix.
        adjoint_direction: Bracket matrix of the twist direction.
        angle_sq_direction: Directional derivative of the squared angle.
        values: The sinc, cosc and tanc factors.
        derivatives: First derivatives of cosc and tanc in the squared angle.

    Returns:
        A 3 by 3 directional derivative matrix.
    """
    return (
        angle_sq_direction * (derivatives[0] * adjoint + derivatives[1] * adjoint_sq)
        + values[1] * adjoint_direction
        + values[2] * (adjoint * adjoint_direction + adjoint_direction * adjoint)
    )


@wp.func
def _inverse_adjoint(xi: wp.vec3d, s: wp.float64, coefficients: wp.vec3d) -> wp.mat33d:
    """Build the inverse adjoint with the same coefficients as the tangent.

    Args:
        xi: Strain in angular, x and y order.
        s: Point distance from the segment entrance.
        coefficients: Planar left Jacobian coefficients at the point.

    Returns:
        Motion transport from the entrance into the point frame.
    """
    z = s * xi[0]
    sinc = coefficients[0]
    cosc = coefficients[1]
    cosine = wp.float64(1.0) - z * z * cosc
    sine = z * sinc
    adjoint_translation = wp.vec2d(
        s * (sinc * xi[2] + z * cosc * xi[1]),
        s * (-sinc * xi[1] + z * cosc * xi[2]),
    )

    adjoint_inverse = wp.mat33d()
    adjoint_inverse[0, 0] = wp.float64(1.0)
    adjoint_inverse[1, 0] = -(
        cosine * adjoint_translation[0] + sine * adjoint_translation[1]
    )
    adjoint_inverse[1, 1] = cosine
    adjoint_inverse[1, 2] = sine
    adjoint_inverse[2, 0] = (
        sine * adjoint_translation[0] - cosine * adjoint_translation[1]
    )
    adjoint_inverse[2, 1] = -sine
    adjoint_inverse[2, 2] = cosine

    return adjoint_inverse


@wp.func
def _constant_strain_operators(
    xi: wp.vec3d,
    xid: wp.vec3d,
    s: wp.float64,
    adjoint_eps: wp.float64,
    tangent_eps: wp.float64,
) -> tuple[wp.mat33d, wp.mat33d, wp.vec3d, wp.vec3d]:
    """Evaluate constant-strain SE(2) recurrence operators.

    Args:
        xi: Constant planar strain of the current segment.
        xid: Constant planar strain rate of the current segment.
        s: Segment-local integration coordinate.
        adjoint_eps: Small-angle tolerance for the exponential adjoint.
        tangent_eps: Small-angle tolerance for tangent derivatives.

    Returns:
        Inverse adjoint, transported left tangent, local velocity, and the
        transported tangent time-derivative action on strain rate.
    """
    z = s * xi[0]
    # Reuse one evaluation for both operators. Recover sin and cos from
    # their scaled forms without a second pair of trigonometric calls.
    cutoff = wp.max(wp.abs(s * adjoint_eps), wp.abs(s * tangent_eps))
    coefficients = planar_left_jacobian_coefficients(z, cutoff)
    sinc = coefficients[0]
    cosc = coefficients[1]
    tanc = coefficients[2]
    adjoint_inverse = _inverse_adjoint(xi, s, coefficients)
    coefficient_x_derivatives = planar_left_jacobian_derivatives(z, coefficients)
    accumulated_x = s * xi[1]
    accumulated_y = s * xi[2]
    lower_left = wp.vec2d(
        cosc * accumulated_y + z * tanc * accumulated_x,
        -cosc * accumulated_x + z * tanc * accumulated_y,
    )
    tangent = wp.mat33d()
    tangent[0, 0] = s
    tangent[1, 0] = s * lower_left[0]
    tangent[1, 1] = s * sinc
    tangent[1, 2] = -s * z * cosc
    tangent[2, 0] = s * lower_left[1]
    tangent[2, 1] = s * z * cosc
    tangent[2, 2] = s * sinc

    accumulated_dot_x = s * xid[1]
    accumulated_dot_y = s * xid[2]
    z_dot = s * xid[0]
    x = z * z
    sinc_x = wp.float64(0.5) * (tanc - cosc)
    cosc_x = coefficient_x_derivatives[0]
    tanc_x = coefficient_x_derivatives[1]
    sinc_dot = wp.float64(2.0) * z * sinc_x * z_dot
    cosc_dot = wp.float64(2.0) * z * cosc_x * z_dot
    z_cosc_dot = z_dot * (cosc + wp.float64(2.0) * x * cosc_x)
    z_tanc = z * tanc
    z_tanc_dot = z_dot * (tanc + wp.float64(2.0) * x * tanc_x)
    lower_left_dot = wp.vec2d(
        cosc_dot * accumulated_y
        + cosc * accumulated_dot_y
        + z_tanc_dot * accumulated_x
        + z_tanc * accumulated_dot_x,
        -cosc_dot * accumulated_x
        - cosc * accumulated_dot_x
        + z_tanc_dot * accumulated_y
        + z_tanc * accumulated_dot_y,
    )
    tangent_dot = wp.mat33d()
    tangent_dot[1, 0] = s * lower_left_dot[0]
    tangent_dot[1, 1] = s * sinc_dot
    tangent_dot[1, 2] = -s * z_cosc_dot
    tangent_dot[2, 0] = s * lower_left_dot[1]
    tangent_dot[2, 1] = s * z_cosc_dot
    tangent_dot[2, 2] = s * sinc_dot

    transported_tangent = adjoint_inverse * tangent
    local_velocity = transported_tangent * xid
    transported_tangent_dot_velocity = adjoint_inverse * (tangent_dot * xid)
    return (
        adjoint_inverse,
        transported_tangent,
        local_velocity,
        transported_tangent_dot_velocity,
    )


@wp.func
def planar_pose_step(
    theta: wp.float64,
    x: wp.float64,
    y: wp.float64,
    xi: wp.vec3d,
    arc_length: wp.float64,
    eps: wp.float64,
) -> wp.vec3d:
    """Integrate one constant-strain SE(2) pose step.

    Args:
        theta: Absolute orientation at the start of the step.
        x: Absolute horizontal position at the start of the step.
        y: Absolute vertical position at the start of the step.
        xi: Constant planar strain in angular-first coordinates.
        arc_length: Local integration distance.
        eps: Requested small-angle threshold.

    Returns:
        Absolute planar pose ``[theta, x, y]`` after the step.
    """
    z = arc_length * xi[0]
    cutoff = wp.abs(arc_length * eps)
    coefficients = planar_left_jacobian_coefficients(z, cutoff)
    vx = arc_length * xi[1]
    vy = arc_length * xi[2]
    local_x = coefficients[0] * vx - z * coefficients[1] * vy
    local_y = z * coefficients[1] * vx + coefficients[0] * vy
    cosine = wp.cos(theta)
    sine = wp.sin(theta)
    return wp.vec3d(
        theta + z,
        x + cosine * local_x - sine * local_y,
        y + sine * local_x + cosine * local_y,
    )


__all__ = [
    "_constant_strain_operators",
    "_left_jacobian_directional_derivative",
    "_small_adjoint",
    "planar_pose_step",
]

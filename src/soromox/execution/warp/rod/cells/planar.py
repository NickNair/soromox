"""Planar strain sampling and cell motion for forward dynamics and JVPs."""

import warp as wp

from ...common.lie_algebra.jacobian_coefficients import (
    planar_left_jacobian_coefficients,
    planar_left_jacobian_derivatives,
)
from ...common.magnus import magnus_acceleration, magnus_kinematics
from ...common.se2 import (
    _inverse_adjoint,
    _left_jacobian_directional_derivative,
    _small_adjoint,
)

wp.set_module_options({"enable_backward": False})


def make_planar_samples(data_type, *, with_acceleration):
    """Build the strain sampler for forward assembly or inertial force JVPs.

    Args:
        data_type: Warp struct type providing basis vectors and state columns.
        with_acceleration: Include acceleration samples in the generated function.

    Returns:
        A Warp function that evaluates strain, strain rate and strain acceleration
        at both Gauss nodes. Forward assembly receives zero acceleration samples.
    """

    @wp.func
    def planar_samples(
        data: data_type,
        q: wp.array2d[wp.float64],
        v: wp.array2d[wp.float64],
        a: wp.array2d[wp.float64],
        row: int,
        node: int,
    ):
        """Apply each basis column once to all three inputs at both Gauss nodes.

        Args:
            data: Ordered nodes with a fixed strain basis.
            q: Configurations or their directions.
            v: Velocities or their directions.
            a: Accelerations or their directions, unused for forward assembly.
            row: State or direction row.
            node: Joint or cell index.

        Returns:
            Both samples of strain, rate and acceleration excluding the reference.
        """
        q1, q2 = wp.vec3d(), wp.vec3d()
        v1, v2 = wp.vec3d(), wp.vec3d()
        a1, a2 = wp.vec3d(), wp.vec3d()
        for i in range(data.basis.shape[2]):
            index = data.columns[node, i]
            first = data.basis[node, 0, i]
            second = data.basis[node, 1, i]
            q1 += first * q[row, index]
            q2 += second * q[row, index]
            v1 += first * v[row, index]
            v2 += second * v[row, index]
            if wp.static(with_acceleration):
                a1 += first * a[row, index]
                a2 += second * a[row, index]
        return q1, q2, v1, v2, a1, a2

    return planar_samples


@wp.func
def local_motion(omega: wp.vec3d, omega_dot: wp.vec3d, omega_ddot: wp.vec3d):
    """Evaluate the exponential and local motion for an integrated planar twist.

    Args:
        omega: Integrated twist in angular, x and y order.
        omega_dot: First time derivative of the integrated twist.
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


@wp.func
def cell_kinematics_from_samples(
    xi1: wp.vec3d,
    xi2: wp.vec3d,
    v1: wp.vec3d,
    v2: wp.vec3d,
    a1: wp.vec3d,
    a2: wp.vec3d,
    distance: wp.float64,
):
    """Integrate a joint or link cell and evaluate motion in its entrance frame.

    For a joint or a constant strain cell, the two samples coincide.
    The quadratic strain rate term contributes even at zero generalized
    acceleration when the two rate samples differ.

    Args:
        xi1: Planar strain at the first Gauss node, including reference strain.
        xi2: Planar strain at the second Gauss node, including reference strain.
        v1: Strain rate at the first node.
        v2: Strain rate at the second node.
        a1: Strain acceleration at the first node.
        a2: Strain acceleration at the second node.
        distance: Cell length, or one for an integrated joint twist.

    Returns:
        Inverse adjoint, left Jacobian, local velocity and local acceleration,
        then the Magnus twist, its first and second time derivatives, and
        the two weights for the sample sum and Lie bracket.
    """
    omega, rate, alpha, weight = magnus_kinematics(xi1, xi2, v1, v2, distance, 0)
    acc = magnus_acceleration(xi1, xi2, v1, v2, a1, a2, alpha, weight)
    transform, tangent, velocity, bias = local_motion(omega, rate, acc)
    return transform, tangent, velocity, bias, omega, rate, acc, alpha, weight

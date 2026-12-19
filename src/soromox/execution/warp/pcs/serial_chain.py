"""Compute PCS dynamics on CPU with one serial chain sweep per rod."""

import warp as wp

from ..common.floating_base import (
    _root_gravity,
    _root_jacobian_column,
    _root_motion,
    _root_rotation,
)
from ..common.lie_algebra.jacobian_coefficients import (
    spatial_left_jacobian_coefficients,
    spatial_left_jacobian_derivatives,
)
from ..common.relative_kinematics import _transport
from ..common.se2 import _constant_strain_operators
from ..common.se3 import (
    Vec6d,
    _ad_action,
    _exponential_transform,
    _left_action,
    _left_total_derivative_action,
)
from ..common.so2 import _rotation_matrix
from ..common.spatial import _column_vector, momentum_wrench
from ..common.spatial_inertia import spatial_mass_action


@wp.func
def _planar_mass_action(masses: wp.array2d[wp.float64], item: int, value: wp.vec3d):
    """Apply the weighted inertia of one sample.

    Args:
        masses: Rows of three diagonal or nine row-major entries.
        item: Row of the quadrature point or tip.
        value: Planar velocity or acceleration.

    Returns:
        Angular and linear components of the momentum or wrench.
    """
    result = wp.vec3d()
    for i in range(3):
        if masses.shape[1] == 3:
            result[i] = masses[item, i] * value[i]
        else:
            for j in range(3):
                result[i] += masses[item, 3 * i + j] * value[j]
    return result


@wp.func
def _planar_root(
    q: wp.array2d[wp.float64],
    v: wp.array2d[wp.float64],
    gravity: wp.array[wp.float64],
    e: int,
    parent: wp.array2d[wp.float64],
):
    """Initialize a planar floating base in its body frame.

    Args:
        q: Configurations with the base angle first.
        v: Velocities with the world base twist first.
        gravity: World gravity including its angular component.
        e: Rod index.
        parent: Entrance Jacobian receiving the base columns.

    Returns:
        Body velocity, rotating-frame bias acceleration and gravity.
    """
    rotation = wp.transpose(_rotation_matrix(q[e, 0]))
    omega = v[e, 0]
    linear = rotation * wp.vec2d(v[e, 1], v[e, 2])
    g = rotation * wp.vec2d(gravity[1], gravity[2])
    start = e * 3
    parent[start, 0] = wp.float64(1.0)
    for i in range(2):
        parent[start + i + 1, 0] = wp.float64(0.0)
        parent[start, i + 1] = wp.float64(0.0)
        for j in range(2):
            parent[start + i + 1, j + 1] = rotation[i, j]
    velocity = wp.vec3d(omega, linear[0], linear[1])
    bias = wp.vec3d(wp.float64(0.0), omega * linear[1], -omega * linear[0])
    return velocity, bias, wp.vec3d(gravity[0], g[0], g[1])


@wp.func
def _planar_point_motion(
    xi: wp.vec3d,
    xid: wp.vec3d,
    s: wp.float64,
    velocity: wp.vec3d,
    acceleration: wp.vec3d,
    adjoint_eps: wp.float64,
    tangent_eps: wp.float64,
) -> tuple[wp.mat33d, wp.mat33d, wp.vec3d, wp.vec3d]:
    """Propagate planar motion from the segment entrance to one sample.

    Args:
        xi: Constant segment strain.
        xid: Segment strain rate.
        s: Distance from the segment entrance.
        velocity: Body velocity at the entrance.
        acceleration: Bias acceleration at the entrance.
        adjoint_eps: Tolerance for the planar exponential.
        tangent_eps: Tolerance for the tangent coefficients.

    Returns:
        Inverse adjoint and strain tangent for the Jacobian, followed by
        velocity and bias acceleration in the sample frame.
    """
    transform, tangent, local, local_bias = _constant_strain_operators(
        xi, xid, s, adjoint_eps, tangent_eps
    )
    transported = transform * velocity
    bias = transform * acceleration + local_bias
    bias[1] += local[0] * transported[2] - local[2] * transported[0]
    bias[2] += local[1] * transported[0] - local[0] * transported[1]
    return transform, tangent, transported + local, bias


@wp.func
def _spatial_point_motion(
    step: Vec6d,
    rate: Vec6d,
    velocity: Vec6d,
    acceleration: Vec6d,
) -> tuple[wp.mat44d, wp.vec4d, Vec6d, Vec6d]:
    """Propagate spatial motion from the segment entrance to one sample.

    Args:
        step: Segment strain multiplied by the sample distance.
        rate: Segment strain rate multiplied by the same distance.
        velocity: Body velocity at the entrance.
        acceleration: Bias acceleration at the entrance.

    Returns:
        Transform and left tangent coefficients for the Jacobian, followed
        by velocity and bias acceleration in the sample frame.
    """
    transform = _exponential_transform(step)
    omega = wp.vec3d(step[0], step[1], step[2])
    angle_sq = wp.dot(omega, omega)
    angle_sq_dot = wp.float64(2.0) * wp.dot(omega, wp.vec3d(rate[0], rate[1], rate[2]))
    coefficients = spatial_left_jacobian_coefficients(angle_sq)
    local = _transport(transform, _left_action(step, rate, coefficients))
    derivative = _left_total_derivative_action(
        step,
        rate,
        rate,
        Vec6d(),
        coefficients,
        spatial_left_jacobian_derivatives(angle_sq) * angle_sq_dot,
    )
    transported = _transport(transform, velocity)
    bias = _transport(transform, acceleration + derivative) - _ad_action(
        local, transported
    )
    return transform, coefficients, transported + local, bias


def _make_serial_chain(planar: bool) -> wp.Kernel:
    """Specialize one dynamics sweep for SE(2) or SE(3).

    Args:
        planar: Use three components for planar motion and six for spatial motion.

    Returns:
        A fused kernel that integrates a batch of independent rods.
    """
    d = 3 if planar else 6
    vector = wp.vec3d if planar else Vec6d
    mass_action = _planar_mass_action if planar else spatial_mass_action

    @wp.kernel(enable_backward=False, module="unique")
    def serial_chain(
        q: wp.array2d[wp.float64],
        v: wp.array2d[wp.float64],
        indices: wp.array2d[wp.int32],
        scales: wp.array2d[wp.float64],
        reference: wp.array2d[wp.float64],
        points: wp.array2d[wp.float64],
        ends: wp.array[wp.int32],
        masses: wp.array2d[wp.float64],
        gravity: wp.array[wp.float64],
        eps: wp.array[wp.float64],
        base: int,
        parent: wp.array2d[wp.float64],
        child: wp.array2d[wp.float64],
        inertia: wp.array3d[wp.float64],
        bias: wp.array2d[wp.float64],
        force: wp.array2d[wp.float64],
    ):
        """Integrate one rod from the base to the last weighted point.

        Args:
            q: Full configurations, one row per rod.
            v: Generalized velocities in the same order.
            indices: Active internal coordinate for each strain, or -1.
            scales: Strain basis scales.
            reference: Reference strains by segment.
            points: Segment-local Gauss distances followed by the tip.
            ends: Cumulative internal velocity counts by segment.
            masses: Weighted diagonal or full inertia rows.
            gravity: World gravity for free bases or mount gravity otherwise.
            eps: Planar exponential and tangent tolerances.
            base: Number of base velocities, zero for a fixed rod.
            parent: Segment entrance Jacobian workspace.
            child: Point Jacobian workspace.
            inertia: Output generalized inertia matrices.
            bias: Output velocity bias forces.
            force: Output generalized gravity forces.

        Returns:
            None. Writes the three dynamics terms for this rod.
        """
        e = wp.tid()
        start = e * d
        n = v.shape[1]
        segments = indices.shape[0]
        weights = masses.shape[0] // segments
        q_start = base + q.shape[1] - n
        velocity = vector()
        acceleration = vector()
        g = vector()
        for i in range(n):
            bias[e, i] = wp.float64(0.0)
            force[e, i] = wp.float64(0.0)
            for j in range(i + 1):
                inertia[e, j, i] = wp.float64(0.0)
        if base == 0:
            for i in range(d):
                g[i] = gravity[i]
        elif wp.static(planar):
            velocity, acceleration, g = _planar_root(q, v, gravity, e, parent)
        else:
            rotation = _root_rotation(q, e)
            velocity, acceleration = _root_motion(rotation, v, e)
            g = _root_gravity(rotation, gravity)
            for col in range(6):
                column = _root_jacobian_column(rotation, col)
                for i in range(6):
                    parent[start + i, col] = column[i]

        inherited = int(base)
        for segment in range(segments):
            active = base + ends[segment]
            xi = vector()
            xid = vector()
            for i in range(d):
                xi[i] = reference[segment, i]
                index = indices[segment, i]
                if index >= 0:
                    xi[i] += scales[segment, i] * q[e, q_start + index]
                    xid[i] = scales[segment, i] * v[e, base + index]

            # Interior tips propagate the entrance state even without tip inertia.
            count = weights if segment == segments - 1 else points.shape[1]
            for point in range(count):
                s = points[segment, point]
                if wp.static(planar):
                    transform, tangent, point_velocity, point_acceleration = (
                        _planar_point_motion(
                            xi, xid, s, velocity, acceleration, eps[0], eps[1]
                        )
                    )
                    gravity_body = transform * g
                else:
                    step = s * xi
                    transform, coefficients, point_velocity, point_acceleration = (
                        _spatial_point_motion(step, s * xid, velocity, acceleration)
                    )
                    gravity_body = _transport(transform, g)

                # Only inherited columns need transport. Each active strain
                # contributes one new column directly at the sample.
                for col in range(inherited):
                    if wp.static(planar):
                        mapped = transform * wp.vec3d(
                            parent[start, col],
                            parent[start + 1, col],
                            parent[start + 2, col],
                        )
                    else:
                        mapped = _transport(
                            transform, _column_vector(parent, start, col)
                        )
                    for i in range(d):
                        child[start + i, col] = mapped[i]
                for k in range(d):
                    index = indices[segment, k]
                    if index >= 0:
                        if wp.static(planar):
                            for i in range(3):
                                child[start + i, base + index] = (
                                    tangent[i, k] * scales[segment, k]
                                )
                        else:
                            basis = Vec6d()
                            basis[k] = s
                            column_step = _transport(
                                transform, _left_action(step, basis, coefficients)
                            )
                            for i in range(6):
                                child[start + i, base + index] = (
                                    column_step[i] * scales[segment, k]
                                )

                if point < weights:
                    item = segment * weights + point
                    momentum = mass_action(masses, item, point_velocity)
                    wrench = mass_action(masses, item, point_acceleration)
                    weight = mass_action(masses, item, gravity_body)
                    if wp.static(planar):
                        wrench += wp.vec3d(
                            point_velocity[1] * momentum[2]
                            - point_velocity[2] * momentum[1],
                            -point_velocity[0] * momentum[2],
                            point_velocity[0] * momentum[1],
                        )
                    else:
                        wrench += momentum_wrench(point_velocity, momentum)
                    for col in range(active):
                        column_value = vector()
                        for i in range(d):
                            column_value[i] = child[start + i, col]
                        bias[e, col] += wp.dot(column_value, wrench)
                        force[e, col] -= wp.dot(column_value, weight)
                        weighted = mass_action(masses, item, column_value)
                        for j in range(col + 1):
                            entry = wp.float64(0.0)
                            for i in range(d):
                                entry += child[start + i, j] * weighted[i]
                            inertia[e, j, col] += entry

                if point == points.shape[1] - 1 and segment < segments - 1:
                    velocity = point_velocity
                    acceleration = point_acceleration
                    g = gravity_body
                    for i in range(d):
                        for j in range(active):
                            parent[start + i, j] = child[start + i, j]
            inherited = active
        for i in range(n):
            for j in range(i):
                inertia[e, i, j] = inertia[e, j, i]

    return serial_chain


planar_serial_chain = _make_serial_chain(True)
spatial_serial_chain = _make_serial_chain(False)

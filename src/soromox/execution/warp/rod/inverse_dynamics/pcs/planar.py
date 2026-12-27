# ruff: noqa: UP018
"""Analytical inertial force and its JVP for fixed and floating planar rods.

The kernels evaluate ``I(q, v, a) = M(q) @ a + C(q, v) @ v + G(q)`` for every
state and its derivative ``DI[dq, dv, da]`` along ``D`` directions per state.
Direction rows are ordered by state, so row ``e * D + d`` belongs to state
``e``.

The recurrence follows the planar dynamics. Every quadrature point and the tip
of a segment is reached directly from the segment entrance through
``exp(s xi)``, so only the segment entrances form a chain and all points are
evaluated in parallel. With constant strain ``xi`` and point distance ``s``,
the twist is ``omega = s xi`` and the motion subspace column is
``S e = X T B e`` with ``X`` the inverse adjoint, ``T`` the SE(2) left Jacobian
and ``B e = s scale e`` constant.

Each variation is linear in the segment strain directions ``d(xi)``,
``d(xi_dot)`` and ``d(xi_ddot)``. The state stages form the three columns
of each derivative together, so each direction only applies 3 by 3 maps.
With one direction on CUDA the state and direction sweeps share a thread.
The general launch runs seven stages:

1. State point terms, per state and point: transport, local motion and the
   maps from strain directions to the pose and local motion variations.
2. State entrance sweep, per state: body motion at every segment entrance,
   through the segment tips only.
3. State point forces, per state and massive point: the point wrench, its
   projection and the map of the projection variation.
4. State wrench sweep, per state: entrance wrenches from tip to base, their
   projections and the tip maps.
5. Direction entrance sweep, per direction row: entrance motion variations.
6. Direction point forces, per direction row and massive point.
7. Direction wrench sweep, per direction row: wrench and projection
   variations.
"""

from __future__ import annotations

from collections.abc import Callable

import warp as wp

from soromox.execution.warp.common.lie_algebra.jacobian_coefficients import (
    planar_left_jacobian_coefficients,
    planar_left_jacobian_derivatives,
)
from soromox.execution.warp.common.planar_inertia import planar_momentum_components
from soromox.execution.warp.common.se2 import (
    _inverse_adjoint,
    _load_planar_vector,
    _planar_spin,
    _rotate_planar_vector,
    _small_adjoint,
)

from ...operands import PlanarPointOperands
from ..common import direction_rows, prepare_launch, validate_point_indices

wp.set_module_options({"enable_backward": False})

# For H and R in the planar tangent, store the two independent coefficients
# of H and R' plus one component each of H' x, all scaled by s².
STATE_FIELDS = 4
_H = wp.constant(0)
_DZ = wp.constant(3)
_VELOCITY = wp.constant(1)
_ACCELERATION = wp.constant(2)
# Per-point maps from the segment strain directions to the variations of the
# pose, local velocity and local acceleration:
# ``p = P d(xi)``, ``d(r) = K d(xi) + P d(xi_dot)`` and
# ``d(rho) = L d(xi) + V d(xi_dot) + P d(xi_ddot)``, with ``P = s T``.
MAP_FIELDS = 4
_POSE = wp.constant(0)
_VELOCITY_Q = wp.constant(1)
_ACCELERATION_Q = wp.constant(2)
_ACCELERATION_V = wp.constant(3)


@wp.struct
class PlanarInertialForceAndJVPData:
    """Inputs, workspace and outputs of the planar inertial force kernels.

    Array fields are non-owning views. Dimensions: E = states, D = directions
    per state, S = segments, P = quadrature points plus the tip per segment,
    M = massive points per segment and N = velocities. Point arrays omit
    the last tip when it has no mass.

    Attributes:
        q: Configurations, shape ``(E, N)``.
        v: Velocities, shape ``(E, N)``.
        a: Accelerations, shape ``(E, N)``.
        dq: Configuration directions, shape ``(E * D, N)``.
        dv: Velocity directions, shape ``(E * D, N)``.
        da: Acceleration directions, shape ``(E * D, N)``.
        indices: Velocity index per strain component, or -1, shape ``(S, 3)``.
        scales: Basis scale per segment and strain component, shape ``(S, 3)``.
        reference: Reference strain per segment, shape ``(S,)``.
        points: Point distances from the segment entrance, the segment length
            last, shape ``(S, P)``.
        masses: Weighted planar inertias of the first M points, shape
            ``(S, M)``.
        floating: Whether the first three coordinates describe a moving base.
        root_wrench: Base wrench in body axes for the rotation derivative.
        gravity: Gravity in world axes for a moving base or in mount axes, shape ``(1,)``.
        eps: Tolerances for the exponential map and its tangent.
        point_transform: Inverse adjoint from the entrance to every point,
            shape ``(E, S * P)``.
        point_state: Projection coefficients and local motion, shape ``(E, S * P, STATE_FIELDS)``.
        point_maps: Strain direction maps, shape ``(E, S * P, MAP_FIELDS)``.
        entrance_motion: Body velocity and acceleration at every segment
            entrance, shape ``(E, S, 2)``.
        point_force: Point wrench in the entrance frame, ``X.T F``, shape
            ``(E, S * M)``.
        point_projection: Point projection ``s T.T X.T F``, shape ``(E, S * M)``.
        point_projection_map: Map from ``d(xi)`` to the variation of the
            projection with ``X.T F`` held fixed, shape ``(E, S * M)``.
        tip_wrench: Wrench of the next segment at each tip in the entrance
            frame, ``X_tip.T W_next``, shape ``(E, S)``.
        tip_projection_map: The same map for ``tip_wrench``, shape ``(E, S)``.
        entrance_directions: Variations of ``entrance_motion``, shape
            ``(E * D, S, 2)``.
        point_force_directions: Variations of ``point_force``, shape
            ``(E * D, S * M)``.
        point_projection_directions: Variations of ``point_projection``, shape
            ``(E * D, S * M)``.
        force: Output inertial force, shape ``(E, N)``.
        force_jvp: Output inertial force variation, shape ``(E * D, N)``.
    """

    q: wp.array2d[wp.float64]
    v: wp.array2d[wp.float64]
    a: wp.array2d[wp.float64]
    dq: wp.array2d[wp.float64]
    dv: wp.array2d[wp.float64]
    da: wp.array2d[wp.float64]
    indices: wp.array2d[wp.int32]
    scales: wp.array2d[wp.float64]
    reference: wp.array[wp.vec3d]
    points: wp.array2d[wp.float64]
    masses: wp.array2d[wp.mat33d]
    floating: bool
    root_wrench: wp.array[wp.vec3d]
    gravity: wp.array[wp.vec3d]
    eps: wp.array[wp.float64]
    point_transform: wp.array2d[wp.mat33d]
    point_state: wp.array3d[wp.vec3d]
    point_maps: wp.array3d[wp.mat33d]
    entrance_motion: wp.array3d[wp.vec3d]
    point_force: wp.array2d[wp.vec3d]
    point_projection: wp.array2d[wp.vec3d]
    point_projection_map: wp.array2d[wp.mat33d]
    tip_wrench: wp.array2d[wp.vec3d]
    tip_projection_map: wp.array2d[wp.mat33d]
    entrance_directions: wp.array3d[wp.vec3d]
    point_force_directions: wp.array2d[wp.vec3d]
    point_projection_directions: wp.array2d[wp.vec3d]
    force: wp.array2d[wp.float64]
    force_jvp: wp.array2d[wp.float64]


@wp.func
def _directions(data: PlanarInertialForceAndJVPData) -> int:
    """Count the directions associated with each state.

    Args:
        data: Configuration rows and their consecutive direction rows.

    Returns:
        Number of seed rows per state.
    """
    return data.dq.shape[0] // data.q.shape[0]


@wp.func
def _strain(
    data: PlanarInertialForceAndJVPData,
    values: wp.array2d[wp.float64],
    row: int,
    segment: int,
) -> wp.vec3d:
    """Apply the strain basis of a segment to one row of coordinate values.

    Args:
        data: Kernel inputs.
        values: Configurations, velocities, accelerations or their directions.
        row: Row of ``values``.
        segment: Segment index.

    Returns:
        Strain relative to the reference, or its rate, in angular, x, y order.
    """
    result = wp.vec3d()
    for k in range(3):
        column = data.indices[segment, k]
        if column >= 0:
            result[k] = data.scales[segment, k] * values[row, column]
    return result


@wp.func
def _planar_block(a: wp.float64, b: wp.float64) -> wp.mat22d:
    """Form the planar linear block ``a I + b J``.

    Args:
        a: Coefficient of the identity.
        b: Coefficient of a positive quarter turn.

    Returns:
        A two by two matrix acting on planar linear components.
    """
    return wp.mat22d(a, -b, b, a)


@wp.func
def _motion_map(angular: wp.float64, column: wp.vec2d, block: wp.mat22d) -> wp.mat33d:
    """Assemble a planar tangent or its variation from the two linear rows.

    Args:
        angular: Angular response to angular input.
        column: Linear response to angular input.
        block: Linear response to the two translation components.

    Returns:
        A three by three map in angular, x, y order.
    """
    zero = wp.float64(0.0)
    return wp.mat33d(
        angular,
        zero,
        zero,
        column[0],
        block[0, 0],
        block[0, 1],
        column[1],
        block[1, 0],
        block[1, 1],
    )


@wp.func
def _projection_map(
    data: PlanarInertialForceAndJVPData, state: int, node: int, wrench: wp.vec3d
) -> wp.mat33d:
    """Form s d(T).T wrench from the cached blocks s² H, s² H' x and s² R'.

    Only the two force components contribute because the angular row of
    the planar tangent is constant. The lower right block vanishes.

    Args:
        data: Cached planar point terms.
        state: Index of the primal state.
        node: Flattened point index in segment order.
        wrench: Point or downstream wrench in the entrance frame.

    Returns:
        Matrix mapping a strain variation to the change in projection with the wrench
        held fixed.
    """
    h = data.point_state[state, node, _H]
    dz = data.point_state[state, node, _DZ]
    f = wp.vec2d(wrench[1], wrench[2])
    linear = _planar_block(h[0], -h[1]) * f
    rotation = _planar_block(dz[0], -dz[1]) * f
    zero = wp.float64(0.0)
    return wp.mat33d(
        h[2] * f[0] + dz[2] * f[1],
        linear[0],
        linear[1],
        rotation[0],
        zero,
        zero,
        rotation[1],
        zero,
        zero,
    )


@wp.func
def planar_inertial_state_terms_at(
    data: PlanarInertialForceAndJVPData, state: int, node: int
):
    """Prepare the transport, local motion and direction maps of one point.

    With ``omega = s xi``, the local velocity is ``T omega_dot`` and the local
    acceleration is ``T omega_ddot + Td omega_dot``, both in the segment
    entrance frame. Write the rotation by a quarter turn as J. For the
    twist (z, x), H = z tanc I - cosc J and R = I - z H. The linear part
    of T (w, u) is H x w + R u. Differentiating this expression gives all
    three columns together and avoids dividing by z at a straight segment.

    Args:
        data: Kernel inputs and workspace.
        state: State index.
        node: Flattened segment and point index.

    Returns:
        None. Writes ``point_transform``, ``point_state`` and ``point_maps``.
    """
    count = data.points.shape[1]
    segment = node // count
    s = data.points[segment, node % count]
    xi = _strain(data, data.q, state, segment) + data.reference[segment]
    xi_dot = _strain(data, data.v, state, segment)
    omega = s * xi
    omega_dot = s * xi_dot
    omega_ddot = s * _strain(data, data.a, state, segment)
    z = omega[0]
    cutoff = wp.max(wp.abs(s * data.eps[0]), wp.abs(s * data.eps[1]))
    values = planar_left_jacobian_coefficients(z, cutoff)
    slopes = planar_left_jacobian_derivatives(z, values)
    # Write the linear part of T [w, u] as u + H (x w - z u).
    # R = I - z H. Primes denote derivatives in z, whereas slopes use z².
    x = wp.vec2d(omega[1], omega[2])
    w, u = omega_dot[0], wp.vec2d(omega_dot[1], omega_dot[2])
    alpha, a = omega_ddot[0], wp.vec2d(omega_ddot[1], omega_ddot[2])
    sinc, cosc, tanc = values[0], values[1], values[2]
    two = wp.float64(2.0)
    zero = wp.float64(0.0)
    h = _planar_block(z * tanc, -cosc)
    dh = _planar_block(cosc - two * tanc, -two * z * slopes[0])
    ddh = _planar_block(
        two * z * (slopes[0] - two * slopes[1]),
        cosc - tanc + wp.float64(6.0) * slopes[0],
    )
    rotation = _planar_block(sinc, z * cosc)
    dr = -h - z * dh
    tangent = _motion_map(wp.float64(1.0), h * x, rotation)
    delta = w * x - z * u
    # In d(w x - z u)/dt, w u cancels z_dot u. Only the derivative
    # of H contributes to the convective term.
    bias = w * (dh * delta)
    data.point_transform[state, node] = _inverse_adjoint(xi, s, values)
    data.point_state[state, node, _VELOCITY] = tangent * omega_dot
    data.point_state[state, node, _ACCELERATION] = tangent * omega_ddot + wp.vec3d(
        zero, bias[0], bias[1]
    )
    dh_x = dh * x
    data.point_state[state, node, _H] = (s * s) * wp.vec3d(h[0, 0], h[1, 0], dh_x[0])
    data.point_state[state, node, _DZ] = (s * s) * wp.vec3d(dr[0, 0], dr[1, 0], dh_x[1])
    velocity_q = s * _motion_map(zero, w * dh_x + dr * u, w * h)
    acceleration_q = s * _motion_map(
        zero,
        alpha * dh_x + dr * a + w * (ddh * delta - dh * u),
        alpha * h + (w * w) * dh,
    )
    acceleration_v = s * _motion_map(zero, dh * delta + w * dh_x, (-z * w) * dh)
    data.point_maps[state, node, _POSE] = s * tangent
    data.point_maps[state, node, _VELOCITY_Q] = velocity_q
    data.point_maps[state, node, _ACCELERATION_Q] = acceleration_q
    data.point_maps[state, node, _ACCELERATION_V] = acceleration_v


@wp.func
def _local_directions(
    data: PlanarInertialForceAndJVPData,
    state: int,
    node: int,
    xi: wp.vec3d,
    xi_dot: wp.vec3d,
    xi_ddot: wp.vec3d,
):
    """Apply the direction maps of one point to segment strain directions.

    Args:
        data: Point maps.
        state: State index.
        node: Flattened segment and point index.
        xi: Strain direction ``d(xi)``.
        xi_dot: Strain rate direction ``d(xi_dot)``.
        xi_ddot: Strain acceleration direction ``d(xi_ddot)``.

    Returns:
        Pose variation and local velocity and acceleration variations.
    """
    pose = data.point_maps[state, node, _POSE]
    return (
        pose * xi,
        data.point_maps[state, node, _VELOCITY_Q] * xi + pose * xi_dot,
        data.point_maps[state, node, _ACCELERATION_Q] * xi
        + data.point_maps[state, node, _ACCELERATION_V] * xi_dot
        + pose * xi_ddot,
    )


@wp.func
def _point_motion(
    data: PlanarInertialForceAndJVPData,
    state: int,
    node: int,
    velocity: wp.vec3d,
    acceleration: wp.vec3d,
):
    """Move the entrance motion of a state to one point.

    Args:
        data: Point terms.
        state: State index.
        node: Flattened segment and point index.
        velocity: Entrance body velocity ``eta``.
        acceleration: Entrance body acceleration ``eta_dot``.

    Returns:
        ``X (eta + r)`` and ``X (eta_dot + rho + [eta, r])``.
    """
    transform = data.point_transform[state, node]
    r = data.point_state[state, node, _VELOCITY]
    return transform * (velocity + r), transform * (
        acceleration
        + data.point_state[state, node, _ACCELERATION]
        + _small_adjoint(velocity) * r
    )


@wp.func
def _point_motion_direction(
    data: PlanarInertialForceAndJVPData,
    state: int,
    node: int,
    velocity: wp.vec3d,
    acceleration: wp.vec3d,
    velocity_direction: wp.vec3d,
    acceleration_direction: wp.vec3d,
    p: wp.vec3d,
    dr: wp.vec3d,
    drho: wp.vec3d,
):
    """Vary the point motion along one direction.

    With pose variation ``p`` and ``d(X) = -X ad(p)``,

    - ``d(eta_p) = X (d(eta) + d(r) - [p, eta + r])``,
    - ``d(eta_dot_p) = X (d(eta_dot) + d(rho) + [d(eta), r] + [eta, d(r)]
      - [p, eta_dot + rho + [eta, r]])``.

    Args:
        data: Point terms.
        state: State index.
        node: Flattened segment and point index.
        velocity: Entrance body velocity ``eta``.
        acceleration: Entrance body acceleration ``eta_dot``.
        velocity_direction: Variation of the entrance velocity.
        acceleration_direction: Variation of the entrance acceleration.
        p: Pose variation.
        dr: Local velocity variation.
        drho: Local acceleration variation.

    Returns:
        Variations of the body velocity and acceleration at the point.
    """
    transform = data.point_transform[state, node]
    r = data.point_state[state, node, _VELOCITY]
    entry_velocity = velocity + r
    entry_acceleration = (
        acceleration
        + data.point_state[state, node, _ACCELERATION]
        + _small_adjoint(velocity) * r
    )
    return transform * (
        velocity_direction + dr - _small_adjoint(p) * entry_velocity
    ), transform * (
        acceleration_direction
        + drho
        + _small_adjoint(velocity_direction) * r
        + _small_adjoint(velocity) * dr
        - _small_adjoint(p) * entry_acceleration
    )


@wp.func
def _project(
    data: PlanarInertialForceAndJVPData,
    output: wp.array2d[wp.float64],
    row: int,
    segment: int,
    column: wp.vec3d,
):
    """Write a segment projection ``(B e).T column`` to its coordinates.

    Args:
        data: Strain scales and velocity indices for each segment.
        output: Destination for generalized forces or their variations.
        row: State or direction row in the destination.
        segment: Segment whose active coordinates receive the projection.
        column: Accumulated projection in angular, x, y order.

    Returns:
        None. Writes the scaled entries of the active columns in the selected row.
    """
    for k in range(3):
        index = data.indices[segment, k]
        if index >= 0:
            output[row, index] = data.scales[segment, k] * column[k]


@wp.func
def planar_inertial_state_entrance_sweep_at(
    data: PlanarInertialForceAndJVPData, state: int, unused: int
):
    """Sweep the entrance motion of one state through the segment tips.

    Args:
        data: Point terms.
        state: State index.
        unused: Index of the single lane per state.

    Returns:
        None. Writes ``entrance_motion``.
    """
    count = data.points.shape[1]
    velocity = wp.vec3d()
    acceleration = -data.gravity[0]
    if data.floating:
        theta = data.q[state, 0]
        velocity = _rotate_planar_vector(-theta, _load_planar_vector(data.v, state))
        rotated = _rotate_planar_vector(
            -theta, _load_planar_vector(data.a, state) - data.gravity[0]
        )
        acceleration = rotated - _planar_spin(velocity[0], velocity)
    for segment in range(data.points.shape[0]):
        data.entrance_motion[state, segment, 0] = velocity
        data.entrance_motion[state, segment, 1] = acceleration
        if segment == data.points.shape[0] - 1:
            break
        velocity, acceleration = _point_motion(
            data, state, segment * count + count - 1, velocity, acceleration
        )


@wp.func
def planar_inertial_state_point_forces_at(
    data: PlanarInertialForceAndJVPData, state: int, index: int
):
    """Evaluate the wrench of one massive point and its projection.

    The wrench is ``F = M eta_dot - ad(eta).T M eta``, moved to the entrance as
    ``X.T F`` and projected as ``s T.T X.T F``.

    Args:
        data: Point terms and entrance motion.
        state: State index.
        index: Flattened segment and massive point index.

    Returns:
        None. Writes ``point_force``, ``point_projection`` and
        ``point_projection_map``.
    """
    massive = data.masses.shape[1]
    segment, point = index // massive, index % massive
    node = segment * data.points.shape[1] + point
    velocity, acceleration = _point_motion(
        data,
        state,
        node,
        data.entrance_motion[state, segment, 0],
        data.entrance_motion[state, segment, 1],
    )
    mass = data.masses[segment, point]
    moment, x, y = planar_momentum_components(velocity, mass * velocity)
    force = wp.transpose(data.point_transform[state, node]) * (
        mass * acceleration + wp.vec3d(moment, x, y)
    )
    data.point_force[state, index] = force
    data.point_projection[state, index] = (
        wp.transpose(data.point_maps[state, node, _POSE]) * force
    )
    data.point_projection_map[state, index] = _projection_map(data, state, node, force)


@wp.func
def planar_inertial_state_wrench_sweep_at(
    data: PlanarInertialForceAndJVPData, state: int, unused: int
):
    """Sweep the entrance wrenches of one state from tip to base.

    The entrance wrench is ``W = sum_p X_p.T F_p + X_tip.T W_next``, and
    segment coordinate ``e`` receives ``(B e).T`` of the point projections
    plus ``s_tip T_tip.T X_tip.T W_next``.

    Args:
        data: Point wrenches.
        state: State index.
        unused: Index of the single lane per state.

    Returns:
        None. Writes ``tip_wrench``, ``tip_projection_map`` and ``force``.
    """
    segments = data.points.shape[0]
    count = data.points.shape[1]
    massive = data.masses.shape[1]
    wrench = wp.vec3d()
    for offset in range(segments):
        segment = segments - 1 - offset
        # Only an interior tip carries the wrench of a following segment.
        projected = wp.vec3d()
        if offset > 0:
            tip = segment * count + count - 1
            child = wp.transpose(data.point_transform[state, tip]) * wrench
            data.tip_wrench[state, segment] = child
            data.tip_projection_map[state, segment] = _projection_map(
                data, state, tip, child
            )
            projected = wp.transpose(data.point_maps[state, tip, _POSE]) * child
            wrench = child
        for point in range(massive):
            index = segment * massive + point
            wrench += data.point_force[state, index]
            projected += data.point_projection[state, index]
        _project(data, data.force, state, segment, projected)
    if data.floating:
        data.root_wrench[state] = wrench
        world = _rotate_planar_vector(data.q[state, 0], wrench)
        for k in range(3):
            data.force[state, k] = world[k]


@wp.func
def planar_inertial_direction_entrance_sweep_at(
    data: PlanarInertialForceAndJVPData, row: int, unused: int
):
    """Sweep the entrance motion variation of one direction row.

    Args:
        data: Point terms and entrance motion.
        row: Direction row.
        unused: Index of the single lane per direction row.

    Returns:
        None. Writes ``entrance_directions``.
    """
    count = data.points.shape[1]
    state = row // _directions(data)
    # A fixed base has no motion variation.
    velocity_direction = wp.vec3d()
    acceleration_direction = wp.vec3d()
    if data.floating:
        theta = data.q[state, 0]
        angle = data.dq[row, 0]
        velocity = data.entrance_motion[state, 0, 0]
        rotated = data.entrance_motion[state, 0, 1] + _planar_spin(
            velocity[0], velocity
        )
        velocity_direction = _rotate_planar_vector(
            -theta, _load_planar_vector(data.dv, row)
        ) - _planar_spin(angle, velocity)
        acceleration_direction = (
            _rotate_planar_vector(-theta, _load_planar_vector(data.da, row))
            - _planar_spin(angle, rotated)
            - _planar_spin(velocity_direction[0], velocity)
            - _planar_spin(velocity[0], velocity_direction)
        )
    for segment in range(data.points.shape[0]):
        data.entrance_directions[row, segment, 0] = velocity_direction
        data.entrance_directions[row, segment, 1] = acceleration_direction
        if segment == data.points.shape[0] - 1:
            break
        tip = segment * count + count - 1
        p, dr, drho = _local_directions(
            data,
            state,
            tip,
            _strain(data, data.dq, row, segment),
            _strain(data, data.dv, row, segment),
            _strain(data, data.da, row, segment),
        )
        velocity_direction, acceleration_direction = _point_motion_direction(
            data,
            state,
            tip,
            data.entrance_motion[state, segment, 0],
            data.entrance_motion[state, segment, 1],
            velocity_direction,
            acceleration_direction,
            p,
            dr,
            drho,
        )


@wp.func
def planar_inertial_direction_point_forces_at(
    data: PlanarInertialForceAndJVPData, row: int, index: int
):
    """Vary the wrench of one massive point and its projection.

    ``d(F) = M d(eta_dot) - ad(d(eta)).T M eta - ad(eta).T M d(eta)``,
    ``d(X.T F) = X.T d(F) - ad(p).T X.T F``, and the projection varies as
    ``s T.T d(X.T F) + s d(T).T X.T F``. The basis column is constant for PCS.

    Args:
        data: Point terms, entrance motion and point wrenches.
        row: Direction row.
        index: Flattened segment and massive point index.

    Returns:
        None. Writes ``point_force_directions`` and
        ``point_projection_directions``.
    """
    massive = data.masses.shape[1]
    segment, point = index // massive, index % massive
    node = segment * data.points.shape[1] + point
    state = row // _directions(data)
    xi = _strain(data, data.dq, row, segment)
    p, dr, drho = _local_directions(
        data,
        state,
        node,
        xi,
        _strain(data, data.dv, row, segment),
        _strain(data, data.da, row, segment),
    )
    entrance_velocity = data.entrance_motion[state, segment, 0]
    entrance_acceleration = data.entrance_motion[state, segment, 1]
    velocity, acceleration = _point_motion(
        data, state, node, entrance_velocity, entrance_acceleration
    )
    velocity_direction, acceleration_direction = _point_motion_direction(
        data,
        state,
        node,
        entrance_velocity,
        entrance_acceleration,
        data.entrance_directions[row, segment, 0],
        data.entrance_directions[row, segment, 1],
        p,
        dr,
        drho,
    )
    mass = data.masses[segment, point]
    # The convective wrench is bilinear in the velocity and the momentum.
    moment, x, y = planar_momentum_components(velocity_direction, mass * velocity)
    moment2, x2, y2 = planar_momentum_components(velocity, mass * velocity_direction)
    force_direction = (
        wp.transpose(data.point_transform[state, node])
        * (mass * acceleration_direction + wp.vec3d(moment + moment2, x + x2, y + y2))
        - wp.transpose(_small_adjoint(p)) * data.point_force[state, index]
    )
    data.point_force_directions[row, index] = force_direction
    data.point_projection_directions[row, index] = (
        wp.transpose(data.point_maps[state, node, _POSE]) * force_direction
        + data.point_projection_map[state, index] * xi
    )


@wp.func
def planar_inertial_direction_wrench_sweep_at(
    data: PlanarInertialForceAndJVPData, row: int, unused: int
):
    """Sweep the wrench variations of one direction row from tip to base.

    The tip transport varies as ``X_tip.T d(W_next) - ad(p_tip).T X_tip.T
    W_next``, and its projection as ``s T_tip.T d(X_tip.T W_next) +
    s d(T_tip).T X_tip.T W_next``.

    Args:
        data: Point and tip wrenches with their variations.
        row: Direction row.
        unused: Index of the single lane per direction row.

    Returns:
        None. Writes ``force_jvp``.
    """
    segments = data.points.shape[0]
    count = data.points.shape[1]
    massive = data.masses.shape[1]
    state = row // _directions(data)
    wrench_direction = wp.vec3d()
    for offset in range(segments):
        segment = segments - 1 - offset
        # Only an interior tip carries the wrench of a following segment.
        projected = wp.vec3d()
        if offset > 0:
            tip = segment * count + count - 1
            xi = _strain(data, data.dq, row, segment)
            pose = data.point_maps[state, tip, _POSE]
            wrench_direction = (
                wp.transpose(data.point_transform[state, tip]) * wrench_direction
                - wp.transpose(_small_adjoint(pose * xi))
                * (data.tip_wrench[state, segment])
            )
            projected = (
                wp.transpose(pose) * wrench_direction
                + data.tip_projection_map[state, segment] * xi
            )
        for point in range(massive):
            index = segment * massive + point
            wrench_direction += data.point_force_directions[row, index]
            projected += data.point_projection_directions[row, index]
        _project(data, data.force_jvp, row, segment, projected)
    if data.floating:
        world = _rotate_planar_vector(
            data.q[state, 0],
            wrench_direction + _planar_spin(data.dq[row, 0], data.root_wrench[state]),
        )
        for k in range(3):
            data.force_jvp[row, k] = world[k]


@wp.kernel(enable_backward=False)
def planar_inertial_state_terms_kernel(data: PlanarInertialForceAndJVPData):
    """Evaluate local terms for every state and retained point.

    Launch over ``(E, S * P)``.

    Args:
        data: Strain basis, quadrature distances and state arrays.

    Returns:
        None. Caches point transforms, local motion and linear maps for the
        directional sweeps.
    """
    state, node = wp.tid()
    planar_inertial_state_terms_at(data, state, node)


@wp.kernel(enable_backward=False)
def planar_inertial_state_entrance_sweep_kernel(data: PlanarInertialForceAndJVPData):
    """Propagate planar motion from the base through the segment tips.

    Launch over ``(E, 1)``.

    Args:
        data: Base motion, gravity and cached point terms for each state.

    Returns:
        None. Writes the velocity and acceleration at each segment entrance.
    """
    state, unused = wp.tid()
    planar_inertial_state_entrance_sweep_at(data, state, unused)


@wp.kernel(enable_backward=False)
def planar_inertial_state_point_forces_kernel(data: PlanarInertialForceAndJVPData):
    """Evaluate one planar wrench per state and point with inertia.

    Launch over ``(E, S * M)``.

    Args:
        data: Entrance motion, point transforms and weighted inertias.

    Returns:
        None. Writes point wrenches, strain projections and their projection maps.
    """
    state, index = wp.tid()
    planar_inertial_state_point_forces_at(data, state, index)


@wp.kernel(enable_backward=False)
def planar_inertial_state_wrench_sweep_kernel(data: PlanarInertialForceAndJVPData):
    """Sum planar loads from the tip to the base for each state.

    Launch over ``(E, 1)``.

    Args:
        data: Point wrenches, their projections and the segment transforms.

    Returns:
        None. Writes generalized forces and caches downstream wrenches and projection
        maps for the direction sweep.
    """
    state, unused = wp.tid()
    planar_inertial_state_wrench_sweep_at(data, state, unused)


@wp.kernel(enable_backward=False)
def planar_inertial_direction_entrance_sweep_kernel(
    data: PlanarInertialForceAndJVPData,
):
    """Propagate one motion variation per direction row.

    Launch over ``(E * D, 1)``.

    Args:
        data: Seed rows, entrance motion and local motion maps.

    Returns:
        None. Writes velocity and acceleration variations at each segment entrance.
    """
    row, unused = wp.tid()
    planar_inertial_direction_entrance_sweep_at(data, row, unused)


@wp.kernel(enable_backward=False)
def planar_inertial_direction_point_forces_kernel(
    data: PlanarInertialForceAndJVPData,
):
    """Differentiate the wrench at each point with inertia.

    Launch over ``(E * D, S * M)``.

    Args:
        data: Weighted inertias, point motion maps and entrance variations.

    Returns:
        None. Stores the wrench and projection variations for every direction row.
    """
    row, index = wp.tid()
    planar_inertial_direction_point_forces_at(data, row, index)


@wp.kernel(enable_backward=False)
def planar_inertial_direction_wrench_sweep_kernel(
    data: PlanarInertialForceAndJVPData,
):
    """Propagate wrench variations from the tip to the base.

    Launch over ``(E * D, 1)``.

    Args:
        data: Tip wrenches, projection maps and point load variations.

    Returns:
        None. Writes the generalized force JVP for every direction row.
    """
    row, unused = wp.tid()
    planar_inertial_direction_wrench_sweep_at(data, row, unused)


@wp.kernel(enable_backward=False)
def _single_entrance_kernel(data: PlanarInertialForceAndJVPData):
    """Propagate entrance motion and one variation together per state.

    Args:
        data: Point transforms, local motion and a single seed per state.

    Returns:
        None. Writes entrance velocities, accelerations and their variations.
    """
    state, unused = wp.tid()
    planar_inertial_state_entrance_sweep_at(data, state, unused)
    planar_inertial_direction_entrance_sweep_at(data, state, unused)


@wp.kernel(enable_backward=False)
def _single_points_kernel(data: PlanarInertialForceAndJVPData):
    """Evaluate a point wrench and its sole variation in one thread.

    Args:
        data: Point terms, weighted inertias and entrance motion with its variation.

    Returns:
        None. Stores point loads, projections and both variations.
    """
    state, point = wp.tid()
    planar_inertial_state_point_forces_at(data, state, point)
    planar_inertial_direction_point_forces_at(data, state, point)


@wp.kernel(enable_backward=False)
def _single_wrench_kernel(data: PlanarInertialForceAndJVPData):
    """Accumulate loads and their sole variation in one sweep per state.

    Args:
        data: Point loads, projections, transforms and their variations.

    Returns:
        None. Writes generalized forces and their JVP, including any base effort.
    """
    state, unused = wp.tid()
    planar_inertial_state_wrench_sweep_at(data, state, unused)
    planar_inertial_direction_wrench_sweep_at(data, state, unused)


def prepare_inertial_force_and_jvp(
    operands: PlanarPointOperands, batch_size: int, device, *, directions: int = 1
) -> Callable[..., None]:
    """Bind planar rod operands and allocate the inertial JVP workspace.

    Args:
        operands: Device arrays for a planar rod with constant strain per segment.
        batch_size: Number of states.
        device: Target Warp device.
        directions: Directions per state.

    Returns:
        Callable taking ``q, v, a`` of shape ``(E, N)``, ``dq, dv, da`` of
        shape ``(E * D, N)`` and the pair of force ``(E, N)`` and force
        variation ``(E * D, N)`` outputs.
    """
    segments, count = operands.points.shape
    massive = operands.masses.shape[1]
    # Keep the final tip only when it carries mass. It has no successor.
    nodes = segments * count - int(massive < count)
    rows = direction_rows(batch_size, directions)
    device = wp.get_device(device)
    validate_point_indices(operands)
    data = PlanarInertialForceAndJVPData()
    data.floating = operands.floating
    if data.floating:
        data.root_wrench = wp.empty(batch_size, dtype=wp.vec3d, device=device)
    for name in (
        "indices",
        "scales",
        "reference",
        "points",
        "masses",
        "gravity",
        "eps",
    ):
        values = getattr(operands, name)
        if values.device != device:
            raise ValueError(f"Expected planar {name} on {device}")
        setattr(data, name, values)

    def empty(shape, dtype=wp.vec3d):
        """Allocate scratch storage for a planar recurrence field.

        Args:
            shape: Logical dimensions of the field.
            dtype: Warp element type for each entry.

        Returns:
            An uninitialized array on the prepared device.
        """
        return wp.empty(shape, dtype=dtype, device=device)

    data.point_transform = empty((batch_size, nodes), wp.mat33d)
    data.point_state = empty((batch_size, nodes, STATE_FIELDS))
    data.point_maps = empty((batch_size, nodes, MAP_FIELDS), wp.mat33d)
    data.entrance_motion = empty((batch_size, segments, 2))
    data.point_force = empty((batch_size, segments * massive))
    data.point_projection = empty((batch_size, segments * massive))
    data.point_projection_map = empty((batch_size, segments * massive), wp.mat33d)
    data.tip_wrench = empty((batch_size, segments))
    data.tip_projection_map = empty((batch_size, segments), wp.mat33d)
    data.entrance_directions = empty((rows, segments, 2))
    data.point_force_directions = empty((rows, segments * massive))
    data.point_projection_directions = empty((rows, segments * massive))
    stages = (
        (planar_inertial_state_terms_kernel, (batch_size, nodes)),
        (planar_inertial_state_entrance_sweep_kernel, (batch_size, 1)),
        (planar_inertial_state_point_forces_kernel, (batch_size, segments * massive)),
        (planar_inertial_state_wrench_sweep_kernel, (batch_size, 1)),
        (planar_inertial_direction_entrance_sweep_kernel, (rows, 1)),
        (planar_inertial_direction_point_forces_kernel, (rows, segments * massive)),
        (planar_inertial_direction_wrench_sweep_kernel, (rows, 1)),
    )

    # With a single direction each thread owns its matching state values.
    # Multiple directions need a kernel boundary before reading shared values.
    if directions == 1 and device.is_cuda:
        stages = (
            (planar_inertial_state_terms_kernel, (batch_size, nodes)),
            (_single_entrance_kernel, (batch_size, 1)),
            (_single_points_kernel, (batch_size, segments * massive)),
            (_single_wrench_kernel, (batch_size, 1)),
        )

    nv = operands.num_velocities
    return prepare_launch(data, stages, device, batch_size, rows, nv, nv)


__all__ = [
    "PlanarInertialForceAndJVPData",
    "planar_inertial_direction_entrance_sweep_at",
    "planar_inertial_direction_entrance_sweep_kernel",
    "planar_inertial_direction_point_forces_at",
    "planar_inertial_direction_point_forces_kernel",
    "planar_inertial_direction_wrench_sweep_at",
    "planar_inertial_direction_wrench_sweep_kernel",
    "planar_inertial_state_entrance_sweep_at",
    "planar_inertial_state_entrance_sweep_kernel",
    "planar_inertial_state_point_forces_at",
    "planar_inertial_state_point_forces_kernel",
    "planar_inertial_state_terms_at",
    "planar_inertial_state_terms_kernel",
    "planar_inertial_state_wrench_sweep_at",
    "planar_inertial_state_wrench_sweep_kernel",
    "prepare_inertial_force_and_jvp",
]

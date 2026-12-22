"""Record PlanarPCS rods with SE(2) motion and composite body inertia."""

from math import prod

import numpy as np
import warp as wp

from ..common.buffers import array
from ..common.recorded import RecordedArena, RecordedLayout, recorded_placeholder
from ..common.se2 import _constant_strain_operators, planar_pose_step
from ..common.so2 import _rotate_vector_transpose, _rotation_matrix
from .operands import dynamics_operands
from .serial_chain import _planar_point_motion


@wp.func
def _momentum_bias(velocity: wp.vec3d, momentum: wp.vec3d):
    """Compute the planar velocity product in body coordinates.

    Args:
        velocity: Body twist in angular, x, y order.
        momentum: Weighted body momentum.

    Returns:
        The negative transpose of the twist bracket applied to momentum.
    """
    return wp.vec3d(
        velocity[1] * momentum[2] - velocity[2] * momentum[1],
        -velocity[0] * momentum[2],
        velocity[0] * momentum[1],
    )


@wp.func_grad(_momentum_bias)
def _momentum_bias_grad(velocity: wp.vec3d, momentum: wp.vec3d, adj_result: wp.vec3d):
    """Apply the transpose of the planar velocity product derivative.

    Args:
        velocity: Body twist.
        momentum: Weighted body momentum.
        adj_result: Incoming wrench cotangent.

    Returns:
        None. Adds the twist and momentum cotangents to Warp's adjoints.
    """
    wp.adjoint[velocity] += wp.vec3d(
        adj_result[2] * momentum[1] - adj_result[1] * momentum[2],
        adj_result[0] * momentum[2],
        -adj_result[0] * momentum[1],
    )
    wp.adjoint[momentum] += wp.vec3d(
        wp.float64(0.0),
        adj_result[2] * velocity[0] - adj_result[0] * velocity[2],
        adj_result[0] * velocity[1] - adj_result[1] * velocity[0],
    )


@wp.struct
class _PlanarFrame:
    """Dense planar dynamics inputs and intermediate arrays for one tape recording.

    Attributes:
        q: Generalized configurations.
        v: Generalized velocities.
        indices: Active coordinate per strain component, or minus one.
        scales: Basis scales for each component.
        reference: Reference strain of each segment.
        points: Quadrature distances followed by each tip distance.
        eps: Exponential and tangent tolerances.
        base: Fixed mount pose or None for a floating base.
        base_gravity: Gravity in the fixed mount frame or the floating base world frame.
        strain: Segment strains.
        rate: Segment strain rates.
        poses: Boundary poses with unwrapped angles.
        velocities: Boundary body velocities.
        accelerations: Boundary bias accelerations.
        weights: Boundary gravity accelerations.
        transforms: Inverse tip adjoints.
        tangents: Tip tangents with respect to full segment strain.
        columns: Body columns indexed by batch, segment and coordinate.
        masses: Weighted inertia matrices including any tip mass.
        parent_mass: Inertia in the entrance twist coordinates.
        cross_mass: Coupling of entrance twist and strain rate.
        local_mass: Inertia in strain coordinates.
        parent_bias: Velocity bias wrench at the entrance.
        local_bias: Bias in strain coordinates.
        parent_gravity: Gravity wrench at the entrance.
        local_gravity: Gravity in strain coordinates.
        composite_mass: Subtree inertia at each boundary.
        composite_bias: Subtree bias wrench.
        composite_gravity: Subtree gravity wrench.
        coupling: Subtree coupling of entrance twist and strain rate.
        diagonal: Subtree inertia in strain coordinates.
        bias: Generalized velocity bias.
        gravity: Generalized gravity.
        active: Segment and strain component, or a negative segment for the base.
        inertia: Generalized inertia.
    """

    q: wp.array2d[wp.float64]
    v: wp.array2d[wp.float64]
    indices: wp.array2d[wp.int32]
    scales: wp.array2d[wp.float64]
    reference: wp.array[wp.vec3d]
    points: wp.array2d[wp.float64]
    eps: wp.array[wp.float64]
    base: wp.array[wp.vec3d]
    base_gravity: wp.array[wp.vec3d]
    strain: wp.array2d[wp.vec3d]
    rate: wp.array2d[wp.vec3d]
    poses: wp.array2d[wp.vec3d]
    velocities: wp.array2d[wp.vec3d]
    accelerations: wp.array2d[wp.vec3d]
    weights: wp.array2d[wp.vec3d]
    transforms: wp.array2d[wp.mat33d]
    tangents: wp.array2d[wp.mat33d]
    columns: wp.array3d[wp.vec3d]
    masses: wp.array2d[wp.mat33d]
    parent_mass: wp.array2d[wp.mat33d]
    cross_mass: wp.array2d[wp.mat33d]
    local_mass: wp.array2d[wp.mat33d]
    parent_bias: wp.array2d[wp.vec3d]
    local_bias: wp.array2d[wp.vec3d]
    parent_gravity: wp.array2d[wp.vec3d]
    local_gravity: wp.array2d[wp.vec3d]
    composite_mass: wp.array2d[wp.mat33d]
    composite_bias: wp.array2d[wp.vec3d]
    composite_gravity: wp.array2d[wp.vec3d]
    coupling: wp.array2d[wp.mat33d]
    diagonal: wp.array2d[wp.mat33d]
    bias: wp.array2d[wp.float64]
    gravity: wp.array2d[wp.float64]
    active: wp.array[wp.vec2i]
    inertia: wp.array3d[wp.float64]


@wp.kernel
def _segment_motion(frames: wp.array[_PlanarFrame]):
    """Propagate the motion at segment boundaries in order from the mount.

    Args:
        frames: Packed inputs and workspace shared by all rows of the dense batch.

    Returns:
        None. Writes one set of boundary data for each batch row.
    """
    d = frames[0]
    e = wp.tid()
    if d.base:
        if d.poses:
            d.poses[e, 0] = d.base[0]
        d.velocities[e, 0] = wp.vec3d()
        d.accelerations[e, 0] = wp.vec3d()
        d.weights[e, 0] = d.base_gravity[0]
    else:
        # The floating base uses world velocities. Differentiate the inverse
        # rotation as well when expressing zero world acceleration in the body.
        theta = d.q[e, 0]
        omega = d.v[e, 0]
        linear = _rotate_vector_transpose(theta, wp.vec2d(d.v[e, 1], d.v[e, 2]))
        g = _rotate_vector_transpose(
            theta, wp.vec2d(d.base_gravity[0][1], d.base_gravity[0][2])
        )
        if d.poses:
            d.poses[e, 0] = wp.vec3d(theta, d.q[e, 1], d.q[e, 2])
        d.velocities[e, 0] = wp.vec3d(omega, linear[0], linear[1])
        d.accelerations[e, 0] = wp.vec3d(
            wp.float64(0.0), omega * linear[1], -omega * linear[0]
        )
        d.weights[e, 0] = wp.vec3d(d.base_gravity[0][0], g[0], g[1])
    for i in range(d.indices.shape[0]):
        xi = d.reference[i]
        xid = wp.vec3d()
        for k in range(3):
            col = d.indices[i, k]
            if col >= 0:
                xi[k] += d.scales[i, k] * d.q[e, col]
                xid[k] = d.scales[i, k] * d.v[e, col]
        d.strain[e, i] = xi
        d.rate[e, i] = xid
        s = d.points[i, d.points.shape[1] - 1]
        if d.poses:
            start = d.poses[e, i]
            d.poses[e, i + 1] = planar_pose_step(
                start[0], start[1], start[2], xi, s, d.eps[0]
            )
        transform, tangent, vel, acc = _planar_point_motion(
            xi, xid, s, d.velocities[e, i], d.accelerations[e, i], d.eps[0], d.eps[1]
        )
        d.velocities[e, i + 1] = vel
        d.accelerations[e, i + 1] = acc
        d.weights[e, i + 1] = transform * d.weights[e, i]
        d.transforms[e, i] = transform
        d.tangents[e, i] = tangent


@wp.func
def _column(
    indices: wp.array2d[wp.int32],
    scales: wp.array2d[wp.float64],
    segment: int,
    column: int,
    transform: wp.mat33d,
    tangent: wp.mat33d,
    parent: wp.vec3d,
):
    """Transport a body Jacobian column and add its local strain contribution.

    Args:
        indices: Active coordinate map.
        scales: Coordinate scales.
        segment: Current segment index.
        column: Generalized velocity index.
        transform: Inverse adjoint from the segment entrance.
        tangent: Local body twist per unit strain rate.
        parent: Body column at the entrance.

    Returns:
        The body Jacobian column at the evaluation point.
    """
    value = transform * parent
    for k in range(3):
        if indices[segment, k] == column:
            value += scales[segment, k] * wp.vec3d(
                tangent[0, k], tangent[1, k], tangent[2, k]
            )
    return value


@wp.func
def _base_column(theta: wp.float64, col: int):
    """Express a unit world twist in the planar base frame.

    Args:
        theta: Base orientation in radians.
        col: Angular, horizontal or vertical velocity index.

    Returns:
        Corresponding column of the base body Jacobian.
    """
    axis = wp.vec3d()
    axis[col] = wp.float64(1.0)
    linear = _rotate_vector_transpose(theta, wp.vec2d(axis[1], axis[2]))
    return wp.vec3d(axis[0], linear[0], linear[1])


@wp.kernel
def _boundary_columns(frames: wp.array[_PlanarFrame]):
    """Compute the entrance Jacobians in parallel over velocity coordinates.

    Args:
        frames: Packed inputs and workspace shared by all rows of the dense batch.

    Returns:
        None. Writes one column at all segment entrances.
    """
    d = frames[0]
    e, col = wp.tid()
    if not d.base and col < 3:
        d.columns[e, 0, col] = _base_column(d.q[e, 0], col)
    else:
        d.columns[e, 0, col] = wp.vec3d()
    for i in range(d.indices.shape[0] - 1):
        d.columns[e, i + 1, col] = _column(
            d.indices,
            d.scales,
            i,
            col,
            d.transforms[e, i],
            d.tangents[e, i],
            d.columns[e, i, col],
        )


@wp.kernel
def _integrate(frames: wp.array[_PlanarFrame]):
    """Integrate each segment before coupling it to its descendants.

    Args:
        frames: Packed inputs and workspace shared by all rows of the dense batch.

    Returns:
        None. Stores three inertia blocks and two pairs of generalized forces.
    """
    d = frames[0]
    e, i = wp.tid()
    entrance_inertia = wp.mat33d()
    coupling = wp.mat33d()
    strain_inertia = wp.mat33d()
    entrance_bias = wp.vec3d()
    strain_bias = wp.vec3d()
    entrance_gravity = wp.vec3d()
    strain_gravity = wp.vec3d()
    for p in range(d.masses.shape[1]):
        transform, tangent, vel, acc = _planar_point_motion(
            d.strain[e, i],
            d.rate[e, i],
            d.points[i, p],
            d.velocities[e, i],
            d.accelerations[e, i],
            d.eps[0],
            d.eps[1],
        )
        m = d.masses[i, p]
        mt = m * transform
        wrench = m * acc + _momentum_bias(vel, m * vel)
        weight = mt * d.weights[e, i]
        if d.inertia:
            ms = m * tangent
            entrance_inertia += wp.transpose(transform) * mt
            coupling += wp.transpose(transform) * ms
            strain_inertia += wp.transpose(tangent) * ms
        entrance_bias += wp.transpose(transform) * wrench
        strain_bias += wp.transpose(tangent) * wrench
        entrance_gravity -= wp.transpose(transform) * weight
        strain_gravity -= wp.transpose(tangent) * weight
    if d.inertia:
        d.parent_mass[e, i] = entrance_inertia
        d.cross_mass[e, i] = coupling
        d.local_mass[e, i] = strain_inertia
    d.parent_bias[e, i] = entrance_bias
    d.local_bias[e, i] = strain_bias
    d.parent_gravity[e, i] = entrance_gravity
    d.local_gravity[e, i] = strain_gravity


@wp.kernel
def _composite(frames: wp.array[_PlanarFrame]):
    """Fold descendant inertia and wrenches into each segment from tip to base.

    Args:
        frames: Packed inputs and workspace shared by all rows of the dense batch.

    Returns:
        None. Writes the composite quantities and projects both force vectors.
    """
    d = frames[0]
    e = wp.tid()
    count = d.indices.shape[0]
    if d.inertia:
        d.composite_mass[e, count] = wp.mat33d()
    d.composite_bias[e, count] = wp.vec3d()
    d.composite_gravity[e, count] = wp.vec3d()
    for reverse in range(count):
        i = count - reverse - 1
        transform = d.transforms[e, i]
        tangent = d.tangents[e, i]
        force = d.composite_bias[e, i + 1]
        weight = d.composite_gravity[e, i + 1]
        if d.inertia:
            mass = d.composite_mass[e, i + 1]
            d.composite_mass[e, i] = d.parent_mass[e, i] + wp.transpose(transform) * (
                mass * transform
            )
            d.coupling[e, i] = d.cross_mass[e, i] + wp.transpose(transform) * (
                mass * tangent
            )
            d.diagonal[e, i] = d.local_mass[e, i] + wp.transpose(tangent) * (
                mass * tangent
            )
        d.composite_bias[e, i] = d.parent_bias[e, i] + wp.transpose(transform) * force
        d.composite_gravity[e, i] = (
            d.parent_gravity[e, i] + wp.transpose(transform) * weight
        )
        velocity_force = d.local_bias[e, i] + wp.transpose(tangent) * force
        gravity_force = d.local_gravity[e, i] + wp.transpose(tangent) * weight
        for k in range(3):
            column = d.indices[i, k]
            if column >= 0:
                d.bias[e, column] = d.scales[i, k] * velocity_force[k]
                d.gravity[e, column] = d.scales[i, k] * gravity_force[k]

    if not d.base:
        for col in range(3):
            # Project the base forces directly so a force seed needs no
            # Jacobian history across the segments.
            axis = _base_column(d.q[e, 0], col)
            d.bias[e, col] = wp.dot(axis, d.composite_bias[e, 0])
            d.gravity[e, col] = wp.dot(axis, d.composite_gravity[e, 0])


@wp.kernel
def _project(frames: wp.array[_PlanarFrame]):
    """Project one pair of active coordinates and write both symmetric entries.

    Args:
        frames: Packed inputs and workspace shared by all rows of the dense batch.

    Returns:
        None. Each unordered pair is written once.
    """
    d = frames[0]
    e, row, col = wp.tid()
    if row <= col:
        left = d.active[row]
        right = d.active[col]
        i = right[0]
        k = right[1]
        if i < 0:
            entry = wp.dot(
                d.columns[e, 0, row], d.composite_mass[e, 0] * d.columns[e, 0, col]
            )
        else:
            block = d.coupling[e, i]
            value = wp.dot(
                d.columns[e, i, row], wp.vec3d(block[0, k], block[1, k], block[2, k])
            )
            if left[0] == i:
                value = d.scales[i, left[1]] * d.diagonal[e, i][left[1], k]
            entry = value * d.scales[i, k]
        d.inertia[e, row, col] = entry
        if row != col:
            d.inertia[e, col, row] = entry


@wp.kernel
def _samples(
    frames: wp.array[_PlanarFrame],
    segments: wp.array[wp.int32],
    s: wp.array[wp.float64],
    poses: wp.array3d[wp.float64],
    jacobians: wp.array4d[wp.float64],
):
    """Evaluate a material point from its retained segment entrance.

    Args:
        frames: Packed inputs and workspace shared by all rows of the dense batch.
        segments: Segment index for each sample.
        s: Segment distances in meters.
        poses: Output poses in angle, x, y order.
        jacobians: Optional output inertial Jacobians.

    Returns:
        None. Writes one pose and its requested velocity columns.
    """
    d = frames[0]
    e, sample = wp.tid()
    i = segments[sample]
    start = d.poses[e, i]
    xi = d.strain[e, i]
    pose = planar_pose_step(start[0], start[1], start[2], xi, s[sample], d.eps[0])
    for k in range(3):
        poses[e, sample, k] = pose[k]
    if jacobians.shape[3] > 0:
        transform, tangent, _, _ = _constant_strain_operators(
            xi, wp.vec3d(), s[sample], d.eps[0], d.eps[1]
        )
        rotation = _rotation_matrix(pose[0])
        for col in range(d.columns.shape[2]):
            body = _column(
                d.indices, d.scales, i, col, transform, tangent, d.columns[e, i, col]
            )
            linear = rotation * wp.vec2d(body[1], body[2])
            jacobians[e, sample, 0, col] = body[0]
            jacobians[e, sample, 1, col] = linear[0]
            jacobians[e, sample, 2, col] = linear[1]


class PlanarRecording:
    """Shared SE(2) constants for planar state derivatives."""

    def __init__(self, model, device):
        """Build body inertia matrices and active coordinate maps.

        Args:
            model: Fixed or floating PlanarPCS model.
            device: Warp device for constants and recordings.

        Returns:
            None. Stores the constant arrays shared by all batch rows.
        """
        op = dynamics_operands(model, device)
        self.device = device
        self.floating = model.floating_base
        self.count = op.num_segments
        self._layouts = {}
        self.ends = np.cumsum(np.asarray(model.L))
        indices = np.asarray(op.active_strain_indices)
        if self.floating:
            indices = np.where(indices >= 0, indices + 3, indices)
        self.indices = array(indices, device)
        active = np.full((model.num_velocities, 2), -1, dtype=np.int32)
        active[indices[indices >= 0]] = np.argwhere(indices >= 0)
        self.active = wp.array(active, dtype=wp.vec2i, device=device)
        self.scales = array(op.active_strain_scales, device)
        self.points = array(op.local_points, device)
        self.eps = array([op.global_eps, op.tangent_eps], device)
        self.reference = wp.array(
            np.asarray(op.reference_strain).reshape(-1, 3),
            dtype=wp.vec3d,
            device=device,
        )
        self.gravity = wp.array(
            np.asarray(op.gravity_world if self.floating else op.gravity_base).reshape(
                1, 3
            ),
            dtype=wp.vec3d,
            device=device,
        )
        self.base = (
            None
            if self.floating
            else wp.array(
                np.asarray(model.fixed_base_pose).reshape(1, 3),
                dtype=wp.vec3d,
                device=device,
            )
        )
        masses = np.asarray(op.weighted_inertias)
        if masses.shape[-1] == 3:
            masses = masses[..., None] * np.eye(3)
        self.masses = wp.array(
            masses.reshape(self.count, -1, 3, 3), dtype=wp.mat33d, device=device
        )

    def _empty(self, shape, dtype=wp.float64):
        """Allocate an output with independent primal and adjoint storage.

        Args:
            shape: Logical array dimensions.
            dtype: Scalar, vector or matrix type.

        Returns:
            A differentiable Warp array on the recording device.
        """
        return wp.empty(shape, dtype=dtype, device=self.device, requires_grad=True)

    def _layout(self, q, v, include_inertia, retain_kinematics):
        """Compile one dense descriptor with disjoint primal and adjoint views.

        Args:
            q: Configuration array defining the input contract.
            v: Velocity array with the same packed shape.
            include_inertia: Reserve the inertia matrix and its composite blocks.
            retain_kinematics: Store world poses for subsequent sampling.

        Returns:
            Reusable pointer layout for this batch shape and output selection.
        """
        batch, width = q.shape
        segments = (batch, self.count)
        boundaries = (batch, self.count + 1)
        frame = _PlanarFrame()
        frame.q, frame.v = recorded_placeholder(q), recorded_placeholder(v)
        frame.indices, frame.scales, frame.reference = (
            self.indices,
            self.scales,
            self.reference,
        )
        frame.points, frame.eps, frame.base = self.points, self.eps, self.base
        frame.base_gravity, frame.masses, frame.active = (
            self.gravity,
            self.masses,
            self.active,
        )
        shapes = {
            "bias": v.shape,
            "gravity": v.shape,
            "strain": (*segments, 3),
            "rate": (*segments, 3),
            "velocities": (*boundaries, 3),
            "accelerations": (*boundaries, 3),
            "weights": (*boundaries, 3),
            "transforms": (*segments, 3, 3),
            "tangents": (*segments, 3, 3),
            "parent_bias": (*segments, 3),
            "local_bias": (*segments, 3),
            "parent_gravity": (*segments, 3),
            "local_gravity": (*segments, 3),
            "composite_bias": (*boundaries, 3),
            "composite_gravity": (*boundaries, 3),
        }
        if retain_kinematics:
            shapes["poses"] = (*boundaries, 3)
        outputs = ("bias", "gravity")
        if include_inertia or retain_kinematics:
            shapes["columns"] = (*segments, width, 3)
        if include_inertia:
            shapes.update(
                parent_mass=(*segments, 3, 3),
                cross_mass=(*segments, 3, 3),
                local_mass=(*segments, 3, 3),
                composite_mass=(*boundaries, 3, 3),
                coupling=(*segments, 3, 3),
                diagonal=(*segments, 3, 3),
                inertia=(batch, width, width),
            )
            outputs = ("inertia", *outputs)
        arena = RecordedArena(sum(map(prod, shapes.values())), device=self.device)
        for name, shape in shapes.items():
            view = arena.empty(shape)
            dtype = _PlanarFrame.vars[name].type.dtype
            if dtype != wp.float64:
                view = view.view(dtype)
                # RecordedLayout identifies workspace pointers by their FP64 owner.
                view._ref = arena.values
            setattr(frame, name, view)
        return RecordedLayout([frame], [frame.q, frame.v], arena, outputs)

    def record(self, q, v, *, include_inertia=True, retain_kinematics=False):
        """Record body motion and generalized forces with optional inertia.

        Args:
            q: Dense generalized configurations.
            v: Dense generalized velocities.
            include_inertia: Compute the full operator for ordinary recordings
                and for VJPs with an inertia seed.
            retain_kinematics: Store boundary poses for record_from().

        Returns:
            Inertia or None, bias and gravity as a tuple, plus the optional
            sample history. Each call owns fresh storage.
        """
        batch, width = q.shape
        key = (batch, include_inertia, retain_kinematics)
        if key not in self._layouts:
            self._layouts[key] = self._layout(q, v, include_inertia, retain_kinematics)
        frames, outputs = self._layouts[key].bind([q, v])
        wp.launch(_segment_motion, batch, [frames], device=self.device)
        if include_inertia or retain_kinematics:
            wp.launch(_boundary_columns, (batch, width), [frames], device=self.device)
        wp.launch(_integrate, (batch, self.count), [frames], device=self.device)
        wp.launch(_composite, batch, [frames], device=self.device)
        terms = outputs[0]
        if include_inertia:
            wp.launch(_project, terms[0].shape, [frames], device=self.device)
        else:
            terms = (None, *terms)
        return terms, (frames, q.shape) if retain_kinematics else None

    def locations(self, s):
        """Locate material samples with segment boundaries assigned to the left.

        Args:
            s: Reference distances from the base in meters.

        Returns:
            Device arrays of segment indices and distances from their entrances.
        """
        indices = np.minimum(np.searchsorted(self.ends, s, side="left"), self.count - 1)
        local = np.asarray(s) - np.r_[0.0, self.ends[:-1]][indices]
        return array(indices, self.device), array(local, self.device)

    def sample(self, nodes, locations, *, pose_only):
        """Record planar samples on the same tape as their boundary states.

        Args:
            nodes: Packed recording and state shape from a call retaining kinematics.
            locations: Segment indices and physical distances within those segments.
            pose_only: Omit Jacobian storage and evaluation.

        Returns:
            World pose array and the inertial Jacobian array or None.
        """
        frames, (batch, width) = nodes
        shape = (batch, locations[0].size)
        poses = self._empty((*shape, 3))
        jacobians = None if pose_only else self._empty((*shape, 3, width))
        wp.launch(
            _samples,
            shape,
            inputs=[frames, *locations],
            outputs=[poses, jacobians],
            device=self.device,
        )
        return poses, jacobians

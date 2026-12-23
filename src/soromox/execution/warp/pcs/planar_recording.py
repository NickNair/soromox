"""Record PlanarPCS rods with SE(2) motion and composite body inertia."""

from functools import cache
from math import prod

import numpy as np
import warp as wp

from ..common.buffers import array
from ..common.planar_inertia import planar_momentum_wrench
from ..common.recorded import (
    RecordedArena,
    RecordedLayout,
    recorded_descriptors,
    recorded_placeholder,
)
from ..common.se2 import _constant_strain_operators, planar_pose_step
from ..common.so2 import _rotate_vector_transpose, _rotation_matrix
from ..rod.jets import J, seeded
from .operands import dynamics_operands
from .serial_chain import _planar_point_motion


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
    e = wp.tid()
    d = frames[wp.min(e, frames.shape[0] - 1)]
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
    e, col = wp.tid()
    d = frames[wp.min(e, frames.shape[0] - 1)]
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
    e, i = wp.tid()
    d = frames[wp.min(e, frames.shape[0] - 1)]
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
        wrench = m * acc + planar_momentum_wrench(vel, m * vel)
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
    e = wp.tid()
    d = frames[wp.min(e, frames.shape[0] - 1)]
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
    e, row, col = wp.tid()
    d = frames[wp.min(e, frames.shape[0] - 1)]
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
        s: Fractions of the segment length.
        poses: Output poses in angle, x, y order.
        jacobians: Optional output inertial Jacobians.

    Returns:
        None. Writes one pose and its requested velocity columns.
    """
    e, sample = wp.tid()
    d = frames[wp.min(e, frames.shape[0] - 1)]
    i = segments[sample]
    distance = d.points[i, d.points.shape[1] - 1] * s[sample]
    start = d.poses[e, i]
    xi = d.strain[e, i]
    pose = planar_pose_step(start[0], start[1], start[2], xi, distance, d.eps[0])
    for k in range(3):
        poses[e, sample, k] = pose[k]
    if jacobians.shape[3] > 0:
        transform, tangent, _, _ = _constant_strain_operators(
            xi, wp.vec3d(), distance, d.eps[0], d.eps[1]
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


@wp.struct
class _PlanarJetConversion:
    """Live physical inputs and SE(2) destinations for one planar design."""

    length: wp.array[J.scalar]
    weighted: wp.array2d[J.scalar]
    scales: wp.array2d[J.scalar]
    points: wp.array2d[J.scalar]
    masses: wp.array2d[J.mat33]


@cache
def _physical_operands(jets):
    """Specialize the planar layout conversion for primal values or Jets.

    Args:
        jets: Whether physical inputs include directional derivatives.

    Returns:
        Kernel mapping segment lengths and weighted inertias to SE(2) operands.
    """
    scalar = J.scalar if jets else wp.float64
    matrix = J.mat33 if jets else wp.mat33d

    @wp.func
    def convert_point(
        i: int,
        j: int,
        length: wp.array[scalar],
        weighted: wp.array2d[scalar],
        normalized: wp.array2d[wp.float64],
        scale_rotation: bool,
        scales: wp.array2d[scalar],
        points: wp.array2d[scalar],
        masses: wp.array2d[matrix],
    ):
        """Bind physical lengths, curvature normalization and planar inertia.

        Args:
            i: Segment index.
            j: Sample index.
            length: Segment lengths in meters.
            weighted: Weighted diagonal or full sectional and tip inertias.
            normalized: Segment fractions at quadrature points and tips.
            scale_rotation: Divide angular basis entries by length.
            scales: Destination strain scales.
            points: Destination local distances.
            masses: Destination body inertias.

        Returns:
            None. Writes the planar recursion inputs.
        """
        points[i, j] = length[i] * normalized[i, j]
        if j == 0:
            if wp.static(jets):
                one = J.constant(wp.float64(1.0))
            else:
                one = wp.float64(1.0)
            if scale_rotation:
                scales[i, 0] = one / length[i]
            else:
                scales[i, 0] = one
            scales[i, 1] = one
            scales[i, 2] = one
        if j < masses.shape[1]:
            item = i * masses.shape[1] + j
            if wp.static(jets):
                a, b, c = J.vec3(), J.vec3(), J.vec3()
                if weighted.shape[1] == 3:
                    a[0] = weighted[item, 0]
                    b[1] = weighted[item, 1]
                    c[2] = weighted[item, 2]
                else:
                    for k in range(3):
                        a[k] = weighted[item, 3 * k]
                        b[k] = weighted[item, 3 * k + 1]
                        c[k] = weighted[item, 3 * k + 2]
                masses[i, j] = J.make_mat33(a, b, c)
            else:
                m = wp.mat33d()
                for k in range(3):
                    if weighted.shape[1] == 3:
                        m[k, k] = weighted[item, k]
                    else:
                        for r in range(3):
                            m[k, r] = weighted[item, 3 * k + r]
                masses[i, j] = m

    if jets:

        @wp.kernel(module="unique", enable_backward=False)
        def convert(
            rows: wp.array[_PlanarJetConversion],
            normalized: wp.array2d[wp.float64],
            scale_rotation: bool,
        ):
            """Convert all distinct planar designs in one launch.

            Args:
                rows: Inputs and destinations per distinct design.
                normalized: Sample fractions including the tip.
                scale_rotation: Normalize angular components by segment length.

            Returns:
                None. Updates SE(2) Jet operands in place.
            """
            row, i, j = wp.tid()
            data = rows[row]
            convert_point(
                i,
                j,
                data.length,
                data.weighted,
                normalized,
                scale_rotation,
                data.scales,
                data.points,
                data.masses,
            )
    else:

        @wp.kernel(module="unique")
        def convert(
            length: wp.array[scalar],
            weighted: wp.array2d[scalar],
            normalized: wp.array2d[wp.float64],
            scale_rotation: bool,
            scales: wp.array2d[scalar],
            points: wp.array2d[scalar],
            masses: wp.array2d[matrix],
        ):
            """Convert a recorded physical design to planar operands.

            Args:
                length: Segment lengths.
                weighted: Quadrature inertias.
                normalized: Sample fractions.
                scale_rotation: Normalize angular components by length.
                scales: Output coordinate scales.
                points: Output sample distances.
                masses: Output planar inertia matrices.

            Returns:
                None. Writes the three ordinary operand arrays.
            """
            i, j = wp.tid()
            convert_point(
                i,
                j,
                length,
                weighted,
                normalized,
                scale_rotation,
                scales,
                points,
                masses,
            )

    return convert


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
        self.scale_rotation = model.scale_rotational_basis_by_length
        self.normalized = array(
            np.asarray(op.local_points) / np.asarray(model.L)[:, None], device
        )
        self.lengths = array(model.L, device)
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
        self.weighted = array(masses.reshape(-1, masses.shape[-1]), device)
        if masses.shape[-1] == 3:
            masses = masses[..., None] * np.eye(3)
        self.masses = wp.array(
            masses.reshape(self.count, -1, 3, 3), dtype=wp.mat33d, device=device
        )

    def jet_conversion(self, bindings):
        """Bind one reusable launch to the distinct designs in a batch.

        Args:
            bindings: Planar Jet inputs and outputs in first occurrence order.

        Returns:
            Warp command retaining the conversion table.
        """
        rows = recorded_descriptors(
            bindings, dtype=_PlanarJetConversion, device=self.device
        )
        return wp.launch(
            _physical_operands(True),
            (len(bindings), *self.points.shape),
            [rows, self.normalized, self.scale_rotation],
            device=self.device,
            record_cmd=True,
        )

    def prepare_physical_operands(self, parameters, *, jets, bindings=None):
        """Resolve planar operands for one design or the authored rod.

        Args:
            parameters: Physical operands with segment lengths and weighted masses.
            jets: Include a direction for each physical value.
            bindings: Optional list for deferred conversion of a batch of Jets.

        Returns:
            Strain scales, sample distances and SE(2) inertia matrices.
        """
        if parameters is None and not jets:
            return self.scales, self.points, self.masses
        inputs = []
        for name, default in (
            ("segment_lengths", self.lengths),
            ("weighted_masses", self.weighted),
        ):
            x = default if parameters is None else getattr(parameters, name)
            if (
                not isinstance(x, wp.array)
                or x.shape != default.shape
                or x.device != self.device
                or not x.is_contiguous
                or (x.dtype != wp.float64 and not (jets and x.dtype == J.scalar))
            ):
                raise ValueError(f"Incompatible {name} for PlanarPCS")
            inputs.append(seeded(x) if jets else x)
        scalar = J.scalar if jets else wp.float64
        matrix = J.mat33 if jets else wp.mat33d
        outputs = [
            wp.empty(x.shape, dtype=dtype, device=self.device, requires_grad=not jets)
            for x, dtype in (
                (self.scales, scalar),
                (self.points, scalar),
                (self.masses, matrix),
            )
        ]
        if jets:
            row = _PlanarJetConversion()
            row.length, row.weighted = inputs
            row.scales, row.points, row.masses = outputs
            if bindings is None:
                self.jet_conversion([row]).launch()
            else:
                bindings.append(row)
            return outputs
        wp.launch(
            _physical_operands(False),
            self.points.shape,
            [*inputs, self.normalized, self.scale_rotation],
            outputs,
            device=self.device,
        )
        return outputs

    def _empty(self, shape, dtype=wp.float64):
        """Allocate an output with independent primal and adjoint storage.

        Args:
            shape: Logical array dimensions.
            dtype: Scalar, vector or matrix type.

        Returns:
            A differentiable Warp array on the recording device.
        """
        return wp.empty(shape, dtype=dtype, device=self.device, requires_grad=True)

    def _layout(self, q, v, include_inertia, retain_kinematics, designs):
        """Compile one dense descriptor with disjoint primal and adjoint views.

        Args:
            q: Configuration array defining the input contract.
            v: Velocity array with the same packed shape.
            designs: Number of separately bound physical operand sets.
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
        inputs = [frame.q, frame.v]
        frames = []
        for _ in range(designs):
            row = _PlanarFrame()
            for name in _PlanarFrame.vars:
                setattr(row, name, getattr(frame, name))
            for name in ("scales", "points", "masses"):
                value = recorded_placeholder(getattr(frame, name))
                inputs.append(value)
                setattr(row, name, value)
            frames.append(row)
        return RecordedLayout(frames or [frame], inputs, arena, outputs)

    def record(
        self,
        q,
        v,
        *,
        include_inertia=True,
        retain_kinematics=False,
        parameters=(),
        nodes_only=False,
    ):
        """Record body motion and generalized forces with optional inertia.

        Args:
            q: Dense generalized configurations.
            v: Dense generalized velocities.
            parameters: Optional physical operands per world.
            nodes_only: Stop at the segment entrances for standalone sampling.
            include_inertia: Compute the full operator for ordinary recordings
                and for VJPs with an inertia seed.
            retain_kinematics: Store boundary poses for record_from().

        Returns:
            Inertia or None, bias and gravity as a tuple, plus the optional
            sample history. Each call owns fresh storage.
        """
        batch, width = q.shape
        if parameters and all(p is parameters[0] for p in parameters):
            parameters = parameters[:1] if parameters[0] is not None else ()
        designs = len(parameters)
        key = (batch, include_inertia, retain_kinematics, designs)
        if key not in self._layouts:
            self._layouts[key] = self._layout(
                q, v, include_inertia, retain_kinematics, designs
            )
        inputs = [q, v]
        for design in parameters:
            inputs.extend(self.prepare_physical_operands(design, jets=False))
        frames, outputs = self._layouts[key].bind(inputs)
        wp.launch(_segment_motion, batch, [frames], device=self.device)
        if include_inertia or retain_kinematics:
            wp.launch(_boundary_columns, (batch, width), [frames], device=self.device)
        if nodes_only:
            return None, (frames, q.shape)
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
            Device arrays of segment indices and fractions of segment length.
        """
        indices = np.minimum(np.searchsorted(self.ends, s, side="left"), self.count - 1)
        local = np.asarray(s) - np.r_[0.0, self.ends[:-1]][indices]
        return array(indices, self.device), array(
            local / np.diff(np.r_[0.0, self.ends])[indices], self.device
        )

    def sample(self, nodes, locations, *, pose_only):
        """Record planar samples on the same tape as their boundary states.

        Args:
            nodes: Packed recording and state shape from a call retaining kinematics.
            locations: Segment indices and fractions of segment length.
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

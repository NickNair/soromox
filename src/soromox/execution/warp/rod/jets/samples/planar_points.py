"""Planar poses and inertial Jacobians at fixed material points."""

import warp as wp

from ..bindings import SampleBindings
from ..common import J, model_at, seed_states
from ..motion.planar import rotate, rotation_coefficients, segment_step
from ..points.planar import (
    PlanarPointJetData,
    model_data,
    segment_strain,
)

wp.set_module_options({"enable_backward": False, "max_unroll": 1})


@wp.func
def _endpoint(
    model: PlanarPointJetData,
    q: wp.array2d[J.scalar],
    environment: int,
    segment: int,
    length: J.scalar,
    start: J.vec3,
):
    """Accumulate an unwrapped world pose and local body tangent.

    Args:
        model: Planar coordinate maps and segment constants.
        q: Configuration Jets, one row per state and direction.
        environment: Row of the state and direction batch.
        segment: Segment index.
        length: Distance from the segment entrance.
        start: World pose at the segment entrance.

    Returns:
        World pose with a continuous angle and the local body tangent.
    """
    x = length * (
        segment_strain(model, q, environment, segment)
        + J.constant_vec3(model.reference[segment])
    )
    coefficients = rotation_coefficients(x[0].value, length.value * model.eps[0], False)
    delta, tangent, _tanc = segment_step(x, length, coefficients)
    return start + rotate(wp.cos(start[0]), wp.sin(start[0]), delta), tangent


@wp.kernel
def _boundaries(
    models: wp.array[PlanarPointJetData],
    q: wp.array2d[J.scalar],
    poses: wp.array2d[J.vec3],
    tangents: wp.array2d[J.mat33],
):
    """Share all complete segment contributions across samples in one row.

    Args:
        models: Planar coordinate maps and segment constants.
        q: Configuration Jets, one row per state and direction.
        poses: Output boundary poses, starting with the base.
        tangents: Output body tangents at segment ends.

    Returns:
        None. Writes the poses and tangents shared by all material samples.
    """
    environment = wp.tid()
    model = model_at(models, environment)
    if model.floating:
        pose = J.make_vec3(q[environment, 0], q[environment, 1], q[environment, 2])
    else:
        pose = J.constant_vec3(model.base[0])
    poses[environment, 0] = pose
    for i in range(model.indices.shape[0]):
        pose, tangent = _endpoint(
            model, q, environment, i, model.points[i, model.points.shape[1] - 1], pose
        )
        poses[environment, i + 1] = pose
        tangents[environment, i] = tangent


@wp.func
def _lever(origin: J.vec3, sample: J.vec3, twist: J.vec3):
    """Shift a world velocity from a segment end to a downstream point.

    Args:
        origin: World pose where the velocity is known.
        sample: World pose of the target point.
        twist: Twist at the origin expressed in world axes.

    Returns:
        Twist at the sample expressed in world axes.
    """
    return J.make_vec3(
        twist[0],
        twist[1] - twist[0] * (sample[2] - origin[2]),
        twist[2] + twist[0] * (sample[1] - origin[1]),
    )


@wp.kernel
def _samples(
    models: wp.array[PlanarPointJetData],
    q: wp.array2d[J.scalar],
    boundaries: wp.array2d[J.vec3],
    tangents: wp.array2d[J.mat33],
    segments: wp.array[wp.int32],
    distances: wp.array[wp.float64],
    poses: wp.array3d[wp.float64],
    jacobians: wp.array4d[wp.float64],
    dposes: wp.array3d[wp.float64],
    djacobians: wp.array4d[wp.float64],
):
    """Write planar poses and inertial Jacobian columns in public coordinates.

    Args:
        models: Planar coordinate maps and segment constants.
        q: Configuration Jets, one row per state and direction.
        boundaries: World poses at segment boundaries.
        tangents: Body tangents at segment ends.
        segments: Segment containing each sample.
        distances: Fraction of each segment at the sample.
        poses: Output poses in world coordinates.
        jacobians: Output inertial Jacobians.
        dposes: Directional poses.
        djacobians: Directional inertial Jacobians.

    Returns:
        None. Writes poses, Jacobians and both derivatives at the requested points.
    """
    environment, sample = wp.tid()
    model = model_at(models, environment)
    end = segments[sample]
    point, partial = _endpoint(
        model,
        q,
        environment,
        end,
        model.points[end, model.points.shape[1] - 1] * distances[sample],
        boundaries[environment, end],
    )
    for r in range(3):
        poses[environment, sample, r] = point.value[r]
        dposes[environment, sample, r] = point.grad[r, 0]
    if model.floating:
        for k in range(3):
            basis = wp.vec3d()
            basis[k] = wp.float64(1.0)
            base = _lever(boundaries[environment, 0], point, J.constant_vec3(basis))
            for r in range(3):
                jacobians[environment, sample, r, k] = base.value[r]
                djacobians[environment, sample, r, k] = base.grad[r, 0]
    for segment in range(model.indices.shape[0]):
        origin = boundaries[environment, segment + 1]
        tangent = tangents[environment, segment]
        if segment == end:
            origin = point
            tangent = partial
        cosine, sine = wp.cos(origin[0]), wp.sin(origin[0])
        for k in range(3):
            index = model.indices[segment, k]
            if index >= 0:
                column = J.vec3()
                if segment <= end:
                    strain_basis = J.vec3()
                    strain_basis[k] = model.scales[segment, k]
                    twist = rotate(cosine, sine, tangent * strain_basis)
                    column = _lever(origin, point, twist)
                for r in range(3):
                    jacobians[environment, sample, r, index] = column.value[r]
                    djacobians[environment, sample, r, index] = column.grad[r, 0]


class PlanarPointSampleJVP:
    """Prepared planar PCS sampling at fixed reference locations."""

    def __init__(self, recorder, locations, shape):
        """Bind the authored rod and allocate the segment boundary history.

        Args:
            recorder: Planar PCS point bindings.
            locations: Segment indices and normalized distances.
            shape: Direction rows and configuration width.
        """
        self.locations = locations
        self.bindings = SampleBindings(model_data, recorder)
        device, rows = recorder.device, shape[0]
        self.state = wp.empty(shape, dtype=J.scalar, device=device)
        self.poses = wp.empty((rows, recorder.count + 1), dtype=J.vec3, device=device)
        self.columns = wp.empty((rows, recorder.count), dtype=J.mat33, device=device)

    def __call__(self, q, dq, outputs, tangents, parameters):
        """Sample all points from the current segment entrances.

        Args:
            q: Configuration rows.
            dq: Configuration directions grouped by state.
            outputs: Planar poses and inertial Jacobians.
            tangents: Pose and Jacobian variations.
            parameters: Optional physical Jets.

        Returns:
            None. Writes both supplied output bundles.
        """
        model = self.bindings.resolve(parameters, q.shape[0], dq.shape[0])
        seed_states(q, dq, self.state)
        args = [model, self.state, self.poses, self.columns]
        wp.launch(_boundaries, dq.shape[0], args, device=q.device)
        wp.launch(
            _samples,
            (dq.shape[0], self.locations.segments.size),
            [*args, *self.locations, *outputs, *tangents],
            device=q.device,
        )

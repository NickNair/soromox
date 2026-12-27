"""Spatial poses and inertial Jacobians at fixed material points."""

import warp as wp

from ..bindings import SampleBindings
from ..common import J, model_at, seed_states
from ..motion import spatial
from ..spatial import SpatialRodJetData, model_data


@wp.struct
class _SpatialSamplingData:
    """Fixed material locations and sampling constants for a spatial rod.

    Attributes:
        sample_segments: Segment index of each sample.
        sample_cells: Cell containing each sample.
        sample_fractions: Normalized distance within the segment.
        base_transform: Transform of the mounted base.
        integration_points: Normalized integration nodes per segment.
        magnus_points: Two Magnus quadrature fractions.
        basis_type_index: Basis family for each segment.
        basis_active_params: Active component flags for each segment.
        basis_order_params: Polynomial orders for each active component.
        scale_rotations_array: Whether to scale angular basis functions by length.
    """

    sample_segments: wp.array[wp.int32]
    sample_cells: wp.array[wp.int32]
    sample_fractions: wp.array[wp.float64]
    base_transform: wp.array2d[wp.float64]
    integration_points: wp.array2d[wp.float64]
    magnus_points: wp.array[wp.float64]
    basis_type_index: wp.array[wp.int32]
    basis_active_params: wp.array2d[wp.float64]
    basis_order_params: wp.array2d[wp.float64]
    scale_rotations_array: wp.array[wp.int32]


def sample_kernel(last_node, increment):
    """Specialize the SE(3) transport loop for points or ordered cells.

    Args:
        last_node: Select the final segment or cell for each sample.
        increment: Compute one integrated twist and its velocity column.

    Returns:
        A kernel that transports pose and body columns to the material point.
    """

    @wp.kernel(enable_backward=False, module="unique", module_options={"max_unroll": 1})
    def _sample_jvp(
        models: wp.array[SpatialRodJetData],
        samples: _SpatialSamplingData,
        q: wp.array2d[J.scalar],
        poses: wp.array4d[wp.float64],
        jacobians: wp.array4d[wp.float64],
        dposes: wp.array4d[wp.float64],
        djacobians: wp.array4d[wp.float64],
    ):
        """Transport a body column to a sample, rotating the result into world axes.

        Args:
            models: Geometry and strain data.
            samples: Material locations and basis metadata.
            q: Configuration Jets by environment.
            poses: Destination world transforms.
            jacobians: Destination geometric Jacobians.
            dposes: Directional world transforms.
            djacobians: Directional geometric Jacobians.

        Returns:
            None. Writes each world transform and Jacobian and its variation.
        """
        environment, sample, coordinate = wp.tid()
        model = model_at(models, environment)
        root = wp.mat33d()
        for r in range(3):
            for j in range(3):
                root[r, j] = samples.base_transform[r, j]
        rot = J.constant_quat(wp.quat_from_matrix(root))
        pos = J.constant_vec3(
            wp.vec3d(
                samples.base_transform[0, 3],
                samples.base_transform[1, 3],
                samples.base_transform[2, 3],
            )
        )
        origin = J.constant_vec3(wp.vec3d())
        if model.floating:
            base = wp.normalize(
                J.make_quat(
                    q[environment, 0],
                    q[environment, 1],
                    q[environment, 2],
                    q[environment, 3],
                )
            )
            origin = J.make_vec3(
                q[environment, 4], q[environment, 5], q[environment, 6]
            )
            pos = origin + wp.quat_rotate(base, pos)
            rot = base * rot
        y = spatial.SpatialVectorJet()
        last = last_node(model, samples, sample)
        for node in range(last + 1):
            x, b = increment(
                model, samples, q, environment, sample, coordinate, node, last
            )
            rot = rot * J.exp_map(x.w)
            inverse, tangent, _weight_rate = spatial.transport_weights(
                x, spatial.SpatialVectorJet()
            )
            # J_r applied to pure translation gives the shift in child axes.
            translation = spatial.SpatialVectorJet(spatial.SpatialVectorJet().w, x.u)
            shift = spatial.transport_column(x, translation, tangent)
            pos = pos + wp.quat_rotate(rot, shift.u)
            y = spatial.add(
                spatial.transport_column(x, y, inverse),
                spatial.transport_column(x, b, tangent),
            )
        result = spatial.SpatialVectorJet(
            wp.quat_rotate(rot, y.w), wp.quat_rotate(rot, y.u)
        )
        if model.floating and coordinate < 6:
            axis = spatial.accumulate(
                spatial.SpatialVectorJet(), coordinate, J.constant(wp.float64(1.0))
            )
            result = spatial.SpatialVectorJet(
                axis.w, axis.u + wp.cross(axis.w, pos - origin)
            )
        for r in range(6):
            entry = spatial.component(result, r)
            jacobians[environment, sample, r, coordinate] = entry.value
            djacobians[environment, sample, r, coordinate] = entry.grad[0]
        if coordinate == 0:
            for j in range(4):
                column = pos
                if j < 3:
                    unit = wp.vec3d()
                    unit[j] = wp.float64(1.0)
                    column = wp.quat_rotate(rot, unit)
                for r in range(3):
                    value = column[r]
                    poses[environment, sample, r, j] = value.value
                    dposes[environment, sample, r, j] = value.grad[0]
                poses[environment, sample, 3, j] = wp.float64(int(j == 3))
                dposes[environment, sample, 3, j] = wp.float64(0.0)

    return _sample_jvp


class SpatialSampleJVPBase:
    """Share SE(3) sampling buffers and launches between the point and cell kernels.

    Each subclass supplies a kernel specialized for its traversal.
    """

    def __init__(self, sampler, shape):
        """Retain sample locations and physical Jet views for graph replay.

        Args:
            sampler: Spatial sampler with fixed material points.
            shape: Direction rows and configuration width.
        """
        self.samples = _SpatialSamplingData()
        for name in _SpatialSamplingData.vars:
            value = (
                sampler.constants[name]
                if name in sampler.constants
                else getattr(sampler, name)
            )
            setattr(self.samples, name, value)
        self.bindings = SampleBindings(model_data, sampler.dynamics)
        self.state = wp.empty(shape, dtype=J.scalar, device=sampler.device)
        self.dim = (shape[0], sampler.num_samples, sampler.dynamics.velocities)

    def __call__(self, q, dq, outputs, tangents, parameters):
        """Launch one thread per sample column.

        Args:
            q: Configuration rows.
            dq: Configuration directions grouped by state.
            outputs: Spatial poses and inertial Jacobians.
            tangents: Pose and Jacobian variations.
            parameters: Optional physical Jets.

        Returns:
            None. Writes both supplied output bundles.
        """
        model = self.bindings.resolve(parameters, q.shape[0], dq.shape[0])
        wp.launch(
            self.kernel,
            self.dim,
            [model, self.samples, seed_states(q, dq, self.state), *outputs, *tangents],
            device=q.device,
        )

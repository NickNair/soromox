"""Spatial poses and inertial Jacobians at fixed material points."""

import warp as wp

from ...common.magnus import magnus_weights
from ..basis import _unscaled_column
from . import spatial
from .common import J, model_at, model_rows, seed_states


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


@wp.func
def _directional_strain_at(
    model: spatial.SpatialRodJetData,
    samples: _SpatialSamplingData,
    q: wp.array2d[J.scalar],
    environment: int,
    segment: int,
    fraction: wp.float64,
    column: int,
):
    """Evaluate a basis at a partial cell's quadrature point.

    Args:
        model: Geometry and strain data.
        samples: Material locations and basis metadata.
        q: Configuration Jets by environment.
        environment: Configuration row.
        segment: Segment index.
        fraction: Normalized arc length in the segment.
        column: Velocity column including the optional base.

    Returns:
        Strain increment and the selected coordinate derivative.
    """
    x, b = spatial.SpatialVectorJet(), spatial.SpatialVectorJet()
    base = 6 if model.floating else 0
    offset = 7 if model.floating else 0
    if model.strain.kinds.shape[0] > 0:
        return spatial.strain_pair(
            model.strain,
            model.link_local_to_global,
            q,
            segment,
            fraction,
            model.segment_lengths[segment],
            column,
            environment,
            base,
        )
    else:
        for local in range(model.link_local_to_global.shape[1]):
            i = model.link_local_to_global[segment, local]
            r = model.link_basis_rows[segment, local]
            if i >= 0 and r >= 0:
                value = _unscaled_column(
                    samples.basis_type_index,
                    samples.basis_active_params,
                    samples.basis_order_params,
                    model.link_basis_rows,
                    segment,
                    local,
                    fraction,
                )
                scaled = J.constant(value)
                if r < 3 and samples.scale_rotations_array[0] != 0:
                    scaled = scaled / model.segment_lengths[segment]
                x = spatial.accumulate(x, r, q[environment, offset + i] * scaled)
                if base + i == column:
                    b = spatial.accumulate(b, r, scaled)
    return x, b


@wp.func
def _directional_sample_cell(
    model: spatial.SpatialRodJetData,
    samples: _SpatialSamplingData,
    q: wp.array2d[J.scalar],
    environment: int,
    sample: int,
    column: int,
):
    """Integrate the part of the last cell preceding a material sample.

    Args:
        model: Geometry and strain data.
        samples: Material locations and basis metadata.
        q: Configuration Jets by environment.
        environment: Configuration row.
        sample: Material sample index.
        column: Velocity column including the optional base.

    Returns:
        Partial Magnus increment and the selected coordinate derivative.
    """
    segment, cell = samples.sample_segments[sample], samples.sample_cells[sample]
    start = samples.integration_points[segment, cell]
    width = samples.sample_fractions[sample] - start
    h = model.segment_lengths[segment] * width
    x, b = _directional_strain_at(
        model,
        samples,
        q,
        environment,
        segment,
        start + samples.magnus_points[0] * width,
        column,
    )
    y, g = _directional_strain_at(
        model,
        samples,
        q,
        environment,
        segment,
        start + samples.magnus_points[1] * width,
        column,
    )
    for r in range(6):
        x = spatial.accumulate(
            x,
            r,
            J.constant(model.link_reference_z1[segment * model.cells + cell, r]),
        )
        y = spatial.accumulate(
            y,
            r,
            J.constant(model.link_reference_z2[segment * model.cells + cell, r]),
        )
    if model.link_constant_strain[segment] != 0:
        return spatial.scale(x, h), spatial.scale(b, h)
    half, k = magnus_weights(h)
    return spatial.magnus_increment(x, y, half, k), spatial.magnus_direction(
        x, y, b, g, half, k
    )


@wp.func
def sample_column_jvp(
    model: spatial.SpatialRodJetData,
    samples: _SpatialSamplingData,
    q: wp.array2d[J.scalar],
    poses: wp.array4d[wp.float64],
    jacobians: wp.array4d[wp.float64],
    dposes: wp.array4d[wp.float64],
    djacobians: wp.array4d[wp.float64],
    environment: int,
    sample: int,
    coordinate: int,
):
    """Transport one directional body column to a fixed material sample.

    Args:
        model: Spatial rod geometry, strain data and coordinate maps.
        samples: Material locations and basis metadata.
        q: Configuration Jets, one row per state and direction.
        poses: Output poses in world coordinates.
        jacobians: Output inertial Jacobians.
        dposes: Directional poses.
        djacobians: Directional inertial Jacobians.
        environment: Row of the state and direction batch.
        sample: Material sample index.
        coordinate: Velocity column including the optional floating base.

    Returns:
        None. Writes one Jacobian column and its variation. Column zero also writes
        the pose and its variation.
    """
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
        origin = J.make_vec3(q[environment, 4], q[environment, 5], q[environment, 6])
        pos = origin + wp.quat_rotate(base, pos)
        rot = base * rot
    y = spatial.SpatialVectorJet()
    last = (
        samples.sample_segments[sample] * (model.cells + 1)
        + samples.sample_cells[sample]
        + 1
    )
    for node in range(last + 1):
        segment = node // (model.cells + 1)
        cell = node % (model.cells + 1) - 1
        x, b = spatial.SpatialVectorJet(), spatial.SpatialVectorJet()
        if node == last:
            x, b = _directional_sample_cell(
                model, samples, q, environment, sample, coordinate
            )
        else:
            x, _rate, _bias, left, right = spatial.strain_increment(
                model, segment, cell, q, q, environment
            )
            mapping = model.link_local_to_global
            if cell < 0:
                mapping = model.joint_local_to_global
            for local in range(mapping.shape[1]):
                index = mapping[segment, local]
                if index >= 0 and index + 6 * int(model.floating) == coordinate:
                    b = spatial.local_source(
                        model, segment, cell, local, q, environment, left, right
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


@wp.kernel(enable_backward=False, module="unique", module_options={"max_unroll": 1})
def _sample_jvp(
    models: wp.array[spatial.SpatialRodJetData],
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
    sample_column_jvp(
        model,
        samples,
        q,
        poses,
        jacobians,
        dposes,
        djacobians,
        environment,
        sample,
        coordinate,
    )


def directional_samples(sampler):
    """Bind the fixed locations and basis metadata for a single rod.

    Args:
        sampler: Prepared spatial sampler with fixed material points.

    Returns:
        Device views of the sample locations and basis coefficients.
    """
    samples = _SpatialSamplingData()
    for name in _SpatialSamplingData.vars:
        setattr(
            samples,
            name,
            sampler.constants[name]
            if name in sampler.constants
            else getattr(sampler, name),
        )
    return samples


def launch_kinematics_jvp(
    sampler, q, dq, outputs, tangents, parameters, state, workspace
):
    """Bind fixed material locations and launch one thread per sample column.

    Args:
        sampler: Prepared material sampler for one spatial model.
        q: FP64 configurations.
        dq: Configuration directions.
        outputs: Destination poses and Jacobians.
        tangents: Destination variations of the same arrays.
        parameters: Optional physical operands for the model.
        state: Reusable configuration Jets.
        workspace: Planar boundary buffers or spatial sampling constants.

    Returns:
        None. Writes both result bundles.
    """
    model = model_rows(
        spatial.model_data, sampler.dynamics, parameters, q.shape[0], dq.shape[0]
    )
    samples = workspace
    wp.launch(
        _sample_jvp,
        (dq.shape[0], sampler.num_samples, sampler.dynamics.velocities),
        [model, samples, seed_states(q, dq, state), *outputs, *tangents],
        device=q.device,
    )

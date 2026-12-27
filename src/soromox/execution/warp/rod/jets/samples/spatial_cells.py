"""Spatial poses and inertial Jacobians at fixed material points."""

import warp as wp

from ....common.magnus import magnus_weights
from ...basis import _unscaled_column
from ..cells import spatial as cells
from ..common import J
from ..motion import spatial
from ..spatial import SpatialRodJetData
from .spatial import SpatialSampleJVPBase, _SpatialSamplingData, sample_kernel


@wp.func
def _directional_strain_at(
    model: SpatialRodJetData,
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
        return cells.strain_pair(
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
    model: SpatialRodJetData,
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
    return cells.magnus_increment(x, y, half, k), cells.magnus_direction(
        x, y, b, g, half, k
    )


@wp.func
def _last_node(model: SpatialRodJetData, samples: _SpatialSamplingData, sample: int):
    """Locate the last cell of the sample traversal.

    Args:
        model: Spatial rod descriptor.
        samples: Fixed sample data.
        sample: Index of the material point.

    Returns:
        Inclusive index of the final step.
    """
    return (
        samples.sample_segments[sample] * (model.cells + 1)
        + samples.sample_cells[sample]
        + 1
    )


# Avoid copying the spatial descriptors at every step of the CPU loop.
@wp.func(inline=True)
def _increment(
    model: SpatialRodJetData,
    samples: _SpatialSamplingData,
    q: wp.array2d[J.scalar],
    environment: int,
    sample: int,
    coordinate: int,
    node: int,
    last: int,
):
    """Evaluate a full step or the final partial step.

    Args:
        model: Spatial rod descriptor.
        samples: Fixed sample data.
        q: Configuration Jets.
        environment: Direction row.
        sample: Index of the material point.
        coordinate: Velocity column.
        node: Current joint or cell.
        last: Final step of this sample.

    Returns:
        Integrated twist and its local Jacobian column.
    """
    segment = node // (model.cells + 1)
    cell = node % (model.cells + 1) - 1
    x, b = spatial.SpatialVectorJet(), spatial.SpatialVectorJet()
    if node == last:
        x, b = _directional_sample_cell(
            model, samples, q, environment, sample, coordinate
        )
    else:
        x, _rate, _bias, left, right = cells.strain_increment(
            model, segment, cell, q, q, environment
        )
        mapping = model.link_local_to_global
        if cell < 0:
            mapping = model.joint_local_to_global
        for local in range(mapping.shape[1]):
            index = mapping[segment, local]
            if index >= 0 and index + 6 * int(model.floating) == coordinate:
                b = cells.local_source(
                    model, segment, cell, local, q, environment, left, right
                )
    return x, b


class SpatialCellSampleJVP(SpatialSampleJVPBase):
    """Sample ordered GVS cells with the shared SE(3) transport kernel."""

    kernel = sample_kernel(_last_node, _increment)

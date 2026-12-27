"""SE(3) sample increments for constant strain segments."""

import warp as wp

from ..common import J
from ..motion.spatial import SpatialVectorJet, accumulate, scale
from ..spatial import SpatialRodJetData
from .spatial import SpatialSampleJVPBase, _SpatialSamplingData, sample_kernel


@wp.func
def point_increment(
    model: SpatialRodJetData,
    q: wp.array2d[J.scalar],
    row: int,
    segment: int,
    fraction: wp.float64,
    column: int,
):
    """Integrate one segment directly to the tip or the requested point.

    Args:
        model: Spatial PCS basis and length Jets.
        q: Configuration Jets.
        row: State and direction row.
        segment: Segment containing the point.
        fraction: Normalized distance from its entrance.
        column: Velocity column in the public layout.

    Returns:
        Integrated twist and its local source for the selected column.
    """
    item = segment * model.point_fractions.shape[1]
    x, b = SpatialVectorJet(), SpatialVectorJet()
    for axis in range(6):
        x = accumulate(x, axis, J.constant(model.link_reference_z1[item, axis]))
    for local in range(model.link_local_to_global.shape[1]):
        index = model.link_local_to_global[segment, local]
        if index >= 0:
            r = model.link_basis_rows[segment, local]
            basis = model.link_basis_z1_values[item, local]
            x = accumulate(x, r, basis * q[row, index + 7 * int(model.floating)])
            if index + 6 * int(model.floating) == column:
                b = accumulate(b, r, basis)
    distance = model.segment_lengths[segment] * fraction
    return scale(x, distance), scale(b, distance)


@wp.func
def _last_node(model: SpatialRodJetData, samples: _SpatialSamplingData, sample: int):
    """Locate the last segment of the sample traversal.

    Args:
        model: Spatial rod descriptor.
        samples: Fixed sample data.
        sample: Index of the material point.

    Returns:
        Inclusive index of the final step.
    """
    return samples.sample_segments[sample]


@wp.func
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
        node: Current segment.
        last: Final step of this sample.

    Returns:
        Integrated twist and its local Jacobian column.
    """
    fraction = samples.sample_fractions[sample] if node == last else wp.float64(1.0)
    return point_increment(model, q, environment, node, fraction, coordinate)


class SpatialPointSampleJVP(SpatialSampleJVPBase):
    """Sample direct PCS points with the shared SE(3) transport kernel."""

    kernel = sample_kernel(_last_node, _increment)

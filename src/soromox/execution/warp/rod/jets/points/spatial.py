"""Direct SE(3) Jet propagation from each PCS segment entrance."""

from typing import Any

import warp as wp

from ..common import J, model_at
from ..motion.spatial import (
    SpatialVectorJet,
    accumulate,
    add,
    apply_transform,
    initial_column,
    scale,
    store_motion_map,
    transport_column,
)
from ..projection.spatial import project_history

wp.set_module_options({"enable_backward": False, "max_unroll": 1})


@wp.kernel
def _point_maps(
    models: Any,
    q: wp.array2d[J.scalar],
    v: wp.array2d[J.scalar],
    transforms: wp.array3d[SpatialVectorJet],
):
    """Build independent motion maps at quadrature points and segment tips.

    Args:
        models: PCS descriptors with distances relative to the segment entrance.
        q: Configuration Jets.
        v: Velocity Jets.
        transforms: Relative maps in the shared spatial layout.

    Returns:
        None. Writes one motion map per point including each required tip.
    """
    e, point = wp.tid()
    model = model_at(models, e)
    segment = point // model.point_fractions.shape[1]
    local_point = point % model.point_fractions.shape[1]
    length = (
        model.segment_lengths[segment] * model.point_fractions[segment, local_point]
    )
    base = 6 if model.floating else 0
    offset = 7 if model.floating else 0
    x, xd = SpatialVectorJet(), SpatialVectorJet()
    for axis in range(6):
        x = accumulate(x, axis, J.constant(model.link_reference_z1[point, axis]))
    for local in range(model.link_local_to_global.shape[1]):
        i = model.link_local_to_global[segment, local]
        if i >= 0:
            axis = model.link_basis_rows[segment, local]
            value = model.link_basis_z1_values[point, local]
            x = accumulate(x, axis, q[e, i + offset] * value)
            xd = accumulate(xd, axis, v[e, i + base] * value)
    x = scale(x, length)
    tangent = store_motion_map(
        x,
        scale(xd, length),
        SpatialVectorJet(),
        model.derivative_method,
        transforms,
        e,
        point,
        -1,
    )
    for local in range(model.link_local_to_global.shape[1]):
        if model.link_local_to_global[segment, local] >= 0:
            axis = model.link_basis_rows[segment, local]
            value = model.link_basis_z1_values[point, local]
            source = accumulate(SpatialVectorJet(), axis, value * length)
            transforms[e, point, 8 + local] = transport_column(x, source, tangent)


@wp.kernel
def _propagate(
    models: Any,
    q: wp.array2d[J.scalar],
    v: wp.array2d[J.scalar],
    transforms: wp.array3d[SpatialVectorJet],
    history: wp.array3d[SpatialVectorJet],
    jacobian_only: bool,
):
    """Transport one column to all points, advancing only at the tip.

    Args:
        models: Prepared spatial rod descriptors.
        q: Configuration Jets.
        v: Velocity Jets.
        transforms: Point maps relative to each segment entrance.
        history: Body columns for projection.
        jacobian_only: Omit the velocity, bias and gravity for inertia actions.

    Returns:
        None. Stores each point directly without a second entrance workspace.
    """
    lane = wp.tid()
    n = v.shape[1]
    width = n if jacobian_only else n + 1
    e, col = lane // width, lane % width
    if e >= v.shape[0]:
        e, col = lane - v.shape[0] * width, n
    elif col == n:
        col = n + 1
    model = model_at(models, e)
    y, a = initial_column(model, q, v, e, col)
    base = 6 if model.floating else 0
    # An internal PCS coordinate first contributes at its own segment.
    # Earlier columns vanish, and on that segment the local column is exact.
    stride = model.point_fractions.shape[1]
    upstream = col < base or col >= n
    for segment in range(model.segment_lengths.shape[0]):
        local = wp.int32(-1)
        if not upstream:
            for k in range(model.link_local_to_global.shape[1]):
                if model.link_local_to_global[segment, k] == col - base:
                    local = k
        count = (
            model.points if segment + 1 == model.segment_lengths.shape[0] else stride
        )
        for point in range(count):
            item = segment * stride + point
            value = SpatialVectorJet()
            bias = SpatialVectorJet()
            if upstream:
                x1, x2, x3 = (
                    transforms[e, item, 0],
                    transforms[e, item, 1],
                    transforms[e, item, 2],
                )
                value = apply_transform(x1, x2, x3, y)
                if col == n:
                    value = add(value, transforms[e, item, 3])
                    derivative = apply_transform(
                        transforms[e, item, 4],
                        transforms[e, item, 5],
                        transforms[e, item, 6],
                        y,
                    )
                    bias = add(
                        add(apply_transform(x1, x2, x3, a), derivative),
                        transforms[e, item, 7],
                    )
            elif local >= 0:
                value = transforms[e, item, 8 + local]
            if point < model.points:
                row = segment * model.points + point
                history[e, row, col] = value
                if col == n:
                    history[e, row, n + 2] = bias
            if point == stride - 1:
                y, a = value, bias
        upstream = upstream or local >= 0


def schedule(record, model, q, v, outputs, states, *, action, primal=None):
    """Bind a direct point sweep and the shared SE(3) projection.

    Args:
        record: Append launches for replay.
        model: PCS point data in the spatial operator layout.
        q: Configuration Jets.
        v: Velocity Jets.
        outputs: Requested dynamics values and directions.
        states: Number of independent configurations.
        action: Optional inertia product.
        primal: Optional forward solve and terms.

    Returns:
        Body columns at the quadrature points.
    """
    batch, n = v.shape
    segments = model.segment_lengths.shape[0]
    history = wp.empty(
        (batch, model.weighted_masses.shape[0], n + 3),
        dtype=SpatialVectorJet,
        device=v.device,
    )
    count = (segments - 1) * model.point_fractions.shape[1] + model.points
    transforms = wp.empty(
        (batch, count, 8 + model.link_local_to_global.shape[1]),
        dtype=SpatialVectorJet,
        device=v.device,
    )
    record(_point_maps, (batch, count), q, v, transforms)
    only = outputs.bias is None
    record(_propagate, batch * (n if only else n + 2), q, v, transforms, history, only)
    return project_history(
        record, history, outputs, states, action=action, primal=primal
    )

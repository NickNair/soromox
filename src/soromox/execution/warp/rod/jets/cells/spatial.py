"""Ordered SE(3) cell Jets for spatial rods with constant or variable strain.

Each thread transports a body Jacobian column through the Magnus increments.
Two additional columns carry motion and gravity.
"""

from typing import Any

import warp as wp

from ....common.magnus import magnus_node, magnus_weights
from ...basis import _basis_slot_value
from ...strain import RodStrainData, profile
from ..common import (
    J,
    as_jet,
    model_at,
)
from ..motion.spatial import (
    SpatialVectorJet,
    accumulate,
    add,
    apply_transform,
    bracket,
    initial_column,
    scale,
    store_motion_map,
    transport_column,
)
from ..projection.spatial import project_history
from ..spatial import SpatialRodJetData

wp.set_module_options({"enable_backward": False, "max_unroll": 1})


@wp.func
def _strain_term(
    strain: RodStrainData,
    segment: int,
    fraction: wp.float64,
    term: int,
    column: int,
    mapping: wp.array2d[wp.int32],
    q: wp.array2d[J.scalar],
    v: wp.array2d[J.scalar],
    environment: int,
    base_dofs: int,
):
    """Sample one term of a spatial strain field.

    Args:
        strain: Term types, basis coefficients and component weights.
        segment: Segment index.
        fraction: Normalized arc length in this segment.
        term: Term index in the segment.
        column: Velocity column including base degrees of freedom.
        mapping: Local to internal coordinate map.
        q: Configuration Jets by environment.
        v: Velocity Jets by environment.
        environment: Row of q and v to read.
        base_dofs: Number of base velocities, zero or six.

    Returns:
        Term value, time derivative, convective acceleration and derivative with
        respect to the selected coordinate.
    """
    kind = strain.kinds[segment, term]
    i = mapping[segment, strain.coordinates[segment, term, 0]] + base_dofs
    offset = int(base_dofs > 0)
    a, av = q[environment, i + offset], v[environment, i]
    zero = J.constant(wp.float64(0.0))
    gradient = zero
    if kind == 1:
        b0 = _basis_slot_value(
            strain.basis[segment, term, 0],
            fraction,
            strain.basis[segment, term, 1],
            strain.basis[segment, term, 2],
        )
        if i == column:
            gradient = J.constant(b0)
        return a * b0, av * b0, zero, gradient
    j = mapping[segment, strain.coordinates[segment, term, 1]] + base_dofs
    k = mapping[segment, strain.coordinates[segment, term, 2]] + base_dofs
    b, c = q[environment, j + offset], q[environment, k + offset]
    bv, cv = v[environment, j], v[environment, k]
    distance = fraction - c
    rate = bv * distance - b * cv
    f, df, ddf = profile(kind, b * distance)
    if i == column:
        gradient += f
    if j == column:
        gradient += a * df * distance
    if k == column:
        gradient -= a * df * b
    bias = wp.float64(2.0) * df * (av * rate - a * bv * cv) + a * ddf * rate * rate
    return a * f, av * f + a * df * rate, bias, gradient


@wp.func
def strain_pair(
    strain: RodStrainData,
    mapping: wp.array2d[wp.int32],
    q: wp.array2d[J.scalar],
    segment: int,
    fraction: wp.float64,
    length: J.scalar,
    column: int,
    environment: int = 0,
    base_dofs: int = 0,
):
    """Sample nonlinear strain and a column of its coordinate derivative.

    Args:
        strain: Field coefficients and coordinate maps.
        mapping: Local to internal coordinate map.
        q: Configuration Jets, optionally including the floating base.
        segment: Segment index.
        fraction: Normalized arc length in the segment.
        length: Physical length and its direction.
        column: Velocity column including the optional base.
        environment: Row of q to read.
        base_dofs: Number of leading base velocities, zero or six.

    Returns:
        Strain increment and the selected Jacobian column.
    """
    x, b = SpatialVectorJet(), SpatialVectorJet()
    for t in range(strain.kinds.shape[1]):
        if strain.kinds[segment, t] != 0:
            a, rate, bias, gradient = _strain_term(
                strain,
                segment,
                fraction,
                t,
                column,
                mapping,
                q,
                q,
                environment,
                base_dofs,
            )
            for r in range(6):
                weight = J.constant(strain.weights[segment, t, r])
                if r < 3 and strain.angular_scaling != 0:
                    weight = weight / length
                x = accumulate(x, r, a * weight)
                b = accumulate(b, r, gradient * weight)
    return x, b


@wp.func
def _sample_strain(
    model: SpatialRodJetData,
    segment: int,
    item: int,
    node: int,
    q: wp.array2d[J.scalar],
    v: wp.array2d[J.scalar],
    environment: int,
):
    """Sample a joint (node zero) or one of the two Magnus abscissae.

    Args:
        model: Rod geometry and strain data.
        segment: Segment index.
        item: Flattened cell index, unused for joints.
        node: Zero for a joint, one or two for a Magnus node.
        q: Configuration Jets by environment.
        v: Velocity Jets by environment.
        environment: Row of q and v to read.

    Returns:
        Spatial strain, strain rate, convective acceleration.
    """
    base = 6 if model.floating else 0
    offset = 7 if model.floating else 0
    x, xd, xdd = SpatialVectorJet(), SpatialVectorJet(), SpatialVectorJet()
    for r in range(6):
        ref = model.joint_reference[segment, r]
        if node == 1:
            ref = model.link_reference_z1[item, r]
        elif node == 2:
            ref = model.link_reference_z2[item, r]
        x = accumulate(x, r, J.constant(ref))
    if node != 0 and model.strain.kinds.shape[0] > 0:
        z = magnus_node(
            model.strain.starts[segment, item % model.cells],
            model.cell_widths[item],
            node,
        )
        for t in range(model.strain.kinds.shape[1]):
            if model.strain.kinds[segment, t] != 0:
                a, av, ab, _gradient = _strain_term(
                    model.strain,
                    segment,
                    z,
                    t,
                    -1,
                    model.link_local_to_global,
                    q,
                    v,
                    environment,
                    base,
                )
                for row in range(6):
                    weight = J.constant(model.strain.weights[segment, t, row])
                    if row < 3 and model.strain.angular_scaling != 0:
                        weight = weight / model.segment_lengths[segment]
                    x = accumulate(x, row, a * weight)
                    xd = accumulate(xd, row, av * weight)
                    xdd = accumulate(xdd, row, ab * weight)
    else:
        for local in range(model.link_local_to_global.shape[1]):
            i = model.link_local_to_global[segment, local]
            if node == 0:
                i = model.joint_local_to_global[segment, local]
            if i >= 0:
                if node == 0:
                    for row in range(6):
                        value = as_jet(model.joint_basis[segment * 6 + row, local])
                        x = accumulate(x, row, q[environment, i + offset] * value)
                        xd = accumulate(xd, row, v[environment, i + base] * value)
                else:
                    row = model.link_basis_rows[segment, local]
                    if row >= 0:
                        value = as_jet(model.link_basis_z1_values[item, local])
                        if node == 2:
                            value = as_jet(model.link_basis_z2_values[item, local])
                        x = accumulate(x, row, q[environment, i + offset] * value)
                        xd = accumulate(xd, row, v[environment, i + base] * value)
    return x, xd, xdd


@wp.func
def magnus_increment(
    x: SpatialVectorJet, y: SpatialVectorJet, half: J.scalar, k: J.scalar
):
    """Integrate a full or partial cell with varying strain.

    Args:
        x: Strain at the first node.
        y: Strain at the second node.
        half: Half the physical interval length.
        k: Weight of the commutator.

    Returns:
        Integrated twist and its variation.
    """
    return add(scale(add(x, y), half), scale(bracket(x, y), k))


@wp.func
def magnus_direction(
    x: SpatialVectorJet,
    y: SpatialVectorJet,
    b: SpatialVectorJet,
    c: SpatialVectorJet,
    half: J.scalar,
    k: J.scalar,
):
    """Differentiate the two point Magnus increment.

    Args:
        x: Strain at the first node.
        y: Strain at the second node.
        b: Variation of the first strain.
        c: Variation of the second strain.
        half: Half the physical interval length.
        k: Weight of the commutator.

    Returns:
        Increment variation for a time or coordinate derivative.
    """
    return add(
        scale(add(b, c), half),
        scale(add(bracket(b, y), bracket(x, c)), k),
    )


@wp.func
def strain_increment(
    model: SpatialRodJetData,
    segment: int,
    cell: int,
    q: wp.array2d[J.scalar],
    v: wp.array2d[J.scalar],
    environment: int,
):
    """Integrate strain and retain the samples needed by every local column.

    Args:
        model: Spatial rod geometry and strain data.
        segment: Segment index.
        cell: Local cell index, or minus one for the joint.
        q: Configuration Jets by environment.
        v: Velocity Jets by environment.
        environment: Row of q and v to read.

    Returns:
        Integrated twist, time derivative, acceleration bias and both node strains.
        Joints and constant strains return the same sample twice.
    """
    item = segment * model.cells + cell
    if cell < 0:
        x, xd, xdd = _sample_strain(model, segment, item, 0, q, v, environment)
        return x, xd, xdd, x, x
    x, xd, xdd = _sample_strain(model, segment, item, 1, q, v, environment)
    h = model.segment_lengths[segment] * model.cell_widths[item]
    if model.link_constant_strain[segment] != 0 and model.strain.kinds.shape[0] == 0:
        return scale(x, h), scale(xd, h), scale(xdd, h), x, x
    y, yd, ydd = _sample_strain(model, segment, item, 2, q, v, environment)
    half, k = magnus_weights(h)
    xi = magnus_increment(x, y, half, k)
    rate = magnus_direction(x, y, xd, yd, half, k)
    bias = add(
        magnus_direction(x, y, xdd, ydd, half, k),
        scale(bracket(xd, yd), wp.float64(2.0) * k),
    )
    return xi, rate, bias, x, y


@wp.func
def local_source(
    model: SpatialRodJetData,
    segment: int,
    cell: int,
    slot: int,
    q: wp.array2d[J.scalar],
    environment: int,
    left: SpatialVectorJet,
    right: SpatialVectorJet,
):
    """Differentiate a joint or link increment using its sampled strain.

    Args:
        model: Spatial rod geometry and strain data.
        segment: Segment index.
        cell: Local cell index, or minus one for the joint.
        slot: Active local index in the joint or link basis.
        q: Configuration Jets used by nonlinear strain fields.
        environment: Configuration row.
        left: Strain at the first Magnus node.
        right: Strain at the second Magnus node.

    Returns:
        Coordinate derivative of the integrated twist.
    """
    b, c = SpatialVectorJet(), SpatialVectorJet()
    if cell < 0:
        for row in range(6):
            b = accumulate(
                b, row, J.constant(model.joint_basis[segment * 6 + row, slot])
            )
        return b
    item = segment * model.cells + cell
    length = model.segment_lengths[segment]
    h = length * model.cell_widths[item]
    if model.strain.kinds.shape[0] > 0:
        base = 6 if model.floating else 0
        column = model.link_local_to_global[segment, slot] + base
        start = model.strain.starts[segment, cell]
        width = model.cell_widths[item]
        _, b = strain_pair(
            model.strain,
            model.link_local_to_global,
            q,
            segment,
            magnus_node(start, width, 1),
            length,
            column,
            environment,
            base,
        )
        _, c = strain_pair(
            model.strain,
            model.link_local_to_global,
            q,
            segment,
            magnus_node(start, width, 2),
            length,
            column,
            environment,
            base,
        )
    else:
        row = model.link_basis_rows[segment, slot]
        if row < 0:
            return b
        b = accumulate(b, row, model.link_basis_z1_values[item, slot])
        if model.link_constant_strain[segment] != 0:
            return scale(b, h)
        c = accumulate(c, row, model.link_basis_z2_values[item, slot])
    half, k = magnus_weights(h)
    return magnus_direction(left, right, b, c, half, k)


@wp.func
def transform_cell(
    model: SpatialRodJetData,
    q: wp.array2d[J.scalar],
    v: wp.array2d[J.scalar],
    transforms: wp.array3d[SpatialVectorJet],
    environment: int,
    item: int,
    slot: int = -1,
):
    """Build a complete affine cell map or one column for packed callers.

    Args:
        model: Spatial rod geometry, strain data and coordinate maps.
        q: Configuration Jets, one row per state and direction.
        v: Generalized velocity Jets in the same row order.
        transforms: Output maps shared by the velocity columns.
        environment: Row of the state and direction batch.
        item: Flattened joint or cell index, with the joint first in each segment.
        slot: Minus one for the full map, 0–2 for axes, 3 for motion or 4 + local index.

    Returns:
        None. Writes the selected map entries for an active slot.
    """
    segment = item // (model.cells + 1)
    cell = item % (model.cells + 1) - 1
    mapping = model.link_local_to_global
    if cell < 0:
        mapping = model.joint_local_to_global
    first_local = wp.int32(0)
    stop_local = mapping.shape[1]
    if slot >= 4:
        first_local = slot - 4
        stop_local = first_local + 1
        if mapping[segment, first_local] < 0:
            return
    x, xd, xdd, left, right = strain_increment(model, segment, cell, q, v, environment)
    tangent = store_motion_map(
        x, xd, xdd, model.derivative_method, transforms, environment, item, slot
    )
    if slot >= 0 and slot < 4:
        return
    for local in range(first_local, stop_local):
        if mapping[segment, local] >= 0:
            source = local_source(
                model, segment, cell, local, q, environment, left, right
            )
            transforms[environment, item, 8 + local] = transport_column(
                x, source, tangent
            )


@wp.kernel
def cell_transforms(
    models: Any,
    q: wp.array2d[J.scalar],
    v: wp.array2d[J.scalar],
    transforms: wp.array3d[SpatialVectorJet],
):
    """Integrate the affine transport of each joint and cell independently.

    The spatial map has blocks [R, 0; P, R]. Its first three columns store
    both R and P. Slot 3 holds the motion source. Slots 4 through 7 store
    their time derivatives. The remaining slots hold local velocity sources.

    Args:
        models: Spatial rod geometry, strain data and coordinate maps.
        q: Configuration Jets, one row per state and direction.
        v: Generalized velocity Jets in the same row order.
        transforms: Output maps indexed by row, item and slot.

    Returns:
        None. Stores the transform, time derivative and local sources.
    """
    environment, item = wp.tid()
    model = model_at(models, environment)
    transform_cell(model, q, v, transforms, environment, item)


@wp.func
def propagate_column(
    model: SpatialRodJetData,
    q: wp.array2d[J.scalar],
    v: wp.array2d[J.scalar],
    transforms: wp.array3d[SpatialVectorJet],
    history: wp.array3d[SpatialVectorJet],
    environment: int,
    column: int,
):
    """Transport one body column with the shared cell maps.

    Args:
        model: Spatial rod geometry, strain data and coordinate maps.
        q: Configuration Jets, one row per state and direction.
        v: Generalized velocity Jets in the same row order.
        transforms: Joint and cell maps indexed by row, item and slot.
        history: Body Jacobian columns, velocity, gravity and bias acceleration at
            each mass point.
        environment: Row of the state and direction batch.
        column: Velocity column, or Nv for motion and Nv + 1 for gravity.

    Returns:
        None. Writes one column and, for motion, the bias acceleration.
    """
    n = v.shape[1]
    y, a = initial_column(model, q, v, environment, column)
    base = 6 if model.floating else 0
    for segment in range(model.segment_lengths.shape[0]):
        link = wp.int32(-1)
        joint = wp.int32(-1)
        if column >= base and column < n:
            for k in range(model.link_local_to_global.shape[1]):
                if model.link_local_to_global[segment, k] == column - base:
                    link = k
                if model.joint_local_to_global[segment, k] == column - base:
                    joint = k
        for cell in range(-1, model.cells):
            item = segment * (model.cells + 1) + cell + 1
            x1 = transforms[environment, item, 0]
            x2 = transforms[environment, item, 1]
            x3 = transforms[environment, item, 2]
            updated = apply_transform(x1, x2, x3, y)
            local = joint if cell < 0 else link
            if column == n:
                updated = add(updated, transforms[environment, item, 3])
                derivative = apply_transform(
                    transforms[environment, item, 4],
                    transforms[environment, item, 5],
                    transforms[environment, item, 6],
                    y,
                )
                a = add(
                    add(apply_transform(x1, x2, x3, a), derivative),
                    transforms[environment, item, 7],
                )
            elif local >= 0:
                updated = add(updated, transforms[environment, item, 8 + local])
            y = updated
            if cell >= 0 and cell < model.points:
                point = segment * model.points + cell
                history[environment, point, column] = y
                if column == n:
                    history[environment, point, n + 2] = a


@wp.kernel
def propagate(
    models: Any,
    q: wp.array2d[J.scalar],
    v: wp.array2d[J.scalar],
    transforms: wp.array3d[SpatialVectorJet],
    history: wp.array3d[SpatialVectorJet],
    jacobian_only: bool,
):
    """Compose the cell maps, including the product rule for acceleration.

    Args:
        models: Spatial rod geometry, strain data and coordinate maps.
        q: Configuration Jets, one row per state and direction.
        v: Generalized velocity Jets in the same row order.
        transforms: Joint and cell maps indexed by row, item and slot.
        history: Body Jacobian columns, velocity, gravity and bias acceleration at
            each mass point.
        jacobian_only: Skip motion and gravity for a pure inertia product.

    Returns:
        None. Writes the body quantities at every mass point.
    """
    # Group motion columns together so their acceleration work does not
    # serialize the other columns in every CUDA warp.
    lane = wp.tid()
    n = v.shape[1]
    environment = lane // (n + 1)
    column = lane % (n + 1)
    if jacobian_only:
        environment = lane // n
        column = lane % n
    elif lane >= v.shape[0] * (n + 1):
        column = n
        environment = lane - v.shape[0] * (n + 1)
    elif column == n:
        column = n + 1
    model = model_at(models, environment)
    propagate_column(model, q, v, transforms, history, environment, column)


def schedule(record, model, q, v, outputs, states, *, action, primal=None):
    """Prepare the spatial dynamics kernels for a batch of directions.

    Args:
        record: Append a kernel launch with its bound model.
        model: Rod constants and coordinate maps.
        q: Configuration Jets, one row per state and direction.
        v: Generalized velocity Jets in the same row order.
        outputs: Inertia, bias and gravity buffers followed by their derivatives.
        states: Number of distinct state rows before broadcasting directions.
        action: Optional vector for the inertia product and its directions.
        primal: Optional terms and solve for implicit derivatives.

    Returns:
        The sampled body columns used for projection.
    """
    batch, n = v.shape
    device = v.device
    history = wp.empty(
        (batch, model.weighted_masses.shape[0], n + 3),
        dtype=SpatialVectorJet,
        device=device,
    )
    local = model.link_local_to_global.shape[1]
    cells = model.segment_lengths.shape[0] * (model.cells + 1)
    transforms = wp.empty(
        (batch, cells, 8 + local), dtype=SpatialVectorJet, device=device
    )
    record(cell_transforms, (batch, cells), q, v, transforms)
    action_only = outputs.bias is None
    record(
        propagate,
        batch * (n if action_only else n + 2),
        q,
        v,
        transforms,
        history,
        action_only,
    )
    return project_history(
        record, history, outputs, states, action=action, primal=primal
    )

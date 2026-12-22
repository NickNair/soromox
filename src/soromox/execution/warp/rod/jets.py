"""Directional spatial rod dynamics using FP64 Warp jets.

A spatial vector is two three-vector jets in angular, linear order. Each thread
transports one column of the body Jacobian through the same Magnus increments
as the ordinary evaluator. Two additional columns carry motion and gravity.
"""

from dataclasses import dataclass
from typing import Any

import warp as wp

from ..common.buffers import _check_array, _require_forward_mode
from .basis import _basis_slot_value
from .strain import RodStrainData, profile

wp.set_module_options({"enable_backward": False, "max_unroll": 1})
J = wp.JetSpace(1, dtype=wp.float64)


@wp.struct
class SpatialVectorJet:
    """Spatial quantity with one FP64 direction per component.

    Attributes:
        w: Angular three-vector.
        u: Linear three-vector.
    """

    w: J.vec3
    u: J.vec3


@dataclass(frozen=True, slots=True)
class RodJetParameters:
    """Optional physical operands shared by spatial PCS and GVS calls.

    Supply contiguous FP64 values or directional Jets in the recorder layout.
    Omitted operands use the authored rod values. If length changes, supply
    consistent length-scaled basis values and integrated masses as needed.

    Attributes:
        segment_lengths: Physical lengths, one per segment.
        link_basis_z1_values: Sparse basis values at the first Magnus nodes.
        link_basis_z2_values: Sparse basis values at the second Magnus nodes.
        weighted_masses: Integrated sectional inertias, six or 36 entries per point.
    """

    segment_lengths: wp.array | None = None
    link_basis_z1_values: wp.array | None = None
    link_basis_z2_values: wp.array | None = None
    weighted_masses: wp.array | None = None


@wp.struct
class RodJetData:
    """Joint and cell data shared by spatial rod derivatives.

    Attributes:
        floating: Whether the state starts with a free spatial base.
        cells: Padded cell count per segment.
        points: Mass samples per segment, including tip inertia when present.
        joint_basis: Joint motion columns in angular, linear order.
        joint_reference: Joint reference twists.
        joint_local_to_global: Local joint columns mapped to internal coordinates.
        link_local_to_global: Local link columns mapped to internal coordinates.
        link_basis_rows: Spatial component of each sparse basis column.
        link_basis_z1_values: Scaled basis at the first Magnus node.
        link_basis_z2_values: Scaled basis at the second Magnus node.
        link_reference_z1: Reference strain at the first Magnus node.
        link_reference_z2: Reference strain at the second Magnus node.
        link_constant_strain: Segments that use one constant strain sample.
        segment_lengths: Segment lengths in meters and their directions.
        cell_widths: Normalized widths of integration cells.
        weighted_masses: Weighted diagonal or full spatial inertias at mass samples.
        gravity: Root gravity in spatial coordinates.
        strain: Coefficients and coordinate maps for nonlinear strain fields.
    """

    floating: bool
    cells: int
    points: int
    joint_basis: wp.array2d[wp.float64]
    joint_reference: wp.array2d[wp.float64]
    joint_local_to_global: wp.array2d[wp.int32]
    link_local_to_global: wp.array2d[wp.int32]
    link_basis_rows: wp.array2d[wp.int32]
    link_basis_z1_values: wp.array2d[J.scalar]
    link_basis_z2_values: wp.array2d[J.scalar]
    link_reference_z1: wp.array2d[wp.float64]
    link_reference_z2: wp.array2d[wp.float64]
    link_constant_strain: wp.array[wp.int32]
    segment_lengths: wp.array[J.scalar]
    cell_widths: wp.array[wp.float64]
    weighted_masses: wp.array2d[J.scalar]
    gravity: wp.array[wp.float64]
    strain: RodStrainData


@wp.func
def add(left: SpatialVectorJet, right: SpatialVectorJet):
    """Add two spatial quantities.

    Args:
        left: First spatial vector.
        right: Second spatial vector.

    Returns:
        Componentwise sum with both directions propagated.
    """
    return SpatialVectorJet(left.w + right.w, left.u + right.u)


@wp.func
def scale(vector: SpatialVectorJet, factor: Any):
    """Scale both parts of a spatial vector.

    Args:
        vector: Spatial quantity to scale.
        factor: Scalar or scalar Jet.

    Returns:
        Scaled spatial vector.
    """
    return SpatialVectorJet(vector.w * factor, vector.u * factor)


@wp.func
def bracket(left: SpatialVectorJet, right: SpatialVectorJet):
    """Evaluate the spatial Lie bracket.

    Args:
        left: First twist.
        right: Second twist.

    Returns:
        The twist ad(left) applied to right.
    """
    return SpatialVectorJet(
        wp.cross(left.w, right.w), wp.cross(left.w, right.u) + wp.cross(left.u, right.w)
    )


@wp.func
def component(vector: SpatialVectorJet, row: int):
    """Read one component in angular, linear order.

    Args:
        vector: Spatial quantity to read.
        row: Component index from zero through five.

    Returns:
        Scalar Jet for the requested row.
    """
    if row < 3:
        return vector.w[row]
    return vector.u[row - 3]


@wp.func
def _entry(vector: J.vec3, index: int, value: J.scalar):
    """Add a scalar contribution to one vector entry.

    Args:
        vector: Three-vector Jet.
        index: Component index from zero through two.
        value: Scalar Jet to add.

    Returns:
        Updated vector Jet.
    """
    vector[index] = vector[index] + value
    return vector


@wp.func
def accumulate(vector: SpatialVectorJet, row: int, value: J.scalar):
    """Accumulate a contribution in one spatial component.

    Args:
        vector: Spatial quantity to update.
        row: Component index from zero through five.
        value: Scalar Jet to add.

    Returns:
        Spatial vector with the selected component updated.
    """
    if row < 3:
        return SpatialVectorJet(_entry(vector.w, row, value), vector.u)
    return SpatialVectorJet(vector.w, _entry(vector.u, row - 3, value))


@wp.func
def field(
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
def sample(
    model: RodJetData,
    segment: int,
    item: int,
    node: int,
    column: int,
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
        column: Velocity column including the optional base.
        q: Configuration Jets by environment.
        v: Velocity Jets by environment.
        environment: Row of q and v to read.

    Returns:
        Spatial strain, strain rate, convective acceleration and one basis column.
    """
    base = 6 if model.floating else 0
    offset = 7 if model.floating else 0
    x, xd, xdd, b = (
        SpatialVectorJet(),
        SpatialVectorJet(),
        SpatialVectorJet(),
        SpatialVectorJet(),
    )
    for r in range(6):
        ref = model.joint_reference[segment, r]
        if node == 1:
            ref = model.link_reference_z1[item, r]
        elif node == 2:
            ref = model.link_reference_z2[item, r]
        x = accumulate(x, r, J.constant(ref))
    if node != 0 and model.strain.kinds.shape[0] > 0:
        z = (
            model.strain.starts[segment, item % model.cells]
            + (
                wp.float64(0.5)
                + wp.float64(2 * node - 3) * wp.sqrt(wp.float64(3.0)) / wp.float64(6.0)
            )
            * model.cell_widths[item]
        )
        for t in range(model.strain.kinds.shape[1]):
            if model.strain.kinds[segment, t] != 0:
                a, av, ab, aj = field(
                    model.strain,
                    segment,
                    z,
                    t,
                    column,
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
                    b = accumulate(b, row, aj * weight)
    else:
        for local in range(model.link_local_to_global.shape[1]):
            i = model.link_local_to_global[segment, local]
            if node == 0:
                i = model.joint_local_to_global[segment, local]
            if i >= 0:
                for row in range(6):
                    value = J.constant(wp.float64(0.0))
                    if node == 0:
                        value = J.constant(model.joint_basis[segment * 6 + row, local])
                    elif model.link_basis_rows[segment, local] == row:
                        value = model.link_basis_z1_values[item, local]
                        if node == 2:
                            value = model.link_basis_z2_values[item, local]
                    x = accumulate(x, row, q[environment, i + offset] * value)
                    xd = accumulate(xd, row, v[environment, i + base] * value)
                    if i + base == column:
                        b = accumulate(b, row, value)
    return x, xd, xdd, b


@wp.func
def increment(
    model: RodJetData,
    segment: int,
    cell: int,
    column: int,
    q: wp.array2d[J.scalar],
    v: wp.array2d[J.scalar],
    environment: int,
):
    """Evaluate the Magnus increment and its time and coordinate variations.

    Args:
        model: Rod geometry and strain data.
        segment: Segment index.
        cell: Local cell index, or minus one for the joint.
        column: Velocity column including the optional base.
        q: Configuration Jets by environment.
        v: Velocity Jets by environment.
        environment: Row of q and v to read.

    Returns:
        Integrated twist, time derivative, acceleration bias and coordinate derivative.
    """
    item = segment * model.cells + cell
    if cell < 0:
        return sample(model, segment, item, 0, column, q, v, environment)
    x, xd, xdd, b = sample(model, segment, item, 1, column, q, v, environment)
    h = model.segment_lengths[segment] * model.cell_widths[item]
    if model.link_constant_strain[segment] != 0 and model.strain.kinds.shape[0] == 0:
        return scale(x, h), scale(xd, h), scale(xdd, h), scale(b, h)
    y, yd, ydd, c = sample(model, segment, item, 2, column, q, v, environment)
    a = h * wp.float64(0.5)
    k = wp.sqrt(wp.float64(3.0)) * h * h / wp.float64(12.0)
    xi = add(scale(add(x, y), a), scale(bracket(x, y), k))
    rate = add(scale(add(xd, yd), a), scale(add(bracket(xd, y), bracket(x, yd)), k))
    cross = add(
        add(bracket(xdd, y), bracket(x, ydd)), scale(bracket(xd, yd), wp.float64(2.0))
    )
    bias = add(scale(add(xdd, ydd), a), scale(cross, k))
    basis = add(scale(add(b, c), a), scale(add(bracket(b, y), bracket(x, c)), k))
    return xi, rate, bias, basis


@wp.func
def transport(
    increment: SpatialVectorJet,
    rate: SpatialVectorJet,
    source: SpatialVectorJet,
    source_rate: SpatialVectorJet,
    initial: SpatialVectorJet,
    initial_bias: SpatialVectorJet,
    motion: bool,
):
    """Transport a spatial column through an exponential increment.

    The Taylor recurrence integrates Y' = source - ad(increment) Y and its time
    derivative. Splitting rotations into pieces of at most half a radian avoids
    division by the angle at straight configurations.

    Args:
        increment: Integrated spatial twist.
        rate: Time derivative of the twist.
        source: Local contribution to the transported column.
        source_rate: Time derivative of the local contribution.
        initial: Column at the start of this interval.
        initial_bias: Convective acceleration at the start of this interval.
        motion: Whether to propagate convective acceleration as well.

    Returns:
        Transported column and its acceleration bias.
    """
    count = 1 + int(wp.length(increment.w.value) * wp.float64(2.0))
    result, bias = initial, initial_bias
    for _piece in range(count):
        term = add(source, bracket(result, increment))
        dterm = SpatialVectorJet()
        if motion:
            dterm = add(
                source_rate, add(bracket(bias, increment), bracket(result, rate))
            )
        for order in range(1, 20):
            factor = wp.float64(1.0) / wp.float64(order * count)
            term = scale(term, factor)
            result = add(result, term)
            if motion:
                dterm = scale(dterm, factor)
                bias = add(bias, dterm)
                dterm = add(bracket(dterm, increment), bracket(term, rate))
            term = bracket(term, increment)
    return result, bias


@wp.kernel
def seed(
    values: wp.array[wp.float64],
    directions: wp.array[wp.float64],
    output: wp.array[J.scalar],
):
    """Pack one FP64 direction with each scalar.

    Args:
        values: Flattened primal array.
        directions: Flattened direction or a null array for zero direction.
        output: Destination scalar Jets.

    Returns:
        None. Writes one Jet per input element.
    """
    i = wp.tid()
    if directions:
        output[i] = J.directional(values[i], directions[i])
    else:
        output[i] = J.constant(values[i])


@wp.func
def initial_column(
    model: RodJetData,
    q: wp.array2d[J.scalar],
    v: wp.array2d[J.scalar],
    environment: int,
    column: int,
):
    """Initialize a velocity, motion or gravity column in the base frame."""
    velocity_count = v.shape[1]
    motion = column == velocity_count
    y, a = SpatialVectorJet(), SpatialVectorJet()
    if column == velocity_count + 1:
        for r in range(6):
            y = accumulate(y, r, J.constant(model.gravity[r]))
    if model.floating:
        if motion:
            for r in range(6):
                y = accumulate(y, r, v[environment, r])
        elif column < 6:
            y = accumulate(y, column, J.constant(wp.float64(1.0)))
        rot = wp.normalize(
            J.make_quat(
                q[environment, 0],
                q[environment, 1],
                q[environment, 2],
                q[environment, 3],
            )
        )
        y = SpatialVectorJet(wp.quat_rotate_inv(rot, y.w), wp.quat_rotate_inv(rot, y.u))
        if motion:
            a = SpatialVectorJet(a.w, -wp.cross(y.w, y.u))
    return y, a


@wp.func
def transform_cell(
    model: RodJetData,
    q: wp.array2d[J.scalar],
    v: wp.array2d[J.scalar],
    transforms: wp.array3d[SpatialVectorJet],
    environment: int,
    item: int,
    slot: int,
):
    """Integrate a single column of the affine cell map for dense or packed rods."""
    segment = item // (model.cells + 1)
    cell = item % (model.cells + 1) - 1
    column = wp.int32(-1)
    if slot >= 4:
        column = model.link_local_to_global[segment, slot - 4]
        if cell < 0:
            column = model.joint_local_to_global[segment, slot - 4]
        if column < 0:
            return
        if model.floating:
            column += 6
    x, xd, xdd, source = increment(model, segment, cell, column, q, v, environment)
    initial = SpatialVectorJet()
    rate = SpatialVectorJet()
    if slot < 3:
        initial = accumulate(initial, slot, J.constant(wp.float64(1.0)))
        source = SpatialVectorJet()
    elif slot == 3:
        source = xd
        rate = xdd
    result, derivative = transport(
        x, xd, source, rate, initial, SpatialVectorJet(), slot < 4
    )
    if slot < 4:
        transforms[environment, item, slot] = result
        transforms[environment, item, slot + 4] = derivative
    else:
        transforms[environment, item, slot + 4] = result


@wp.kernel
def cell_transforms(
    model: RodJetData,
    q: wp.array2d[J.scalar],
    v: wp.array2d[J.scalar],
    transforms: wp.array3d[SpatialVectorJet],
):
    """Integrate the affine transport of each joint and cell independently.

    The spatial map has blocks [R, 0; P, R]. Its first three columns store
    both R and P. Slot 3 holds the motion source. Slots 4 through 7 store
    their time derivatives. The remaining slots hold local velocity sources.
    """
    environment, item, slot = wp.tid()
    transform_cell(model, q, v, transforms, environment, item, slot)


@wp.func
def apply_transform(
    x: SpatialVectorJet,
    y: SpatialVectorJet,
    z: SpatialVectorJet,
    vector: SpatialVectorJet,
):
    """Apply the shared rotation and translation blocks to a spatial vector."""
    w, u = vector.w, vector.u
    return SpatialVectorJet(
        x.w * w[0] + y.w * w[1] + z.w * w[2],
        x.u * w[0] + y.u * w[1] + z.u * w[2] + x.w * u[0] + y.w * u[1] + z.w * u[2],
    )


@wp.func
def propagate_column(
    model: RodJetData,
    q: wp.array2d[J.scalar],
    v: wp.array2d[J.scalar],
    transforms: wp.array3d[SpatialVectorJet],
    history: wp.array3d[SpatialVectorJet],
    environment: int,
    column: int,
):
    """Transport one body column with the shared cell maps."""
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
    model: RodJetData,
    q: wp.array2d[J.scalar],
    v: wp.array2d[J.scalar],
    transforms: wp.array3d[SpatialVectorJet],
    history: wp.array3d[SpatialVectorJet],
):
    """Compose the cell maps, including the product rule for acceleration."""
    environment, column = wp.tid()
    propagate_column(model, q, v, transforms, history, environment, column)


@wp.kernel
def chain(
    model: RodJetData,
    q: wp.array2d[J.scalar],
    v: wp.array2d[J.scalar],
    history: wp.array3d[SpatialVectorJet],
):
    """Integrate columns directly for small CPU models."""
    environment, column = wp.tid()
    velocity_count = v.shape[1]
    motion = column == velocity_count
    y, a = initial_column(model, q, v, environment, column)
    for segment in range(model.segment_lengths.shape[0]):
        for cell in range(-1, model.cells):
            x, xd, xdd, b = increment(model, segment, cell, column, q, v, environment)
            if motion:
                b = xd
            y, a = transport(x, xd, b, xdd, y, a, motion)
            if cell >= 0 and cell < model.points:
                item = segment * model.points + cell
                history[environment, item, column] = y
                if motion:
                    history[environment, item, velocity_count + 2] = a


@wp.func
def mass(model: RodJetData, item: int, vector: SpatialVectorJet):
    """Apply weighted sectional inertia.

    Args:
        model: Rod data with diagonal or full inertia.
        item: Flattened mass sample index.
        vector: Motion or acceleration in body coordinates.

    Returns:
        Weighted spatial momentum or wrench.
    """
    result = SpatialVectorJet()
    for i in range(6):
        value = J.constant(wp.float64(0.0))
        if model.weighted_masses.shape[1] == 6:
            value = component(vector, i) * model.weighted_masses[item, i]
        else:
            for j in range(6):
                value += component(vector, j) * model.weighted_masses[item, i * 6 + j]
        result = accumulate(result, i, value)
    return result


@wp.func
def _local_wrench(
    model: RodJetData,
    history: wp.array3d[SpatialVectorJet],
    environment: int,
    k: int,
    j: int,
):
    """Apply inertia and add the convective wrench for the velocity column."""
    n = history.shape[2] - 3
    v = history[environment, k, j]
    force = mass(model, k, v)
    if j == n:
        convective = SpatialVectorJet(
            wp.cross(v.w, force.w) + wp.cross(v.u, force.u), wp.cross(v.w, force.u)
        )
        force = add(mass(model, k, history[environment, k, n + 2]), convective)
    return force


@wp.kernel
def _prepare_forces(model: RodJetData, history: wp.array3d[SpatialVectorJet]):
    """Replace velocity and gravity at each mass point with their local wrenches.

    Transport has finished. Each thread reads only its own column and, for
    bias, the separate acceleration column. The Jacobian stays intact.
    """
    e, k, component = wp.tid()
    j = history.shape[2] - 3 + component
    history[e, k, j] = _local_wrench(model, history, e, k, j)


@wp.func
def project_entry(
    model: RodJetData,
    history: wp.array3d[SpatialVectorJet],
    environment: int,
    i: int,
    j: int,
    forces_ready: bool = False,
):
    """Project one column, optionally using wrenches shared across rows."""
    total = J.constant(wp.float64(0.0))
    for k in range(history.shape[1]):
        y = history[environment, k, i]
        force = history[environment, k, j]
        if not forces_ready:
            force = _local_wrench(model, history, environment, k, j)
        total += wp.dot(y.w, force.w) + wp.dot(y.u, force.u)
    return total


@wp.func
def write_projection(
    e: int,
    i: int,
    col: int,
    value: J.scalar,
    inertia: wp.array3d[wp.float64],
    bias: wp.array2d[wp.float64],
    gravity: wp.array2d[wp.float64],
    di: wp.array3d[wp.float64],
    db: wp.array2d[wp.float64],
    dg: wp.array2d[wp.float64],
):
    """Store one matrix or force entry and its direction for either rod dimension."""
    if col == bias.shape[1]:
        bias[e, i] = value.value
        db[e, i] = value.grad[0]
    elif col > bias.shape[1]:
        gravity[e, i] = -value.value
        dg[e, i] = -value.grad[0]
    else:
        inertia[e, i, col] = value.value
        di[e, i, col] = value.grad[0]


@wp.kernel
def project(
    model: RodJetData,
    history: wp.array3d[SpatialVectorJet],
    inertia: wp.array3d[wp.float64],
    bias: wp.array2d[wp.float64],
    gravity: wp.array2d[wp.float64],
    d_inertia: wp.array3d[wp.float64],
    d_bias: wp.array2d[wp.float64],
    d_gravity: wp.array2d[wp.float64],
):
    """Project inertia, convective wrench and signed gravity onto each column.

    Args:
        model: Weighted inertias and geometry.
        history: Body columns and motion at mass samples.
        inertia: Destination mass matrices.
        bias: Destination velocity bias vectors.
        gravity: Destination gravity vectors.
        d_inertia: Directional mass matrices.
        d_bias: Directional velocity bias vectors.
        d_gravity: Directional gravity vectors.

    Returns:
        None. Writes each value and its directional derivative.
    """
    environment, i, j = wp.tid()
    velocity_count = bias.shape[1]
    if not inertia:
        j += velocity_count
    total = project_entry(model, history, environment, i, j, j >= velocity_count)
    write_projection(
        environment, i, j, total, inertia, bias, gravity, d_inertia, d_bias, d_gravity
    )


def physical_operand(parameters, name, default):
    """Validate replacement buffers before the kernels use topology indices.

    Args:
        parameters: Prepared physical inputs or None for authored values.
        name: Canonical operand name.
        default: Array defining the expected device and shape.

    Returns:
        Matching FP64 or Jet array.
    """
    if parameters is None:
        return default
    x = getattr(parameters, name)
    if x is None and isinstance(parameters, RodJetParameters):
        return default
    if (
        not isinstance(x, wp.array)
        or x.dtype not in (wp.float64, J.scalar)
        or x.device != default.device
        or not x.is_contiguous
        or not (
            x.shape == default.shape
            or (name == "weighted_masses" and x.shape == (default.shape[0], 36))
        )
    ):
        raise ValueError(f"Incompatible {name} for this rod on {default.device}")
    return x


def model_data(recorder, parameters):
    """Bind immutable topology and the current physical arrays.

    Args:
        recorder: Spatial dynamics recorder that owns the topology.
        parameters: Optional prepared physical operands.

    Returns:
        Rod descriptor with directions on physical operands.
    """
    m = RodJetData()
    m.floating, m.cells, m.points = recorder.floating, recorder.cells, recorder.points
    m.gravity, m.strain = recorder.gravity, recorder.strain
    arrays = recorder.arrays
    for name in RodJetData.vars:
        if name in arrays:
            value = arrays[name]
            if name in (
                "link_basis_z1_values",
                "link_basis_z2_values",
                "segment_lengths",
                "weighted_masses",
            ):
                value = seeded(physical_operand(parameters, name, value))
            setattr(m, name, value)
    return m


@wp.kernel
def seed_rows(
    values: wp.array2d[wp.float64],
    directions: wp.array2d[wp.float64],
    output: wp.array2d[J.scalar],
):
    """Broadcast each state row over its consecutive direction rows."""
    row, i = wp.tid()
    output[row, i] = J.directional(
        values[row // (output.shape[0] // values.shape[0]), i], directions[row, i]
    )


class DynamicsJVP:
    """Reusable state and dynamics buffers for one homogeneous rod batch.

    Each call overwrites the returned arrays. Use independent plans for
    overlapping calls. Physical operands supplied at call time are refreshed.
    """

    def __init__(self, recorder, q_shape, v_shape, results):
        self.recorder = recorder
        self.results = results
        self.model = self._model_data(recorder, None)
        device = recorder.device
        batch = results[0].bias.shape[0]
        self.inputs = []
        for shape in (q_shape, v_shape):
            jets = wp.empty((batch, shape[1]), dtype=J.scalar, device=device)
            cmd = wp.launch(
                seed_rows,
                jets.shape,
                [None, None, jets],
                device=device,
                record_cmd=True,
            )
            self.inputs.append((shape, jets, cmd))
        qs, vs = (x[1] for x in self.inputs)

        self.commands = []

        def record(kernel, dim, *args):
            """Retain fixed inputs and workspace storage with the launch."""
            self.commands.append(
                wp.launch(
                    kernel,
                    dim,
                    [self.model, *args],
                    device=device,
                    record_cmd=True,
                    block_dim=32 if device.is_cuda else None,
                )
            )

        args = [a for t in results for a in (t.inertia, t.bias, t.gravity)]
        self._schedule(record, qs, vs, args)
        self.bound = self.model

    _model_data = staticmethod(model_data)

    def _schedule(self, record, qs, vs, args):
        """Prepare the spatial transport and projection commands."""
        recorder = self.recorder
        batch, n = vs.shape
        device = recorder.device
        history = wp.empty(
            (batch, self.model.weighted_masses.shape[0], n + 3),
            dtype=SpatialVectorJet,
            device=device,
        )
        local = self.model.link_local_to_global.shape[1]
        if device.is_cpu and n <= local + 2:
            record(chain, (batch, n + 2), qs, vs, history)
        else:
            cells = recorder.segments * (recorder.cells + 1)
            transforms = wp.empty(
                (batch, cells, 8 + local), dtype=SpatialVectorJet, device=device
            )
            record(cell_transforms, (batch, cells, 4 + local), qs, vs, transforms)
            record(propagate, (batch, n + 2), qs, vs, transforms, history)
        record(_prepare_forces, (batch, history.shape[1], 2), history)
        record(
            project,
            (batch, n, n + 2 if args[0] is not None else 2),
            history,
            *args,
        )

    def __call__(self, q, v, dq, dv, *, parameters=None):
        """Evaluate directions ordered by state row and then direction index.

        Args:
            q: Configuration rows (E, Nq).
            v: Velocity rows (E, Nv).
            dq: Configuration seeds (E * directions, Nq).
            dv: Velocity seeds (E * directions, Nv).
            parameters: Optional physical operands shared by the batch.

        Returns:
            Reusable value and tangent buffers, each with E * directions rows.
        """
        _require_forward_mode()
        device = self.recorder.device
        model = (
            self.model
            if parameters is None
            else self._model_data(self.recorder, parameters)
        )
        if model is not self.bound:
            for cmd in self.commands:
                cmd.set_param_at_index(0, model)
            self.bound = model
        for (shape, jets, cmd), values, seeds in zip(
            self.inputs, (q, v), (dq, dv), strict=True
        ):
            _check_array(values, shape, device)
            _check_array(seeds, jets.shape, device)
            cmd.set_param_at_index(0, values)
            cmd.set_param_at_index(1, seeds)
            cmd.launch()
        for cmd in self.commands:
            cmd.launch()
        return self.results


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
            a, rate, bias, gradient = field(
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


def seeded(values, directions=None):
    """Pack an FP64 array with a tangent, or reuse an existing jet array.

    Args:
        values: FP64 values or an array already carrying a direction.
        directions: Matching FP64 direction, defaulting to zero.

    Returns:
        Jet array with the original shape and device.
    """
    if values.dtype == J.scalar:
        return values
    out = wp.empty(values.size, dtype=J.scalar, device=values.device)
    if values.size:
        wp.launch(
            seed,
            values.size,
            [
                values.flatten(),
                None if directions is None else directions.flatten(),
                out,
            ],
            device=values.device,
        )
    return out.reshape(values.shape)


@wp.kernel
def repeat_state(values: wp.array2d[wp.float64], output: wp.array2d[wp.float64]):
    """Expand a state into independent differentiable rows before recording."""
    row, i = wp.tid()
    output[row, i] = values[row // (output.shape[0] // values.shape[0]), i]

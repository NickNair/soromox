"""Directional spatial rod dynamics using FP64 Warp jets.

A spatial vector is two three-vector jets in angular, linear order. Each thread
transports one column of the body Jacobian through the same Magnus increments
as the ordinary evaluator. Two additional columns carry motion and gravity.
"""

from typing import Any

import warp as wp

from ...common.lie_algebra.jacobian_coefficients import (
    spatial_left_jacobian_coefficients,
    spatial_left_jacobian_derivatives,
    spatial_left_jacobian_second_derivatives,
)
from ...common.magnus import magnus_node, magnus_weights
from ...common.motion_subspace.se3 import body_motion_and_directions
from ...common.se3 import Vec6d
from ...common.spatial import spatial_momentum_components
from ...derivative_method import (
    DERIVATIVE_METHOD_ANALYTICAL,
    DerivativeMethod,
    derivative_method_code,
)
from ..basis import _basis_slot_value
from ..strain import RodStrainData, profile
from .common import (
    InertiaAction,
    J,
    RotationJacobianCoefficients,
    action_entry,
    as_jet,
    model_at,
    rotation_coefficient_jets,
    rotation_slope_jets,
    seeded,
    write_projection,
)

wp.set_module_options({"enable_backward": False, "max_unroll": 1})


@wp.struct
class SpatialVectorJet:
    """Spatial quantity with one FP64 direction per component.

    Attributes:
        w: Angular three-vector.
        u: Linear three-vector.
    """

    w: J.vec3
    u: J.vec3


@wp.struct
class SpatialRodJetData:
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
        derivative_method: Warp method code for SE(3) joint and cell motion.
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
    derivative_method: int


# Keep the original import available to packed Warp integrations.
RodJetData = SpatialRodJetData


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
def _add_component(vector: J.vec3, index: int, value: J.scalar):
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
        return SpatialVectorJet(_add_component(vector.w, row, value), vector.u)
    return SpatialVectorJet(vector.w, _add_component(vector.u, row - 3, value))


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
def initial_column(
    model: SpatialRodJetData,
    q: wp.array2d[J.scalar],
    v: wp.array2d[J.scalar],
    environment: int,
    column: int,
):
    """Initialize a velocity, motion or gravity column in the base frame.

    Args:
        model: Spatial rod geometry, strain data and coordinate maps.
        q: Configuration Jets, one row per state and direction.
        v: Generalized velocity Jets in the same row order.
        environment: Row of the state and direction batch.
        column: Velocity column, or Nv for motion and Nv + 1 for gravity.

    Returns:
        Base column and its convective acceleration in body coordinates.
    """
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


@wp.struct
class _AdjointPolynomialWeights:
    """Reduced polynomial in the spatial adjoint.

    Attributes:
        first: Weight of the first adjoint power.
        second: Weight of the second adjoint power.
        lower_first: First angular correction to the linear block.
        lower_second: Second angular correction to the linear block.
    """

    first: J.scalar
    second: J.scalar
    lower_first: J.scalar
    lower_second: J.scalar


@wp.func
def _weighted_adjoint_powers(
    p: SpatialVectorJet, r: SpatialVectorJet, weights: _AdjointPolynomialWeights
):
    """Apply the reduced polynomial to two adjoint powers.

    Args:
        p: First adjoint action.
        r: Second adjoint action.
        weights: Reduced coefficients including the linear block corrections.

    Returns:
        Weighted spatial vector and its variation.
    """
    return SpatialVectorJet(
        p.w * weights.first + r.w * weights.second,
        p.u * weights.first
        + r.u * weights.second
        + p.w * weights.lower_first
        + r.w * weights.lower_second,
    )


@wp.func
def transport_weights(x: SpatialVectorJet, xd: SpatialVectorJet):
    """Evaluate the inverse adjoint, right Jacobian and its coefficient rates.

    Args:
        x: Integrated cell or joint twist.
        xd: Time derivative of the twist.

    Returns:
        Three sets of weights for the reduced adjoint polynomial.
    """
    # For A = ad(x) and L(w, u) = (0, w), A³ = -angle_sq A - k L A.
    # Reduce exp(-A) and J_r(x) to I, A, A² and their linear block corrections.
    angle_sq = wp.dot(x.w, x.w)
    two = wp.float64(2.0)
    k = two * wp.dot(x.w, x.u)
    angle_sq_rate = two * wp.dot(x.w, xd.w)
    k_rate = two * (wp.dot(xd.w, x.u) + wp.dot(x.w, xd.u))
    c = spatial_left_jacobian_coefficients(angle_sq.value)
    dc = spatial_left_jacobian_derivatives(angle_sq.value)
    ddc = spatial_left_jacobian_second_derivatives(angle_sq.value, dc)
    delta = angle_sq.grad[0]
    # Reducing the SE(3) polynomial gives the same rotation as SE(2).
    # Its cosc and tanc slopes are -c3 and -c4. Only the spatial linear
    # block needs their time derivatives as well.
    cosc_value = c[0] - angle_sq.value * c[2]
    tanc_value = c[1] - angle_sq.value * c[3]
    values = wp.vec3d(
        wp.float64(1.0) - angle_sq.value * tanc_value, cosc_value, tanc_value
    )
    coefficients = RotationJacobianCoefficients(
        values, wp.vec2d(-c[2], -c[3]), wp.vec2d(-dc[2], -dc[3])
    )
    sinc, cosc, tanc = rotation_coefficient_jets(delta, coefficients)
    dcosc, dtanc = rotation_slope_jets(delta, coefficients)
    c3, c4 = -dcosc, -dtanc
    c3_rate = J.directional(dc[2], ddc[2] * delta) * angle_sq_rate
    c4_rate = J.directional(dc[3], ddc[3] * delta) * angle_sq_rate
    inverse = _AdjointPolynomialWeights(
        -sinc, cosc, wp.float64(0.5) * k * (cosc - tanc), -k * c3
    )
    right = _AdjointPolynomialWeights(-cosc, tanc, k * c3, -k * c4)
    rate = _AdjointPolynomialWeights(
        c3 * angle_sq_rate,
        -c4 * angle_sq_rate,
        k_rate * c3 + k * c3_rate,
        -k_rate * c4 - k * c4_rate,
    )
    return inverse, right, rate


@wp.func
def transport_column(
    x: SpatialVectorJet, vector: SpatialVectorJet, weights: _AdjointPolynomialWeights
):
    """Apply the inverse adjoint or right Jacobian to one vector.

    Args:
        x: Integrated twist.
        vector: Input column.
        weights: Coefficients of the requested operator.

    Returns:
        Transported spatial vector.
    """
    first = bracket(x, vector)
    return add(vector, _weighted_adjoint_powers(first, bracket(x, first), weights))


@wp.func
def _spatial_parts(vector: SpatialVectorJet):
    """Split a spatial Jet into its value and direction.

    Args:
        vector: Spatial quantity and its direction.

    Returns:
        Value and direction in angular, linear order.
    """
    return (
        Vec6d(
            vector.w[0].value,
            vector.w[1].value,
            vector.w[2].value,
            vector.u[0].value,
            vector.u[1].value,
            vector.u[2].value,
        ),
        Vec6d(
            vector.w[0].grad[0],
            vector.w[1].grad[0],
            vector.w[2].grad[0],
            vector.u[0].grad[0],
            vector.u[1].grad[0],
            vector.u[2].grad[0],
        ),
    )


@wp.func
def _weight_parts(weights: _AdjointPolynomialWeights):
    """Split the right tangent coefficients into values and directions.

    Args:
        weights: Reduced polynomial coefficients or their time derivatives.

    Returns:
        Two vectors ordered as A, A², L A and L A².
    """
    return (
        wp.vec4d(
            weights.first.value,
            weights.second.value,
            weights.lower_first.value,
            weights.lower_second.value,
        ),
        wp.vec4d(
            weights.first.grad[0],
            weights.second.grad[0],
            weights.lower_first.grad[0],
            weights.lower_second.grad[0],
        ),
    )


@wp.func
def _spatial_jet(value: Vec6d, direction: Vec6d):
    """Pair a spatial value with its direction.

    Args:
        value: Value in angular, linear order.
        direction: Direction in the same order.

    Returns:
        Spatial Jet.
    """
    return SpatialVectorJet(
        J.make_vec3(
            J.directional(value[0], direction[0]),
            J.directional(value[1], direction[1]),
            J.directional(value[2], direction[2]),
        ),
        J.make_vec3(
            J.directional(value[3], direction[3]),
            J.directional(value[4], direction[4]),
            J.directional(value[5], direction[5]),
        ),
    )


@wp.func
def local_motion_jets(
    x: SpatialVectorJet,
    xd: SpatialVectorJet,
    xdd: SpatialVectorJet,
    tangent: _AdjointPolynomialWeights,
    rate: _AdjointPolynomialWeights,
    with_bias: bool,
):
    """Reuse the right tangent and its rate for analytical SE(3) motion.

    Args:
        x: Integrated twist.
        xd: Time derivative of the twist.
        xdd: Acceleration bias of the twist.
        tangent: Right tangent weights used to transport the local columns.
        rate: Time derivative of the tangent weights.
        with_bias: Whether to evaluate the acceleration bias.

    Returns:
        Body motion and bias with the incoming Jet direction.
    """
    omega, omega_direction = _spatial_parts(x)
    omega_dot, omega_dot_direction = _spatial_parts(xd)
    omega_ddot, omega_ddot_direction = _spatial_parts(xdd)
    weights, weights_direction = _weight_parts(tangent)
    weights_dot, weights_dot_direction = _weight_parts(rate)
    velocity, acceleration, velocity_direction, acceleration_direction = (
        body_motion_and_directions(
            omega,
            omega_dot,
            omega_ddot,
            weights,
            weights_dot,
            omega_direction,
            omega_dot_direction,
            omega_ddot_direction,
            weights_direction,
            weights_dot_direction,
            with_bias,
        )
    )
    return _spatial_jet(velocity, velocity_direction), _spatial_jet(
        acceleration, acceleration_direction
    )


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
    inverse, tangent, rate = transport_weights(x, xd)
    if slot < 4:
        bias = SpatialVectorJet()
        if model.derivative_method == DERIVATIVE_METHOD_ANALYTICAL:
            motion, bias = local_motion_jets(
                x, xd, xdd, tangent, rate, slot < 0 or slot == 3
            )
        else:
            # The local velocity is J_r(x) xd. Differentiate its two brackets
            # and the coefficients separately to obtain the convective bias.
            first = bracket(x, xd)
            second = bracket(x, first)
            motion = add(xd, _weighted_adjoint_powers(first, second, tangent))
            if slot < 0 or slot == 3:
                dfirst = bracket(x, xdd)
                dsecond = add(bracket(xd, first), bracket(x, dfirst))
                bias = add(
                    xdd,
                    add(
                        _weighted_adjoint_powers(dfirst, dsecond, tangent),
                        _weighted_adjoint_powers(first, second, rate),
                    ),
                )
        if slot < 0 or slot == 3:
            transforms[environment, item, 3] = motion
            transforms[environment, item, 7] = bias
        for axis in range(3):
            if slot < 0 or slot == axis:
                initial = accumulate(
                    SpatialVectorJet(), axis, J.constant(wp.float64(1.0))
                )
                column = transport_column(x, initial, inverse)
                transforms[environment, item, axis] = column
                transforms[environment, item, axis + 4] = bracket(column, motion)
        if slot >= 0:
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
def apply_transform(
    x: SpatialVectorJet,
    y: SpatialVectorJet,
    z: SpatialVectorJet,
    vector: SpatialVectorJet,
):
    """Apply the shared rotation and translation blocks to a spatial vector.

    Args:
        x: First block column of the transform.
        y: Second block column.
        z: Third block column.
        vector: Spatial quantity in the parent frame.

    Returns:
        Spatial quantity in the child frame.
    """
    w, u = vector.w, vector.u
    return SpatialVectorJet(
        x.w * w[0] + y.w * w[1] + z.w * w[2],
        x.u * w[0] + y.u * w[1] + z.u * w[2] + x.w * u[0] + y.w * u[1] + z.w * u[2],
    )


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


@wp.func
def _apply_sectional_inertia(
    model: SpatialRodJetData, item: int, vector: SpatialVectorJet
):
    """Apply weighted sectional inertia.

    Args:
        model: Rod data with diagonal or full inertia.
        item: Flattened mass sample index.
        vector: Motion or acceleration in body coordinates.

    Returns:
        Weighted spatial momentum or wrench.
    """
    inertia = model.weighted_masses
    if inertia.shape[1] == 6:
        # Each diagonal entry scales one component. Keep the two vector
        # blocks intact instead of gathering and scattering six scalar Jets.
        return SpatialVectorJet(
            J.make_vec3(
                vector.w[0] * inertia[item, 0],
                vector.w[1] * inertia[item, 1],
                vector.w[2] * inertia[item, 2],
            ),
            J.make_vec3(
                vector.u[0] * inertia[item, 3],
                vector.u[1] * inertia[item, 4],
                vector.u[2] * inertia[item, 5],
            ),
        )
    result = SpatialVectorJet()
    for i in range(6):
        value = J.constant(wp.float64(0.0))
        for j in range(6):
            value += component(vector, j) * inertia[item, i * 6 + j]
        result = accumulate(result, i, value)
    return result


@wp.func
def _local_wrench(
    model: SpatialRodJetData,
    history: wp.array3d[SpatialVectorJet],
    environment: int,
    point: int,
    column: int,
):
    """Apply inertia and add the convective wrench for the velocity column.

    Args:
        model: Spatial rod data with weighted inertias.
        history: Body Jacobian, velocity, gravity and bias acceleration.
        environment: Row of the state and direction batch.
        point: Flattened mass point index.
        column: Inertia column, or Nv for bias and Nv + 1 for gravity.

    Returns:
        Body wrench and its direction before projection.
    """
    n = history.shape[2] - 3
    v = history[environment, point, column]
    force = _apply_sectional_inertia(model, point, v)
    if column == n:
        moment, linear = spatial_momentum_components(v.w, v.u, force.w, force.u)
        convective = SpatialVectorJet(moment, linear)
        force = add(
            _apply_sectional_inertia(model, point, history[environment, point, n + 2]),
            convective,
        )
    return force


@wp.func
def _inertia_column(
    history: wp.array3d[SpatialVectorJet],
    action: InertiaAction,
    row: int,
    point: int,
    include_gravity: bool,
):
    """Contract a body Jacobian with a generalized vector at a mass point.

    Args:
        history: Body columns by direction and mass point.
        action: Generalized vector and its optional directions.
        row: State and direction row.
        point: Mass point index.
        include_gravity: Start from the local gravity column.

    Returns:
        Gravity minus J a, or just minus J a for a pure inertia product.
    """
    state = row // (history.shape[0] // action.vector.shape[0])
    n = action.vector.shape[1]
    value = SpatialVectorJet()
    if include_gravity:
        value = history[row, point, n + 1]
    for i in range(n):
        value = add(
            value, scale(history[row, point, i], -action_entry(action, state, row, i))
        )
    return value


@wp.kernel
def _apply_inertia_action(
    models: Any,
    history: wp.array3d[SpatialVectorJet],
    action: InertiaAction,
    include_gravity: bool,
):
    """Prepare the signed inertia column before local wrench evaluation.

    Args:
        models: Shared or per-direction rod data for this projection.
        history: Body columns by direction and mass point.
        action: Generalized vector and its optional directions.
        include_gravity: Add gravity for inverse dynamics.

    Returns:
        None. Updates the gravity column for projection with a minus sign.
    """
    row, point = wp.tid()
    history[row, point, action.vector.shape[1] + 1] = _inertia_column(
        history, action, row, point, include_gravity
    )


@wp.kernel
def _acceleration_wrench(
    models: Any,
    history: wp.array3d[SpatialVectorJet],
    action: InertiaAction,
):
    """Combine bias, gravity and solved acceleration before projection.

    Args:
        models: Shared or per-direction spatial rod data and weighted sectional inertias.
        history: Body columns by direction and mass point.
        action: Solved acceleration held fixed during differentiation.

    Returns:
        None. Stores the total local wrench in the bias column.
    """
    row, point = wp.tid()
    model = model_at(models, row)
    n = action.vector.shape[1]
    value = _inertia_column(history, action, row, point, True)
    bias = history[row, point, n + 2]
    history[row, point, n + 2] = SpatialVectorJet(bias.w - value.w, bias.u - value.u)
    history[row, point, n] = _local_wrench(model, history, row, point, n)


@wp.kernel
def _prepare_forces(models: Any, history: wp.array3d[SpatialVectorJet], columns: int):
    """Replace velocity and gravity at each mass point with their local wrenches.

    Transport has finished. Each thread reads only its own column and, for
    bias, the separate acceleration column. The Jacobian stays intact.

    Args:
        models: Spatial rod data with weighted inertias.
        history: Body quantities indexed by row, mass point and column.
        columns: One for inertia action alone, two to include velocity bias.

    Returns:
        None. Stores the two wrenches for reuse by every projection row.
    """
    component, environment, point = wp.tid()
    model = model_at(models, environment)
    column = history.shape[2] - 1 - columns + component
    history[environment, point, column] = _local_wrench(
        model, history, environment, point, column
    )


@wp.func
def project_entry(
    model: SpatialRodJetData,
    history: wp.array3d[SpatialVectorJet],
    environment: int,
    i: int,
    j: int,
    forces_ready: bool = False,
):
    """Project one spatial inertia or force column onto a body Jacobian row.

    Args:
        model: Spatial rod data with weighted inertias.
        history: Jacobian columns and either motion or prepared wrenches.
        environment: Row of the state and direction batch.
        i: Generalized velocity row for projection.
        j: Mass matrix column, or Nv for bias and Nv + 1 for gravity.
        forces_ready: Whether the selected column already holds local wrenches.

    Returns:
        Projected scalar Jet before applying the gravity sign.
    """
    total = J.constant(wp.float64(0.0))
    for k in range(history.shape[1]):
        y = history[environment, k, i]
        force = history[environment, k, j]
        if not forces_ready:
            force = _local_wrench(model, history, environment, k, j)
        total += wp.dot(y.w, force.w) + wp.dot(y.u, force.u)
    return total


@wp.kernel
def _primal_terms(
    models: Any,
    history: wp.array3d[SpatialVectorJet],
    inertia: wp.array3d[wp.float64],
    bias: wp.array2d[wp.float64],
    gravity: wp.array2d[wp.float64],
):
    """Project one primal mass matrix and force pair per state.

    Args:
        models: Shared or per-direction spatial rod data.
        history: Propagated columns shared with the directional projection.
        inertia: Mass matrices by state.
        bias: Convective forces by state.
        gravity: Gravity terms by state.

    Returns:
        None. Writes the lower triangle read by Cholesky and both force vectors.
    """
    state, i, j = wp.tid()
    n = bias.shape[1]
    if i < j and j < n:
        return
    row = state * (history.shape[0] // inertia.shape[0])
    model = model_at(models, row)
    value = project_entry(model, history, row, i, j)
    if j < n:
        inertia[state, i, j] = value.value
    elif j == n:
        bias[state, i] = value.value
    else:
        gravity[state, i] = -value.value


@wp.kernel
def project(
    models: Any,
    history: wp.array3d[SpatialVectorJet],
    inertia: wp.array3d[wp.float64],
    bias: wp.array2d[wp.float64],
    gravity: wp.array2d[wp.float64],
    dinertia: wp.array3d[wp.float64],
    dbias: wp.array2d[wp.float64],
    dgravity: wp.array2d[wp.float64],
):
    """Project inertia, convective wrench and signed gravity onto each column.

    Args:
        models: Weighted inertias and geometry.
        history: Body columns and prepared bias and gravity wrenches.
        inertia: Destination mass matrices.
        bias: Destination velocity bias vectors.
        gravity: Destination gravity vectors.
        dinertia: Directional mass matrices.
        dbias: Directional velocity bias vectors.
        dgravity: Directional gravity vectors.

    Returns:
        None. Writes each value and its directional derivative.
    """
    environment, i, j = wp.tid()
    model = model_at(models, environment)
    velocity_count = gravity.shape[1]
    if not bias:
        j = velocity_count + 1
    elif not inertia:
        j += velocity_count
    total = project_entry(model, history, environment, i, j, j >= velocity_count)
    write_projection(
        environment, i, j, total, inertia, bias, gravity, dinertia, dbias, dgravity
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


def model_data(recorder, parameters, *, derivative_method=DerivativeMethod.AUTODIFF):
    """Bind immutable topology and the current physical arrays.

    Args:
        recorder: Spatial dynamics recorder that owns the topology.
        parameters: Optional prepared physical operands.
        derivative_method: Rule for spatial velocity and acceleration bias.

    Returns:
        Rod descriptor with directions on physical operands.
    """
    m = SpatialRodJetData()
    m.floating, m.cells, m.points = recorder.floating, recorder.cells, recorder.points
    m.derivative_method = derivative_method_code(derivative_method)
    m.gravity, m.strain = recorder.gravity, recorder.strain
    arrays = recorder.arrays
    for name in SpatialRodJetData.vars:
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
    forces = 1 if action_only else 2
    record(
        propagate,
        batch * (n if action_only else n + 2),
        q,
        v,
        transforms,
        history,
        action_only,
    )
    if primal is not None:
        terms, solve = primal
        record(
            _primal_terms,
            (states, n, n + 2),
            history,
            terms.inertia,
            terms.bias,
            terms.gravity,
        )
        record(solve)
        record(_acceleration_wrench, (batch, history.shape[1]), history, action)
    else:
        if action is not None:
            record(
                _apply_inertia_action,
                (batch, history.shape[1]),
                history,
                action,
                not action_only,
            )
        record(_prepare_forces, (forces, batch, history.shape[1]), history, forces)
    record(
        project,
        (batch, n, 1 if primal is not None else outputs.columns),
        history,
        *outputs,
    )
    return history


for _stage in (
    cell_transforms,
    propagate,
    _apply_inertia_action,
    _acceleration_wrench,
    _primal_terms,
    _prepare_forces,
    project,
):
    wp.overload(_stage, {"models": SpatialRodJetData})
    wp.overload(_stage, {"models": wp.array[SpatialRodJetData]})

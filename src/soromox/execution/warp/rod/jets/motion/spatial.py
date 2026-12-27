"""Local SE(3) motion Jets for spatial dynamics and material sampling."""

from typing import Any

import warp as wp

from ....common.lie_algebra.jacobian_coefficients import (
    spatial_left_jacobian_coefficients,
    spatial_left_jacobian_derivatives,
    spatial_left_jacobian_second_derivatives,
)
from ....common.motion_subspace.se3 import motion_and_directions
from ....derivative_method import DERIVATIVE_METHOD_ANALYTICAL
from ..common import (
    J,
    RotationJacobianCoefficients,
    rotation_coefficient_jets,
    rotation_slope_jets,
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
def initial_column(
    model: Any,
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
def weighted_adjoint_powers(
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
    return add(vector, weighted_adjoint_powers(first, bracket(x, first), weights))


@wp.func
def _spatial_parts(vector: SpatialVectorJet):
    """Split a spatial Jet into its value and direction.

    Args:
        vector: Spatial quantity and its direction.

    Returns:
        Value and direction in angular, linear order.
    """
    return (
        wp.spatial_vectord(
            vector.w[0].value,
            vector.w[1].value,
            vector.w[2].value,
            vector.u[0].value,
            vector.u[1].value,
            vector.u[2].value,
        ),
        wp.spatial_vectord(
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
def _spatial_jet(value: wp.spatial_vectord, direction: wp.spatial_vectord):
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
        motion_and_directions(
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
def store_motion_map(
    x: SpatialVectorJet,
    xd: SpatialVectorJet,
    xdd: SpatialVectorJet,
    derivative_method: int,
    transforms: wp.array3d[SpatialVectorJet],
    environment: int,
    item: int,
    slot: int,
):
    """Store the shared SE(3) motion map for a joint, cell or direct point.

    Args:
        x: Integrated twist.
        xd: Integrated twist rate.
        xdd: Bias in the second time derivative of the twist.
        derivative_method: Local motion differentiation rule.
        transforms: Output maps in body coordinates.
        environment: State and direction row.
        item: Index of the local motion map.
        slot: Minus one for all columns, or the packed column to compute.

    Returns:
        Tangent weights used to transport the local basis columns.
    """
    inverse, tangent, rate = transport_weights(x, xd)
    if slot < 4:
        bias = SpatialVectorJet()
        if derivative_method == DERIVATIVE_METHOD_ANALYTICAL:
            motion, bias = local_motion_jets(
                x, xd, xdd, tangent, rate, slot < 0 or slot == 3
            )
        else:
            # The local velocity is J_r(x) xd. Differentiate its two brackets
            # and the coefficients separately to obtain the convective bias.
            first = bracket(x, xd)
            second = bracket(x, first)
            motion = add(xd, weighted_adjoint_powers(first, second, tangent))
            if slot < 0 or slot == 3:
                dfirst = bracket(x, xdd)
                dsecond = add(bracket(xd, first), bracket(x, dfirst))
                bias = add(
                    xdd,
                    add(
                        weighted_adjoint_powers(dfirst, dsecond, tangent),
                        weighted_adjoint_powers(first, second, rate),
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
    return tangent

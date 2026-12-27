"""Planar inertia actions for point and cell recurrences."""

from typing import Any

import warp as wp

from soromox.execution.warp.common.storage import _matrix_value, _vector_value

SPATIAL_DIM = 3


@wp.func
def _mass_vector_action(
    masses: wp.array2d[wp.float64],
    item: int,
    row: int,
    first: wp.array2d[wp.float64],
    second: wp.array2d[wp.float64],
    use_first: bool,
    base_row: int,
) -> wp.float64:
    """Apply diagonal or row-major full planar inertia to a stored vector.

    Args:
        masses: Weighted inertia rows, shaped ``(items, 3)`` for diagonal
            inertia or ``(items, 9)`` for full matrices in row-major order.
        item: Inertia row for the current quadrature or link-tip contribution.
        row: Planar component of the resulting vector, in angular-first order.
        first: First flattened planar-vector buffer.
        second: Second flattened planar-vector buffer.
        use_first: Whether to read from the first buffer.
        base_row: First flattened row of the stored three-component vector.

    Returns:
        The selected component of the weighted inertia-vector product.
    """
    if masses.shape[1] == SPATIAL_DIM:
        return masses[item, row] * _vector_value(
            first, second, use_first, base_row, row
        )
    value = wp.float64(0.0)
    for column in range(SPATIAL_DIM):
        value += masses[item, row * SPATIAL_DIM + column] * _vector_value(
            first, second, use_first, base_row, column
        )
    return value


@wp.func
def _mass_jacobian_action(
    masses: wp.array2d[wp.float64],
    item: int,
    row: int,
    first: wp.array2d[wp.float64],
    second: wp.array2d[wp.float64],
    use_first: bool,
    base_row: int,
    column: int,
) -> wp.float64:
    """Apply diagonal or full planar inertia to one Jacobian column.

    Args:
        masses: Weighted inertia rows, shaped ``(items, 3)`` for diagonal
            inertia or ``(items, 9)`` for full matrices in row-major order.
        item: Inertia row for the current quadrature or link-tip contribution.
        row: Planar row of the product, in angular-first order.
        first: First Jacobian buffer, with planar blocks stacked by row.
        second: Second Jacobian buffer, with planar blocks stacked by row.
        use_first: Whether to read from the first buffer.
        base_row: First row of the stored three-row Jacobian block.
        column: Generalized-velocity column of the Jacobian.

    Returns:
        The selected entry of the weighted inertia-Jacobian product.
    """
    if masses.shape[1] == SPATIAL_DIM:
        return masses[item, row] * _matrix_value(
            first, second, use_first, base_row, row, column
        )
    value = wp.float64(0.0)
    for k in range(SPATIAL_DIM):
        value += masses[item, row * SPATIAL_DIM + k] * _matrix_value(
            first, second, use_first, base_row, k, column
        )
    return value


@wp.func
def planar_mass_action(masses: wp.array2d[wp.float64], item: int, value: wp.vec3d):
    """Apply the weighted inertia of one sample.

    Args:
        masses: Rows of three diagonal or nine row-major entries.
        item: Row of the quadrature point or tip.
        value: Planar velocity or acceleration.

    Returns:
        Angular and linear components of the momentum or wrench.
    """
    result = wp.vec3d()
    for i in range(3):
        if masses.shape[1] == 3:
            result[i] = masses[item, i] * value[i]
        else:
            for j in range(3):
                result[i] += masses[item, 3 * i + j] * value[j]
    return result


@wp.func
def _sectional_row(masses: Any, item: int, row: int, value: Any):
    """Multiply a spatial inertia row by the Z rotation and XY translations."""
    start = 6 * row + 2
    return (
        masses[item, start] * value[0]
        + masses[item, start + 1] * value[1]
        + masses[item, start + 2] * value[2]
    )


@wp.func
def planar_sectional_components(masses: Any, item: int, value: Any):
    """Apply the planar block of a spatial inertia to ordinary vectors or Jets.

    Args:
        masses: Spatial diagonal (6) or full row-major (36) physical inertias.
        item: Index of the quadrature sample or tip.
        value: Planar motion in angular, x, y order.

    Returns:
        Momentum components for rotation about Z and translation along X and Y.
    """
    if masses.shape[1] == 6:
        return (
            masses[item, 2] * value[0],
            masses[item, 3] * value[1],
            masses[item, 4] * value[2],
        )
    return (
        _sectional_row(masses, item, 2, value),
        _sectional_row(masses, item, 3, value),
        _sectional_row(masses, item, 4, value),
    )


@wp.func
def planar_momentum_components(velocity: Any, momentum: Any):
    """Compute the convective wrench for ordinary vectors or vector Jets.

    Args:
        velocity: Planar body twist in angular, x, y order.
        momentum: Weighted momentum in the same frame.

    Returns:
        Moment and the two linear force components.
    """
    return (
        velocity[1] * momentum[2] - velocity[2] * momentum[1],
        -velocity[0] * momentum[2],
        velocity[0] * momentum[1],
    )


@wp.func
def planar_momentum_wrench(velocity: wp.vec3d, momentum: wp.vec3d):
    """Compute the planar velocity product in body coordinates.

    Args:
        velocity: Body twist in angular, x, y order.
        momentum: Weighted body momentum.

    Returns:
        The negative transpose of the twist bracket applied to momentum.
    """
    moment, x, y = planar_momentum_components(velocity, momentum)
    return wp.vec3d(moment, x, y)


@wp.func_grad(planar_momentum_wrench)
def planar_momentum_wrench_grad(
    velocity: wp.vec3d, momentum: wp.vec3d, adj_result: wp.vec3d
):
    """Apply the transpose of the planar velocity product derivative.

    Args:
        velocity: Body twist.
        momentum: Weighted body momentum.
        adj_result: Incoming wrench cotangent.

    Returns:
        None. Adds the twist and momentum cotangents to Warp's adjoints.
    """
    wp.adjoint[velocity] += wp.vec3d(
        adj_result[2] * momentum[1] - adj_result[1] * momentum[2],
        adj_result[0] * momentum[2],
        -adj_result[0] * momentum[1],
    )
    wp.adjoint[momentum] += wp.vec3d(
        wp.float64(0.0),
        adj_result[2] * velocity[0] - adj_result[0] * velocity[2],
        adj_result[0] * velocity[1] - adj_result[1] * velocity[0],
    )

# ruff: noqa: I001, UP018
"""Spatial vector and force helpers shared by SE(3) Warp kernels."""

from __future__ import annotations

from typing import Any

import warp as wp

from soromox.execution.warp.common.se3 import _ad_action
from soromox.execution.warp.common.spatial_inertia import _mass_vector_action
from soromox.execution.warp.common.storage import _vector_value

wp.set_module_options({"enable_backward": False})

SPATIAL_DIM = 6


@wp.func
def _load_spatial_vector(
    values: wp.array2d[wp.float64], item: int
) -> wp.spatial_vectord:
    """Load one six-vector from item-major storage.

    Args:
        values: Item-major spatial-vector storage.
        item: Item row to load.

    Returns:
        Six-dimensional spatial vector stored at ``item``.
    """

    return wp.spatial_vectord(
        values[item, 0],
        values[item, 1],
        values[item, 2],
        values[item, 3],
        values[item, 4],
        values[item, 5],
    )


@wp.func
def _load_spatial_vector3d(
    values: wp.array3d[wp.float64], environment: int, item: int
) -> wp.spatial_vectord:
    """Load one six-vector from batched item-major storage.

    Args:
        values: Batched item-major spatial-vector storage.
        environment: Batch row to load.
        item: Item row to load.

    Returns:
        Six-dimensional spatial vector stored at ``environment, item``.
    """

    return wp.spatial_vectord(
        values[environment, item, 0],
        values[environment, item, 1],
        values[environment, item, 2],
        values[environment, item, 3],
        values[environment, item, 4],
        values[environment, item, 5],
    )


@wp.func
def _store_spatial_vector(
    values: wp.array2d[wp.float64], item: int, value: wp.spatial_vectord
):
    """Store one six-vector in item-major storage.

    Args:
        values: Item-major spatial-vector storage.
        item: Item row to update.
        value: Six-dimensional spatial vector to store.

    Returns:
        None. ``values`` is updated in place.
    """

    for row in range(SPATIAL_DIM):
        values[item, row] = value[row]


@wp.func
def _flattened_matrix_action(
    matrix: wp.array2d[wp.float64], base_row: int, value: wp.spatial_vectord
) -> wp.spatial_vectord:
    """Apply one flattened six-by-six matrix to a spatial vector.

    Args:
        matrix: Row-flattened six-by-six matrices.
        base_row: First row of the matrix to apply.
        value: Spatial vector to transform.

    Returns:
        Matrix action on ``value``.
    """

    result = wp.spatial_vectord()
    for row in range(SPATIAL_DIM):
        for column in range(SPATIAL_DIM):
            result[row] += matrix[base_row + row, column] * value[column]
    return result


@wp.func
def _flattened_matrix_transpose_action(
    matrix: wp.array2d[wp.float64], base_row: int, value: wp.spatial_vectord
) -> wp.spatial_vectord:
    """Apply the transpose of one flattened six-by-six matrix.

    Args:
        matrix: Row-flattened six-by-six matrices.
        base_row: First row of the matrix to apply.
        value: Spatial vector to transform.

    Returns:
        Transposed matrix action on ``value``.
    """

    result = wp.spatial_vectord()
    for column in range(SPATIAL_DIM):
        for row in range(SPATIAL_DIM):
            result[column] += matrix[base_row + row, column] * value[row]
    return result


@wp.func
def _rotate_spatial_vector(
    rotation: wp.mat33d, x: wp.spatial_vectord
) -> wp.spatial_vectord:
    """Change the axes of the angular and linear parts at a common origin."""
    angular = rotation * wp.vec3d(x[0], x[1], x[2])
    linear = rotation * wp.vec3d(x[3], x[4], x[5])
    return wp.spatial_vectord(
        angular[0], angular[1], angular[2], linear[0], linear[1], linear[2]
    )


@wp.func
def _swap_halves(x: wp.spatial_vectord) -> wp.spatial_vectord:
    """Exchange the angular and linear parts to apply a transposed tangent."""
    return wp.spatial_vectord(x[3], x[4], x[5], x[0], x[1], x[2])


@wp.func
def _rotate_spatial_to_inertial(
    pose: wp.mat44d, value: wp.spatial_vectord
) -> wp.spatial_vectord:
    """Rotate a body-frame spatial vector into the inertial frame.

    Args:
        pose: Homogeneous pose whose rotation maps body to inertial coordinates.
        value: Body-frame spatial vector.

    Returns:
        Inertial-frame spatial vector.
    """

    result = wp.spatial_vectord()
    for row in range(SPATIAL_DIM):
        local_row = row if row < 3 else row - 3
        offset = 0 if row < 3 else 3
        for column in range(3):
            result[row] += pose[local_row, column] * value[offset + column]
    return result


@wp.func
def _rotate_spatial_from_inertial(
    pose: wp.mat44d, value: wp.spatial_vectord
) -> wp.spatial_vectord:
    """Rotate an inertial-frame spatial cotangent into the body frame.

    Args:
        pose: Homogeneous pose whose rotation maps body to inertial coordinates.
        value: Inertial-frame spatial cotangent.

    Returns:
        Body-frame spatial cotangent.
    """

    result = wp.spatial_vectord()
    for row in range(SPATIAL_DIM):
        local_row = row if row < 3 else row - 3
        offset = 0 if row < 3 else 3
        for column in range(3):
            result[row] += pose[column, local_row] * value[offset + column]
    return result


@wp.func
def spatial_momentum_components(omega: Any, linear: Any, moment: Any, force: Any):
    """Compute the convective wrench for ordinary vectors or vector Jets.

    Args:
        omega: Body angular velocity.
        linear: Body linear velocity.
        moment: Angular momentum in the same frame.
        force: Linear momentum in the same frame.

    Returns:
        Angular and linear components of the convective wrench.
    """
    return wp.cross(omega, moment) + wp.cross(linear, force), wp.cross(omega, force)


@wp.func
def _coadjoint_wrench(
    velocity_first: wp.array2d[wp.float64],
    velocity_second: wp.array2d[wp.float64],
    derivative_first: wp.array2d[wp.float64],
    derivative_second: wp.array2d[wp.float64],
    use_first: bool,
    base_row: int,
    masses: wp.array2d[wp.float64],
    quadrature: int,
) -> wp.spatial_vectord:
    """Combine inertial acceleration and coadjoint momentum terms.

    Args:
        velocity_first: First flattened spatial-velocity buffer.
        velocity_second: Second flattened spatial-velocity buffer.
        derivative_first: First flattened velocity-derivative buffer.
        derivative_second: Second flattened velocity-derivative buffer.
        use_first: Whether the first pair of buffers is active.
        base_row: First flattened row of the current spatial vector.
        masses: Packed diagonal or full weighted spatial inertias.
        quadrature: Row of ``masses`` used by the current item.

    Returns:
        Spatial wrench ``M @ eta_dot + ad(eta).T @ M @ eta``.
    """
    omega = wp.vec3d(
        _vector_value(velocity_first, velocity_second, use_first, base_row, 0),
        _vector_value(velocity_first, velocity_second, use_first, base_row, 1),
        _vector_value(velocity_first, velocity_second, use_first, base_row, 2),
    )
    linear_velocity = wp.vec3d(
        _vector_value(velocity_first, velocity_second, use_first, base_row, 3),
        _vector_value(velocity_first, velocity_second, use_first, base_row, 4),
        _vector_value(velocity_first, velocity_second, use_first, base_row, 5),
    )
    momentum = wp.spatial_vectord()
    acceleration = wp.spatial_vectord()
    for row in range(SPATIAL_DIM):
        momentum[row] = _mass_vector_action(
            masses,
            quadrature,
            row,
            velocity_first,
            velocity_second,
            use_first,
            base_row,
        )
        acceleration[row] = _mass_vector_action(
            masses,
            quadrature,
            row,
            derivative_first,
            derivative_second,
            use_first,
            base_row,
        )
    moment = wp.vec3d(momentum[0], momentum[1], momentum[2])
    force = wp.vec3d(momentum[3], momentum[4], momentum[5])
    angular, linear = spatial_momentum_components(omega, linear_velocity, moment, force)
    return acceleration + wp.spatial_vectord(
        angular[0], angular[1], angular[2], linear[0], linear[1], linear[2]
    )


@wp.func
def _diagonal_coadjoint_wrench(
    velocity_first: wp.array2d[wp.float64],
    velocity_second: wp.array2d[wp.float64],
    derivative_first: wp.array2d[wp.float64],
    derivative_second: wp.array2d[wp.float64],
    use_first: bool,
    base_row: int,
    masses: wp.array2d[wp.float64],
    quadrature: int,
) -> wp.spatial_vectord:
    """Combine inertial acceleration and coadjoint momentum terms.

    Args:
        velocity_first: First flattened spatial-velocity buffer.
        velocity_second: Second flattened spatial-velocity buffer.
        derivative_first: First flattened velocity-derivative buffer.
        derivative_second: Second flattened velocity-derivative buffer.
        use_first: Whether the first pair of buffers is active.
        base_row: First flattened row of the current spatial vector.
        masses: Diagonal spatial inertias for all quadrature items.
        quadrature: Row of ``masses`` used by the current item.

    Returns:
        Spatial wrench ``M @ eta_dot + ad(eta).T @ M @ eta``.
    """
    omega = wp.vec3d(
        _vector_value(velocity_first, velocity_second, use_first, base_row, 0),
        _vector_value(velocity_first, velocity_second, use_first, base_row, 1),
        _vector_value(velocity_first, velocity_second, use_first, base_row, 2),
    )
    linear_velocity = wp.vec3d(
        _vector_value(velocity_first, velocity_second, use_first, base_row, 3),
        _vector_value(velocity_first, velocity_second, use_first, base_row, 4),
        _vector_value(velocity_first, velocity_second, use_first, base_row, 5),
    )
    moment = wp.vec3d(
        masses[quadrature, 0] * omega[0],
        masses[quadrature, 1] * omega[1],
        masses[quadrature, 2] * omega[2],
    )
    force = wp.vec3d(
        masses[quadrature, 3] * linear_velocity[0],
        masses[quadrature, 4] * linear_velocity[1],
        masses[quadrature, 5] * linear_velocity[2],
    )
    angular, linear = spatial_momentum_components(omega, linear_velocity, moment, force)
    return wp.spatial_vectord(
        masses[quadrature, 0]
        * _vector_value(derivative_first, derivative_second, use_first, base_row, 0)
        + angular[0],
        masses[quadrature, 1]
        * _vector_value(derivative_first, derivative_second, use_first, base_row, 1)
        + angular[1],
        masses[quadrature, 2]
        * _vector_value(derivative_first, derivative_second, use_first, base_row, 2)
        + angular[2],
        masses[quadrature, 3]
        * _vector_value(derivative_first, derivative_second, use_first, base_row, 3)
        + linear[0],
        masses[quadrature, 4]
        * _vector_value(derivative_first, derivative_second, use_first, base_row, 4)
        + linear[1],
        masses[quadrature, 5]
        * _vector_value(derivative_first, derivative_second, use_first, base_row, 5)
        + linear[2],
    )


@wp.func
def _motion_action(
    matrix: wp.array2d[wp.float64], base: int, value: wp.spatial_vectord
) -> wp.spatial_vectord:
    """Apply a spatial motion transform using its repeated block structure.

    Args:
        matrix: Stacked six-row operators with blocks ``[R, 0; P, R]``.
            Accepts SE(3) adjoints and their time derivatives.
        base: First row of the selected operator in ``matrix``.
        value: Spatial motion vector in angular-then-linear order.

    Returns:
        The operator times ``value`` as a six-component vector.
    """
    result = wp.spatial_vectord()
    for row in range(3):
        for k in range(3):
            result[row] += matrix[base + row, k] * value[k]
            result[row + 3] += matrix[base + row + 3, k] * value[k]
            result[row + 3] += matrix[base + row, k] * value[k + 3]
    return result


@wp.func
def _force_action(
    matrix: wp.array2d[wp.float64], base: int, value: wp.spatial_vectord
) -> wp.spatial_vectord:
    """Apply the transpose of a spatial motion transform to a wrench.

    Args:
        matrix: Stacked six-row operators with blocks ``[R, 0; P, R]``.
            Accepts SE(3) adjoints and their time derivatives.
        base: First row of the selected operator in ``matrix``.
        value: Spatial wrench in moment-then-force order.

    Returns:
        The transposed operator times ``value``, preserving motion-force duality.
    """
    result = wp.spatial_vectord()
    for row in range(3):
        for k in range(3):
            result[row] += matrix[base + k, row] * value[k]
            result[row] += matrix[base + k + 3, row] * value[k + 3]
            result[row + 3] += matrix[base + k, row] * value[k + 3]
    return result


@wp.func
def _column_vector(
    values: wp.array2d[wp.float64], row: int, column: int
) -> wp.spatial_vectord:
    """Read a spatial vector from a column of a flattened workspace.

    Args:
        values: Two-dimensional array containing stacked spatial vectors.
        row: First of six consecutive rows to read.
        column: Column containing the requested vector.

    Returns:
        Six-component vector read from ``values[row:row + 6, column]``.
    """
    result = wp.spatial_vectord()
    for k in range(6):
        result[k] = values[row + k, column]
    return result


@wp.func
def momentum_wrench(
    velocity: wp.spatial_vectord, momentum: wp.spatial_vectord
) -> wp.spatial_vectord:
    """Compute the convective wrench from body velocity and momentum.

    Args:
        velocity: Six-vector of body angular and linear velocity.
        momentum: Six-vector of angular and linear momentum in the same frame.

    Returns:
        A ``wp.spatial_vectord`` holding the convective moment followed by the
        convective force, both expressed in the body frame.
    """
    omega = wp.vec3d(velocity[0], velocity[1], velocity[2])
    linear = wp.vec3d(velocity[3], velocity[4], velocity[5])
    angular_momentum = wp.vec3d(momentum[0], momentum[1], momentum[2])
    linear_momentum = wp.vec3d(momentum[3], momentum[4], momentum[5])
    moment, force = spatial_momentum_components(
        omega, linear, angular_momentum, linear_momentum
    )
    return wp.spatial_vectord(
        moment[0], moment[1], moment[2], force[0], force[1], force[2]
    )


@wp.func
def transport_joint_motion(
    adjoint: wp.array2d[wp.float64],
    adjoint_dot: wp.array2d[wp.float64],
    base: int,
    velocity: wp.spatial_vectord,
    bias: wp.spatial_vectord,
    relative_velocity: wp.spatial_vectord,
    tangent_dot: wp.spatial_vectord,
):
    """Propagate body velocity and convective acceleration through a joint.

    Args:
        adjoint: Stacked inverse motion adjoints.
        adjoint_dot: Time derivatives of the inverse motion adjoints.
        base: First row of the joint operator.
        velocity: Parent spatial velocity.
        bias: Parent convective acceleration.
        relative_velocity: Relative joint velocity in the parent frame.
        tangent_dot: Joint tangent derivative applied to the generalized velocity.

    Returns:
        Child spatial velocity and convective acceleration.
    """
    child_velocity = _motion_action(adjoint, base, velocity + relative_velocity)
    child_bias = _motion_action(adjoint, base, bias + tangent_dot) + _motion_action(
        adjoint_dot, base, velocity
    )
    return child_velocity, child_bias


@wp.func
def transport_cell_motion(
    adjoint: wp.array2d[wp.float64],
    base: int,
    velocity: wp.spatial_vectord,
    bias: wp.spatial_vectord,
    tangent_dot: wp.spatial_vectord,
    step_velocity: wp.spatial_vectord,
):
    """Propagate body velocity and convective acceleration through a Magnus cell.

    Args:
        adjoint: Stacked inverse motion adjoints.
        base: First row of the cell operator.
        velocity: Parent spatial velocity.
        bias: Parent convective acceleration.
        tangent_dot: Cell tangent derivative applied to the generalized velocity.
        step_velocity: Velocity of the Magnus step in the child frame.

    Returns:
        Child spatial velocity and convective acceleration.
    """
    transported = _motion_action(adjoint, base, velocity)
    # The cell evaluator already applied the inverse adjoint to the link velocity.
    child_velocity = transported + step_velocity
    child_bias = _motion_action(adjoint, base, bias + tangent_dot) - _ad_action(
        step_velocity, transported
    )
    return child_velocity, child_bias


@wp.func
def projection_indices(n: int, item: int):
    """Decode a column-major upper triangle followed by two force vectors.

    Args:
        n: Number of generalized velocities.
        item: Flat index of the output assigned to this thread.

    Returns:
        Row and column, with columns n and n + 1 for bias and gravity.
    """
    pairs = n * (n + 1) // 2
    row = int(0)
    column = int(0)
    if item < pairs:
        # Column-major triangular indexing from the output entry index.
        column = int(
            wp.sqrt(wp.float64(2.0) * wp.float64(item) + wp.float64(0.25))
            - wp.float64(0.5)
        )
        row = item - column * (column + 1) // 2
    else:
        row = (item - pairs) % n
        column = n + (item - pairs) // n
    return row, column

# ruff: noqa: I001, UP018
"""Shared floating-base root operators for continuum Warp kernels."""

from __future__ import annotations

import warp as wp

from soromox.execution.warp.common.rotations import (
    _quaternion_rotation_transpose_entry,
    _quaternion_rotation_matrix,
)

wp.set_module_options({"enable_backward": False})


@wp.func
def _root_rotation(base_pose: wp.array2d[wp.float64], environment: int) -> wp.mat33d:
    """Map world vectors into the floating base frame.

    Args:
        base_pose: Batched poses with a scalar-last quaternion followed by translation.
        environment: Index of the rod in the batch.

    Returns:
        World to base rotation for the selected pose.
    """
    return wp.transpose(_quaternion_rotation_matrix(base_pose, environment))


@wp.func
def _root_rotation_direction(
    q: wp.array2d[wp.float64], dq: wp.array2d[wp.float64], state: int, row: int
) -> wp.spatial_vectord:
    """Body angular variation of a normalized scalar-last quaternion.

    The imaginary part of 2 * inverse(q) * dq includes the derivative
    of normalization. At zero use the rotation helper's identity fallback.
    """
    xyz = wp.vec3d(q[state, 0], q[state, 1], q[state, 2])
    w = q[state, 3]
    norm_sq = wp.dot(xyz, xyz) + w * w
    result = wp.spatial_vectord()
    if norm_sq > wp.float64(0.0):
        dxyz = wp.vec3d(dq[row, 0], dq[row, 1], dq[row, 2])
        angle = (wp.float64(2.0) / norm_sq) * (
            w * dxyz - dq[row, 3] * xyz - wp.cross(xyz, dxyz)
        )
        for k in range(3):
            result[k] = angle[k]
    return result


@wp.func
def _root_jacobian_column(rotation: wp.mat33d, column: int) -> wp.spatial_vectord:
    """Return a column of the angular and linear velocity map diag(R.T, R.T).

    Args:
        rotation: Rotation mapping world vectors into the base frame.
        column: Generalized velocity index, with base velocities first.

    Returns:
        Six entries of the base velocity map, zero for an internal coordinate.
    """
    result = wp.spatial_vectord()
    if column < 3:
        for row in range(3):
            result[row] = rotation[row, column]
    elif column < 6:
        for row in range(3):
            result[row + 3] = rotation[row, column - 3]
    return result


@wp.func
def _root_motion(rotation: wp.mat33d, v: wp.array2d[wp.float64], environment: int):
    """Return the body velocity and the bias from the rotating base frame.

    Args:
        rotation: Rotation mapping world vectors into the base frame.
        v: Generalized velocities with world angular and linear velocities first.
        environment: Index of the rod in the batch.

    Returns:
        Body velocity and bias acceleration in angular then linear order.
    """
    omega = rotation * wp.vec3d(v[environment, 0], v[environment, 1], v[environment, 2])
    linear = rotation * wp.vec3d(
        v[environment, 3], v[environment, 4], v[environment, 5]
    )
    bias = -wp.cross(omega, linear)
    velocity = wp.spatial_vectord(
        omega[0], omega[1], omega[2], linear[0], linear[1], linear[2]
    )
    zero = wp.float64(0.0)
    return velocity, wp.spatial_vectord(zero, zero, zero, bias[0], bias[1], bias[2])


@wp.func
def _root_gravity(
    rotation: wp.mat33d, gravity: wp.array[wp.float64]
) -> wp.spatial_vectord:
    """Express both parts of the spatial gravity vector in the base frame.

    Args:
        rotation: Rotation mapping world vectors into the base frame.
        gravity: Spatial gravity vector in world coordinates, angular components first.

    Returns:
        Six gravity components expressed in the base frame.
    """
    angular = rotation * wp.vec3d(gravity[0], gravity[1], gravity[2])
    linear = rotation * wp.vec3d(gravity[3], gravity[4], gravity[5])
    return wp.spatial_vectord(
        angular[0], angular[1], angular[2], linear[0], linear[1], linear[2]
    )


@wp.func
def _spatial_root_jacobian_entry(
    base_pose: wp.array2d[wp.float64], environment: int, row: int, column: int
) -> wp.float64:
    """Return one root body-Jacobian entry for world-frame base velocity.

    Args:
        base_pose: Batched scalar-last quaternion poses with shape ``(E, 7)``.
        environment: Environment row in ``base_pose``.
        row: Requested spatial row.
        column: Requested base-velocity column.

    Returns:
        Entry of ``diag(R.T, R.T)`` in angular-first spatial ordering.
    """
    if row < 3 and column < 3:
        return _quaternion_rotation_transpose_entry(base_pose, environment, row, column)
    if row >= 3 and column >= 3:
        return _quaternion_rotation_transpose_entry(
            base_pose, environment, row - 3, column - 3
        )
    return wp.float64(0.0)


@wp.kernel(enable_backward=False)
def _prepend_zeros_kernel(
    values_internal: wp.array2d[wp.float64],
    prefix: int,
    values: wp.array2d[wp.float64],
):
    """Copy an internal generalized vector behind an exact zero prefix.

    Args:
        values_internal: Batched internal generalized vectors.
        prefix: Number of leading entries to set to zero.
        values: Caller-owned augmented generalized vectors.

    Returns:
        None. One entry in ``values`` is written per thread.
    """
    environment, column = wp.tid()
    value = wp.float64(0.0)
    if column >= prefix:
        value = values_internal[environment, column - prefix]
    values[environment, column] = value


def launch_prepend_zeros(
    values_internal: wp.array2d[wp.float64],
    prefix: int,
    values: wp.array2d[wp.float64],
):
    """Launch a specialized zero-prefix copy into caller-owned storage.

    Args:
        values_internal: Batched internal generalized vectors.
        prefix: Number of leading floating-base entries.
        values: Batched total generalized-vector output.

    Returns:
        None. ``values`` is updated in place.
    """
    wp.launch(
        _prepend_zeros_kernel,
        dim=values.shape,
        inputs=[values_internal, prefix],
        outputs=[values],
    )


__all__ = [
    "_spatial_root_jacobian_entry",
    "launch_prepend_zeros",
]

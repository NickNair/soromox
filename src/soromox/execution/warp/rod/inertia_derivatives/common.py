"""Shared layout checks for prepared inertial force derivatives."""

from ...common.buffers import _check_array, _require_forward_mode


def direction_rows(batch_size: int, directions: int) -> int:
    """Validate the launch dimensions before allocating the recurrence workspace.

    Args:
        batch_size: Number of independent states.
        directions: Number of directions per state.

    Returns:
        Total number of direction rows in state order.
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if type(directions) is not int or directions < 1:
        raise ValueError("directions must be a positive integer")
    return batch_size * directions


def check_arrays(q, v, a, dq, dv, da, outputs, *, state_shape, direction_shape, device):
    """Check inputs and outputs against the allocated workspace before launching.

    Args:
        q: Configurations.
        v: Velocities.
        a: Accelerations.
        dq: Configuration directions.
        dv: Velocity directions.
        da: Acceleration directions.
        outputs: Inertial force and its directional derivative.
        state_shape: One row per state.
        direction_shape: One row per state and direction.
        device: Warp device that owns the workspace.

    Returns:
        None. Rejects reverse recording and incompatible arrays.
    """
    _require_forward_mode()
    force, force_jvp = outputs
    for value in (q, v, a, force):
        _check_array(value, state_shape, device)
    for value in (dq, dv, da, force_jvp):
        _check_array(value, direction_shape, device)

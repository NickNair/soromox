"""Validated, reusable Warp launches for analytical inertial force derivatives."""

import warp as wp

from ...common.buffers import _check_array, _require_forward_mode


def direction_rows(batch_size: int, directions: int) -> int:
    """Validate launch dimensions before allocating workspace.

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


def _check_disjoint(outputs, inputs):
    """Reject overlapping byte ranges, including slices of a shared allocation.

    Args:
        outputs: Contiguous FP64 force and force direction buffers.
        inputs: Read-only FP64 buffers, which may share storage.

    Returns:
        None. Raises before either sweep can overwrite a live input.
    """
    for i, out in enumerate(outputs):
        if out.size == 0:
            continue
        for other in (*outputs[:i], *inputs):
            if (
                other is not None
                and other.size > 0
                and out.ptr < other.ptr + 8 * other.size
                and other.ptr < out.ptr + 8 * out.size
            ):
                raise ValueError(
                    "Inertial force outputs must not overlap inputs or each other"
                )


def prepare_launch(data, stages, device, batch_size, rows, nq, nv):
    """Bind a shared descriptor and record one command per recurrence stage.

    Args:
        data: Planar or spatial descriptor with geometry and workspace.
        stages: Ordered kernel and grid pairs.
        device: Device owning the descriptor arrays.
        batch_size: Number of states.
        rows: Total number of direction rows.
        nq: Configuration width.
        nv: Generalized velocity width.

    Returns:
        Callable writing force and its JVP into disjoint output buffers.
        Use separate prepared launches for concurrent calls.
    """
    # Fixed rigid rods have empty forces. Validate their buffers without
    # recording zero-sized launches, which Warp cannot replay.
    if nv == 0:
        stages = ()
    commands = [
        wp.launch(
            kernel,
            dim=dim,
            inputs=[data],
            device=device,
            record_cmd=True,
            # Match Jet launches so small batches spread over more CUDA blocks.
            block_dim=32 if device.is_cuda else None,
        )
        for kernel, dim in stages
    ]
    bound = None

    def launch(q, v, a, dq, dv, da, outputs):
        """Bind new arrays and replay the stages on the prepared device.

        Args:
            q: Configurations, one row per state.
            v: Velocities.
            a: Accelerations.
            dq: Configuration directions in state order.
            dv: Velocity directions.
            da: Acceleration directions.
            outputs: Force and force variation, disjoint from all inputs.

        Returns:
            None. Writes the supplied buffers.
        """
        nonlocal bound
        _require_forward_mode()
        force, force_jvp = outputs
        arrays = (q, v, a, dq, dv, da, force, force_jvp)
        if bound is None or any(x is not y for x, y in zip(arrays, bound, strict=True)):
            _check_array(q, (batch_size, nq), device)
            _check_array(dq, (rows, nq), device)
            for x in (v, a, force):
                _check_array(x, (batch_size, nv), device)
            for x in (dv, da, force_jvp):
                _check_array(x, (rows, nv), device)
            _check_disjoint((force, force_jvp), arrays[:6])
            data.q, data.v, data.a = q, v, a
            data.dq, data.dv, data.da = dq, dv, da
            data.force, data.force_jvp = force, force_jvp
            for command in commands:
                command.set_param_at_index(0, data)
            bound = arrays
        for command in commands:
            command.launch()

    return launch

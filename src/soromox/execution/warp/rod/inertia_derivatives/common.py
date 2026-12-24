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


@wp.kernel(enable_backward=False)
def _add_passive(
    passive: wp.array2d[wp.float64],
    dpassive: wp.array2d[wp.float64],
    force: wp.array2d[wp.float64],
    dforce: wp.array2d[wp.float64],
):
    """Add optional passive effort and its directions once per output row."""
    row, column = wp.tid()
    directions = dforce.shape[0] // force.shape[0]
    if passive and row % directions == 0:
        state = row // directions
        force[state, column] += passive[state, column]
    if dpassive:
        dforce[row, column] += dpassive[row, column]


class AnalyticalInverseDynamicsJVP:
    """Prepared state derivative with reusable outputs and optional passive effort."""

    def __init__(self, owner, directions):
        """Prepare a rod recurrence and the zero seeds shared across calls.

        Args:
            owner: Warp evaluator for a dense batch.
            directions: Seed rows per state.

        Returns:
            None. Allocates the force and direction buffers.
        """
        if owner.design_parameters is not None:
            raise NotImplementedError(
                "Analytical inverse dynamics does not support bound design parameters"
            )
        self.device = owner.device
        self.launch = owner._launches.inertial_force_and_jvp(
            owner.model, owner.batch_size, owner.device, directions=directions
        )
        rows = owner.batch_size * directions
        nq, nv = owner.model.num_coordinates, owner.model.num_velocities
        self.outputs = (
            wp.empty((owner.batch_size, nv), dtype=wp.float64, device=self.device),
            wp.empty((rows, nv), dtype=wp.float64, device=self.device),
        )
        self.zero_v = wp.zeros_like(self.outputs[1])
        self.zero_q = (
            self.zero_v
            if nq == nv
            else wp.zeros((rows, nq), dtype=wp.float64, device=self.device)
        )

    def __call__(
        self,
        q,
        v,
        a,
        *,
        dq=None,
        dv=None,
        da=None,
        passive_force=None,
        dpassive_force=None,
        parameters=None,
        dparameters=None,
    ):
        """Evaluate inertial effort and its JVP with fixed physical inputs.

        Args:
            q: Configurations, including any base pose.
            v: Velocities, including any base twist in world axes.
            a: Prescribed accelerations.
            dq: Configuration directions, zero if omitted.
            dv: Velocity directions, zero if omitted.
            da: Acceleration directions, zero if omitted.
            passive_force: Optional additional effort per state.
            dpassive_force: Optional effort directions.
            parameters: Unsupported physical operands.
            dparameters: Unsupported physical directions.

        Returns:
            Reusable force and direction arrays overwritten on the next call.
        """
        if parameters is not None or dparameters is not None:
            raise NotImplementedError(
                "Analytical inverse dynamics does not support physical parameters or directions"
            )
        if passive_force is not None or dpassive_force is not None:
            for x, out in zip(
                (passive_force, dpassive_force), self.outputs, strict=True
            ):
                if x is not None:
                    _check_array(x, out.shape, self.device)
            _check_disjoint(self.outputs, (passive_force, dpassive_force))
        self.launch(
            q,
            v,
            a,
            self.zero_q if dq is None else dq,
            self.zero_v if dv is None else dv,
            self.zero_v if da is None else da,
            self.outputs,
        )
        if passive_force is not None or dpassive_force is not None:
            wp.launch(
                _add_passive,
                self.outputs[1].shape,
                inputs=[passive_force, dpassive_force],
                outputs=list(self.outputs),
                device=self.device,
            )
        return self.outputs

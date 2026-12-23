"""Prepared reverse derivatives for dense batches of planar and spatial rods."""

import warp as wp

from ..common.buffers import _check_array, _require_forward_mode
from ..common.recorded import RecordedGraph


@wp.kernel(enable_backward=False)
def repeat_state(values: wp.array2d[wp.float64], output: wp.array2d[wp.float64]):
    """Expand a state into independent differentiable rows before recording.

    Args:
        values: Input configurations or velocities, one row per state.
        output: Destination with one row per state and reverse direction.

    Returns:
        None. Writes consecutive copies of each input row.
    """
    row, i = wp.tid()
    output[row, i] = values[row // (output.shape[0] // values.shape[0]), i]


class DynamicsVJP:
    """Replay dynamics with independent output seeds for each state.

    Each graph owns its workspaces and seed buffers. Full dynamics and force
    evaluations share the input buffers, so calls must run in sequence.
    """

    def __init__(self, record, q_shape, v_shape, rows, device, *, refresh=None):
        """Bind the state storage shared by both recording modes.

        Args:
            record: Dense dynamics recording method for the expanded batch.
            q_shape: Configuration shape before broadcasting.
            v_shape: Velocity shape before broadcasting.
            rows: Total number of state and direction pairs.
            device: Warp device for the inputs and recordings.
            refresh: Optional reusable physical operands for state derivatives.

        Returns:
            None. The first call for each output selection records its graph.
        """
        self._refresh = refresh
        self._parameters = None
        self._record = record
        self._q_shape = q_shape
        self._v_shape = v_shape
        self._device = device
        self._inputs = tuple(
            wp.empty((rows, width), dtype=wp.float64, device=device, requires_grad=True)
            for _, width in (q_shape, v_shape)
        )
        self._broadcasts = ()
        if rows > q_shape[0]:
            self._broadcasts = tuple(
                wp.launch(
                    repeat_state, buf.shape, [None, buf], device=device, record_cmd=True
                )
                for buf in self._inputs
            )
        self._graphs = {}

    def _record_graph(self, include_inertia):
        """Record the dynamics and bind persistent output seeds.

        Args:
            include_inertia: Whether to differentiate the mass matrix as well
                as the bias and gravity forces.

        Returns:
            A graph and its seed buffers in inertia, bias, gravity order.
                The inertia buffer is None for force derivatives alone.
        """
        with wp.Tape() as tape:
            terms = self._record(
                *self._inputs,
                include_inertia=include_inertia,
                parameters=self._parameters,
            )
        outputs = (terms.inertia, terms.bias, terms.gravity)
        grads = {
            output: wp.zeros_like(output, requires_grad=False)
            for output in outputs
            if output is not None
        }
        graph = RecordedGraph(tape, grads=grads)
        return graph, tuple(grads.get(output) for output in outputs)

    def __call__(self, q, v, *, inertia=None, bias=None, gravity=None):
        """Apply one or more reverse directions to each state.

        Args:
            q: Configuration rows (E, Nq).
            v: Generalized velocity rows (E, Nv).
            inertia: Optional mass matrix seeds (E * directions, Nv, Nv).
            bias: Optional velocity bias seeds (E * directions, Nv).
            gravity: Optional gravity seeds (E * directions, Nv).

        Returns:
            Fresh configuration and velocity gradients grouped by state,
            then direction.
        """
        _require_forward_mode()
        device = self._device
        _check_array(q, self._q_shape, device)
        _check_array(v, self._v_shape, device)
        if inertia is None and bias is None and gravity is None:
            raise ValueError("Supply at least one output seed")
        include_inertia = inertia is not None
        rows, n = self._inputs[1].shape
        if include_inertia:
            _check_array(inertia, (rows, n, n), device)
        for seed in (bias, gravity):
            if seed is not None:
                _check_array(seed, (rows, n), device)
        if include_inertia not in self._graphs and device.is_capturing:
            raise RuntimeError("Warm up the requested VJP before graph capture")

        if self._broadcasts:
            for command, state in zip(self._broadcasts, (q, v), strict=True):
                command.set_param_at_index(0, state)
                command.launch()
        else:
            wp.copy(self._inputs[0], q)
            wp.copy(self._inputs[1], v)

        if self._refresh is not None:
            count = rows // self._q_shape[0]
            self._parameters = [p for p in self._refresh() for _ in range(count)]
        if include_inertia not in self._graphs:
            self._graphs[include_inertia] = self._record_graph(include_inertia)
        graph, buffers = self._graphs[include_inertia]
        for buf, seed in zip(buffers, (inertia, bias, gravity), strict=True):
            if buf is None:
                continue
            if seed is None:
                buf.zero_()
            else:
                wp.copy(buf, seed)
        graph.launch()
        # A subsequent replay clears the graph's private input gradients.
        return wp.clone(self._inputs[0].grad), wp.clone(self._inputs[1].grad)

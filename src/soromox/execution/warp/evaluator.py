"""Prepared Warp operations for individual rods and batches."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import warp as wp
from numpy.typing import ArrayLike

from ..types import KinematicsOperation
from .common.buffers import _check_array, _require_forward_mode, array, material_points
from .common.recorded import RecordedGraph, RecordedViews
from .gvs import prepared_launches as gvs_launches
from .gvs import recording as gvs_recording
from .gvs.packed_launches import PackedGVSLaunches
from .pcs import planar, planar_jets
from .pcs import prepared_launches as pcs_launches
from .pcs import recording as pcs_recording
from .recording.dynamics import (
    DenseDynamicsBatch,
    RecordedDynamics,
    RecordedDynamicsBatch,
)
from .recording.kinematics import DenseKinematicsBatch, RecordedKinematicsBatch
from .rod.jets import DynamicsJVP, RodJetParameters, repeat_state
from .rod.samples import launch_kinematics_jvp

if TYPE_CHECKING:
    from .gvs.operands import GVSOperandSource
    from .gvs.parameters import PreparedGVSParameters
    from .pcs.operands import PCSOperandSource

    _Model = GVSOperandSource | PCSOperandSource
    _Rows = wp.array | Sequence[wp.array]


@dataclass(frozen=True, slots=True)
class DynamicsTerms:
    """Generalized inertia, velocity bias and gravity, including base velocities.

    Attributes:
        inertia: Mass matrices shaped (E, Nv, Nv), or None when omitted.
        bias: Velocity bias forces shaped (E, Nv).
        gravity: Gravity terms shaped (E, Nv).
    """

    inertia: wp.array | None
    bias: wp.array
    gravity: wp.array
    _history: _KinematicsHistory | None = field(default=None, repr=False)
    _index: int = field(default=0, repr=False)


class Kinematics(NamedTuple):
    """Sample arrays in the world frame. Unrequested fields are None.

    Attributes:
        poses: Planar poses (E, S, 3) or spatial transforms (E, S, 4, 4).
        inertial_jacobians: Inertial Jacobians (E, S, 3 or 6, Nv).
    """

    poses: wp.array | None
    inertial_jacobians: wp.array | None


class _KinematicsHistory(NamedTuple):
    """State retained by one dynamics recording for subsequent material sampling.

    Attributes:
        owner: Evaluator that recorded the dynamics.
        tape: Warp tape containing the recording.
        launch_index: Index of the final dynamics launch on the tape.
        launch: Launch object used to detect a reset of the tape.
        q: Configuration inputs in model coordinates, in the caller's batch layout.
        q_rows: Configuration rows used by the spatial sampler after any base conversion.
        parameters: Physical parameter bindings in model order.
        nodes: Retained segment data for planar or spatial sampling.
    """

    owner: WarpEvaluator
    tape: wp.Tape
    launch_index: int
    launch: object
    q: _Rows
    q_rows: Sequence
    parameters: tuple
    nodes: list | tuple

    @staticmethod
    def from_results(owner: WarpEvaluator, dynamics) -> _KinematicsHistory:
        """Check the owner, tape and row order before sampling node data.

        Args:
            owner: Evaluator that prepared the sample operation.
            dynamics: Dense result or one result per model.

        Returns:
            The shared history of this dynamics call.

        Raises:
            ValueError: If results are missing, reordered or from a different recording.
        """
        if owner._rods:
            if not isinstance(dynamics, Sequence) or len(dynamics) != owner.batch_size:
                raise ValueError("Expected one dynamics result per model")
            results = dynamics
        else:
            if not isinstance(dynamics, DynamicsTerms):
                raise ValueError("Expected a single dense dynamics result")
            results = (dynamics,)
        history = results[0]._history
        if history is None or history.owner is not owner:
            raise ValueError(
                "Expected dynamics recorded with retain_kinematics=True on this evaluator"
            )
        # A reset can reuse both the tape and the index, but not the launch object.
        launches = history.tape.launches
        if (
            history.tape is not wp._src.context.runtime.tape
            or history.launch_index >= len(launches)
            or launches[history.launch_index] is not history.launch
        ):
            raise ValueError("Expected dynamics from the same active tape")
        if owner._rods and any(
            result._history is not history or result._index != index
            for index, result in enumerate(results)
        ):
            raise ValueError("Expected results from one recording in model order")
        return history


class WarpEvaluator:
    """Prepare native Warp operations for one model or an ordered group of rods.

    Use contiguous FP64 arrays on the selected device. Each row describes one
    rod. Configurations have `Nq` entries and velocities have `Nv` entries,
    including the floating base when present.

    Reuse prepared operations across steps. Overlapping launches on different
    streams require separate workspaces. Warm up before CUDA graph capture and
    keep arrays and operations alive through replay.
    """

    def __init__(
        self, model: _Model, *, device: wp.DeviceLike = None, batch_size: int = 1
    ) -> None:
        """Bind a model to a dense batch on a Warp device.

        Args:
            model: PlanarPCS, PCS or GVS model.
            device: Warp device or alias. Defaults to Warp's current device.
            batch_size: Positive number of rows sharing this model.

        Returns:
            None. Individual operations allocate their workspaces at preparation.
        """
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self._is_gvs = hasattr(model, "_supports_warp_strain")
        if self._is_gvs:
            if not model._supports_warp_strain:
                raise NotImplementedError(
                    "GVS strain requires a native Warp implementation"
                )
            self._launches = gvs_launches
            self._recording = gvs_recording
        elif hasattr(model, "active_strain_indices"):
            self._launches = pcs_launches
            self._recording = pcs_recording
        else:
            raise TypeError("Expected PlanarPCS, PCS or GVS")
        self.model = model
        self.device = wp.get_device(device)
        self.batch_size = batch_size
        self._rods = None
        self._packed = False

    @classmethod
    def from_models(
        cls, models: Sequence[_Model], *, device: wp.DeviceLike = None
    ) -> WarpEvaluator:
        """Prepare a group with one input row and one result per rod.

        Args:
            models: A sequence of PCS models or a sequence of GVS models.
                Use one row per model and supply arrays in model order.
            device: Common Warp device or alias.

        Returns:
            Evaluator for ordered sequences, allowing unequal sizes and bases.
        """
        models = tuple(models)
        if not models:
            raise ValueError("Provide at least one rod")
        group = cls(models[0], device=device)
        # Repeated references share their model constants and recording setup.
        rods = {}
        for model in models:
            if id(model) not in rods:
                rods[id(model)] = cls(model, device=group.device)
        group._rods = tuple(rods[id(model)] for model in models)
        if any(r._launches is not group._launches for r in group._rods):
            raise ValueError("Group PCS and GVS models separately")
        group.batch_size = len(models)
        group._packed = group._is_gvs
        return group

    @property
    def supports_recording(self) -> bool:
        """Report whether the selected model family supports native dynamics AD.

        Returns:
            True for PlanarPCS, PCS and GVS.
        """
        return True

    @cached_property
    def _planar_recording(self):
        """Prepare native planar recursion for dense fixed or floating rods.

        Returns:
            A shared planar recorder or None for the spatial batch schedule.
        """
        if self._rods or self._is_gvs or not self.model.is_planar:
            return None
        return pcs_recording.PlanarRecording(self.model, self.device)

    @cached_property
    def _recorders(self) -> tuple[RecordedDynamics, ...]:
        """Prepare the shared spatial operand bindings once.

        Returns:
            Single-rod evaluators in batch order.
        """
        if self._rods:
            return tuple(r._recorders[0] for r in self._rods)
        recorder = self._recording.dynamics(self.model, self.device)
        return (recorder,) * self.batch_size

    def prepare_dynamics_terms(self) -> DynamicsEvaluator:
        """Prepare inertia, velocity bias and gravity evaluation.

        Returns:
            Operation with reusable forward workspace and optional recording.
        """
        return DynamicsEvaluator(self)

    def prepare_kinematics(
        self,
        *,
        material_points: ArrayLike | Sequence[ArrayLike] | None = None,
        num_samples: int | None = None,
        outputs: KinematicsOperation = "both",
    ) -> KinematicsEvaluator:
        """Prepare fixed material samples or runtime distances.

        Args:
            material_points: Reference distances in meters. For `from_models`,
                pass one vector per model. Each point follows its segment as
                the length changes during differentiation.
            num_samples: Count of runtime distances per rod instead of fixed points.
            outputs: Select `"pose"`, `"jacobian"` or `"both"`. Unrequested
                fields in the result are `None`.

        Returns:
            Operation for forward launches and material point recordings.
        """
        if outputs not in ("pose", "jacobian", "both"):
            raise ValueError("Expected pose, jacobian or both")
        if (material_points is None) == (num_samples is None):
            raise ValueError("Specify exactly one of material_points or num_samples")
        return KinematicsEvaluator(self, material_points, num_samples, outputs)


def _bind_group(owner, group, rows, operation=None):
    """Bind one packed GVS command sequence outside graph capture.

    Args:
        owner: Group evaluator.
        group: Existing prepared sequence or None on first use.
        rows: Input and output arrays in model order.
        operation: Requested samples, or None for dynamics.

    Returns:
        Commands retaining the bound arrays.
    """
    if owner.device.is_capturing:
        raise RuntimeError(
            "Warm up the group with the same arrays before graph capture"
        )
    if group is None:
        group = PackedGVSLaunches(
            [r.model for r in owner._rods], owner.device, operation
        )
    group.bind(*rows)
    return group


class DynamicsEvaluator:
    """Prepared native dynamics operation."""

    def __init__(self, owner: WarpEvaluator, *, packed=False) -> None:
        """Allocate a reusable forward pipeline.

        Args:
            owner: Parent WarpEvaluator.
            packed: Only prepare the row layout for a packed launch.

        Returns:
            None. Recording layouts are cached on first use.
        """
        self.owner = owner
        self._batches = {}
        if owner._rods:
            self._children = [
                DynamicsEvaluator(r, packed=owner._packed) for r in owner._rods
            ]
            self._group = None
            return
        model, n = owner.model, owner.batch_size
        self._q = (n, model.num_coordinates)
        self._v = (n, model.num_velocities)
        self._matrix = (*self._v, model.num_velocities)
        self._planar_base = model.is_planar and model.floating_base
        if not packed:
            self._launch = owner._launches.dynamics(model, n, owner.device)

    @cached_property
    def _input_views(self):
        """Prepare row bindings on the first dense recording.

        Returns:
            Layouts for the configuration and velocity arrays.
        """
        count = self.owner.batch_size
        return tuple(
            RecordedViews(
                range(0, count * width, width),
                [(1, width)] * count,
                device=self.owner.device,
            )
            for width in (
                (self._q[1] + 4, self._v[1] + 3)
                if self._planar_base
                else (self._q[1], self._v[1])
            )
        )

    @property
    def supports_recording(self) -> bool:
        """Report whether the prepared dynamics can run on a tape.

        Returns:
            True for PlanarPCS, PCS and GVS.
        """
        return self.owner.supports_recording

    def allocate_outputs(self) -> DynamicsTerms | list[DynamicsTerms]:
        """Allocate reusable dynamics buffers.

        Returns:
            DynamicsTerms for a dense input or a list in model order.
        """
        if self.owner._rods:
            return [c.allocate_outputs() for c in self._children]
        return DynamicsTerms(
            *(
                wp.empty(shape, dtype=wp.float64, device=self.owner.device)
                for shape in (self._matrix, self._v, self._v)
            )
        )

    def _direction_rows(self, directions):
        """Check that each direction has a homogeneous state row."""
        _require_forward_mode()
        if self.owner._rods:
            raise NotImplementedError("Prepared directions require a dense batch")
        if type(directions) is not int or directions < 1:
            raise ValueError("directions must be a positive integer")
        return self.owner.batch_size * directions

    def prepare_jvp(
        self, *, directions: int = 1, include_inertia: bool = True
    ) -> DynamicsJVP:
        """Prepare reusable dynamics and tangent storage for PlanarPCS, PCS or GVS.

        Args:
            directions: Consecutive seed rows per state. Use smaller batches of
                directions to bound memory when constructing large Jacobians.
            include_inertia: Allocate and project the mass matrix and its tangent.

        Returns:
            A callable like jvp with reusable results. For E states and D
            directions, state arrays have E rows, seeds and results have E*D.
            Use separate plans for overlapping calls.
        """
        rows = self._direction_rows(directions)
        n = self._v[1]
        device = self.owner.device
        results = tuple(
            DynamicsTerms(
                wp.empty((rows, n, n), dtype=wp.float64, device=device)
                if include_inertia
                else None,
                wp.empty((rows, n), dtype=wp.float64, device=device),
                wp.empty((rows, n), dtype=wp.float64, device=device),
            )
            for _ in range(2)
        )
        if self.owner.model.is_planar:
            return planar_jets.PlanarJVP(
                self.owner._planar_recording, self._q, self._v, results
            )
        return DynamicsJVP(self.owner._recorders[0], self._q, self._v, results)

    def prepare_vjp(self, *, directions: int = 1):
        """Prepare independent reverse directions for state derivatives.

        The first call records a graph for the requested outputs. Later calls
        replay it with fresh states and seeds. Calls without an inertia seed
        use a separate graph that skips the mass matrix and chain Jacobians.
        Warm up each required case before CUDA capture. Use separate plans
        for overlapping calls.

        Args:
            directions: Number of output seeds per state. Each row gets its own
                recording storage. Limit directions to fit available memory.

        Returns:
            A callable accepting q, v and optional inertia, bias and gravity
            keyword seeds. Returns fresh configuration and velocity gradients
            ordered by state row then direction. Use record() for physical
            parameters or custom tape composition.
        """
        rows = self._direction_rows(directions)
        device = self.owner.device
        inputs = tuple(
            wp.empty((rows, width), dtype=wp.float64, device=device, requires_grad=True)
            for _, width in (self._q, self._v)
        )
        dense = self
        broadcasts = ()
        if directions > 1:
            # Expand states into fixed graph inputs without allocating an
            # ordinary forward workspace for the extra rows.
            dense = DynamicsEvaluator(
                WarpEvaluator(self.owner.model, device=device, batch_size=rows),
                packed=True,
            )
            broadcasts = tuple(
                wp.launch(
                    repeat_state, buf.shape, [None, buf], device=device, record_cmd=True
                )
                for buf in inputs
            )
        graphs = {}

        def vjp(q, v, *, inertia=None, bias=None, gravity=None):
            """Apply output cotangents to the dynamics at the supplied states."""
            _require_forward_mode()
            _check_array(q, self._q, device)
            _check_array(v, self._v, device)
            if inertia is None and bias is None and gravity is None:
                raise ValueError("Supply at least one output seed")
            include_inertia = inertia is not None
            seeds = (inertia, bias, gravity) if include_inertia else (bias, gravity)
            n = self._v[1]
            if include_inertia:
                _check_array(inertia, (rows, n, n), device)
            for seed in (bias, gravity):
                if seed is not None:
                    _check_array(seed, (rows, n), device)
            if include_inertia not in graphs and device.is_capturing:
                raise RuntimeError("Warm up the requested VJP before graph capture")
            if broadcasts:
                for cmd, x in zip(broadcasts, (q, v), strict=True):
                    cmd.set_param_at_index(0, x)
                    cmd.launch()
            else:
                wp.copy(inputs[0], q)
                wp.copy(inputs[1], v)
            if include_inertia not in graphs:
                graphs[include_inertia] = dense._vjp_graph(inputs, include_inertia)
            graph = graphs[include_inertia]
            for buf, seed in zip(graph.grads.values(), seeds, strict=True):
                if seed is None:
                    buf.zero_()
                else:
                    wp.copy(buf, seed)
            graph.launch()
            # A subsequent replay clears the graph's private input gradients.
            return wp.clone(inputs[0].grad), wp.clone(inputs[1].grad)

        return vjp

    def _vjp_graph(self, inputs, include_inertia):
        """Bind a dense recording to persistent state and output seed buffers."""
        with wp.Tape() as tape:
            terms = self.record(*inputs, include_inertia=include_inertia)
        outputs = (terms.bias, terms.gravity)
        if include_inertia:
            outputs = (terms.inertia, *outputs)
        return RecordedGraph(
            tape, grads={x: wp.zeros_like(x, requires_grad=False) for x in outputs}
        )

    def jvp(
        self,
        q: _Rows,
        v: _Rows,
        dq: _Rows,
        dv: _Rows,
        *,
        parameters: RodJetParameters
        | PreparedGVSParameters
        | Sequence[RodJetParameters | PreparedGVSParameters | None]
        | None = None,
    ) -> (
        tuple[DynamicsTerms, DynamicsTerms]
        | tuple[list[DynamicsTerms], list[DynamicsTerms]]
    ):
        """Evaluate dynamics and their directional derivatives with jets.

        Args:
            q: Dense FP64 configurations or a list of one-row arrays.
            v: Generalized velocities with the same batch layout.
            dq: Direction in configuration coordinates, including quaternion entries.
            dv: Direction in generalized velocities.
            parameters: RodJetParameters for spatial PCS or GVS, or GVS operands
                from prepare() or prepare_jvp(),
                one entry per rod for a group.

        Returns:
            Pair of fresh DynamicsTerms (values, directions), or two ordered
            lists for heterogeneous models. No gradient storage is needed.

        Raises:
            ValueError: If input layouts are incompatible with the model.
            NotImplementedError: For physical parameter seeds on PlanarPCS.
            RuntimeError: If a Warp tape is active.
        """
        _require_forward_mode()
        if self.owner._rods:
            params = [None] * len(self._children) if parameters is None else parameters
            results = [
                child.jvp(qi, vi, dqi, dvi, parameters=p)
                for child, qi, vi, dqi, dvi, p in zip(
                    self._children, q, v, dq, dv, params, strict=True
                )
            ]
            return [r[0] for r in results], [r[1] for r in results]
        return self.prepare_jvp()(q, v, dq, dv, parameters=parameters)

    def launch(
        self,
        q: _Rows,
        v: _Rows,
        outputs: DynamicsTerms | Sequence[DynamicsTerms],
    ) -> None:
        """Write dynamics terms using the reusable forward workspace.

        Args:
            q: Generalized configurations (E, Nq) or ordered one-row arrays.
            v: Generalized velocities (E, Nv) or ordered one-row arrays.
            outputs: Buffers matching allocate_outputs().

        Returns:
            None. Enqueues work on the current stream of the bound device.
        """
        _require_forward_mode()
        if self.owner._packed:
            rows = (tuple(q), tuple(v), tuple(outputs))
            if self._group is None or self._group.binding != rows:
                device = self.owner.device
                for child, q_row, v_row, out in zip(self._children, *rows, strict=True):
                    _check_array(q_row, child._q, device)
                    _check_array(v_row, child._v, device)
                    _check_array(out.inertia, child._matrix, device)
                    _check_array(out.bias, child._v, device)
                    _check_array(out.gravity, child._v, device)
                self._group = _bind_group(self.owner, self._group, rows)
            self._group.launch()
            return
        if self.owner._rods:
            for child, q_row, v_row, out in zip(
                self._children, q, v, outputs, strict=True
            ):
                child.launch(q_row, v_row, out)
            return
        device = self.owner.device
        _check_array(q, self._q, device)
        _check_array(v, self._v, device)
        _check_array(outputs.inertia, self._matrix, device)
        _check_array(outputs.bias, self._v, device)
        _check_array(outputs.gravity, self._v, device)
        buffers = (outputs.inertia, outputs.bias, outputs.gravity)
        if wp.get_device() is device:
            self._launch(q, v, buffers)
        else:
            with wp.ScopedDevice(device):
                self._launch(q, v, buffers)

    def _record_state(self, q, v):
        """Validate the public state and convert a planar floating base if present.

        Args:
            q: Configuration array in the model coordinates.
            v: Velocity array in the model coordinates.

        Returns:
            Validated configurations and velocities for the spatial recording.
        """
        _check_array(q, self._q, self.owner.device)
        _check_array(v, self._v, self.owner.device)
        return planar.launch_planar_lift_base(q, v) if self._planar_base else (q, v)

    def _record_terms(self, terms, history, index=0):
        """Return recorded results in the model's velocity coordinates.

        Args:
            terms: Recorded inertia, velocity bias and gravity arrays.
            history: Retained spatial nodes or None when sampling is disabled.
            index: Rod index in the batch history.

        Returns:
            Dynamics terms and their associated history in model coordinates.
        """
        if self._planar_base:
            terms = planar.launch_planar_project_terms(*terms)
        return DynamicsTerms(*terms, history, index)

    def record(
        self,
        q: _Rows,
        v: _Rows,
        *,
        parameters: PreparedGVSParameters
        | Sequence[PreparedGVSParameters | None]
        | None = None,
        retain_kinematics: bool = False,
        include_inertia: bool = True,
    ) -> DynamicsTerms | list[DynamicsTerms]:
        """Record dynamics on the active Warp tape.

        Each call owns its workspace. Keep the inputs unchanged until the
        backward pass finishes.

        Args:
            q: Generalized configurations (E, Nq) or ordered one-row arrays.
            v: Generalized velocities (E, Nv) or ordered one-row arrays.
            parameters: For GVS only. A shared bundle for a dense batch or one entry per model
                for `from_models`. Use `None` for the original model parameters.
            retain_kinematics: Save node states for `record_from()`.
            include_inertia: Set to False for dense force derivatives without
                sampling. The returned inertia is then None.

        Returns:
            Fresh DynamicsTerms or a list in model order.
        """
        owner = self.owner
        tape = wp._src.context.runtime.tape
        if tape is None:
            raise RuntimeError("record requires an active wp.Tape")
        n = owner.batch_size
        params = (
            tuple(parameters)
            if owner._rods and parameters is not None
            else (parameters,) * n
        )
        if not owner._is_gvs and any(p is not None for p in params):
            raise ValueError("Physical parameter recording requires GVS")
        if not include_inertia and (owner._rods or retain_kinematics):
            raise ValueError("Force recordings require a dense batch without samples")
        if owner._rods:
            q = tuple(q)
        if owner._planar_recording is not None:
            _check_array(q, self._q, owner.device)
            _check_array(v, self._v, owner.device)
            results = owner._planar_recording.record(
                q,
                v,
                retain_kinematics=retain_kinematics,
                include_inertia=include_inertia,
            )
            q_rows = ()
        else:
            results, q_rows = self._record_spatial(
                q, v, params, retain_kinematics, include_inertia
            )
        history = None
        if retain_kinematics:
            nodes = [row[3:] for row in results] if owner._rods else results[1]
            history = _KinematicsHistory(
                owner,
                tape,
                len(tape.launches) - 1,
                tape.launches[-1],
                q,
                q_rows,
                params,
                nodes,
            )
        if owner._rods:
            return [
                self._children[i]._record_terms(
                    tuple(a.array() for a in r[:3]), history, i
                )
                for i, r in enumerate(results)
            ]
        terms, _ = results
        return DynamicsTerms(*terms, history)

    def _record_spatial(self, q, v, params, retain_kinematics, include_inertia):
        """Bind the shared spatial recording schedule for dense or grouped rods.

        Args:
            q: Dense spatial configurations or per-model configurations.
            v: Dense spatial velocities or per-model velocities.
            params: Per-rod physical parameter bindings.
            retain_kinematics: Save node data for sampling on this tape.
            include_inertia: Retain the Jacobian and mass matrix columns.

        Returns:
            Recorded dynamics results and the row views used by the spatial sampler.
        """
        owner = self.owner
        n = owner.batch_size
        if owner._rods:
            if owner._is_gvs:
                q_rows, v_rows = q, tuple(v)
            else:
                states = [
                    child._record_state(qi, vi)
                    for child, qi, vi in zip(self._children, q, v, strict=True)
                ]
                q_rows, v_rows = zip(*states, strict=True)
        else:
            q, v = self._record_state(q, v)
            if n == 1:
                q_rows, v_rows = (q,), (v,)
            else:
                q_views, v_views = self._input_views
                q_rows = q_views.bind(q, references=True)
                v_rows = v_views.bind(v, references=True)
        key = (retain_kinematics, include_inertia)
        if key not in self._batches:
            batch_type = RecordedDynamicsBatch if owner._rods else DenseDynamicsBatch
            self._batches[key] = batch_type(
                owner._recorders,
                retain_kinematics=retain_kinematics,
                include_inertia=include_inertia,
            )
        batch = self._batches[key]
        results = batch.evaluate(
            q_rows, v_rows, parameters=params, output_references=True
        )
        return results, q_rows


class KinematicsEvaluator:
    """Prepared pose and inertial Jacobian operation."""

    def __init__(
        self,
        owner: WarpEvaluator,
        points: ArrayLike | Sequence[ArrayLike] | None,
        count: int | None,
        operation: KinematicsOperation,
        *,
        packed=False,
    ) -> None:
        """Prepare the requested sample topology.

        Args:
            owner: Parent WarpEvaluator.
            points: Fixed reference distances or None.
            count: Number of runtime samples or None.
            operation: Pose, Jacobian or both.
            packed: Only prepare the row layout for a packed launch.

        Returns:
            None. Allocates reusable forward workspaces.
        """
        self.owner = owner
        self._operation = operation
        self._points = points
        if owner._rods:
            self._group = None
            sets = [None] * owner.batch_size if points is None else points
            self._children = [
                KinematicsEvaluator(r, p, count, operation, packed=owner._packed)
                for r, p in zip(owner._rods, sets, strict=True)
            ]
            return
        model, n, device = owner.model, owner.batch_size, owner.device
        self._s = None
        if points is not None:
            lengths = model.segment_lengths if owner._is_gvs else model.L
            points = material_points(points, np.sum(np.asarray(lengths)))
            self._points = points
            count = len(points)
            self._s = array(np.broadcast_to(points, (n, count)), device)
        if type(count) is not int or count < 1:
            raise ValueError("num_samples must be a positive integer")
        is_planar = model.is_planar
        self._q = (n, model.num_coordinates)
        self._samples = (n, count)
        self._poses = (n, count, 3) if is_planar else (n, count, 4, 4)
        self._jac = (n, count, 3 if is_planar else 6, model.num_velocities)
        if not packed:
            self._launch = owner._launches.kinematics(
                model, n, device, count, operation
            )

    def jvp(
        self,
        q: _Rows,
        dq: _Rows,
        *,
        parameters: RodJetParameters
        | PreparedGVSParameters
        | Sequence[RodJetParameters | PreparedGVSParameters | None]
        | None = None,
    ) -> tuple[Kinematics, Kinematics] | tuple[list[Kinematics], list[Kinematics]]:
        """Return sampled poses and geometric Jacobians and their variations.

        Args:
            q: FP64 configurations or an ordered list of one-row arrays.
            dq: Directions in configuration coordinates, with the same layout.
            parameters: RodJetParameters for spatial PCS or GVS, or GVS operands
                from prepare() or prepare_jvp(),
                one entry per rod for a group.

        Returns:
            Pair of Kinematics or pair of lists in model order. Requires
            fixed material points and the 'both' output mode.

        Raises:
            ValueError: If input layouts are incompatible with the model.
            NotImplementedError: If the sample configuration is unsupported.
            RuntimeError: If a Warp tape is active.
        """
        _require_forward_mode()
        if self.owner._rods:
            params = [None] * len(self._children) if parameters is None else parameters
            results = [
                c.jvp(x, dx, parameters=p)
                for c, x, dx, p in zip(self._children, q, dq, params, strict=True)
            ]
            return [r[0] for r in results], [r[1] for r in results]
        if self._points is None or self._operation != "both":
            raise NotImplementedError(
                "Jet samples require poses and Jacobians at fixed points"
            )
        for x in (q, dq):
            _check_array(x, self._q, self.owner.device)
        outputs, tangents = self.allocate_outputs(), self.allocate_outputs()
        if self.owner.model.is_planar:
            planar_jets.launch_samples(
                self.owner._planar_recording,
                self._planar_locations,
                q,
                dq,
                outputs,
                tangents,
                parameters,
            )
        else:
            launch_kinematics_jvp(
                self._sampler.evaluators[0], q, dq, outputs, tangents, parameters
            )
        return outputs, tangents

    def allocate_outputs(self) -> Kinematics | list[Kinematics]:
        """Allocate only the requested public sample arrays.

        Returns:
            Kinematics or a list of Kinematics in model order.
        """
        if self.owner._rods:
            return [c.allocate_outputs() for c in self._children]
        device = self.owner.device
        return Kinematics(
            None
            if self._operation == "jacobian"
            else wp.empty(self._poses, dtype=wp.float64, device=device),
            None
            if self._operation == "pose"
            else wp.empty(self._jac, dtype=wp.float64, device=device),
        )

    def launch(
        self,
        q: _Rows,
        outputs: Kinematics | Sequence[Kinematics],
        *,
        s: _Rows | None = None,
    ) -> None:
        """Write poses and/or inertial Jacobians at the selected samples.

        Args:
            q: Generalized configurations (E, Nq) or one row per model.
            outputs: Buffers matching allocate_outputs().
            s: Distances (E, S) in meters, required only for runtime samples.

        Returns:
            None. Writes the requested outputs on the current stream.
        """
        _require_forward_mode()
        if self.owner._packed:
            if self._points is not None and s is not None:
                raise ValueError("Material points are already specified")
            distances = tuple(c._s for c in self._children) if s is None else tuple(s)
            rows = (tuple(q), distances, tuple(outputs))
            if self._group is None or self._group.binding != rows:
                device = self.owner.device
                for child, q_row, points, out in zip(
                    self._children, *rows, strict=True
                ):
                    _check_array(q_row, child._q, device)
                    _check_array(points, child._samples, device)
                    if self._operation != "jacobian":
                        _check_array(out.poses, child._poses, device)
                    if self._operation != "pose":
                        _check_array(out.inertial_jacobians, child._jac, device)
                self._group = _bind_group(
                    self.owner, self._group, rows, self._operation
                )
            self._group.launch()
            return
        if self.owner._rods:
            samples = [None] * len(self._children) if s is None else s
            for child, q_row, out, distances in zip(
                self._children, q, outputs, samples, strict=True
            ):
                child.launch(q_row, out, s=distances)
            return
        device = self.owner.device
        _check_array(q, self._q, device)
        if self._s is not None:
            if s is not None:
                raise ValueError("Material points are already specified")
            s = self._s
        else:
            _check_array(s, self._samples, device)
        if self._operation != "jacobian":
            _check_array(outputs.poses, self._poses, device)
        if self._operation != "pose":
            _check_array(outputs.inertial_jacobians, self._jac, device)
        if self._operation == "both":
            buffers = outputs
        elif self._operation == "pose":
            buffers = (outputs.poses,)
        else:
            buffers = (outputs.inertial_jacobians,)
        if wp.get_device() is device:
            self._launch(q, s, buffers)
        else:
            with wp.ScopedDevice(device):
                self._launch(q, s, buffers)

    @property
    def supports_recording(self) -> bool:
        """Report support for sampling saved node states.

        Returns:
            True for fixed material points.
        """
        return self.owner.supports_recording and self._points is not None

    @cached_property
    def _sampler(self):
        """Prepare the matching recorded sample layout.

        Returns:
            Spatial batch sampler sharing its parent's recording operands.
        """
        owner = self.owner
        if owner._rods:
            samplers = [
                owner._recording.kinematics(child.owner.model, child._points, recorder)
                for child, recorder in zip(
                    self._children, owner._recorders, strict=True
                )
            ]
            return RecordedKinematicsBatch(
                samplers, pose_only=self._operation == "pose"
            )
        sampler = owner._recording.kinematics(
            owner.model, self._points, owner._recorders[0]
        )
        return DenseKinematicsBatch(
            [sampler] * owner.batch_size, pose_only=self._operation == "pose"
        )

    @cached_property
    def _planar_locations(self):
        """Locate the fixed samples on the reference centerline.

        Returns:
            Device arrays of segment indices and distances from each entrance.
        """
        return self.owner._planar_recording.locations(self._points)

    def record_from(
        self, dynamics: DynamicsTerms | Sequence[DynamicsTerms]
    ) -> Kinematics | list[Kinematics]:
        """Sample a state on the same active tape as the dynamics call.

        The samples use the configuration and physical parameters saved by
        `record`. For a group of rods, pass all results in their original order.

        Args:
            dynamics: Result of record(..., retain_kinematics=True) from this evaluator.

        Returns:
            Recorded Kinematics or a list in model order.
        """
        if not self.supports_recording:
            raise NotImplementedError("Recording requires fixed material points")
        history = _KinematicsHistory.from_results(self.owner, dynamics)
        if self.owner._planar_recording is not None:
            return self._selected_outputs(
                *self.owner._planar_recording.sample(
                    history.nodes,
                    self._planar_locations,
                    pose_only=self._operation == "pose",
                )
            )
        samples = self._sampler.evaluate(
            history.q_rows, history.nodes, parameters=history.parameters
        )
        if self.owner._rods:
            return [
                child._recorded_outputs(q, *row)
                for child, q, row in zip(
                    self._children, history.q, samples, strict=True
                )
            ]
        return self._recorded_outputs(history.q, *samples)

    @cached_property
    def _angles(self):
        """Cache the unwrapped angle map for planar material samples.

        Returns:
            Curvature coefficients and yaw offsets, or None for floating bases.
        """
        return planar.planar_angle_map(
            self.owner.model, self._points, self.owner.device
        )

    def _recorded_outputs(self, q, poses, jacobians=None):
        """Convert spatial samples to the model's public pose and Jacobian format.

        Args:
            q: Configuration inputs in model coordinates.
            poses: Recorded spatial transforms.
            jacobians: Recorded spatial inertial Jacobians or None for poses alone.

        Returns:
            Requested pose and Jacobian arrays in model coordinates.
        """
        if self.owner.model.is_planar:
            poses, jacobians = planar.launch_planar_project_samples(
                q, self._angles, self.owner.model.global_eps, poses, jacobians
            )
        return self._selected_outputs(poses, jacobians)

    def _selected_outputs(self, poses, jacobians) -> Kinematics:
        """Select the outputs requested when preparing this operation.

        Args:
            poses: Recorded world poses.
            jacobians: Recorded inertial Jacobians.

        Returns:
            Sample arrays with each unrequested field set to `None`.
        """
        return Kinematics(
            poses if self._operation != "jacobian" else None,
            jacobians if self._operation != "pose" else None,
        )

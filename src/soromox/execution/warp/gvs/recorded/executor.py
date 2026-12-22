"""Bind GVS threadlike actuation for native tape recording."""

import math

import numpy as np
import warp as wp

from soromox.execution.warp.common.buffers import _check_array, _require_forward_mode
from soromox.execution.warp.common.recorded import (
    RecordedLayout,
    RecordedSchedule,
    recorded_placeholder,
)
from soromox.execution.warp.gvs.strain_parameterization import native_strain_data
from soromox.execution.warp.rod.jets import physical_operand, seeded

from .actuation import _KERNELS as _ACTUATION_KERNELS
from .actuation import _RecordedThreadlikeData, _threadlike_jvp


class DifferentiableGVSThreadlike:
    """Native Warp derivatives for built-in linear threadlike routing and direct effort.

    Construct from ``GVSThreadlikeOperands`` outside a Tape. A recorded evaluation
    retains its strain and quadrature contributions until the Tape is reset.
    """

    def __init__(self, operands, *, device="cpu", floating=False):
        """Prepare linear threadlike routing constants and retained buffer shapes.

        Construct outside the Tape; numerical evaluation and differentiation use
        Warp only.

        Args:
            operands (GVSThreadlikeOperands): GVSThreadlikeOperands for built-in linear routing and direct
                effort.
            device (str | wp.Device): Warp device or alias for constants and evaluation.
            floating (bool): Whether configurations start with seven floating-base coordinates.

        Returns:
            result (None): Copies model constants and caches a single-rod packed schedule.
        """
        self.device = wp.get_device(device)
        self.offset = 7 if floating else 0
        names = (
            "link_local_to_global",
            "link_global_to_local",
            "link_basis",
            "reference_strain",
            "physical_points",
            "integration_weights",
            "segment_lengths",
            "normalized_points",
        )
        routing_names = (
            "intercepts",
            "slopes",
            "start_segments",
            "end_segments",
            "coordinate_scales",
        )
        for source, fields in ((operands, names), (operands.routing, routing_names)):
            for name in fields:
                value = np.asarray(getattr(source, name))
                setattr(
                    self,
                    name,
                    wp.array(
                        value,
                        dtype=wp.int32 if value.dtype.kind in "iu" else wp.float64,
                        device=self.device,
                    ),
                )

        self.field = native_strain_data(
            operands.strain_parameterization, device=self.device, requires_grad=True
        )
        self.field.mapping = wp.array(
            np.asarray(operands.link_local_to_global) + self.offset,
            dtype=wp.int32,
            device=self.device,
        )
        self.field.global_coordinates = 1
        self.eps = wp.array([operands.global_eps], dtype=wp.float64, device=self.device)

        segments, points = self.physical_points.shape
        coordinates, paths = (
            self.link_global_to_local.shape[1],
            self.coordinate_scales.shape[0],
        )
        self.shapes = {
            "strain": (1, segments, points, 6),
            "parts": (segments * points, self.link_basis.shape[3], paths),
            "force": (1, coordinates),
        }
        self._batch = DifferentiableGVSThreadlikeBatch([self])

    def evaluate(self, q, u, *, parameters=None):
        """Evaluate threadlike generalized force with native Warp gradients.

        Record on a Warp Tape and keep inputs unchanged until backward. The
        evaluation retains its strain and quadrature contributions.

        Args:
            q (wp.array): FP64 configuration array (1, num_coordinates) on the evaluator device.
            u (wp.array): FP64 direct-effort commands (1, num_actuators), in model actuator order.
            parameters (PreparedRodParameters | None): Prepared RodDesignParameters bundle supplying current bases,
                physical points and weights, or None for authored operands.

        Returns:
            result (wp.array): Fresh FP64 array (1, num_internal_dofs); floating-base force
                entries are omitted.

        Raises:
            ValueError: If input shapes, precision or devices differ from the evaluator
                contract.
        """
        return self._batch.evaluate([q], [u], parameters=[parameters])[0]

    def jvp(
        self, q: wp.array, u: wp.array, dq: wp.array, du: wp.array, *, parameters=None
    ) -> tuple[wp.array, wp.array]:
        """Evaluate threadlike generalized force and one directional derivative.

        Args:
            q (wp.array): FP64 configuration row including the optional base.
            u (wp.array): FP64 command row in model actuator order.
            dq (wp.array): Configuration direction matching q.
            du (wp.array): Command direction matching u.
            parameters (PreparedRodParameters | None): Physical operands from
                prepare() or prepare_jvp(). Defaults to the authored model.

        Returns:
            result (tuple[wp.array, wp.array]): Fresh force and derivative rows
                of shape (1, num_internal_dofs), excluding the base.

        Raises:
            ValueError: If a buffer has an incompatible layout or device.
            RuntimeError: If a Warp tape is active.
        """
        _require_forward_mode()
        shape = self.shapes["force"]
        for values in (q, dq):
            _check_array(values, (1, self.offset + shape[1]), self.device)
        for values in (u, du):
            _check_array(values, (1, self.coordinate_scales.shape[0]), self.device)
        internal_q = seeded(q, dq)
        if self.offset:
            internal_q = internal_q[:, self.offset :]
        force = wp.empty(shape, dtype=wp.float64, device=self.device)
        d_force = wp.empty_like(force)
        wp.launch(
            _threadlike_jvp,
            dim=shape[1],
            inputs=[
                self._routing_frame(),
                internal_q,
                seeded(u, du),
                seeded(
                    physical_operand(
                        parameters, "segment_lengths", self.segment_lengths
                    )
                ),
                seeded(physical_operand(parameters, "link_basis", self.link_basis)),
                seeded(
                    physical_operand(
                        parameters, "physical_points", self.physical_points
                    )
                ),
                seeded(
                    physical_operand(
                        parameters, "integration_weights", self.integration_weights
                    )
                ),
            ],
            outputs=[force, d_force],
            device=self.device,
        )
        return force, d_force

    def _routing_frame(self):
        """Bind the geometry shared by recorded and directional evaluations.

        Returns:
            result (_RecordedThreadlikeData): Routing constants and coordinate maps.
        """
        data = _RecordedThreadlikeData()
        data.offset = self.offset
        data.field, data.points = self.field, self.normalized_points
        data.local_mapping, data.global_mapping = (
            self.link_local_to_global,
            self.link_global_to_local,
        )
        data.reference, data.intercepts, data.slopes = (
            self.reference_strain,
            self.intercepts,
            self.slopes,
        )
        data.starts, data.ends, data.scales, data.eps = (
            self.start_segments,
            self.end_segments,
            self.coordinate_scales,
            self.eps,
        )
        return data

    def _frame(self, q, u, physical, arena):
        """Build prototype actuation bindings for a cached heterogeneous layout.

        Args:
            q (wp.array): Placeholder one-row configuration.
            u (wp.array): Placeholder one-row actuation commands.
            physical (tuple[wp.array, ...]): Placeholder basis, physical points and integration weights.
            arena (RecordedArena): Prototype storage for strain, contributions and force.

        Returns:
            result (_RecordedThreadlikeData): Prototype descriptor; no numerical stage runs.
        """
        data = self._routing_frame()
        data.q, data.u = q, u
        data.basis, data.physical, data.weights, data.lengths = physical
        for name, shape in self.shapes.items():
            setattr(data, name, arena.empty(shape))
        return data


class DifferentiableGVSThreadlikeBatch:
    """Record heterogeneous routing, coordinate counts, and physical parameters together."""

    def __init__(self, evaluators):
        """Cache a packed actuation schedule across heterogeneous rods.

        Args:
            evaluators (Sequence[DifferentiableGVSThreadlike]): Nonempty sequence of threadlike evaluators on one device;
                routing and coordinate counts may differ.

        Returns:
            result (None): Stores ordered evaluators, work maps and total workspace size.

        Raises:
            ValueError: If the sequence is empty or evaluator devices differ.
        """
        self.evaluators = tuple(evaluators)
        if not self.evaluators:
            raise ValueError("Provide at least one threadlike evaluator")
        self.device = self.evaluators[0].device
        if any(e.device != self.device for e in self.evaluators):
            raise ValueError("All evaluators must use the same device")
        counts = [
            tuple(math.prod(shape) for shape in e.shapes.values())
            for e in self.evaluators
        ]
        self.schedule = RecordedSchedule(
            _RecordedThreadlikeData,
            _ACTUATION_KERNELS,
            counts,
            [e.shapes.values() for e in self.evaluators],
            device=self.device,
        )

        self.parameter_names = (
            "link_basis",
            "physical_points",
            "integration_weights",
            "segment_lengths",
        )
        self.defaults = [
            tuple(getattr(e, name) for name in self.parameter_names)
            for e in self.evaluators
        ]
        arena = self.schedule.arena()
        inputs, frames = [], []
        for e, defaults in zip(self.evaluators, self.defaults, strict=True):
            q = wp.empty(
                (1, e.offset + e.link_global_to_local.shape[1]),
                dtype=wp.float64,
                device=self.device,
            )
            u = wp.empty(
                (1, e.coordinate_scales.shape[0]), dtype=wp.float64, device=self.device
            )
            physical = [recorded_placeholder(value) for value in defaults]
            inputs.extend((q, u, *physical))
            frames.append(e._frame(q, u, physical, arena))
        self.layout = RecordedLayout(frames, inputs, arena, ("force",))

    def evaluate(self, q, u, *, parameters=None):
        """Evaluate heterogeneous threadlike forces in shared recorded launches.

        Args:
            q (Sequence[wp.array]): One-row configuration arrays in evaluator order.
            u (Sequence[wp.array]): One-row command arrays in evaluator order.
            parameters (Sequence[PreparedRodParameters | None] | None): Prepared per-rod bundles or None entries; None for the
                sequence uses authored operands.

        Returns:
            result (list[wp.array]): List of FP64 internal-force arrays, each shaped (1, that
                rod's internal DOFs), in evaluator order.

        Raises:
            ValueError: If sequence lengths or input array contracts do not match
                evaluators.
        """
        parameters = [None] * len(self.evaluators) if parameters is None else parameters
        inputs = []
        for qi, ui, p, defaults in zip(q, u, parameters, self.defaults, strict=True):
            physical = defaults if p is None else p.bindings(self.parameter_names)
            inputs.extend((qi, ui, *physical))
        descriptors, outputs = self.layout.bind(inputs)
        self.schedule.launch_descriptors(descriptors)
        return [row[0] for row in outputs]

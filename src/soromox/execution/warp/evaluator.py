"""Prepared Warp operations for individual rods and batches."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import cached_property
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import warp as wp
from numpy.typing import ArrayLike

from ..types import KinematicsOperation
from .common.buffers import _check_array, _require_forward_mode, array, material_points
from .common.recorded import RecordedViews
from .derivative_method import DerivativeMethod
from .design import PreparedRodParameters
from .design.directions import (
    ConfigurationJVP,
    PhysicalDirections,
    bind_designs,
    direction_count,
)
from .design.jacobian import prepare_material_jacobian
from .design.material import MaterialResponseEvaluator
from .gvs import prepared_launches as gvs_launches
from .gvs import recording as gvs_recording
from .gvs.packed_launches import PackedGVSLaunches
from .gvs.planar import PlanarGVS
from .outputs import DynamicsTerms, Kinematics, MaterialOperators
from .pcs import prepared_launches as pcs_launches
from .pcs import recording as pcs_recording
from .recording.dynamics import (
    DenseDynamicsBatch,
    RecordedDynamics,
    RecordedDynamicsBatch,
)
from .recording.kinematics import DenseKinematicsBatch, RecordedKinematicsBatch
from .recording.vjp import DynamicsVJP
from .rod import forward_dynamics, inverse_dynamics
from .rod.jets import prepare_dynamics_jvp
from .rod.jets.inertia import InertiaActionJVP, KineticEnergyJVP
from .rod.jets.samples.planar_cells import PlanarCellSampleJVP
from .rod.jets.samples.planar_points import PlanarPointSampleJVP
from .rod.jets.samples.spatial_cells import SpatialCellSampleJVP
from .rod.jets.samples.spatial_points import SpatialPointSampleJVP

if TYPE_CHECKING:
    from .gvs.operands import GVSOperandSource
    from .pcs.operands import PCSOperandSource

    _Model = GVSOperandSource | PCSOperandSource | PlanarGVS
    _Rows = wp.array | Sequence[wp.array]
    _DesignParameters = (
        PreparedRodParameters | Sequence[PreparedRodParameters | None] | None
    )
    _DesignDirections = _DesignParameters | Sequence[_DesignParameters]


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


def _resolve_world_parameters(parameters, count):
    """Normalize shared and independently prepared physical values.

    Args:
        parameters: Shared bundle or one bundle per world.
        count: Number of state rows.

    Returns:
        One validated physical binding per world.
    """
    rows = (
        tuple(parameters) if isinstance(parameters, Sequence) else (parameters,) * count
    )
    if len(rows) != count:
        raise ValueError("Expected one design per world")
    for p in rows:
        if p is not None and (
            not isinstance(p, PreparedRodParameters)
            or p.segment_lengths.dtype != wp.float64
        ):
            raise ValueError("Expected FP64 PreparedRodParameters from evaluate()")
    return rows


class WarpEvaluator:
    """Prepare native Warp operations for one model or an ordered group of rods.

    Use contiguous FP64 arrays on the selected device. Each row describes one
    rod. Configurations have `Nq` entries and velocities have `Nv` entries,
    including the floating base when present. With a moving base, planar rods
    prepend yaw, x and y to the configuration and three components to the
    velocity. Spatial rods prepend a quaternion (x, y, z, w) and XYZ position
    to the configuration and six twist components to the velocity.

    For a dense batch of E states and D directions per state, direction
    arrays have E * D rows. The D rows for each state are consecutive.
    For a group of different rods, supply one array per rod in model order.

    Pass ``PlanarGVS(model)`` to evaluate an XY view of a spatial GVS rod.
    The view validates the plane and defines the coordinate layout before
    the evaluator prepares device arrays.

    Reuse prepared operations across steps. Overlapping launches on different
    streams require separate workspaces. Warm up before CUDA graph capture and
    keep arrays and operations alive through replay.
    """

    def __init__(
        self,
        model: _Model,
        *,
        device: wp.DeviceLike = None,
        batch_size: int = 1,
        design_parameters=None,
    ) -> None:
        """Bind a model to a dense batch on a Warp device.

        Args:
            model: PlanarPCS, PCS, PlanarGVS or GVS model.
            device: Warp device or alias. Defaults to Warp's current device.
            batch_size: Positive number of rows sharing this model.
            design_parameters (RodDesignParameters | RodDesignParametersBatch | Sequence | None):
                A shared design or one design per world. Use None for model defaults.

        Returns:
            None. Individual operations allocate their workspaces at preparation.
        """
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self._planar_gvs = isinstance(model, PlanarGVS)
        self._is_gvs = self._planar_gvs or hasattr(model, "_supports_warp_strain")
        if self._is_gvs:
            if not self._planar_gvs and not model._supports_warp_strain:
                raise NotImplementedError(
                    "GVS strain requires a native Warp implementation"
                )
            self._recording = gvs_recording
        elif hasattr(model, "active_strain_indices"):
            self._recording = pcs_recording
        else:
            raise TypeError("Expected PlanarPCS, PCS, PlanarGVS or GVS")
        self.model = model
        self.device = wp.get_device(device)
        self.batch_size = batch_size
        self.design_parameters = bind_designs(
            design_parameters, [model] * batch_size, self.device
        )
        self._rods = None
        self._packed = False
        self._requires_separate_evaluation = False

    @classmethod
    def from_models(
        cls,
        models: Sequence[_Model],
        *,
        device: wp.DeviceLike = None,
        design_parameters=None,
    ) -> WarpEvaluator:
        """Prepare a group with one input row and one result per rod.

        Args:
            models: An ordered sequence of PlanarPCS, PCS, PlanarGVS or GVS models.
                Use one row per model and supply arrays in model order.
            device: Common Warp device or alias.
            design_parameters (RodDesignParameters | RodDesignParametersBatch | Sequence | None):
                Designs in model order. Use None for model defaults.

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
        group._requires_separate_evaluation = any(
            r.model.is_planar or r._is_gvs != group._is_gvs for r in group._rods
        )
        group.batch_size = len(models)
        group._packed = group._is_gvs and not group._requires_separate_evaluation
        group.design_parameters = bind_designs(design_parameters, models, group.device)
        return group

    @property
    def supports_recording(self) -> bool:
        """Report whether the selected model family supports native dynamics AD.

        Returns:
            True for PCS in both geometries and for spatial GVS.
        """
        return (
            all(child.supports_recording for child in self._rods)
            if self._rods
            else not self._planar_gvs
        )

    @cached_property
    def _cell_grid(self):
        """Prepare one grid per GVS evaluator.

        Returns:
            The cell grid shared by dynamics, sampling and derivative plans.
        """
        return gvs_launches.cell_grid(self.model, self.device)

    @cached_property
    def _point_grid(self):
        """Prepare the PCS quadrature grid once per evaluator.

        Returns:
            Device arrays shared by forward dynamics and derivative plans.
        """
        return pcs_launches.point_grid(self.model, self.device)

    @cached_property
    def _planar_recording(self):
        """Bind a planar point or cell recurrence for either base type.

        Returns:
            A shared planar recorder or None for the spatial batch schedule.
        """
        if self._rods or not self.model.is_planar:
            return None
        if self._is_gvs:
            return self._cell_grid.sampling
        return pcs_recording.PlanarPointRecording(self.model, self._point_grid)

    @cached_property
    def _recorders(self) -> tuple[RecordedDynamics, ...]:
        """Prepare the shared spatial operand bindings once.

        Returns:
            One dynamics recorder per world in batch order. Worlds sharing a
            model reuse the same recorder.
        """
        if self._rods:
            return tuple(r._recorders[0] for r in self._rods)
        if self._is_gvs:
            recorder = gvs_recording.from_cells(self._cell_grid.spatial_data)
        else:
            recorder = pcs_recording.dynamics(
                self.model,
                self.device,
                point_operands=self._point_grid.derivative_operands,
            )
        return (recorder,) * self.batch_size

    def _parameters(self, parameters):
        """Resolve explicit operands or evaluate the bound physical inputs.

        Args:
            parameters: Optional operands shared with another operation.

        Returns:
            Physical bundles in world order or None for authored properties.
        """
        if parameters is not None or self.design_parameters is None:
            return parameters
        return self.design_parameters.evaluate()

    def dynamics(self) -> DynamicsEvaluator:
        """Prepare inertia, velocity bias and gravity evaluation.

        Returns:
            Operation with reusable forward workspace and optional recording.
        """
        return DynamicsEvaluator(self)

    def material_response(self) -> MaterialResponseEvaluator:
        """Prepare elastic energy, elastic force and damping for design evaluation.

        Returns:
            A material evaluator acting on internal coordinates.
        """
        return MaterialResponseEvaluator(self)

    def kinematics(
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


class PreparedDynamicsJVP:
    """Bind physical inputs and one dynamics workspace per distinct batch row layout."""

    def __init__(self, dynamics, directions, include_inertia, *, derivative_method):
        """Bind a Jet plan for each rod in the batch.

        Args:
            dynamics: Dynamics evaluator owning the state layout and model constants.
            directions: Number of consecutive directions per state.
            include_inertia: Whether to allocate inertia matrices and their derivatives.
            derivative_method: Rule for differentiating local motion in each Jet sweep.
        """
        self.directions = PhysicalDirections(dynamics.owner, directions)
        self.children = None
        if dynamics.owner._rods:
            # Every rod receives the selection before the group is launched.
            self.children = [
                PreparedDynamicsJVP(
                    op, directions, include_inertia, derivative_method=derivative_method
                )
                for op in dynamics._children
            ]
        else:
            self.kernel = dynamics._prepare_jvp(
                dynamics._direction_rows(directions),
                include_inertia,
                derivative_method=derivative_method,
            )

    def __call__(self, q, v, *, dq=None, dv=None, parameters=None, dparameters=None):
        """Evaluate a state or design direction, overwriting the previous results.

        Args:
            q: Configuration rows.
            v: Velocity rows.
            dq: Configuration directions or None for zero.
            dv: Velocity directions or None for zero.
            parameters: Previously prepared physical Jets instead of design seeds.
            dparameters: Design seeds keyed by field or by design.

        Returns:
            Reusable values and tangents in world and direction order.
        """
        params = self.directions.resolve(parameters, dparameters)
        dq = self.directions.state(q, dq)
        dv = self.directions.state(v, dv)
        if self.children is None:
            return self.kernel(q, v, dq, dv, parameters=params)
        if not isinstance(params, Sequence):
            params = [params] * len(self.children)
        pairs = [
            op(x, y, dq=dx, dv=dy, parameters=p)
            for op, x, y, dx, dy, p in zip(
                self.children, q, v, dq, dv, params, strict=True
            )
        ]
        return [x for x, _ in pairs], [dx for _, dx in pairs]


class DynamicsEvaluator:
    """Prepared native dynamics operation."""

    def __init__(self, owner: WarpEvaluator, *, packed: bool = False) -> None:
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
        if not packed:
            if owner._is_gvs:
                self._launch = gvs_launches.dynamics(owner._cell_grid, n)
            else:
                self._launch = pcs_launches.dynamics(owner._point_grid, n)

    def _prepare_inertial_force_and_jvp(self, *, directions):
        """Prepare the analytical inertial force recurrence for this rod.

        Args:
            directions: Number of consecutive seed rows per state.

        Returns:
            A callable that writes the inertial force and its JVP using a private
            workspace.
        """
        owner = self.owner
        grid = owner._cell_grid if owner._is_gvs else owner._point_grid
        return inverse_dynamics.prepare_inertial_force_and_jvp(
            grid,
            owner.batch_size,
            owner.device,
            directions=directions,
        )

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
            for width in (self._q[1], self._v[1])
        )

    @property
    def supports_recording(self) -> bool:
        """Report whether the prepared dynamics can run on a tape.

        Returns:
            True for PCS in both geometries and for spatial GVS.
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
        """Check that each direction has a homogeneous state row.

        Args:
            directions: Number of independent seed rows per state.

        Returns:
            Total number of state and direction pairs.
        """
        _require_forward_mode()
        if self.owner._rods:
            raise NotImplementedError("Prepared directions require a dense batch")
        if type(directions) is not int or directions < 1:
            raise ValueError("directions must be a positive integer")
        return self.owner.batch_size * directions

    def prepare_jvp(
        self,
        *,
        directions: int = 1,
        include_inertia: bool = True,
        derivative_method: DerivativeMethod = DerivativeMethod.AUTODIFF,
    ) -> PreparedDynamicsJVP:
        """Prepare reusable dynamics and tangent storage for models supporting Jets.

        Args:
            directions: Consecutive seed rows per state. Use smaller batches of
                directions to bound memory when constructing large Jacobians.
            include_inertia: Allocate and project the mass matrix and its tangent.
            derivative_method: Internal selection of the local motion rule,
                applied to every rod of a group.

        Returns:
            A callable with the same arguments as jvp and reusable results.
                Groups return one result per rod in model order.
                For E states and D directions, state arrays have E rows and
                seeds and results have E * D. Use separate callables for
                overlapping calls.
        """
        return PreparedDynamicsJVP(
            self,
            directions,
            include_inertia,
            derivative_method=DerivativeMethod(derivative_method),
        )

    def prepare_material_jacobian(
        self,
    ) -> Callable[
        [_Rows, _Rows],
        tuple[MaterialOperators, MaterialOperators]
        | tuple[list[MaterialOperators], list[MaterialOperators]],
    ]:
        """Prepare all density, Young, shear and material damping columns.

        Bind a physical design for each world when creating the evaluator.

        Returns:
            A callable taking q and v and returning the five operators and
            their Jacobians in reusable buffers. Columns follow field order,
            then segment order. Mixed models return two lists in model order.
        """
        if self.owner.design_parameters is None:
            raise ValueError("Material Jacobians require design_parameters")
        return prepare_material_jacobian(self, self.owner.design_parameters)

    def prepare_inertia_action_jvp(
        self,
        *,
        directions: int = 1,
        derivative_method: DerivativeMethod = DerivativeMethod.AUTODIFF,
    ) -> InertiaActionJVP:
        """Prepare the product M x and its derivative for a dense batch.

        Args:
            directions: Consecutive seed rows per state.
            derivative_method: Only autodiff supports inertia derivatives.

        Returns:
            A callable accepting q, x and keyword directions dq and dx.
            It returns M x per state and (dM) x + M dx per direction in
            reusable buffers.
            Omit dx to obtain (dM) x alone.
        """
        if DerivativeMethod(derivative_method) is not DerivativeMethod.AUTODIFF:
            raise NotImplementedError(
                "prepare_inertia_action_jvp requires an inertia derivative. "
                "The analytical local motion rule only contributes to velocity bias."
            )
        return InertiaActionJVP(self, self._direction_rows(directions))

    def prepare_inverse_dynamics_jvp(
        self,
        *,
        directions: int = 1,
        derivative_method: DerivativeMethod = DerivativeMethod.AUTODIFF,
    ) -> (
        inverse_dynamics.JetInverseDynamicsJVP
        | inverse_dynamics.AnalyticalInverseDynamicsJVP
    ):
        """Prepare the effort for a prescribed acceleration and its derivative.

        Args:
            directions: Consecutive seed rows per state.
            derivative_method: AUTODIFF uses Jets. ANALYTICAL uses the complete
                inertial force recurrence for fixed or floating rods with a
                fixed strain basis and fixed physical parameters.

        Returns:
            A callable accepting q, v, a and keyword directions dq, dv and da.
            It returns M a + bias + gravity and its directions in reusable arrays.
            Supply passive_force and dpassive_force to include passive effort
            as in model.inverse_dynamics.

        Raises:
            NotImplementedError: Analytical requests with nonlinear strain or
                design parameters. Per-call physical inputs fail at binding.
        """
        return inverse_dynamics.prepare_inverse_dynamics_jvp(
            self, directions=directions, derivative_method=derivative_method
        )

    def prepare_kinetic_energy_jvp(
        self,
        *,
        directions: int = 1,
        derivative_method: DerivativeMethod = DerivativeMethod.AUTODIFF,
    ) -> KineticEnergyJVP:
        """Prepare kinetic energy and its derivative for a dense batch.

        Args:
            directions: Consecutive seed rows per state.
            derivative_method: Only autodiff supports inertia derivatives.

        Returns:
            A callable accepting q, v and keyword directions dq and dv.
            It returns one energy per state and one scalar per direction
            in reusable arrays.
        """
        if DerivativeMethod(derivative_method) is not DerivativeMethod.AUTODIFF:
            raise NotImplementedError(
                "prepare_kinetic_energy_jvp requires an inertia derivative. "
                "The analytical local motion rule only contributes to velocity bias."
            )
        return KineticEnergyJVP(self, self._direction_rows(directions))

    def prepare_acceleration_jvp(
        self,
        *,
        directions: int = 1,
        derivative_method: DerivativeMethod = DerivativeMethod.AUTODIFF,
    ) -> (
        forward_dynamics.JetAccelerationJVP | forward_dynamics.AnalyticalAccelerationJVP
    ):
        """Prepare forward dynamics and its derivatives for a dense batch.

        Call the result with ``q, v`` and keyword directions ``dq, dv``
        and supply ``applied_force`` and ``dapplied_force`` by keyword.
        The applied force is actuation plus external force minus passive force.
        The solver includes bias and gravity and requires a positive definite
        mass matrix.

        Args:
            directions: Consecutive seed rows per state, shared by the state and
                applied force tangents.
            derivative_method: AUTODIFF uses Jets. ANALYTICAL differentiates
                the inertial force with the complete recurrence for fixed or
                floating rods with a fixed strain basis and fixed physical
                parameters, and reuses the mass matrix factorization.

        Returns:
            A callable returning acceleration per state and its variation per
            direction. Its two output arrays are reused on subsequent calls.

        Raises:
            NotImplementedError: Analytical requests with nonlinear strain or
                design parameters. Per-call physical inputs fail at binding.
        """
        return forward_dynamics.prepare_acceleration_jvp(
            self, directions=directions, derivative_method=derivative_method
        )

    def _prepare_jvp(
        self,
        rows,
        include_inertia,
        *,
        derivative_method=DerivativeMethod.AUTODIFF,
        action=None,
        primal=None,
        action_only=False,
    ):
        """Bind the rod kernels for terms or the forward dynamics residual.

        Args:
            rows: Total number of direction rows.
            include_inertia: Whether to project the entire inertia matrix.
            derivative_method: Local motion rule bound into every Jet descriptor.
            action: Optional generalized vector and its directions.
            primal: Optional terms and solve for implicit derivatives.
            action_only: Project M x alone, skipping bias and gravity.

        Returns:
            Prepared directional evaluation with private workspaces.
        """
        n = self._v[1]
        device = self.owner.device
        if action_only:
            results = tuple(
                wp.empty((count, n), dtype=wp.float64, device=device)
                for count in (self._v[0], rows)
            )
        else:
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
        recorder = self.owner._planar_recording
        if recorder is None:
            recorder = self.owner._recorders[0]
        grid = self.owner._cell_grid if self.owner._is_gvs else self.owner._point_grid
        return prepare_dynamics_jvp(
            recorder,
            grid,
            self._q,
            self._v,
            results,
            derivative_method=derivative_method,
            action_only=action_only,
            action=action,
            primal=primal,
        )

    def prepare_vjp(
        self,
        *,
        directions: int = 1,
        derivative_method: DerivativeMethod = DerivativeMethod.AUTODIFF,
    ) -> DynamicsVJP:
        """Prepare reverse derivatives of dynamics with respect to the state.

        Warm up each required case with or without inertia before CUDA capture.
        Use separate callables for overlapping evaluations.

        Args:
            directions: Number of output seeds per state. Use fewer directions
                per call to limit memory use when computing large Jacobians.
            derivative_method: Internal selection. Reverse mode supports
                autodiff through the recorded tape alone.

        Returns:
            A callable accepting q, v and at least one of the keyword seeds
                inertia, bias or gravity. It returns fresh configuration and
                velocity gradients ordered by state row and then direction.
        """
        if not self.supports_recording:
            raise NotImplementedError("Planar GVS recording is unavailable")
        if DerivativeMethod(derivative_method) is not DerivativeMethod.AUTODIFF:
            raise NotImplementedError(
                "prepare_vjp differentiates through the recorded tape. The "
                "analytical local motion rule is implemented for forward mode only"
            )
        rows = self._direction_rows(directions)
        device = self.owner.device
        dense = self
        if directions > 1:
            # The extra rows only need recording storage.
            dense = DynamicsEvaluator(
                WarpEvaluator(self.owner.model, device=device, batch_size=rows),
                packed=True,
            )
        refresh = None
        if self.owner.design_parameters is not None:
            refresh = self.owner.design_parameters.prepare_evaluation()
        return DynamicsVJP(
            dense.record, self._q, self._v, rows, device, refresh=refresh
        )

    def vjp(self, q, v, *, inertia=None, bias=None, gravity=None):
        """Apply the transpose of the dynamics Jacobian to output seeds.

        Supply at least one seed for the dense batch. Omitted seeds are zero.
        Use a Warp tape to differentiate physical designs.

        Args:
            q (wp.array): Configurations of shape (E, Nq).
            v (wp.array): Velocities of shape (E, Nv).
            inertia (wp.array | None): Mass matrix seeds of shape (E * D, Nv, Nv).
            bias (wp.array | None): Velocity bias seeds of shape (E * D, Nv).
            gravity (wp.array | None): Gravity seeds of shape (E * D, Nv).

        Returns:
            result (tuple[wp.array, wp.array]): Configuration and velocity gradients
                of shape (E * D, Nq) and (E * D, Nv), grouped by state.
        """
        seed = next((x for x in (inertia, bias, gravity) if x is not None), None)
        return self.prepare_vjp(directions=direction_count(q, seed))(
            q, v, inertia=inertia, bias=bias, gravity=gravity
        )

    def jvp(
        self,
        q,
        v,
        *,
        dq=None,
        dv=None,
        parameters=None,
        dparameters=None,
        include_inertia=True,
    ):
        """Differentiate dynamics along each supplied direction.

        Omitted state directions are zero. Supply physical directions as
        precomputed Jets or as seeds for the bound designs.

        Args:
            q (wp.array | Sequence): Configurations of shape (E, Nq) or one array per rod.
            v (wp.array | Sequence): Velocities of shape (E, Nv) or one array per rod.
            dq (wp.array | Sequence | None): Configuration directions (E * D, Nq).
            dv (wp.array | Sequence | None): Velocity directions (E * D, Nv).
            parameters (PreparedRodParameters | Sequence | None): Physical Jets.
            dparameters (dict | Sequence | None): Design seeds by field or design.
            include_inertia (bool): Compute the mass matrix and its derivative.

        Returns:
            result (tuple): Values and derivatives as two DynamicsTerms objects, or two
                lists in model order. Both use one row per state and direction.
        """
        count = direction_count(q, dq if dq is not None else dv, dparameters)
        return self.prepare_jvp(directions=count, include_inertia=include_inertia)(
            q, v, dq=dq, dv=dv, parameters=parameters, dparameters=dparameters
        )

    def evaluate(
        self,
        q,
        v,
        outputs=None,
        *,
        parameters=None,
        retain_kinematics=False,
        include_inertia=True,
    ):
        """Evaluate dynamics and record the operation on an active Warp tape.

        Args:
            q (wp.array | Sequence): Configurations of shape (E, Nq) or one array per rod.
            v (wp.array | Sequence): Velocities of shape (E, Nv) or one array per rod.
            outputs (DynamicsTerms | Sequence | None): Storage from allocate_outputs().
                Omit this argument when recording.
            parameters (PreparedRodParameters | Sequence | None): Physical values
                overriding bound designs.
            retain_kinematics (bool): Keep nodes for sampling on the same tape.
            include_inertia (bool): Set to False on a tape to record only forces.

        Returns:
            result (DynamicsTerms | Sequence[DynamicsTerms]): Inertia, bias and
                gravity in supplied or fresh storage, in model order.
        """
        if wp._src.context.runtime.tape is not None:
            if outputs is not None:
                raise RuntimeError("An active tape requires fresh outputs")
            return self.record(
                q,
                v,
                parameters=parameters,
                retain_kinematics=retain_kinematics,
                include_inertia=include_inertia,
            )
        if retain_kinematics or not include_inertia:
            raise ValueError(
                "Node retention and force-only evaluation require an active tape"
            )
        if outputs is None:
            outputs = self.allocate_outputs()
        self._launch_into(q, v, outputs, parameters=self.owner._parameters(parameters))
        return outputs

    def _launch_into(
        self,
        q: _Rows,
        v: _Rows,
        outputs: DynamicsTerms | Sequence[DynamicsTerms],
        *,
        parameters: _DesignParameters = None,
    ) -> None:
        """Write dynamics terms using the reusable forward workspace.

        Args:
            q: Generalized configurations (E, Nq) or ordered one-row arrays.
            v: Generalized velocities (E, Nv) or ordered one-row arrays.
            outputs: Buffers matching allocate_outputs().
            parameters: Optional physical values shared by the batch or per world.

        Returns:
            None. Enqueues work on the current stream of the bound device.
        """
        _require_forward_mode()
        if parameters is not None:
            params = _resolve_world_parameters(parameters, self.owner.batch_size)
            if self.owner._rods:
                for child, qi, vi, out, p in zip(
                    self._children, q, v, outputs, params, strict=True
                ):
                    child._launch_into(qi, vi, out, parameters=[p])
                return
            for value, shape in (
                (outputs.inertia, self._matrix),
                (outputs.bias, self._v),
                (outputs.gravity, self._v),
            ):
                _check_array(value, shape, self.owner.device)
            (terms, _), _ = self._evaluate(q, v, params, False, True)
            for dst, src in zip(
                (outputs.inertia, outputs.bias, outputs.gravity), terms, strict=True
            ):
                wp.copy(dst, src)
            return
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
                child._launch_into(q_row, v_row, out)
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
        """Validate the public state before recording.

        Args:
            q: Configuration array in the model coordinates.
            v: Velocity array in the model coordinates.

        Returns:
            Validated configurations and velocities for the spatial recording.
        """
        _check_array(q, self._q, self.owner.device)
        _check_array(v, self._v, self.owner.device)
        return q, v

    def record(
        self,
        q: _Rows,
        v: _Rows,
        *,
        parameters: _DesignParameters = None,
        retain_kinematics: bool = False,
        include_inertia: bool = True,
    ) -> DynamicsTerms | list[DynamicsTerms]:
        """Record dynamics on the active Warp tape.

        Each call owns its workspace. Keep the inputs unchanged until the
        backward pass finishes.

        Args:
            q: Generalized configurations (E, Nq) or ordered one-row arrays.
            v: Generalized velocities (E, Nv) or ordered one-row arrays.
            parameters: Shared bundle or one per world in model order.
                Use `None` for authored values.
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
        parameters = owner._parameters(parameters)
        params = (
            _resolve_world_parameters(parameters, owner.batch_size)
            if parameters is not None
            else (None,) * owner.batch_size
        )
        if not include_inertia and (owner._rods or retain_kinematics):
            raise ValueError("Force recordings require a dense batch without samples")
        if owner._rods:
            q = tuple(q)
        if owner._requires_separate_evaluation:
            results = [
                child.record(qi, vi, parameters=p, retain_kinematics=retain_kinematics)
                for child, qi, vi, p in zip(self._children, q, v, params, strict=True)
            ]
            q_rows = ()
        else:
            results, q_rows = self._evaluate(
                q, v, params, retain_kinematics, include_inertia
            )
        history = None
        if retain_kinematics:
            nodes = (
                results
                if owner._requires_separate_evaluation
                else ([row[3:] for row in results] if owner._rods else results[1])
            )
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
        if owner._requires_separate_evaluation:
            return [
                DynamicsTerms(t.inertia, t.bias, t.gravity, history, i)
                for i, t in enumerate(results)
            ]
        if owner._rods:
            return [
                DynamicsTerms(*(a.array() for a in r[:3]), history, i)
                for i, r in enumerate(results)
            ]
        terms, _ = results
        return DynamicsTerms(*terms, history)

    def _evaluate(
        self, q, v, params, retain_kinematics, include_inertia, *, nodes_only=False
    ):
        """Evaluate ordinary or recorded dynamics with physical operand bindings.

        Args:
            q: Dense spatial configurations or per-model configurations.
            v: Dense spatial velocities or per-model velocities.
            params: Per-rod physical parameter bindings.
            retain_kinematics: Save node data for sampling on this tape.
            include_inertia: Retain the Jacobian and mass matrix columns.
            nodes_only: Stop after computing the nodes for material samples.

        Returns:
            Recorded dynamics results and the row views used by the spatial sampler.
        """
        owner = self.owner
        if owner._planar_gvs:
            raise NotImplementedError("Planar GVS recording is unavailable")
        if owner._planar_recording is not None:
            _check_array(q, self._q, owner.device)
            _check_array(v, self._v, owner.device)
            return owner._planar_recording.record(
                q,
                v,
                parameters=params,
                nodes_only=nodes_only,
                retain_kinematics=retain_kinematics,
                include_inertia=include_inertia,
            ), ()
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
        key = (retain_kinematics, include_inertia, nodes_only)
        if key not in self._batches:
            batch_type = RecordedDynamicsBatch if owner._rods else DenseDynamicsBatch
            self._batches[key] = batch_type(
                owner._recorders,
                nodes_only=nodes_only,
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
        packed: bool = False,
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
            if owner._is_gvs:
                self._launch = gvs_launches.kinematics(
                    owner._cell_grid, n, count, operation
                )
            else:
                self._launch = pcs_launches.kinematics(
                    owner._point_grid, n, count, operation
                )

    def prepare_jvp(self, *, directions=1):
        """Prepare repeated pose and Jacobian derivatives at fixed material points.

        Args:
            directions (int): Positive number of directions per world.

        Returns:
            result (ConfigurationJVP): A callable that reuses its output arrays and
                sampling workspace. Each call overwrites the previous result.

        Raises:
            NotImplementedError: If the operation uses runtime points or
                requests only poses or only Jacobians.
        """
        return ConfigurationJVP(self, directions)

    def jvp(self, q, *, dq=None, parameters=None, dparameters=None):
        """Differentiate poses and inertial Jacobians at fixed material points.

        Args:
            q (wp.array | Sequence): Configurations of shape (E, Nq) or one array per rod.
            dq (wp.array | Sequence | None): Configuration directions (E * D, Nq).
                Omit for zero configuration directions.
            parameters (PreparedRodParameters | Sequence | None): Physical Jets.
            dparameters (dict | Sequence | None): Seeds for bound designs in
                place of precomputed Jets.

        Returns:
            result (tuple): Sample values and derivatives as two Kinematics objects,
                or two lists in model order. Each state has D consecutive rows.
        """
        return self.prepare_jvp(directions=direction_count(q, dq, dparameters))(
            q, dq=dq, parameters=parameters, dparameters=dparameters
        )

    def _jvp_workspace(self, rows):
        """Allocate buffers for a fixed number of directional rows.

        Args:
            rows: Number of worlds times the number of directions.

        Returns:
            Values, derivatives and the prepared sampling operation.
        """
        if self._points is None or self._operation != "both":
            raise NotImplementedError(
                "Jet samples require poses and Jacobians at fixed points"
            )
        shape = (rows, self._q[1])
        if self.owner.model.is_planar:
            sampler = (
                PlanarCellSampleJVP if self.owner._is_gvs else PlanarPointSampleJVP
            )
            sample = sampler(
                self.owner._planar_recording, self._planar_locations, shape
            )
        else:
            sampler = (
                SpatialCellSampleJVP if self.owner._is_gvs else SpatialPointSampleJVP
            )
            sample = sampler(self._sampler.evaluators[0], shape)
        return self._allocate(rows), self._allocate(rows), sample

    def _jvp(self, q, dq, parameters, workspace):
        """Apply the directions to the current configuration.

        Args:
            q: Configuration rows.
            dq: Configuration directions grouped by world.
            parameters: Optional physical Jets.
            workspace: Storage allocated by the prepared call.

        Returns:
            Values and derivatives in reusable buffers.
        """
        outputs, tangents, sample = workspace
        _check_array(q, self._q, self.owner.device)
        _check_array(dq, (outputs.poses.shape[0], self._q[1]), self.owner.device)
        sample(q, dq, outputs, tangents, parameters)
        return outputs, tangents

    def evaluate(self, q, outputs=None, *, s=None, parameters=None):
        """Sample poses or inertial Jacobians at material points.

        Recording on a Warp tape requires fixed points and fresh outputs.

        Args:
            q (wp.array | Sequence): Configurations of shape (E, Nq) or one array per rod.
            outputs (Kinematics | Sequence | None): Optional buffers from
                allocate_outputs() for use outside a tape.
            s (wp.array | Sequence | None): Distances from the base in metres,
                shaped (E, S) for S runtime points. Omit for fixed points.
            parameters (PreparedRodParameters | Sequence | None): Physical values
                overriding bound designs.

        Returns:
            result (Kinematics | Sequence[Kinematics]): Samples in model order.
                Planar poses contain yaw, x and y. Spatial poses are 4 by 4
                transforms. Unrequested fields are None.
        """
        parameters = self.owner._parameters(parameters)
        if wp._src.context.runtime.tape is not None:
            if outputs is not None or s is not None or self._points is None:
                raise ValueError(
                    "Recorded kinematics requires fixed points and fresh outputs"
                )
            if self.owner._rods:
                params = _resolve_world_parameters(parameters, self.owner.batch_size)
                return [
                    op.evaluate(x, parameters=p)
                    for op, x, p in zip(self._children, q, params, strict=True)
                ]
            dynamics, zero = self._sampling_workspace
            params = _resolve_world_parameters(parameters, self.owner.batch_size)
            (_, nodes), views = dynamics._evaluate(
                q, zero, params, True, True, nodes_only=True
            )
            return self._sample(q, views, nodes, params)
        if outputs is None:
            outputs = self.allocate_outputs()
        self._launch_into(q, outputs, s=s, parameters=parameters)
        return outputs

    def allocate_outputs(self) -> Kinematics | list[Kinematics]:
        """Allocate only the requested public sample arrays.

        Returns:
            Kinematics or a list of Kinematics in model order.
        """
        if self.owner._rods:
            return [c.allocate_outputs() for c in self._children]
        return self._allocate(self._q[0])

    def _allocate(self, rows):
        """Allocate dense samples for ordinary rows or direction rows.

        Args:
            rows: Total number of output rows.

        Returns:
            Requested pose and Jacobian arrays.
        """
        device = self.owner.device
        return Kinematics(
            None
            if self._operation == "jacobian"
            else wp.empty(
                (rows, *self._poses[1:]),
                dtype=wp.float64,
                device=device,
            ),
            None
            if self._operation == "pose"
            else wp.empty(
                (rows, *self._jac[1:]),
                dtype=wp.float64,
                device=device,
            ),
        )

    def _launch_into(
        self,
        q: _Rows,
        outputs: Kinematics | Sequence[Kinematics],
        *,
        s: _Rows | None = None,
        parameters: _DesignParameters = None,
    ) -> None:
        """Write poses and/or inertial Jacobians at the selected samples.

        Args:
            q: Generalized configurations (E, Nq) or one row per model.
            outputs: Buffers matching allocate_outputs().
            parameters: Optional physical values shared by the batch or per world.
            s: Distances (E, S) in meters, required only for runtime samples.

        Returns:
            None. Writes the requested outputs on the current stream.
        """
        _require_forward_mode()
        if parameters is not None:
            if self._points is None or s is not None:
                raise ValueError("Physical designs require fixed material points")
            params = _resolve_world_parameters(parameters, self.owner.batch_size)
            if self.owner._rods:
                for child, qi, out, p in zip(
                    self._children, q, outputs, params, strict=True
                ):
                    child._launch_into(qi, out, parameters=[p])
                return
            dynamics, zero_velocities = self._sampling_workspace
            (_, nodes), q_rows = dynamics._evaluate(
                q,
                zero_velocities,
                params,
                retain_kinematics=True,
                include_inertia=True,
                nodes_only=True,
            )
            samples = self._sample(q, q_rows, nodes, params)
            for dst, src in zip(outputs, samples, strict=True):
                if src is not None:
                    _check_array(dst, src.shape, self.owner.device)
                    wp.copy(dst, src)
            return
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
                child._launch_into(q_row, out, s=distances)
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
            owner.model,
            self._points,
            owner._recorders[0],
        )
        return DenseKinematicsBatch(
            [sampler] * owner.batch_size, pose_only=self._operation == "pose"
        )

    @cached_property
    def _planar_locations(self):
        """Locate the fixed samples on the reference centerline.

        Returns:
            Device arrays of segment indices and normalized segment fractions.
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
        if self.owner._requires_separate_evaluation:
            return [
                child.record_from(t)
                for child, t in zip(self._children, history.nodes, strict=True)
            ]
        return self._sample(
            history.q, history.q_rows, history.nodes, history.parameters
        )

    @cached_property
    def _sampling_workspace(self):
        """Prepare the node pass used when no history was supplied.

        Returns:
            A dynamics evaluator and zero velocities on the same device.
        """
        dyn = DynamicsEvaluator(self.owner, packed=True)
        return dyn, wp.zeros(dyn._v, dtype=wp.float64, device=self.owner.device)

    def _sample(self, q, q_rows, nodes, parameters):
        """Sample physical points with the same geometry as the node pass.

        Args:
            q: Configurations in public coordinates.
            q_rows: Spatial configuration views.
            nodes: Retained poses and Jacobians.
            parameters: Physical operands in world order.

        Returns:
            Requested kinematics arrays for the batch.
        """
        if self.owner._planar_recording is not None:
            return self._selected_outputs(
                *self.owner._planar_recording.sample(
                    nodes,
                    self._planar_locations,
                    pose_only=self._operation == "pose",
                )
            )
        samples = self._sampler.evaluate(q_rows, nodes, parameters=parameters)
        if self.owner._rods:
            # Only homogeneous spatial groups use the packed sampler.
            return [
                child._selected_outputs(*row)
                for child, row in zip(self._children, samples, strict=True)
            ]
        return self._selected_outputs(*samples)

    def _selected_outputs(self, poses, jacobians=None) -> Kinematics:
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

"""Evaluate material point kinematics from the node states saved by rod dynamics."""

import math

import numpy as np
import warp as wp

from soromox.execution.warp.common.floating_kinematics import (
    _compose_spatial_jacobians_at,
    _compose_spatial_poses_at,
)
from soromox.execution.warp.common.recorded import (
    RecordedArena,
    RecordedLayout,
    RecordedWork,
    make_recorded_kernel,
    recorded_placeholder,
    recorded_view,
)
from soromox.execution.warp.rod.operands import RodKinematicsOperands
from soromox.execution.warp.rod.samples.spatial_cells import (
    SPATIAL_DIM,
    SpatialCellSamplesData,
    _load_node_pose,
    _relative_pose_from_inverse_adjoint,
    _store_node_pose,
    sample_cell_at,
)
from soromox.execution.warp.rod.strain import sample_strain_data

from ..rod.samples.locations import (
    prepare_cell_sample_locations,
    prepare_point_sample_locations,
)


class RecordedKinematics:
    """Bind material samples to the spatial nodes retained by a dynamics recording."""

    def __init__(self, operands: RodKinematicsOperands, material_points, dynamics):
        """Bind material points to a spatial dynamics recording.

        Args:
            operands: Geometry, basis and numerical tolerances for sampling the rod.
            material_points: Reference distances from the base in meters.
            dynamics: Recorded dynamics supplying the device and link strain arrays.

        Returns:
            None. Stores the constant device arrays and sample locations.
        """
        self.direct_points = dynamics.direct_points
        self.dynamics = dynamics
        self.device = dynamics.device
        self.floating_base = dynamics.floating
        lengths = np.asarray(dynamics.operands.segment_lengths)
        if dynamics.direct_points:
            segments, fractions = prepare_point_sample_locations(
                lengths, material_points, self.device
            )
            cells = wp.zeros_like(segments)
        else:
            segments, cells, fractions = prepare_cell_sample_locations(
                lengths, operands.integration_points, material_points, self.device
            )
        self.sample_segments, self.sample_cells, self.sample_fractions = (
            segments,
            cells,
            fractions,
        )
        self.num_samples = len(material_points)
        self.constants = dict(dynamics.arrays)
        self.sample_strain = sample_strain_data(
            dynamics.strain, self.constants["link_local_to_global"]
        )
        for name in (
            "base_transform",
            "integration_points",
            "basis_active_params",
            "basis_order_params",
            "magnus_points",
        ):
            self.constants[name] = wp.array(
                np.asarray(getattr(operands, name)),
                dtype=wp.float64,
                device=self.device,
            )
        self.constants["basis_type_index"] = wp.array(
            np.asarray(operands.basis_type_index), dtype=wp.int32, device=self.device
        )
        for name, values, dtype in (
            (
                "scale_rotations_array",
                [int(operands.scale_rotational_basis_by_length)],
                wp.int32,
            ),
            (
                "epsilons",
                [float(operands.global_eps), float(operands.tangent_eps)],
                wp.float64,
            ),
        ):
            self.constants[name] = wp.array(values, dtype=dtype, device=self.device)

    def evaluate(self, q, history, *, parameters=None):
        """Compute sample poses and Jacobians from the dynamics outputs.

        Args:
            q: Generalized configuration (1,Nq).
            history: Three arrays: node body Jacobians, joint inverse adjoints,
                and cell inverse adjoints from retain_kinematics=True.
            parameters: Prepared physical design parameters, or None for authored lengths.

        Returns:
            Pair (poses, jacobians) shaped (1,S,4,4) and (1,S,6,Nv).
        """
        if not hasattr(self, "_batch"):
            self._batch = RecordedKinematicsBatch([self])
        return self._batch.evaluate([q], [history], parameters=[parameters])[0]


@wp.func
def _advance_node_pose(
    node_pose: wp.array2d[wp.float64],
    node_item: int,
    parent_item: int,
    adjoint: wp.array2d[wp.float64],
    base_row: int,
):
    """Write the next pose and keep its parent available for the backward pass.

    Args:
        node_pose: Stacked homogeneous transforms, including the root pose.
        node_item: Destination node.
        parent_item: Retained pose at the start of this step.
        adjoint: Stacked inverse motion adjoints for joints or cells.
        base_row: First row of the relative transform in the adjoint array.

    Returns:
        None. Stores the child transform in its own four rows.
    """
    parent = _load_node_pose(node_pose, parent_item)
    relative = _relative_pose_from_inverse_adjoint(adjoint, base_row)
    _store_node_pose(node_pose, node_item, parent * relative)


@wp.struct
class _KinematicsData:
    """Inputs, workspace and outputs for one rod in a packed evaluation.

    Attributes:
        q: Full generalized configuration (1, Nq).
        floating_base: Whether q includes a floating base.
        direct_points: Whether the parent of each point is the segment entrance.
        lanes_per_sample: Number of threads sharing one sample Jacobian.
        base_transform: Fixed base transform (4, 4).
        joint_adjoint: Inverse adjoints at joints from the dynamics evaluation.
        cell_adjoint: Inverse adjoints at integration cells.
        sample_cells: Cell indices in the reference grid.
        sample_segments: Segment index of each material sample.
        sample_fractions: Normalized position of each sample in its segment.
        node_pose: Node transforms including the root (nodes * 4, 4).
        samples: Internal coordinates, node views and relative sample outputs.
        world_poses: World poses (1, S, 4, 4).
        world_jacobians: Inertial Jacobians (1, S, 6, Nv).
    """

    q: wp.array2d[wp.float64]
    floating_base: bool
    direct_points: bool
    lanes_per_sample: int
    base_transform: wp.array2d[wp.float64]
    joint_adjoint: wp.array2d[wp.float64]
    cell_adjoint: wp.array2d[wp.float64]
    sample_cells: wp.array[wp.int32]
    sample_segments: wp.array[wp.int32]
    sample_fractions: wp.array[wp.float64]
    node_pose: wp.array2d[wp.float64]
    samples: SpatialCellSamplesData
    world_poses: wp.array4d[wp.float64]
    world_jacobians: wp.array4d[wp.float64]


@wp.func
def _prepare_kinematics(frame: _KinematicsData, index: int):
    """Compute internal coordinates and node poses once per rod.

    Args:
        frame: Inputs and retained intermediate arrays for one rod.
        index: Unused work index for the single preparation task per rod.

    Returns:
        None. Fills the internal coordinate and pose arrays.
    """
    data = frame.samples
    offset = 7 if frame.floating_base else 0
    for i in range(data.q_internal.shape[1]):
        data.q_internal[0, i] = frame.q[0, offset + i]

    # Backward reads the parent transform at each joint and cell.
    num_cells = data.num_cells_array[0]
    _store_node_pose(frame.node_pose, 0, _load_node_pose(frame.base_transform, 0))
    for node_item in range(1, frame.node_pose.shape[0] // 4):
        segment = (node_item - 1) // (num_cells + 1)
        local = (node_item - 1) % (num_cells + 1)
        if local == 0:
            _advance_node_pose(
                frame.node_pose,
                node_item,
                node_item - 1,
                frame.joint_adjoint,
                segment * SPATIAL_DIM,
            )
        else:
            cell = segment * num_cells + local - 1
            _advance_node_pose(
                frame.node_pose,
                node_item,
                node_item - local if frame.direct_points else node_item - 1,
                frame.cell_adjoint,
                cell * SPATIAL_DIM,
            )


@wp.func
def _sample_kinematics(frame: _KinematicsData, index: int):
    """Evaluate a material sample and express its pose and Jacobian in the world frame.

    Args:
        frame: Inputs and retained intermediate arrays for one rod.
        index: Flattened sample index and starting Jacobian column.

    Returns:
        None. Stores the sample pose and inertial Jacobian in world coordinates.
    """
    data = frame.samples
    sample = index // frame.lanes_per_sample
    column_start = index % frame.lanes_per_sample
    sample_cell_at(
        data,
        0,
        sample,
        frame.sample_segments[sample],
        frame.sample_cells[sample],
        frame.sample_fractions[sample],
        column_start,
        frame.lanes_per_sample,
    )
    if frame.floating_base:
        _compose_spatial_poses_at(0, sample, frame.q, data.poses, frame.world_poses)
        if data.jacobians.shape[3] > 0:
            _compose_spatial_jacobians_at(
                0, sample, frame.q, data.poses, data.jacobians, frame.world_jacobians
            )


_PREPARE = make_recorded_kernel(_prepare_kinematics, _KinematicsData)
_SAMPLES = make_recorded_kernel(_sample_kinematics, _KinematicsData)


class RecordedKinematicsBatch:
    """Compute poses and Jacobians for rods with different models and sample counts.

    Each call shares two kernel launches across the batch and allocates a fresh
    workspace for the backward pass.
    """

    _dense = False

    def __init__(self, evaluators, *, pose_only=False):
        """Cache workspace shapes and compact per-stage work maps.

        Args:
            evaluators: Nonempty ordered RecordedKinematics instances on one device.
            pose_only: Omit Jacobian work and return one pose array per row.

        Returns:
            None. Prepares immutable shapes and defers pointer-layout compilation until use.

        Raises:
            ValueError: If the sequence is empty or devices differ.
        """
        self.evaluators = tuple(evaluators)
        if not self.evaluators:
            raise ValueError("Provide at least one kinematics evaluator")
        self.device = self.evaluators[0].device
        if any(evaluator.device != self.device for evaluator in self.evaluators):
            raise ValueError("All evaluators must use the same device")
        self.pose_only = pose_only
        self.shapes = []
        for evaluator in self.evaluators:
            dynamics = evaluator.dynamics
            nodes = dynamics.shapes["jac"][0]
            shapes = {
                "q_internal": (1, dynamics.internal),
                "node_pose": (nodes * 4, 4),
                "relative_poses": (1, evaluator.num_samples, 4, 4),
            }
            if evaluator.floating_base:
                shapes["world_poses"] = (1, evaluator.num_samples, 4, 4)
            if not pose_only:
                shapes["relative_jacobians"] = (
                    1,
                    evaluator.num_samples,
                    6,
                    dynamics.internal,
                )
                if evaluator.floating_base:
                    shapes["world_jacobians"] = (
                        1,
                        evaluator.num_samples,
                        6,
                        dynamics.velocities,
                    )
            self.shapes.append(shapes)
        self.size = sum(
            math.prod(shape) for shapes in self.shapes for shape in shapes.values()
        )
        self.prepare = RecordedWork([1] * len(self.evaluators), device=self.device)
        # Floating composition consumes the entire relative result on the same thread.
        # Each thread starts at a different column and advances by the group size.
        self.lanes_per_sample = tuple(
            min(8, max(1, e.dynamics.internal // 8))
            if self.device.is_cuda and not pose_only and not e.floating_base
            else 1
            for e in self.evaluators
        )
        self.samples = RecordedWork(
            [
                e.num_samples * lanes_per_sample
                for e, lanes_per_sample in zip(
                    self.evaluators, self.lanes_per_sample, strict=True
                )
            ],
            device=self.device,
        )
        self.layout = None

    def _compile(self, inputs):
        """Compile nested descriptor bindings once for the heterogeneous input shapes.

        Args:
            inputs: Configuration, node Jacobians, joint and cell adjoints, and segment lengths per rod.

        Returns:
            RecordedLayout exposing final poses and inertial Jacobians per rod.
        """
        placeholders = [recorded_placeholder(a) for a in inputs]
        for i, evaluator in enumerate(self.evaluators):
            dynamics = evaluator.dynamics
            expected = (
                (1, dynamics.internal + (7 if evaluator.floating_base else 0)),
                dynamics.shapes["jac"],
                dynamics.shapes["ja"],
                dynamics.shapes["ca"],
                (dynamics.segments,),
            )
            for value, shape in zip(
                placeholders[5 * i : 5 * i + 5], expected, strict=True
            ):
                if (
                    value.shape != shape
                    or value.dtype != wp.float64
                    or value.device != self.device
                ):
                    raise ValueError(
                        "Kinematics inputs must match each rod's FP64 shapes and device"
                    )
        arena = RecordedArena(self.size, device=self.device)
        frames = []
        fields = ("poses",) if self.pose_only else ("poses", "jacobians")
        outputs = tuple("world_" + name for name in fields)
        dense_fields = ()
        if self._dense:
            prefix = "world_" if self.evaluators[0].floating_base else "relative_"
            dense_fields = tuple(prefix + name for name in fields)
            outputs = ()
        rows, self._output_views = arena.allocate_rows(
            self.shapes, dense_fields=dense_fields
        )
        for i, (evaluator, shapes, buffers) in enumerate(
            zip(self.evaluators, self.shapes, rows, strict=True)
        ):
            frame = _KinematicsData()
            (
                frame.q,
                jacobian,
                frame.joint_adjoint,
                frame.cell_adjoint,
                lengths,
            ) = placeholders[5 * i : 5 * i + 5]
            data = SpatialCellSamplesData()
            data.strain = evaluator.sample_strain
            for name in SpatialCellSamplesData.vars:
                if name in evaluator.constants:
                    setattr(data, name, evaluator.constants[name])
            data.q_internal = buffers["q_internal"]
            data.segment_lengths = lengths
            frame.node_pose = buffers["node_pose"]
            # The shared sampler starts at the first joint, after the 4 by 4 root pose.
            offset = (frame.node_pose.ptr - arena.values.ptr) // 8 + 16
            data.node_pose = arena.view(offset, (shapes["node_pose"][0] - 4, 4))
            data.num_cells_array = evaluator.dynamics.cell_count
            data.poses = buffers["relative_poses"]
            if not self.pose_only:
                # Alias both the values and adjoints after the six root rows.
                # Keep the full velocity stride for floating bases.
                nodes, _, nv = jacobian.shape
                data.node_jacobian = recorded_view(
                    jacobian, 6 * nv, ((nodes - 1) * 6, nv)
                )
                data.jacobians = buffers["relative_jacobians"]
                frame.world_jacobians = (
                    buffers["world_jacobians"]
                    if evaluator.floating_base
                    else data.jacobians
                )
            frame.direct_points = evaluator.dynamics.direct_points
            frame.lanes_per_sample = self.lanes_per_sample[i]
            frame.sample_cells = evaluator.sample_cells
            frame.samples = data
            frame.base_transform = evaluator.constants["base_transform"]
            frame.sample_segments, frame.sample_fractions, frame.floating_base = (
                evaluator.sample_segments,
                evaluator.sample_fractions,
                evaluator.floating_base,
            )
            frame.world_poses = (
                buffers["world_poses"] if evaluator.floating_base else data.poses
            )
            frames.append(frame)
        return RecordedLayout(frames, placeholders, arena, outputs)

    def evaluate(self, q, histories, *, parameters=None, output_references=False):
        """Record sample poses and Jacobians in the order of the evaluators.

        Args:
            q: Per-rod generalized configuration arrays (1,Nq).
            histories: Per-rod (node Jacobian, joint adjoints, cell adjoints) histories.
            parameters: Prepared physical parameters per rod, or None for authored lengths.
            output_references: Return buffer references for the next packed stage.
                The default returns Warp arrays.

        Returns:
            Tuples of poses and optional Jacobians with each rod's sample and velocity dimensions.
            Call array() on a buffer reference to access its Warp array.
        """
        parameters = [None] * len(self.evaluators) if parameters is None else parameters
        inputs = []
        for evaluator, qi, history, p in zip(
            self.evaluators, q, histories, parameters, strict=True
        ):
            lengths = (
                evaluator.constants["segment_lengths"]
                if p is None
                else p.segment_lengths
            )
            inputs.extend((qi, *history, lengths))
        if self.layout is None:
            self.layout = self._compile(inputs)
        if self._dense:
            descriptors, outputs, _ = self.layout.bind_dense(inputs, self._output_views)
        else:
            descriptors, outputs = self.layout.bind(
                inputs, output_references=output_references
            )
        self.prepare.launch(_PREPARE, descriptors)
        self.samples.launch(_SAMPLES, descriptors)
        return outputs


class DenseKinematicsBatch(RecordedKinematicsBatch):
    """Return batched pose and Jacobian arrays for WarpEvaluator."""

    _dense = True

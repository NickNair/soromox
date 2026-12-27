"""Batched Warp launches for GVS rods of different sizes."""

import numpy as np
import warp as wp

from soromox.execution.warp.common.buffers import (
    array,
    chain_workspace,
    named_workspace,
)
from soromox.execution.warp.common.packed_launches import PackedLaunches, descriptor
from soromox.execution.warp.rod.cells.spatial import SpatialCellTermsData
from soromox.execution.warp.rod.samples.spatial_cells import SpatialCellSamplesData
from soromox.execution.warp.rod.strain import sample_strain_data

from ..common import floating_kinematics as floating
from ..common import joints, joints_cooperative
from ..rod.cells.grid import SpatialCellData, SpatialCellGeometry
from . import cell, kinematics, packed
from .operands import (
    GVSFloatingKinematicsOperands,
    GVSKinematicsOperands,
    GVSKinematicsShapes,
    GVSPipelineShapes,
    dynamics_operands,
)
from .prepared_launches import _LocalTerms


@wp.struct
class _ParameterizedCells:
    """Cell inputs and strain derivatives shared by a rod's tangent columns."""

    data: SpatialCellTermsData
    projection: wp.array[cell.CellProjection]
    derivatives: wp.array3d[wp.float64]


@wp.kernel(enable_backward=False, module="unique")
def _evaluate_cells(rods: wp.array[_ParameterizedCells], work: wp.array[wp.vec3i]):
    """Evaluate each CPU cell once for all tangent columns.

    Args:
        rods: Per-rod cell operands and workspace.
        work: Rod, cell and unused index triples.

    Returns:
        None. Writes cell motion, adjoints and tangents.
    """
    item = work[wp.tid()]
    rod = rods[item[0]]
    cell.evaluate_parameterized_cell(item[1], rod.data, rod.derivatives)


@wp.kernel(enable_backward=False, module="unique")
def _prepare_cells(rods: wp.array[_ParameterizedCells], work: wp.array[wp.vec3i]):
    """Cache one strain evaluation per cell for the CUDA projection.

    Args:
        rods: Per-rod cell operands and workspace.
        work: Rod, cell and unused index triples.

    Returns:
        None. Writes cell motion, projections and strain derivatives.
    """
    item = work[wp.tid()]
    rod = rods[item[0]]
    cell.prepare_parameterized_cell(item[1], rod.data, rod.projection, rod.derivatives)


@wp.kernel(enable_backward=False, module="unique")
def _project_columns(rods: wp.array[_ParameterizedCells], work: wp.array[wp.vec3i]):
    """Project cached strain derivatives across CUDA lanes.

    Args:
        rods: Per-rod cell operands and workspace.
        work: Rod, cell and local column triples.

    Returns:
        None. Writes adjoints and tangent columns.
    """
    item = work[wp.tid()]
    rod = rods[item[0]]
    cell.project_parameterized_column(
        item[1], item[2], rod.data, rod.projection, rod.derivatives
    )


@wp.struct
class _LocalData:
    """One rod's internal state, padded link state and joint tangent."""

    q_internal: wp.array2d[wp.float64]
    v_internal: wp.array2d[wp.float64]
    mapping: wp.array2d[wp.int32]
    q_link: wp.array2d[wp.float64]
    v_link: wp.array2d[wp.float64]
    columns: wp.array2d[wp.int32]
    tangent: wp.array2d[wp.float64]
    active: wp.array2d[wp.float64]


@wp.kernel(enable_backward=False)
def _gather(data: wp.array[_LocalData], work: wp.array[wp.vec3i]):
    """Gather internal coordinates and rates in padded segment order.

    Args:
        data: State views and index maps in model order.
        work: Rod, segment and padded column triples.

    Returns:
        None. Writes the local state for cell assembly.
    """
    item = work[wp.tid()]
    row, col = item[1], item[2]
    d = data[item[0]]
    index = d.mapping[row, col]
    d.q_link[row, col] = d.q_internal[0, index] if index >= 0 else wp.float64(0.0)
    d.v_link[row, col] = d.v_internal[0, index] if index >= 0 else wp.float64(0.0)


@wp.kernel(enable_backward=False)
def _expand(data: wp.array[_LocalData], work: wp.array[wp.vec3i]):
    """Expand padded joint tangents into generalized velocity columns.

    Args:
        data: One descriptor per rod.
        work: Rod, spatial row and internal coordinate triples.

    Returns:
        None. Writes each rod's dense joint tangent.
    """
    item = work[wp.tid()]
    row, col = item[1], item[2]
    d = data[item[0]]
    index = d.columns[row // 6, col]
    d.active[row, col] = d.tangent[row, index] if index >= 0 else wp.float64(0.0)


class PackedGVSLaunches(PackedLaunches):
    """Prepare a single sequence of kernel commands for a group of GVS rods."""

    def __init__(self, models, device, operation=None):
        """Build local operators and work maps shared by all forward launches.

        Args:
            models: GVS models in input order.
            device: Device on which to prepare the group.
            operation: Kinematics selection, or None for dynamics.

        Returns:
            None. Each rod owns scratch storage for its actual dimensions.
        """
        super().__init__(device)
        self.models = models
        self.operation = operation
        self.block = 64 if device.is_cuda else 1
        self.local = []
        self.ops = []
        self.zero = []
        for model in models:
            if operation is None:
                op = dynamics_operands(model, device)
                geometry = SpatialCellData(op, device)
            else:
                op = (
                    GVSFloatingKinematicsOperands.from_model(
                        model, block_dim=self.block
                    ).base_relative_kinematics
                    if model.floating_base
                    else GVSKinematicsOperands.from_model(model, block_dim=self.block)
                )
                geometry = SpatialCellGeometry(op, device)
                self.zero.append(
                    wp.zeros(
                        (1, model.num_internal_dofs), dtype=wp.float64, device=device
                    )
                )
            self.ops.append(op)
            self.local.append(_LocalTerms(geometry, 1, model.num_internal_dofs))

    def _bind_local(self, q_internal, v_internal):
        """Prepare the joint, tangent and cell stages for the whole group.

        Args:
            q_internal: One internal configuration row per model.
            v_internal: One internal velocity row per model.

        Returns:
            None. Binds the local stages to the supplied arrays.
        """
        states, joints_data, gather = [], [], []
        fixed, active = [], []
        for i, (op, local) in enumerate(zip(self.ops, self.local, strict=True)):
            states.append(
                descriptor(
                    _LocalData,
                    q_internal=q_internal[i],
                    v_internal=v_internal[i],
                    mapping=local.cells.link_local_to_global,
                    q_link=local.q_link,
                    v_link=local.v_link,
                    columns=local.cells.joint_global_to_local,
                    tangent=local.local_tangent,
                    active=local.active_tangent,
                )
            )
            joints_data.append(
                descriptor(
                    joints.JointTermsData,
                    q_internal=q_internal[i],
                    v_internal=v_internal[i],
                    **local.joint_inputs,
                    **local.joint_outputs,
                )
            )
            gather.extend(
                (i, j, k) for j in range(op.num_segments) for k in range(op.max_dof)
            )
            moving = np.any(np.asarray(op.joint_local_to_global) >= 0, axis=1)
            for j, enabled in enumerate(moving):
                (active if enabled else fixed).append((i, j, 0))
        state = self._table(states, _LocalData)
        joint_table = self._table(joints_data, joints.JointTermsData)
        # A fixed joint's transform and zero tangent are independent of the state.
        # Initialize these rows once when binding the group.
        for joint in (fixed, active):
            if not joint:
                continue
            if self.device.is_cuda:
                self._stage(
                    joints_cooperative.packed_cooperative_joint_terms_kernel,
                    joint_table,
                    joint,
                    lanes=None,
                    block=32,
                )
            else:
                self._stage(joints.packed_joint_terms_kernel, joint_table, joint)
            expand = [
                (i, 6 * j + r, k)
                for i, j, _ in joint
                for r in range(6)
                for k in range(self.models[i].num_internal_dofs)
            ]
            self._stage(_expand, state, expand)
            if joint is fixed:
                self.launch()
                self.commands.clear()
        self._stage(_gather, state, gather)
        self._bind_cells()

    def _bind_cells(self):
        """Group cells by the operators needed for their strain fields.

        Returns:
            None. Adds a fixed number of commands independent of rod count.
        """
        cells, links = [], []
        parameterized, cell_work, column_work = [], [], []
        for op, local in zip(self.ops, self.local, strict=True):
            data = SpatialCellTermsData()
            data.q_link, data.v_link = local.q_link, local.v_link
            for name, value in local.cell_outputs.items():
                setattr(data, name, value)
            size = op.num_segments * op.num_cells
            if local.strain is None:
                for name, value in local.cell_inputs.items():
                    setattr(data, name, value)
                index = len(cells)
                links.extend((index, j, 0) for j in range(size))
                cells.append(data)
            else:
                data.strain = local.strain
                data.reference_z1 = local.cells.link_reference_z1
                data.reference_z2 = local.cells.link_reference_z2
                data.segment_lengths = local.cells.segment_lengths
                data.cell_widths = local.cells.cell_widths
                index = len(parameterized)
                row = _ParameterizedCells()
                row.data, row.derivatives = data, local.derivatives
                if self.device.is_cuda:
                    row.projection = local.projection
                    column_work.extend(
                        (index, j, k)
                        for j in range(size)
                        for k in range(max(6, op.max_dof))
                    )
                parameterized.append(row)
                cell_work.extend((index, j, 0) for j in range(size))
        if parameterized:
            table = self._table(parameterized, _ParameterizedCells)
            if self.device.is_cuda:
                self._stage(_prepare_cells, table, cell_work, block=32)
                self._stage(_project_columns, table, column_work, block=32)
            else:
                self._stage(_evaluate_cells, table, cell_work)
        if not cells:
            return
        cell_table = self._table(cells, SpatialCellTermsData)
        if self.device.is_cuda:
            self._stage(
                cell.packed_cooperative_cell_terms_kernel,
                cell_table,
                links,
                lanes=2,
                block=32,
            )
        else:
            self._stage(cell.packed_cell_terms_kernel, cell_table, links)

    def _bind_dynamics(self, q, v, outputs):
        """Bind the mixed chain sweep and CUDA mass projection.

        Args:
            q: Full configurations in rod order.
            v: Full generalized velocities.
            outputs: Per-rod dynamics terms.

        Returns:
            None. Appends the chain commands.
        """
        worlds = []
        counts = [op.num_velocities for op in self.ops]
        lanes = array([self.block], self.device)
        for op, local, q_row, v_row, out in zip(
            self.ops, self.local, q, v, outputs, strict=True
        ):
            shapes = GVSPipelineShapes.from_operands(op, batch_size=1)
            mass, bias, gravity = chain_workspace(shapes, self.device)
            g = local.cells.gravity
            worlds.append(
                descriptor(
                    packed.GVSMixedChainData,
                    joint_adjoint=local.joint_adjoint,
                    joint_adjoint_dot=local.joint_outputs["adjoint_dot"],
                    joint_tangent=local.active_tangent,
                    joint_tangent_dot_v=local.joint_outputs["tangent_dot_v"],
                    joint_velocity=local.joint_outputs["joint_velocity"],
                    **{
                        "cell_" + key: value
                        for key, value in local.cell_outputs.items()
                    },
                    global_to_local=local.cells.link_global_to_local,
                    active_dofs=local.cells.active_dofs,
                    v=v_row,
                    weighted_masses=local.cells.weighted_inertias,
                    gravity_base=g,
                    gravity_world=g,
                    num_cells_array=local.cells.num_cells,
                    lanes_per_block=lanes,
                    mass_wrenches=mass,
                    velocity_wrenches=bias,
                    gravity_wrenches=gravity,
                    inertia=out.inertia,
                    coriolis_v=out.bias,
                    gravity_force=out.gravity,
                    base_pose=q_row[:, :7] if op.floating else q_row,
                )
            )
        table = self._table(worlds, packed.GVSMixedChainData)
        variants = array([int(op.floating) for op in self.ops], self.device)
        self.storage.append(variants)
        sweep = (
            packed.packed_mixed_chain_sweep_kernel
            if self.device.is_cuda
            else packed.packed_mixed_chain_kernel
        )
        self._stage(
            sweep,
            table,
            packed.make_packed_chain_sweep_work(counts, self.block),
            lanes=None,
            block=self.block,
            extra=(variants,),
        )
        if self.device.is_cuda:
            self._stage(
                packed.packed_mixed_chain_projection_kernel,
                table,
                packed.make_packed_chain_projection_work(counts),
                lanes=None,
                block=packed._PROJECTION_BLOCK_DIM,
                extra=(variants,),
            )

    def _bind_samples(self, q, q_internal, s, outputs):
        """Bind node propagation, material samples and floating base composition.

        Args:
            q: Full generalized configurations.
            q_internal: Internal rod coordinates.
            s: Sample distances per rod.
            outputs: Pose and Jacobian destinations.

        Returns:
            None. Appends only the stages needed by the requested outputs.
        """
        pose_only = self.operation == "pose"
        node_type = (
            kinematics.GVSNodePosesData if pose_only else kinematics.GVSNodeStatesData
        )
        sample_type = (
            kinematics.GVSPoseSamplesData if pose_only else SpatialCellSamplesData
        )
        nodes, samples, poses, jacobians = [], [], [], []
        node_work, sample_work, base_work = [], [], []
        for i, (model, op, local, q_row, points, out) in enumerate(
            zip(self.models, self.ops, self.local, q, s, outputs, strict=True)
        ):
            count = points.shape[1]
            shapes = GVSKinematicsShapes.from_operands(
                op, batch_size=1, num_samples=count
            )
            workspace = named_workspace(
                shapes.pose_workspace() if pose_only else shapes.workspace(),
                self.device,
            )
            nodes.append(
                descriptor(
                    node_type,
                    joint_adjoint=local.joint_adjoint,
                    cell_adjoint=local.cell_adjoint,
                    joint_tangent=local.active_tangent,
                    cell_tangent_local=local.cell_tangent,
                    link_global_to_local=local.cells.link_global_to_local,
                    base_transform=array(op.base_transform, self.device),
                    segment_lengths=local.cells.segment_lengths,
                    num_cells_array=local.cells.num_cells,
                    **workspace,
                )
            )
            p = out.poses
            j = out.inertial_jacobians
            if model.floating_base or p is None:
                p = wp.empty(shapes.pose_output(), dtype=wp.float64, device=self.device)
            if model.floating_base:
                base = q_row[:, :7]
                index = len(poses)
                poses.append(
                    descriptor(
                        floating.SpatialPoseCompositionData,
                        base_pose=base,
                        relative_pose=p,
                        poses=out.poses if out.poses is not None else p,
                    )
                )
                if not pose_only:
                    j = wp.empty(
                        shapes.jacobian_output(), dtype=wp.float64, device=self.device
                    )
                    jacobians.append(
                        descriptor(
                            floating.SpatialJacobianCompositionData,
                            base_pose=base,
                            relative_pose=p,
                            jacobians_internal=j,
                            jacobians=out.inertial_jacobians,
                        )
                    )
                base_work.extend((index, k, 0) for k in range(count))
            samples.append(
                descriptor(
                    sample_type,
                    strain=sample_strain_data(
                        local.strain, local.cells.link_local_to_global
                    ),
                    q_internal=q_internal[i],
                    s=points,
                    link_local_to_global=local.cells.link_local_to_global,
                    link_global_to_local=local.cells.link_global_to_local,
                    link_basis_rows=local.cells.link_basis_rows,
                    link_constant_strain=local.cells.link_constant_strain,
                    link_reference_z1=local.cells.link_reference_z1,
                    link_reference_z2=local.cells.link_reference_z2,
                    segment_lengths=local.cells.segment_lengths,
                    segment_starts=array(op.segment_starts, self.device),
                    integration_points=array(op.integration_points, self.device),
                    basis_type_index=array(op.basis_type_index, self.device),
                    basis_active_params=array(op.basis_active_params, self.device),
                    basis_order_params=array(op.basis_order_params, self.device),
                    magnus_points=array(op.magnus_points, self.device),
                    scale_rotations_array=array(
                        [int(op.scale_rotational_basis_by_length)], self.device
                    ),
                    epsilons=array([op.global_eps, op.tangent_eps], self.device),
                    num_cells_array=local.cells.num_cells,
                    poses=p,
                    jacobians=j,
                    **workspace,
                )
            )
            node_work.append((i, 0, 0))
            sample_work.extend((i, k, 0) for k in range(count))
        table = self._table(nodes, node_type)
        if pose_only:
            self._stage(kinematics.packed_gvs_node_poses_kernel, table, node_work)
        elif self.device.is_cuda:
            self._stage(
                kinematics.packed_gvs_cooperative_node_states_kernel,
                table,
                node_work,
                lanes=None,
                block=self.block,
            )
        else:
            self._stage(kinematics.packed_gvs_node_states_kernel, table, node_work)
        kernel = (
            kinematics.packed_gvs_pose_samples_kernel
            if pose_only
            else kinematics.packed_gvs_samples_kernel
        )
        self._stage(kernel, self._table(samples, sample_type), sample_work)
        if poses and self.operation != "jacobian":
            self._stage(
                floating.packed_compose_spatial_poses_kernel,
                self._table(poses, floating.SpatialPoseCompositionData),
                base_work,
            )
        if jacobians:
            self._stage(
                floating.packed_compose_spatial_jacobians_kernel,
                self._table(jacobians, floating.SpatialJacobianCompositionData),
                base_work,
            )

    def bind(self, q, values, outputs):
        """Bind the supplied arrays for repeated forward evaluation.

        Args:
            q: One configuration row per model.
            values: Velocity rows or material distances.
            outputs: Matching dynamics or sample buffers.

        Returns:
            None. Retains the device descriptors and their backing allocations.
        """
        self.storage = []
        self.commands.clear()
        self.binding = None
        q_internal = [
            q_row[:, 7:] if m.floating_base else q_row
            for m, q_row in zip(self.models, q, strict=True)
        ]
        if self.operation is None:
            v_internal = [
                v_row[:, 6:] if m.floating_base else v_row
                for m, v_row in zip(self.models, values, strict=True)
            ]
            self._bind_local(q_internal, v_internal)
            self._bind_dynamics(q, values, outputs)
        else:
            self._bind_local(q_internal, self.zero)
            self._bind_samples(q, q_internal, values, outputs)
        self.binding = (q, values, outputs)

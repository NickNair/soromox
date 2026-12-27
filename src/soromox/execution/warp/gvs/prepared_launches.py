"""Native GVS launch sequences for reusable forward workspaces."""

from functools import partial

import warp as wp

from soromox.execution.warp.common.buffers import (
    array,
    chain_workspace,
    named_workspace,
    workspace,
)
from soromox.execution.warp.common.floating_kinematics import (
    prepare_floating_kinematics,
)
from soromox.execution.warp.gvs.strain_parameterization import native_strain_data

from ..recording.planar_cells import PlanarCellRecording
from ..rod.cells.grid import RodCellGrid, SpatialCellGeometry
from ..rod.inverse_dynamics import prepare_inertial_force_and_jvp
from . import (
    launch_homogeneous_cell_terms,
    launch_homogeneous_cooperative_joint_terms,
    launch_homogeneous_floating_persistent_chain,
    launch_homogeneous_gvs_forward_kinematics,
    launch_homogeneous_gvs_inertial_jacobians,
    launch_homogeneous_gvs_kinematics,
    launch_homogeneous_joint_terms,
    launch_homogeneous_persistent_chain,
    launch_parameterized_cell_terms,
    launch_parameterized_gvs_kinematics,
)
from .cell import CellProjection
from .operands import (
    GVSFloatingKinematicsOperands,
    GVSKinematicsOperands,
    GVSKinematicsShapes,
    GVSPipelineShapes,
    planar_operands,
    recorded_dynamics_operands,
)
from .planar import PlanarGVS
from .planar.dynamics import prepare_planar_dynamics
from .planar.kinematics import prepare_planar_kinematics


@wp.kernel(enable_backward=False)
def _gather(
    q_internal: wp.array2d[wp.float64],
    v_internal: wp.array2d[wp.float64],
    mapping: wp.array2d[wp.int32],
    q_link: wp.array2d[wp.float64],
    v_link: wp.array2d[wp.float64],
):
    """Gather padded link coordinates and velocities together.

    Args:
        q_internal: Internal coordinates.
        v_internal: Internal velocities.
        mapping: Link to active coordinate indices, negative for padding.
        q_link: Local coordinates.
        v_link: Local velocities.

    Returns:
        None. Writes padded link arrays.
    """
    row, col = wp.tid()
    world = row // mapping.shape[0]
    index = mapping[row % mapping.shape[0], col]
    q_link[row, col] = q_internal[world, index] if index >= 0 else wp.float64(0.0)
    v_link[row, col] = v_internal[world, index] if index >= 0 else wp.float64(0.0)


@wp.kernel(enable_backward=False)
def _expand(
    local: wp.array2d[wp.float64],
    mapping: wp.array2d[wp.int32],
    active: wp.array2d[wp.float64],
):
    """Scatter local joint tangents into active velocity columns.

    Args:
        local: Padded joint tangent rows.
        mapping: Active to local joint columns.
        active: Dense active tangent rows.

    Returns:
        None. Writes all active columns.
    """
    row, col = wp.tid()
    index = mapping[(row // 6) % mapping.shape[0], col]
    active[row, col] = local[row, index] if index >= 0 else wp.float64(0.0)


class _LocalTerms:
    """Shared joint and link geometry for one forward operation."""

    def __init__(self, geometry: SpatialCellGeometry, batch_size, dofs):
        """Prepare local gathers, tangent expansion and cell launches.

        Args:
            geometry: Prepared dynamics or relative kinematics arrays.
            batch_size: Number of configurations.
            dofs: Number of internal coordinates.

        Returns:
            None. Allocates all scratch arrays.
        """
        self.cells = geometry
        op, device = geometry.operands, geometry.device
        shapes = GVSPipelineShapes(
            batch_size, op.num_segments, dofs, op.max_dof, op.num_cells
        )
        self.q_link = wp.empty(shapes.local_state, dtype=wp.float64, device=device)
        self.v_link = wp.empty_like(self.q_link)
        self.joint = (
            launch_homogeneous_cooperative_joint_terms
            if device.is_cuda
            else launch_homogeneous_joint_terms
        )
        joint = named_workspace(shapes.joint_outputs(), device)
        self.joint_inputs = {
            "basis": geometry.joint_basis,
            "reference": geometry.joint_reference,
            "local_to_global": geometry.joint_local_to_global,
        }
        self.joint_args = (*self.joint_inputs.values(), *joint.values())
        self.joint_outputs = joint.copy()
        self.local_tangent = joint["tangent_local"]
        self.active_tangent = wp.empty(
            (self.local_tangent.shape[0], dofs), dtype=wp.float64, device=device
        )
        cell = named_workspace(shapes.cell_outputs(), device)
        self.cell_outputs = cell
        self.strain = None
        if op.strain_parameterization is None:
            self.cell = launch_homogeneous_cell_terms
            self.cell_inputs = {
                "basis_z1": geometry.link_basis_z1_values,
                "basis_z2": geometry.link_basis_z2_values,
                "basis_rows": geometry.link_basis_rows,
                "reference_z1": geometry.link_reference_z1,
                "reference_z2": geometry.link_reference_z2,
                "segment_lengths": geometry.segment_lengths,
                "cell_widths": geometry.cell_widths,
                "num_cells": geometry.num_cells,
                "link_constant_strain": geometry.link_constant_strain,
            }
            self.cell_args = (*self.cell_inputs.values(), *cell.values())
        else:
            self.cell = launch_parameterized_cell_terms
            field = self.strain = native_strain_data(
                op.strain_parameterization, device=device
            )
            size = self.q_link.shape[0] * op.num_cells
            self.projection = (
                wp.empty(size, dtype=CellProjection, device=device)
                if device.is_cuda
                else None
            )
            self.derivatives = wp.empty(
                (size, field.kinds.shape[1], 6), dtype=wp.float64, device=device
            )
            self.cell_args = (
                field.kinds,
                field.coordinates,
                field.basis,
                field.weights,
                field.starts,
                field.angular_scaling,
                geometry.link_reference_z1,
                geometry.link_reference_z2,
                geometry.segment_lengths,
                geometry.cell_widths,
                *cell.values(),
                self.projection,
                self.derivatives,
            )
        # The chain uses the expanded tangent. The joint kernel writes the
        # local tangent into the buffers already bound in joint_args.
        joint["tangent_local"] = self.active_tangent
        self.terms = (*joint.values(), *cell.values())
        self.joint_adjoint = joint["adjoint"]
        self.cell_adjoint = cell["adjoint"]
        self.cell_tangent = cell["tangent_local"]

    def launch(self, q_internal, v_internal):
        """Evaluate local operators for the prepared chain or sampler.

        Args:
            q_internal: Internal coordinates.
            v_internal: Internal velocities or zeros for kinematics.

        Returns:
            None. Updates the shared local arrays.
        """
        self.joint(q_internal, v_internal, *self.joint_args)
        wp.launch(
            _expand,
            self.active_tangent.shape,
            inputs=[self.local_tangent, self.cells.joint_global_to_local],
            outputs=[self.active_tangent],
        )
        wp.launch(
            _gather,
            self.q_link.shape,
            inputs=[q_internal, v_internal, self.cells.link_local_to_global],
            outputs=[self.q_link, self.v_link],
        )
        self.cell(self.q_link, self.v_link, *self.cell_args)


def cell_grid(model, device) -> RodCellGrid:
    """Prepare planar or spatial GVS constants once on the selected device.

    Args:
        model: Planar GVS view or spatial GVS model.
        device: Warp device that owns the arrays.

    Returns:
        A reusable cell grid retaining the spatial source for sampling and recording.
    """
    device = wp.get_device(device)
    source = recorded_dynamics_operands(model, device)
    if isinstance(model, PlanarGVS):
        return RodCellGrid(
            source,
            device,
            project=planar_operands,
            planar_recording_factory=partial(PlanarCellRecording, model),
        )

    def sampling(grid):
        """Bind just the geometry used by this rod's native sampler."""
        if grid.operands.floating:
            return GVSFloatingKinematicsOperands.from_model(
                model, block_dim=source.block_dim
            ).base_relative_kinematics
        return GVSKinematicsOperands.from_model(model, block_dim=source.block_dim)

    return RodCellGrid(source, device, sampling_factory=sampling)


def dynamics(grid: RodCellGrid, batch_size: int):
    """Prepare forward assembly with shared geometry and private scratch arrays.

    Args:
        grid: Device grid for a planar or spatial GVS model.
        batch_size: Number of configurations.

    Returns:
        Callable writing the three dynamics terms.
    """
    if grid.is_planar:
        return prepare_planar_dynamics(grid, batch_size)
    op, geometry, device = grid.operands, grid.data, grid.device
    floating = op.floating
    local = _LocalTerms(geometry, batch_size, op.num_internal_dofs)
    shapes = GVSPipelineShapes.from_operands(op, batch_size=batch_size)
    args = (
        geometry.link_global_to_local,
        geometry.active_dofs,
        geometry.weighted_inertias,
        geometry.gravity,
        *local.terms,
        geometry.num_cells,
        geometry.block_dim,
        op.block_dim,
        *chain_workspace(shapes, device),
    )

    def launch(q, v, outputs):
        """Assemble the requested batch of dynamics terms.

        Args:
            q: Full configurations.
            v: Full velocities.
            outputs: Inertia, bias and gravity arrays.

        Returns:
            None. Writes all three arrays.
        """
        if floating:
            local.launch(q[:, 7:], v[:, 6:])
            launch_homogeneous_floating_persistent_chain(q[:, :7], v, *args, *outputs)
        else:
            local.launch(q, v)
            launch_homogeneous_persistent_chain(v, *args, *outputs)

    return launch


def inertial_force_and_jvp(model, batch_size, device, directions=1):
    """Prepare the analytical inertial force JVP of a fixed or floating GVS rod.

    Args:
        model: GVS model with a fixed strain basis.
        batch_size: Number of states.
        device: Target Warp device or alias.
        directions: Directions per state, sharing the state terms.

    Returns:
        Callable writing the inertial force ``(E, N)`` and its variations
        ``(E * directions, N)`` into supplied arrays.

    Raises:
        NotImplementedError: For configuration-dependent strain.
    """
    device = wp.get_device(device)
    return prepare_inertial_force_and_jvp(
        cell_grid(model, device), batch_size, device, directions=directions
    )


def kinematics(grid: RodCellGrid, batch_size, num_samples, operation):
    """Prepare sampling in the native geometry of the cell grid.

    Args:
        grid: Shared cell grid from cell_grid().
        batch_size: Number of configurations.
        num_samples: Samples per configuration.
        operation: Requested pose, Jacobian or combined output.

    Returns:
        Callable writing the requested world quantities.
    """
    if grid.is_planar:
        return prepare_planar_kinematics(grid.planar_recording, batch_size, operation)
    cells, op = grid.spatial_data, grid.sampling
    device, floating = grid.device, grid.operands.floating
    block = grid.operands.block_dim
    local = _LocalTerms(cells, batch_size, op.num_dofs)
    zero = wp.zeros((batch_size, op.num_dofs), dtype=wp.float64, device=device)
    shapes = GVSKinematicsShapes.from_operands(
        op, batch_size=batch_size, num_samples=num_samples
    )
    args = (
        local.cells.link_basis_rows,
        local.cells.link_reference_z1,
        local.cells.link_reference_z2,
        local.cells.segment_lengths,
        array(op.segment_starts, device),
        array(op.integration_points, device),
        array(op.basis_type_index, device),
        array(op.basis_active_params, device),
        array(op.basis_order_params, device),
        array(op.magnus_points, device),
        array([int(op.scale_rotational_basis_by_length)], device),
        array([op.global_eps, op.tangent_eps], device),
        local.cells.num_cells,
        local.cells.link_constant_strain,
    )
    base = array(op.base_transform, device)
    before, after = (), ()
    field = local.strain
    if operation == "pose" and field is None:
        sample = launch_homogeneous_gvs_forward_kinematics
        args = (
            local.joint_adjoint,
            local.cell_adjoint,
            base,
            local.cells.link_local_to_global,
            *args,
            *workspace(shapes.pose_workspace(), device),
        )
    else:
        args = (
            local.joint_adjoint,
            local.active_tangent,
            local.cell_adjoint,
            local.cell_tangent,
            base,
            local.cells.link_local_to_global,
            local.cells.link_global_to_local,
            *args,
            block,
        )
        if field is not None:
            sample = launch_parameterized_gvs_kinematics
            args += (
                field.angular_scaling,
                field.kinds,
                field.coordinates,
                field.basis,
                field.weights,
            )
            if operation == "pose":
                after = (
                    wp.empty(shapes.jacobian_output(), dtype=wp.float64, device=device),
                )
            elif operation == "jacobian" and not floating:
                before = (
                    wp.empty(shapes.pose_output(), dtype=wp.float64, device=device),
                )
        elif operation == "jacobian" and not floating:
            sample = launch_homogeneous_gvs_inertial_jacobians
        else:
            sample = launch_homogeneous_gvs_kinematics
        args += workspace(shapes.workspace(), device)

    def launch(q_internal, s, outputs):
        """Sample the internal chain in its mounting frame.

        Args:
            q_internal: Internal configurations.
            s: Physical distances.
            outputs: Requested sample arrays.

        Returns:
            None. Writes the supplied arrays.
        """
        local.launch(q_internal, zero)
        sample(q_internal, s, *args, *before, *outputs, *after)

    if floating:
        return prepare_floating_kinematics(
            launch, shapes, operation, False, block, device
        )
    return launch

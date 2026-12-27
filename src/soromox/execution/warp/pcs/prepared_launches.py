"""Prepared native forward launches shared by planar and spatial PCS."""

from functools import partial

import warp as wp

from ..common.buffers import array, chain_workspace, workspace
from ..common.floating_kinematics import prepare_floating_kinematics
from ..recording.planar_points import PlanarPointRecording
from ..rod.inverse_dynamics import prepare_inertial_force_and_jvp
from ..rod.points.grid import RodPointGrid
from . import (
    launch_planar_floating_persistent_chain,
    launch_planar_forward_kinematics,
    launch_planar_inertial_jacobians,
    launch_planar_kinematics,
    launch_planar_local_operators,
    launch_planar_persistent_chain,
    launch_spatial_cooperative_inertial_jacobians,
    launch_spatial_cooperative_kinematics,
    launch_spatial_floating_persistent_chain,
    launch_spatial_forward_kinematics,
    launch_spatial_inertial_jacobians,
    launch_spatial_kinematics,
    launch_spatial_local_operators,
    launch_spatial_persistent_chain,
)
from .operands import (
    PCSFloatingKinematicsOperands,
    PCSFloatingPipelineShapes,
    PCSKinematicsOperands,
    PCSKinematicsShapes,
    PCSPipelineShapes,
    dynamics_operands,
)
from .serial_chain import planar_serial_chain, spatial_serial_chain


def point_grid(model, device) -> RodPointGrid:
    """Prepare planar or spatial PCS constants once on the selected device.

    Args:
        model: Planar or spatial PCS model with either base type.
        device: Warp device that owns the arrays.

    Returns:
        The point grid shared by forward, recording and derivative plans.
    """

    def sampling(grid):
        """Use the mounting frame for fixed rods and the root frame for floating rods."""
        if grid.operands.floating:
            return PCSFloatingKinematicsOperands.from_model(
                model
            ).base_relative_kinematics
        return PCSKinematicsOperands.from_model(model)

    return RodPointGrid(
        dynamics_operands(model, device),
        device,
        sampling_factory=sampling,
        planar_recording_factory=partial(PlanarPointRecording, model)
        if model.is_planar
        else None,
    )


def dynamics(grid: RodPointGrid, batch_size: int):
    """Prepare the fused serial or cooperative PCS dynamics sweep.

    Args:
        grid: Device grid for a planar or spatial PCS model.
        batch_size: Number of configurations.

    Returns:
        Callable writing inertia, bias and gravity into supplied arrays.
    """
    op, device = grid.operands, grid.device
    floating = op.floating
    shapes = (
        PCSFloatingPipelineShapes if floating else PCSPipelineShapes
    ).from_operands(op, batch_size=batch_size)
    strain, eps, points = grid.strain, grid.eps, grid.points
    ends = array(op.active_dof_ends, device)
    physical = (grid.masses, grid.gravity)
    nq, nv = (3, 3) if op.is_planar else (7, 6)
    if device.is_cpu:
        kernel = planar_serial_chain if op.is_planar else spatial_serial_chain
        args = (
            *strain,
            points,
            ends,
            *physical,
            eps[0] if eps else None,
            nv if floating else 0,
            *chain_workspace(shapes, device, jacobians_only=True),
        )

        def fused(q, v, outputs):
            """Evaluate operators in the chain without storing the quadrature grid.

            Args:
                q: Full configurations.
                v: Generalized velocities.
                outputs: Inertia, velocity bias and gravity buffers.

            Returns:
                None. Writes the three supplied buffers.
            """
            wp.launch(
                kernel,
                batch_size,
                inputs=[q, v, *args],
                outputs=list(outputs),
            )

        return fused

    if op.is_planar:
        local = launch_planar_local_operators
        chain = (
            launch_planar_floating_persistent_chain
            if floating
            else launch_planar_persistent_chain
        )
    else:
        local = launch_spatial_local_operators
        chain = (
            launch_spatial_floating_persistent_chain
            if floating
            else launch_spatial_persistent_chain
        )
    # Warp rejects a slice starting at the end of a row. A floating rigid
    # rod still needs its reference strain operators for the base dynamics.
    empty_internal = (
        wp.empty((batch_size, 0), dtype=wp.float64, device=device)
        if floating and op.num_internal_dofs == 0
        else None
    )
    operators = workspace(shapes.operator_outputs(), device)
    local_args = (*strain, points, *eps, *operators)
    prefix = (*operators, *strain[:2], ends)
    suffix = (
        array(op.inertia_upper_rows, device),
        array(op.inertia_upper_columns, device),
        *physical,
        op.block_dim,
        *chain_workspace(shapes, device),
    )

    def launch(q, v, outputs):
        """Run local operators followed by the chain sweep.

        Args:
            q: Full configurations.
            v: Generalized velocities.
            outputs: Three dynamics buffers.

        Returns:
            None. Writes the supplied buffers.
        """
        if floating:
            if empty_internal is None:
                local(q[:, nq:], v[:, nv:], *local_args)
            else:
                local(empty_internal, empty_internal, *local_args)
            chain(*prefix, q[:, :nq], v, *suffix, *outputs)
        else:
            local(q, v, *local_args)
            chain(*prefix, v, *suffix, *outputs)

    return launch


def inertial_force_and_jvp(model, batch_size, device, directions=1):
    """Prepare the analytical inertial force JVP of a fixed or floating PCS.

    Both geometries reach each point directly from its segment entrance.

    Args:
        model: Planar or spatial PCS model.
        batch_size: Number of states.
        device: Target Warp device or alias.
        directions: Directions per state, sharing the state terms.

    Returns:
        Callable writing the inertial force ``(E, N)`` and its variations
        ``(E * directions, N)`` into supplied arrays.
    """
    device = wp.get_device(device)
    return prepare_inertial_force_and_jvp(
        point_grid(model, device), batch_size, device, directions=directions
    )


def kinematics(grid: RodPointGrid, batch_size, num_samples, operation):
    """Prepare the reduced or combined PCS sample pipeline.

    Args:
        grid: Shared point grid from point_grid().
        batch_size: Number of configurations.
        num_samples: Samples per configuration.
        operation: Requested pose, Jacobian or combined output.

    Returns:
        Callable writing the requested world quantities.
    """
    device, floating, op = grid.device, grid.operands.floating, grid.sampling
    shapes = PCSKinematicsShapes.from_operands(
        op, batch_size=batch_size, num_samples=num_samples
    )
    strain, eps = grid.strain, grid.eps
    if operation == "pose":
        sample = (
            launch_planar_forward_kinematics
            if op.is_planar
            else launch_spatial_forward_kinematics
        )
        buffers = shapes.pose_workspace()
    elif operation == "jacobian" and not floating:
        sample = (
            launch_planar_inertial_jacobians
            if op.is_planar
            else (
                launch_spatial_cooperative_inertial_jacobians
                if device.is_cuda
                else launch_spatial_inertial_jacobians
            )
        )
        buffers = shapes.jacobian_workspace()
    else:
        sample = (
            launch_planar_kinematics
            if op.is_planar
            else (
                launch_spatial_cooperative_kinematics
                if device.is_cuda
                else launch_spatial_kinematics
            )
        )
        buffers = shapes.workspace()
    args = (
        *strain,
        array(op.segment_lengths, device),
        array(op.segment_starts, device),
        array(op.base_pose, device),
        *eps,
        *workspace(buffers, device),
    )

    def launch(q_internal, s, outputs):
        """Evaluate the rod relative to its mounting frame.

        Args:
            q_internal: Internal configurations.
            s: Sample distances in meters.
            outputs: Requested sample arrays.

        Returns:
            None. Writes the supplied arrays.
        """
        sample(q_internal, s, *args, *outputs)

    if floating:
        return prepare_floating_kinematics(
            launch,
            shapes,
            operation,
            op.is_planar,
            op.block_dim if device.is_cuda else 1,
            device,
        )
    return launch

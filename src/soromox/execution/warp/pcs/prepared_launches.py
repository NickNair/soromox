"""Prepared native forward launches shared by planar and spatial PCS."""

from functools import cached_property

import numpy as np
import warp as wp

from ..common.buffers import array, chain_workspace, workspace
from ..common.floating_kinematics import prepare_floating_kinematics
from ..rod.inverse_dynamics import prepare_inertial_force_and_jvp
from ..rod.operands import PlanarPointOperands, SpatialPointOperands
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


def _constants(op, device):
    """Copy active strain data and planar tolerances.

    Args:
        op: PCS dynamics or kinematics operands.
        device: Target Warp device.

    Returns:
        Common strain arrays and optional planar tolerances.
    """
    strain = (
        array(op.active_strain_indices, device),
        array(op.active_strain_scales, device),
        array(np.asarray(op.reference_strain).reshape(op.num_segments, -1), device),
    )
    eps = (array([op.global_eps, op.tangent_eps], device),) if op.is_planar else ()
    return strain, eps


class PCSPointGrid:
    """Bind one model's immutable quadrature data for all prepared operations."""

    def __init__(self, model, device):
        """Bind the model constants used by the PCS point kernels.

        Args:
            model: Planar or spatial PCS rod with a fixed or floating base.
            device: Warp device that owns the point arrays.

        Returns:
            None. Stores strain data, local distances, weighted inertias and gravity
            on the grid.
        """
        self.device = device
        self.floating = model.floating_base
        self.num_velocities = model.num_velocities
        op = dynamics_operands(model, device)
        self.operands = op
        self.strain, self.eps = _constants(op, device)
        self.points = array(op.local_points, device)
        # Reshape the host view to avoid dispatching a JAX reshape when
        # binding the flattened inertia rows.
        weighted = np.asarray(op.weighted_inertias)
        self.masses = array(weighted.reshape(-1, weighted.shape[-1]), device)
        self.gravity = array(
            op.gravity_world if self.floating else op.gravity_base, device
        )

    @cached_property
    def derivative_operands(self) -> PlanarPointOperands | SpatialPointOperands:
        """Prepare the derivative layout on first use.

        Returns:
            Planar or spatial point operands sharing the forward arrays where
            possible. Planar derivatives require dense inertias and velocity indices
            that include the base.
        """
        indices, scales, reference = self.strain
        if not self.operands.is_planar:
            return SpatialPointOperands(
                self.num_velocities,
                self.floating,
                indices,
                scales,
                reference,
                self.points,
                self.masses,
                self.gravity,
            )

        # Planar derivatives address all velocity columns and read dense
        # inertias. Allocate extra storage only for the two differing layouts.
        if self.floating:
            internal = np.asarray(self.operands.active_strain_indices)
            indices = array(
                np.where(internal >= 0, internal + 3, internal), self.device
            )
        weighted = self.operands.weighted_inertias
        if weighted.shape[-1] == 3:
            dense = np.asarray(weighted)[..., None] * np.eye(3)
            masses = wp.array(dense, dtype=wp.mat33d, device=self.device)
        else:
            masses = self.masses.reshape((*weighted.shape[:2], 3, 3)).view(wp.mat33d)
        return PlanarPointOperands(
            self.num_velocities,
            self.floating,
            indices,
            scales,
            reference.view(wp.vec3d),
            self.points,
            masses,
            self.gravity.reshape((1, 3)).view(wp.vec3d),
            self.eps[0],
        )


def dynamics(model, batch_size, device, *, point_grid: PCSPointGrid | None = None):
    """Prepare the fused serial or cooperative PCS dynamics sweep.

    Args:
        model: Planar or spatial PCS model.
        batch_size: Number of configurations.
        device: Target Warp device.
        point_grid: Optional PCS arrays shared with derivative plans.

    Returns:
        Callable writing inertia, bias and gravity into supplied arrays.
    """
    grid = point_grid if point_grid is not None else PCSPointGrid(model, device)
    op, floating = grid.operands, grid.floating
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
        if floating and model.num_internal_dofs == 0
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
    operands = PCSPointGrid(model, device).derivative_operands
    return prepare_inertial_force_and_jvp(
        operands, batch_size, device, directions=directions
    )


def kinematics(model, batch_size, device, count, operation):
    """Select the reduced or combined PCS sample pipeline.

    Args:
        model: Planar or spatial PCS model.
        batch_size: Number of configurations.
        device: Target Warp device.
        count: Number of samples per configuration.
        operation: Requested pose, Jacobian or combined output.

    Returns:
        Callable writing the requested world quantities.
    """
    floating = model.floating_base
    op = (
        PCSFloatingKinematicsOperands.from_model(model).relative
        if floating
        else PCSKinematicsOperands.from_model(model)
    )
    shapes = PCSKinematicsShapes.from_operands(
        op, batch_size=batch_size, num_samples=count
    )
    strain, eps = _constants(op, device)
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

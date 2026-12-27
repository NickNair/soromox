# ruff: noqa: UP018, SIM102
"""Shared spatial sweeps and coordinate projection for GVS chain kernels.

Each lane owns a complete mass derivative or force column. Its six-vector
stays in registers during each sweep, so no inter-lane communication or node
barriers are needed. The forward sweep stores each node's inertia action.
Deferred projection overwrites it with the transported composite wrench on
the backward sweep, distributing coordinate projection over a second kernel.
Structural dimensions remain runtime inputs, including packed world batches.
"""

import warp as wp

from soromox.execution.warp.common.floating_base import (
    _root_gravity,
    _root_jacobian_column,
    _root_motion,
    _root_rotation,
    _spatial_root_jacobian_entry,
)
from soromox.execution.warp.common.spatial import (
    _column_vector,
    _force_action,
    _motion_action,
    momentum_wrench,
    projection_indices,
    transport_cell_motion,
    transport_joint_motion,
)
from soromox.execution.warp.common.spatial_inertia import make_mass_action

wp.set_module_options({"enable_backward": False})


def validate_history_shapes(
    joint_adjoint, cell_adjoint, v, mass_wrenches, velocity_wrenches, gravity_wrenches
):
    """Check native workspace shapes before a dynamics launch.

    Uses host shape metadata only, so validation is safe during graph capture.
    Packed callers must allocate the same shapes for each world descriptor.

    Args:
        joint_adjoint: Stacked joint adjoints for all worlds.
        cell_adjoint: Stacked cell adjoints for all worlds.
        v: Generalized velocities, shape ``(worlds, num_velocities)``.
        mass_wrenches: Node mass-wrench columns.
        velocity_wrenches: Node convective-wrench history.
        gravity_wrenches: Node gravity-wrench history.

    Returns:
        None when all history shapes satisfy the allocation contract.

    Raises:
        ValueError: If a history has an incorrect shape.
    """
    rows = joint_adjoint.shape[0] + cell_adjoint.shape[0] + v.shape[0] * 6
    expected = ((rows, v.shape[1]), *((rows, 1),) * 2)
    history = (mass_wrenches, velocity_wrenches, gravity_wrenches)
    if tuple(array.shape for array in history) != expected:
        raise ValueError(
            "Recursive GVS dynamics requires node-history buffers allocated by "
            "GVSPipelineShapes.chain_outputs() (or its floating variant)."
        )


def make_chain_sweep(
    diagonal: bool,
    static_floating: bool | None,
    homogeneous: bool = False,
    defer_projection: bool = False,
    parallel_columns: bool = False,
) -> wp.Function:
    """Build a spatial sweep specialized to the root and inertia layouts.

    Args:
        diagonal: Whether weighted inertias always use diagonal storage.
        static_floating: Fixed root kind for homogeneous and CPU specialization,
            or None to select the root kind at runtime in a mixed CUDA sweep.
        homogeneous: Whether all worlds share one array layout, permitting
            lane assignment based on the batch dimension.
        defer_projection: Whether to store composite wrenches for a separate
            projection kernel. False assembles generalized forces in the sweep.
        parallel_columns: Whether the caller supplies one thread per column.
            False strides columns within one world block.

    Returns:
        Warp function that sweeps one lane of one world's chain. Structural
        dimensions remain runtime inputs.
    """

    mass_action = make_mass_action(diagonal)

    @wp.func
    def chain_sweep(
        environment: int,
        lane: int,
        floating_root: bool,
        base_pose: wp.array2d[wp.float64],
        v: wp.array2d[wp.float64],
        global_to_local: wp.array2d[wp.int32],
        active_dofs: wp.array[wp.int32],
        weighted_masses: wp.array2d[wp.float64],
        gravity_base: wp.array[wp.float64],
        joint_adjoint: wp.array2d[wp.float64],
        joint_adjoint_dot: wp.array2d[wp.float64],
        joint_tangent: wp.array2d[wp.float64],
        joint_tangent_dot_v: wp.array2d[wp.float64],
        joint_velocity: wp.array2d[wp.float64],
        cell_adjoint: wp.array2d[wp.float64],
        cell_tangent_local: wp.array2d[wp.float64],
        cell_link_velocity: wp.array2d[wp.float64],
        cell_step_velocity: wp.array2d[wp.float64],
        cell_tangent_velocity_dot: wp.array2d[wp.float64],
        num_cells_array: wp.array[wp.int32],
        lanes_per_block: wp.array[wp.int32],
        mass_wrenches: wp.array2d[wp.float64],
        velocity_wrenches: wp.array2d[wp.float64],
        gravity_wrenches: wp.array2d[wp.float64],
        inertia: wp.array3d[wp.float64],
        coriolis_v: wp.array2d[wp.float64],
        gravity_force: wp.array2d[wp.float64],
    ):
        """Propagate one lane of mass and force columns through a serial chain.

        Args:
            environment: World index within the batched arrays.
            lane: Cooperative lane index assigned to this sweep.
            floating_root: Runtime root kind, used when static_floating is None.
            base_pose: Root poses in ``[qx, qy, qz, qw, x, y, z]`` order.
            v: Generalized velocities, shape ``(worlds, num_velocities)``.
            global_to_local: Active-to-local link-coordinate map; negative entries identify
                joints.
            active_dofs: Cumulative internal velocity count after each segment.
            weighted_masses: Weighted spatial inertias, with 6 diagonal or 36 row-major
                entries per item.
            gravity_base: Six-component gravity expressed in the fixed base frame, or world
                frame for a floating base.
            joint_adjoint: Stacked joint inverse adjoints, six rows per joint and world.
            joint_adjoint_dot: Time derivatives of the stacked joint inverse adjoints.
            joint_tangent: Joint tangent columns in active internal coordinates.
            joint_tangent_dot_v: Joint tangent-derivative actions, six rows per joint.
            joint_velocity: Joint relative spatial velocities, six rows per joint.
            cell_adjoint: Stacked cell inverse adjoints, six rows per cell and world.
            cell_tangent_local: Cell tangent columns in padded local coordinates.
            cell_link_velocity: Link velocities supplied by the chain interface. Their
                transformed values are available in cell_step_velocity.
            cell_step_velocity: Relative body velocities of the Magnus steps.
            cell_tangent_velocity_dot: Cell tangent-derivative actions on link velocities.
            num_cells_array: One-entry array containing the number of cells per segment.
            lanes_per_block: One-entry array containing the cooperative lane count.
            mass_wrenches: Node mass-wrench columns, shaped by ``chain_outputs()``.
            velocity_wrenches: Node convective-wrench history.
            gravity_wrenches: Node gravity-wrench history.
            inertia: Writable mass matrices, shape ``(worlds, num_velocities,
                num_velocities)``.
            coriolis_v: Writable convective forces, shape ``(worlds, num_velocities)``.
            gravity_force: Writable gravity forces, shape ``(worlds, num_velocities)``.

        Returns:
            None. Writes wrench histories and, unless projection is deferred,
            the mass matrix, convective force and gravity force. Deferred mode
            leaves composite wrenches for the projection kernel.
        """
        floating = floating_root
        if wp.static(static_floating is not None):
            floating = wp.static(static_floating)
        n = v.shape[1]
        cells = num_cells_array[0]
        segments = active_dofs.shape[0]
        nodes = segments * (cells + 1)
        mass_points = weighted_masses.shape[0] // segments
        stride = lanes_per_block[0]
        if wp.static(parallel_columns):
            # Each GPU thread owns one column; different tiles of the same
            # world may run independently because the sweep has no barriers.
            stride = n + 2
        offset = int(0)
        if floating:
            offset = 6
        root = environment * (nodes + 1) * 6

        # A column owns its output entries and history. Striding also supports
        # native CPU execution with one lane and systems wider than a block.
        slot = lane
        padding = int(0)
        end_slot = n + 2
        if wp.static(homogeneous):
            # Small batches can use spare lanes to isolate the force branches.
            # Packed descriptors expose only one world's array size, so they
            # must not infer the launch's batch size from v.shape[0].
            if stride >= n + 32 and v.shape[0] <= 64:
                padding = 30
                end_slot += padding
        while slot < end_slot:
            column = slot
            if padding > 0:
                # Forces occupy lanes 0/1; mass columns start at lane 32.
                if slot < 2:
                    column = n + slot
                elif slot < 32:
                    slot += stride
                    continue
                else:
                    column = slot - 32
            motion = wp.spatial_vectord()
            velocity = wp.spatial_vectord()
            if wp.static(not defer_projection):
                for row in range(n):
                    if column < n:
                        if row <= column:
                            inertia[environment, row, column] = wp.float64(0.0)
                    elif column == n:
                        coriolis_v[environment, row] = wp.float64(0.0)
                    else:
                        gravity_force[environment, row] = wp.float64(0.0)
            if floating:
                if column < 6:
                    motion = _root_jacobian_column(
                        _root_rotation(base_pose, environment), column
                    )
                elif column == n:
                    velocity, motion = _root_motion(
                        _root_rotation(base_pose, environment), v, environment
                    )
                elif column == n + 1:
                    motion = _root_gravity(
                        _root_rotation(base_pose, environment), gravity_base
                    )
            elif column == n + 1:
                for k in range(6):
                    motion[k] = gravity_base[k]

            node = int(0)
            while node < nodes:
                segment = node // (cells + 1)
                cell = node % (cells + 1) - 1
                first_internal = int(0)
                if segment > 0:
                    first_internal = active_dofs[segment - 1]
                fixed = bool(False)
                if cell < 0:
                    fixed = first_internal == active_dofs[segment]
                    if first_internal < active_dofs[segment]:
                        fixed = global_to_local[segment, first_internal] >= 0
                if fixed:
                    node += 1
                    continue
                if wp.static(diagonal):
                    if node == nodes - 1 and cell >= mass_points:
                        break
                current = root + (node + 1) * 6
                joint_row = (environment * segments + segment) * 6
                cell_row = ((environment * segments + segment) * cells + cell) * 6
                if not fixed:
                    if column < n:
                        if column < offset + active_dofs[segment]:
                            tangent = wp.spatial_vectord()
                            if column >= offset:
                                internal = column - offset
                                if cell < 0:
                                    tangent = _column_vector(
                                        joint_tangent, joint_row, internal
                                    )
                                else:
                                    local = global_to_local[segment, internal]
                                    if local >= 0:
                                        tangent = _column_vector(
                                            cell_tangent_local, cell_row, local
                                        )
                            if cell < 0:
                                motion = _motion_action(
                                    joint_adjoint, joint_row, motion + tangent
                                )
                            else:
                                motion = _motion_action(
                                    cell_adjoint, cell_row, motion + tangent
                                )
                    elif column == n:
                        if cell < 0:
                            velocity, motion = transport_joint_motion(
                                joint_adjoint,
                                joint_adjoint_dot,
                                joint_row,
                                velocity,
                                motion,
                                _column_vector(joint_velocity, joint_row, 0),
                                _column_vector(joint_tangent_dot_v, joint_row, 0),
                            )
                        else:
                            velocity, motion = transport_cell_motion(
                                cell_adjoint,
                                cell_row,
                                velocity,
                                motion,
                                _column_vector(cell_tangent_velocity_dot, cell_row, 0),
                                _column_vector(cell_step_velocity, cell_row, 0),
                            )
                    else:
                        if cell < 0:
                            motion = _motion_action(joint_adjoint, joint_row, motion)
                        else:
                            motion = _motion_action(cell_adjoint, cell_row, motion)
                own = wp.spatial_vectord()
                if cell >= 0 and cell < mass_points:
                    item = segment * mass_points + cell
                    own = mass_action(weighted_masses, item, motion)
                    if column == n:
                        momentum = mass_action(weighted_masses, item, velocity)
                        own += momentum_wrench(velocity, momentum)
                    elif column == n + 1:
                        own = -own
                for k in range(6):
                    if column < n:
                        mass_wrenches[current + k, column] = own[k]
                    elif column == n:
                        velocity_wrenches[current + k, 0] = own[k]
                    else:
                        gravity_wrenches[current + k, 0] = own[k]
                node += 1

            composite = wp.spatial_vectord()
            node = nodes - 1
            while node >= 0:
                segment = node // (cells + 1)
                cell = node % (cells + 1) - 1
                first_internal = int(0)
                if segment > 0:
                    first_internal = active_dofs[segment - 1]
                fixed = bool(False)
                if cell < 0:
                    fixed = first_internal == active_dofs[segment]
                    if first_internal < active_dofs[segment]:
                        fixed = global_to_local[segment, first_internal] >= 0
                if fixed:
                    node -= 1
                    continue
                if wp.static(diagonal):
                    if node == nodes - 1 and cell >= mass_points:
                        node -= 1
                        continue
                current = root + (node + 1) * 6
                joint_row = (environment * segments + segment) * 6
                cell_row = ((environment * segments + segment) * cells + cell) * 6
                if column < n:
                    composite += _column_vector(mass_wrenches, current, column)
                elif column == n:
                    composite += _column_vector(velocity_wrenches, current, 0)
                else:
                    composite += _column_vector(gravity_wrenches, current, 0)
                if not fixed:
                    if cell < 0:
                        composite = _force_action(joint_adjoint, joint_row, composite)
                    else:
                        composite = _force_action(cell_adjoint, cell_row, composite)
                    if wp.static(defer_projection):
                        for k in range(6):
                            if column < n:
                                mass_wrenches[current + k, column] = composite[k]
                            elif column == n:
                                velocity_wrenches[current + k, 0] = composite[k]
                            else:
                                gravity_wrenches[current + k, 0] = composite[k]
                    else:
                        internal = first_internal
                        end = active_dofs[segment]
                        if column < n:
                            end = wp.min(end, column - offset + 1)
                        while internal < end:
                            local = global_to_local[segment, internal]
                            tangent = wp.spatial_vectord()
                            if cell < 0 and local < 0:
                                tangent = _column_vector(
                                    joint_tangent, joint_row, internal
                                )
                            elif cell >= 0 and local >= 0:
                                tangent = _column_vector(
                                    cell_tangent_local, cell_row, local
                                )
                            value = wp.dot(tangent, composite)
                            if column < n:
                                inertia[environment, offset + internal, column] += value
                            elif column == n:
                                coriolis_v[environment, offset + internal] += value
                            else:
                                gravity_force[environment, offset + internal] += value
                            internal += 1
                node -= 1
            if wp.static(defer_projection):
                if floating:
                    for k in range(6):
                        if column < n:
                            mass_wrenches[root + k, column] = composite[k]
                        elif column == n:
                            velocity_wrenches[root + k, 0] = composite[k]
                        else:
                            gravity_wrenches[root + k, 0] = composite[k]
            else:
                if floating:
                    for row in range(6):
                        if column < n and row > column:
                            continue
                        value = wp.float64(0.0)
                        for k in range(6):
                            value += (
                                _spatial_root_jacobian_entry(
                                    base_pose, environment, k, row
                                )
                                * composite[k]
                            )
                        if column < n:
                            inertia[environment, row, column] = value
                        elif column == n:
                            coriolis_v[environment, row] = value
                        else:
                            gravity_force[environment, row] = value
                if column < n:
                    # Only this column writes either half of these symmetric entries.
                    for row in range(column):
                        inertia[environment, column, row] = inertia[
                            environment, row, column
                        ]
            slot += stride

    return chain_sweep


def make_projection_at(data_type, floating: bool) -> wp.Function:
    """Build the shared projection of one saved wrench into one output entry.

    Args:
        data_type: Warp chain descriptor type with composite-wrench histories
            and mass and force output fields.
        floating: Whether the first six coordinates describe the floating root.

    Returns:
        Function accepting a descriptor, environment index and output-entry index.
        The caller owns bounds checking and assigns each output exactly once.
    """

    @wp.func
    def project_at(data: data_type, environment: int, item: int):
        """Write one triangular mass entry or generalized force component.

        Args:
            data: Chain descriptor with completed composite-wrench histories
                and writable mass, convective-force and gravity-force outputs.
            environment: World index within the descriptor's batched arrays.
            item: Output index in ``[0, n * (n + 1) // 2 + 2 * n)``, where n
                is the velocity count. Entries enumerate the upper mass
                triangle, then convective and gravity forces.

        Returns:
            None. Writes one output entry and its symmetric counterpart for
            mass entries.
        """
        n = data.inertia.shape[1]
        row, column = projection_indices(n, item)
        offset = int(0)
        if wp.static(floating):
            offset = 6
        cells = data.num_cells_array[0]
        segments = data.active_dofs.shape[0]
        nodes = segments * (cells + 1)
        root = environment * (nodes + 1) * 6
        value = wp.float64(0.0)
        if row < offset:
            for k in range(6):
                component = wp.float64(0.0)
                if column < n:
                    component = data.mass_wrenches[root + k, column]
                elif column == n:
                    component = data.velocity_wrenches[root + k, 0]
                else:
                    component = data.gravity_wrenches[root + k, 0]
                if wp.static(floating):
                    value += (
                        _spatial_root_jacobian_entry(
                            data.base_pose, environment, k, row
                        )
                        * component
                    )
        else:
            internal = row - offset
            segment = int(0)
            while internal >= data.active_dofs[segment]:
                segment += 1
            local = data.global_to_local[segment, internal]
            first = segment * (cells + 1)
            if local < 0:
                current = root + (first + 1) * 6
                tangent = _column_vector(
                    data.joint_tangent, (environment * segments + segment) * 6, internal
                )
                if column < n:
                    value = wp.dot(
                        tangent, _column_vector(data.mass_wrenches, current, column)
                    )
                elif column == n:
                    value = wp.dot(
                        tangent, _column_vector(data.velocity_wrenches, current, 0)
                    )
                else:
                    value = wp.dot(
                        tangent, _column_vector(data.gravity_wrenches, current, 0)
                    )
            else:
                mass_points = data.weighted_masses.shape[0] // segments
                # Match the sweep's summation order. The terminal massless
                # cell has no composite wrench and may have unwritten scratch.
                cell = cells - 1
                while cell >= 0:
                    if segment == segments - 1 and cell >= mass_points:
                        cell -= 1
                        continue
                    current = root + (first + cell + 2) * 6
                    tangent = _column_vector(
                        data.cell_tangent_local,
                        ((environment * segments + segment) * cells + cell) * 6,
                        local,
                    )
                    if column < n:
                        value += wp.dot(
                            tangent,
                            _column_vector(data.mass_wrenches, current, column),
                        )
                    elif column == n:
                        value += wp.dot(
                            tangent,
                            _column_vector(data.velocity_wrenches, current, 0),
                        )
                    else:
                        value += wp.dot(
                            tangent, _column_vector(data.gravity_wrenches, current, 0)
                        )
                    cell -= 1
        if column < n:
            data.inertia[environment, row, column] = value
            data.inertia[environment, column, row] = value
        elif column == n:
            data.coriolis_v[environment, row] = value
        else:
            data.gravity_force[environment, row] = value

    return project_at


def make_projection_kernel(data_type, floating: bool) -> wp.Kernel:
    """Build a kernel projecting saved composite wrenches onto coordinates.

    Launch over ``(worlds, n * (n + 1) // 2 + 2 * n)`` after a deferred
    spatial sweep, where ``n`` is the generalized velocity count. Each mass
    entry owns its symmetric counterpart. Force entries follow the triangle.

    Args:
        data_type: Fixed- or floating-base chain data struct type.
        floating: Whether to project onto the six root velocity coordinates.

    Returns:
        Warp kernel writing the mass matrix, convective force and gravity
        force from the existing node histories without additional scratch.
    """

    project_at = make_projection_at(data_type, floating)

    @wp.kernel(enable_backward=False, module="unique")
    def project(data: data_type):
        """Project independent output entries across a homogeneous batch.

        Args:
            data: Batched chain inputs, completed composite-wrench histories
                and writable mass, convective-force and gravity-force outputs.

        Returns:
            None. Writes the mass matrix and both force vectors in place.
        """
        environment, item = wp.tid()
        project_at(data, environment, item)

    return project

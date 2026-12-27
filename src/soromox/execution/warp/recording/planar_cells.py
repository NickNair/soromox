# ruff: noqa: UP018
"""Native SE(2) cell histories for dynamics, material sampling and Warp tapes."""

from functools import cached_property
from typing import NamedTuple

import numpy as np
import warp as wp

from ..common.buffers import array
from ..common.magnus import (
    magnus_acceleration,
    magnus_jacobian_action,
    magnus_kinematics,
)
from ..common.planar_inertia import planar_momentum_wrench, planar_sectional_components
from ..common.recorded import recorded_descriptors
from ..common.se2 import (
    PlanarMotion,
    _constant_strain_operators,
    _load_planar_vector,
    _planar_spin,
    _rotate_planar_vector,
    compose_planar_motion,
    planar_pose_step,
)
from ..rod.cells.grid import PlanarCellData
from ..rod.cells.topology import active_nodes
from ..rod.samples.locations import prepare_cell_sample_locations
from ..rod.samples.planar_cells import (
    PlanarCellParameters,
    PlanarCellSamplesData,
    sample_cells,
)


@wp.func
def _basis(
    grid: PlanarCellData,
    model: PlanarCellParameters,
    rows: wp.array2d[wp.int32],
    node: int,
    segment: int,
    item: int,
    slot: int,
):
    """Read joint vectors or the two scaled link basis samples.

    Args:
        grid: Packed chain.
        model: Physical arrays for the current state.
        rows: Active planar basis rows.
        node: Packed node index.
        segment: Segment index.
        item: Flattened cell index or minus one for a joint.
        slot: Local column.

    Returns:
        Planar basis vectors in angular, x, y order.
    """
    if item < 0:
        return grid.basis[node, 0, slot], grid.basis[node, 1, slot]
    a, b = wp.vec3d(), wp.vec3d()
    axis = rows[segment, slot]
    if axis >= 0:
        a[axis] = model.link_basis_z1_values[item, slot]
        b[axis] = model.link_basis_z2_values[item, slot]
    return a, b


@wp.func
def _strain_pair(
    grid: PlanarCellData,
    model: PlanarCellParameters,
    rows: wp.array2d[wp.int32],
    q: wp.array2d[wp.float64],
    v: wp.array2d[wp.float64],
    e: int,
    node: int,
    segment: int,
    item: int,
):
    """Isolate the basis sum so reverse replay reconstructs the complete strain.

    Args:
        grid: Chain data.
        model: Physical basis samples.
        rows: Active planar components.
        q: Configurations.
        v: Optional velocities.
        e: Batch row.
        node: Packed node.
        segment: Segment index.
        item: Basis row or minus one for a joint.

    Returns:
        The two strains and, for dynamics, their rates.
    """
    x = wp.vec3d(grid.reference[node, 0])
    y = wp.vec3d(grid.reference[node, 1])
    u, w = wp.vec3d(), wp.vec3d()
    for i in range(grid.columns.shape[1]):
        a, b = _basis(grid, model, rows, node, segment, item, i)
        col = grid.columns[node, i]
        x += a * q[e, col]
        y += b * q[e, col]
        if v:
            u += a * v[e, col]
            w += b * v[e, col]
    return x, y, u, w


@wp.kernel
def _local(
    grid: PlanarCellData,
    models: wp.array[PlanarCellParameters],
    rows: wp.array2d[wp.int32],
    widths: wp.array2d[wp.float64],
    q: wp.array2d[wp.float64],
    v: wp.array2d[wp.float64],
    increments: wp.array2d[wp.vec3d],
    transforms: wp.array2d[wp.mat33d],
    columns: wp.array3d[wp.vec3d],
    velocities: wp.array2d[wp.vec3d],
    biases: wp.array2d[wp.vec3d],
):
    """Evaluate full steps in parallel for sampling and recorded dynamics.

    Args:
        grid: Packed chain in traversal order.
        models: Physical bindings by state.
        rows: Planar component of each link column.
        widths: Normalized cell widths.
        q: Configurations.
        v: Velocities, omitted for standalone samples.
        increments: Integrated twists for pose reconstruction.
        transforms: Inverse adjoints.
        columns: Local body Jacobian columns.
        velocities: Local body velocities.
        biases: Local bias accelerations.

    Returns:
        None. Fills the requested local quantities.
    """
    e, node = wp.tid()
    model = models[0 if models.shape[0] == 1 else e]
    cells = widths.shape[1]
    source = grid.sources[node][0]
    segment = source // (cells + 1)
    cell = source % (cells + 1) - 1
    length = wp.float64(1.0)
    item = wp.int32(-1)
    if cell >= 0:
        item = segment * cells + cell
        length = model.segment_lengths[segment] * widths[segment, cell]
    x, y, u, w = _strain_pair(grid, model, rows, q, v, e, node, segment, item)
    omega, rate, h, k = magnus_kinematics(x, y, u, w, length, 0)
    if increments:
        increments[e, node] = omega
    if columns:
        X, T, vel, bias = _constant_strain_operators(
            omega, rate, wp.float64(1.0), wp.float64(0.0), wp.float64(0.0)
        )
        transforms[e, node] = X
        if v:
            velocities[e, node] = vel
            biases[e, node] = bias + T * magnus_acceleration(
                x, y, u, w, wp.vec3d(), wp.vec3d(), h, k
            )
        for i in range(grid.columns.shape[1]):
            a, b = _basis(grid, model, rows, node, segment, item, i)
            columns[e, node, i] = T * magnus_jacobian_action(x, y, a, b, h, k)


@wp.kernel
def _chain(
    grid: PlanarCellData,
    base: wp.vec3d,
    q: wp.array2d[wp.float64],
    increments: wp.array2d[wp.vec3d],
    transforms: wp.array2d[wp.mat33d],
    columns: wp.array3d[wp.vec3d],
    poses: wp.array2d[wp.vec3d],
    jac: wp.array3d[wp.vec3d],
):
    """Retain each parent pose and body column for Warp's reverse sweep.

    Args:
        grid: Node ranges for each internal velocity.
        base: Mount pose for a fixed base.
        q: Current configurations.
        increments: Integrated local twists.
        transforms: Relative adjoints.
        columns: Local Jacobian contributions.
        poses: World poses including the base.
        jac: Body Jacobians including the base.

    Returns:
        None. Each thread owns one column or the pose history.
    """
    e, col = wp.tid()
    if poses and (not jac or col == q.shape[1]):
        poses[e, 0] = _load_planar_vector(q, e) if grid.floating else base
        for i in range(increments.shape[1]):
            p = poses[e, i]
            poses[e, i + 1] = planar_pose_step(
                p[0], p[1], p[2], increments[e, i], wp.float64(1.0), wp.float64(0.0)
            )
    else:
        root = wp.vec3d()
        span = wp.vec3i()
        offset = 3 if grid.floating else 0
        if col < offset:
            axis = wp.vec3d()
            axis[col] = wp.float64(1.0)
            root = _rotate_planar_vector(-q[e, 0], axis)
        else:
            span = grid.ranges[col - offset]
        jac[e, col, 0] = root
        for i in range(transforms.shape[1]):
            body = transforms[e, i] * jac[e, col, i]
            if i >= span[0] and i < span[0] + span[1]:
                body += columns[e, i, span[2]]
            jac[e, col, i + 1] = body


@wp.kernel
def _motion(
    grid: PlanarCellData,
    q: wp.array2d[wp.float64],
    v: wp.array2d[wp.float64],
    transforms: wp.array2d[wp.mat33d],
    velocities: wp.array2d[wp.vec3d],
    biases: wp.array2d[wp.vec3d],
    velocity: wp.array2d[wp.vec3d],
    bias: wp.array2d[wp.vec3d],
    gravity: wp.array2d[wp.vec3d],
):
    """Compose local motions while retaining each entrance for the adjoint.

    Args:
        grid: Base type and gravity.
        q: Configuration rows.
        v: Velocity rows.
        transforms: Inverse adjoints.
        velocities: Relative velocities.
        biases: Relative bias accelerations.
        velocity: Body velocity history.
        bias: Body bias history.
        gravity: Signed gravity history.

    Returns:
        None. Writes the three histories for one state.
    """
    e = wp.tid()
    vel, acc = wp.vec3d(), wp.vec3d()
    g = -grid.gravity[0]
    if grid.floating:
        vel = _rotate_planar_vector(-q[e, 0], _load_planar_vector(v, e))
        acc = -_planar_spin(vel[0], vel)
        g = _rotate_planar_vector(-q[e, 0], g)
    velocity[e, 0] = vel
    bias[e, 0] = acc
    gravity[e, 0] = g
    for i in range(transforms.shape[1]):
        X = transforms[e, i]
        step = PlanarMotion(X, velocities[e, i], biases[e, i])
        speed, convective = compose_planar_motion(
            step, X * velocity[e, i], X * bias[e, i]
        )
        velocity[e, i + 1] = speed
        bias[e, i + 1] = convective
        gravity[e, i + 1] = X * gravity[e, i]


@wp.func
def _mass(m: wp.array2d[wp.float64], row: int, x: wp.vec3d):
    """Apply the planar block of a physical inertia.

    Args:
        m: Spatial diagonal or row-major full inertias.
        row: Quadrature or tip entry.
        x: Planar motion.

    Returns:
        Angular momentum about Z and linear momentum in XY.
    """
    angular, linear_x, linear_y = planar_sectional_components(m, row, x)
    return wp.vec3d(angular, linear_x, linear_y)


@wp.kernel
def _wrench(
    grid: PlanarCellData,
    models: wp.array[PlanarCellParameters],
    jac: wp.array3d[wp.vec3d],
    velocity: wp.array2d[wp.vec3d],
    bias: wp.array2d[wp.vec3d],
    gravity: wp.array2d[wp.vec3d],
    forces: wp.array3d[wp.vec3d],
):
    """Compute mass actions and bias and gravity wrenches at each node.

    Args:
        grid: Packed node to mass indices.
        models: Shared or per-state physical parameters.
        jac: Body Jacobian columns, omitted for forces alone.
        velocity: Body velocities.
        bias: Convective accelerations.
        gravity: Signed local gravity.
        forces: Output wrenches with bias and gravity last.

    Returns:
        None. Massless nodes contribute zero.
    """
    e, col, node = wp.tid()
    m = models[0 if models.shape[0] == 1 else e].weighted_masses
    item = grid.sources[node][1]
    value = wp.vec3d()
    if item >= 0:
        if col < forces.shape[1] - 2:
            value = _mass(m, item, jac[e, col, node + 1])
        elif col == forces.shape[1] - 2:
            vel = velocity[e, node + 1]
            value = _mass(m, item, bias[e, node + 1]) + planar_momentum_wrench(
                vel, _mass(m, item, vel)
            )
        else:
            value = _mass(m, item, gravity[e, node + 1])
    forces[e, col, node] = value


@wp.kernel
def _accumulate_wrenches(
    transforms: wp.array2d[wp.mat33d],
    forces: wp.array3d[wp.vec3d],
    wrenches: wp.array3d[wp.vec3d],
):
    """Transport the bias and gravity wrenches from the tip to the base.

    Args:
        transforms: Inverse adjoints from parent to child.
        forces: Local bias and gravity wrenches.
        wrenches: Subtree wrenches at each node exit, retained for the tape.

    Returns:
        None. Each thread writes one column for one state.
    """
    e, col = wp.tid()
    last = forces.shape[2] - 1
    wrenches[e, col, last] = forces[e, col, last]
    for node in range(last - 1, -1, -1):
        child = wp.transpose(transforms[e, node + 1]) * wrenches[e, col, node + 1]
        wrenches[e, col, node] = forces[e, col, node] + child


@wp.kernel
def _project_forces(
    grid: PlanarCellData,
    q: wp.array2d[wp.float64],
    transforms: wp.array2d[wp.mat33d],
    columns: wp.array3d[wp.vec3d],
    wrenches: wp.array3d[wp.vec3d],
    bias: wp.array2d[wp.float64],
    gravity: wp.array2d[wp.float64],
):
    """Project accumulated wrenches without materializing the body Jacobians.

    Args:
        grid: Local column ranges for each internal coordinate.
        q: Configurations including the floating base angle when present.
        transforms: Inverse adjoints, including the first step from the base.
        columns: Local motion columns at each node.
        wrenches: Accumulated bias and gravity in body coordinates.
        bias: Generalized bias forces.
        gravity: Generalized gravity forces.

    Returns:
        None. Writes one component of bias or gravity.
    """
    e, row, col = wp.tid()
    offset = 3 if grid.floating else 0
    total = wp.float64(0.0)
    if row < offset:
        base = wp.transpose(transforms[e, 0]) * wrenches[e, col, 0]
        total = _rotate_planar_vector(q[e, 0], base)[row]
    else:
        span = grid.ranges[row - offset]
        # Dynamics can omit massless cells at the tip of the sampling grid.
        end = wp.min(span[0] + span[1], wrenches.shape[2])
        for node in range(span[0], end):
            total += wp.dot(columns[e, node, span[2]], wrenches[e, col, node])
    if col == 0:
        bias[e, row] = total
    else:
        gravity[e, row] = total


@wp.kernel
def _project(
    jac: wp.array3d[wp.vec3d],
    forces: wp.array3d[wp.vec3d],
    inertia: wp.array3d[wp.float64],
    bias: wp.array2d[wp.float64],
    gravity: wp.array2d[wp.float64],
):
    """Project the recorded point wrenches into generalized coordinates.

    Args:
        jac: Body Jacobian at the root and node exits.
        forces: Local wrenches excluding the root.
        inertia: Optional mass matrix destination.
        bias: Bias force destination.
        gravity: Gravity force destination.

    Returns:
        None. Writes one generalized force or mass entry.
    """
    e, row, col = wp.tid()
    total = wp.float64(0.0)
    for node in range(forces.shape[2]):
        total += wp.dot(jac[e, row, node + 1], forces[e, col, node])
    if col < forces.shape[1] - 2:
        inertia[e, row, col] = total
    elif col == forces.shape[1] - 2:
        bias[e, row] = total
    else:
        gravity[e, row] = total


class _History(NamedTuple):
    """Node values retained for repeated material queries.

    Attributes:
        models: Physical arrays used to compute the nodes.
        q: Planar configurations.
        poses: World poses at the base and node exits.
        jac: Body Jacobians at these poses.
    """

    models: wp.array
    q: wp.array
    poses: wp.array
    jac: wp.array


class PlanarCellRecording:
    """Bind planar cell data to standalone and recorded sampling and dynamics."""

    def __init__(self, model, grid):
        """Retain the fixed topology and per-segment physical defaults.

        Args:
            model: Validated planar GVS view.
            grid: Evaluator's shared cell grid.
        """
        self.model, self.grid, self.device = model.spatial, grid, grid.device
        op = grid.operands
        self.rows = array(op.link_basis_rows, self.device)
        self.widths = array(op.cell_widths, self.device)
        self.cells = op.num_cells
        self.lengths = np.asarray(op.segment_lengths)
        authored = grid.source
        self.defaults = PlanarCellParameters()
        self.defaults.segment_lengths = array(self.lengths, self.device)
        for name in ("link_basis_z1_values", "link_basis_z2_values", "weighted_masses"):
            values = np.asarray(
                authored.weighted_inertias
                if name == "weighted_masses"
                else getattr(authored, name)
            )
            setattr(
                self.defaults,
                name,
                array(values.reshape(-1, values.shape[-1]), self.device),
            )
        self.nominal = recorded_descriptors(
            [self.defaults], PlanarCellParameters, device=self.device
        )

    @cached_property
    def geometry(self):
        """Bind the basis family and complete traversal for sampling.

        Returns:
            Sample geometry including the fixed mount and segment boundary indices.
        """
        source = self.model
        op = self.grid.operands
        data = PlanarCellSamplesData()
        mount = np.asarray(source.g0)
        data.base = wp.vec3d(
            np.arctan2(mount[1, 0], mount[0, 0]), mount[0, 3], mount[1, 3]
        )
        data.starts = array(np.r_[0.0, np.cumsum(self.lengths)], self.device)
        data.points = array(source.integration_points, self.device)
        active = np.asarray(active_nodes(op, op.weighted_inertias.shape[1]))[:, 0]
        data.first = array(
            np.searchsorted(active, np.arange(op.num_segments) * (self.cells + 1) + 1),
            self.device,
        )
        data.rows = array(source.link_basis_rows, self.device)
        data.family = array(source.basis_type_index, self.device)
        data.active = array(
            np.asarray(source.basis_active_params, dtype=np.float64), self.device
        )
        data.orders = array(
            np.asarray(source.basis_order_params, dtype=np.float64), self.device
        )
        data.magnus = array(
            np.asarray([source.Z1, source.Z2], dtype=np.float64), self.device
        )
        data.scaled = source.scale_rotational_basis_by_length
        return data

    def locations(self, s):
        """Bind material samples to the undeformed rod.

        Args:
            s: Reference distances in metres.

        Returns:
            Segment indices, cell indices and segment fractions.
        """
        return prepare_cell_sample_locations(
            self.lengths, self.model.integration_points, s, self.device
        )

    def _models(self, parameters):
        """Bind current lengths, basis coefficients and masses.

        Args:
            parameters: Prepared physical arrays in batch order.

        Returns:
            Descriptor array retaining the physical inputs for the tape.
        """
        if not parameters or all(p is None for p in parameters):
            return self.nominal
        if all(p is parameters[0] for p in parameters):
            parameters = parameters[:1]
        entries = []
        for p in parameters:
            entry = PlanarCellParameters()
            for name in PlanarCellParameters.vars:
                value = getattr(self.defaults if p is None else p, name)
                original = getattr(self.defaults, name)
                if (
                    value.device != self.device
                    or value.dtype != wp.float64
                    or not value.is_contiguous
                    or (
                        value.shape != original.shape
                        and not (
                            name == "weighted_masses"
                            and value.shape == (original.shape[0], 36)
                        )
                    )
                ):
                    raise ValueError(f"Incompatible {name} for planar GVS")
                setattr(entry, name, value)
            entries.append(entry)
        return recorded_descriptors(entries, PlanarCellParameters, device=self.device)

    def prepare_sampling(self, batch, *, jacobian):
        """Bind constants and a reusable primal workspace before graph capture.

        Args:
            batch: Number of states.
            jacobian: Retain the columns needed for Jacobian queries.

        Returns:
            Sampling workspace for a single consumer.
        """
        _ = self.geometry
        return self._workspace(
            batch,
            self.grid.operands.num_velocities,
            samples=True,
            dynamics=False,
            jacobian=jacobian,
            grad=False,
        )

    def _workspace(self, batch, n, *, samples, dynamics, jacobian, grad):
        """Allocate one set of node outputs per consumer.

        Args:
            batch: State count.
            n: Generalized velocity count.
            samples: Retain poses through the last link tip.
            dynamics: Include motion outputs.
            jacobian: Retain the cumulative body columns for inertia or sampling.
            grad: Allocate adjoints.

        Returns:
            Local motion arrays and the two optional histories.
        """
        grid = self.grid.sampling_data if samples else self.grid.data
        nodes = grid.lengths.shape[0]

        def empty(*shape, dtype=wp.vec3d):
            """Allocate node storage on the evaluator device."""
            return wp.empty(
                (batch, *shape), dtype=dtype, device=self.device, requires_grad=grad
            )

        local = [
            empty(nodes) if samples else None,
            empty(nodes, dtype=wp.mat33d) if dynamics or jacobian else None,
            empty(nodes, grid.columns.shape[1]) if dynamics or jacobian else None,
            empty(nodes) if dynamics else None,
            empty(nodes) if dynamics else None,
        ]
        return (
            grid,
            local,
            empty(nodes + 1) if samples else None,
            empty(n, nodes + 1) if jacobian else None,
        )

    def nodes(self, workspace, models, q, v=None):
        """Propagate poses and body columns once for all samples.

        Args:
            workspace: Private arrays for this operation.
            models: Physical descriptor array.
            q: Planar configuration batch.
            v: Velocity batch for dynamics.

        Returns:
            Node history for repeated sampling, or None for forces alone.
        """
        grid, local, poses, jac = workspace
        wp.launch(
            _local,
            (q.shape[0], grid.lengths.shape[0]),
            [grid, models, self.rows, self.widths, q, v],
            local,
            device=self.device,
        )
        width = (q.shape[1] if jac is not None else 0) + int(poses is not None)
        if not width:
            return None
        base = self.geometry.base if poses is not None else wp.vec3d()
        wp.launch(
            _chain,
            (q.shape[0], width),
            [grid, base, q, *local[:3]],
            [poses, jac],
            device=self.device,
        )
        return _History(models, q, poses, jac)

    def record(
        self,
        q,
        v,
        *,
        include_inertia=True,
        retain_kinematics=False,
        parameters=(),
        nodes_only=False,
    ):
        """Record a planar sweep with fresh adjoints on each call.

        Args:
            q: Configuration rows.
            v: Velocity rows.
            include_inertia: Include the full mass matrix.
            retain_kinematics: Store poses and Jacobians for subsequent samples.
            parameters: Physical values in world order.
            nodes_only: Stop after computing the sampling history.

        Returns:
            Dynamics tuple and optional retained planar history.
        """
        batch, n = q.shape
        grad = wp._src.context.runtime.tape is not None
        workspace = self._workspace(
            batch,
            n,
            samples=nodes_only or retain_kinematics,
            dynamics=not nodes_only,
            jacobian=nodes_only or retain_kinematics or include_inertia,
            grad=grad,
        )
        grid, local, _, jac = workspace
        models = self._models(parameters)
        history = self.nodes(workspace, models, q, None if nodes_only else v)
        if nodes_only:
            return None, history
        nodes = grid.lengths.shape[0]
        motion = [
            wp.empty(
                (batch, nodes + 1),
                dtype=wp.vec3d,
                device=self.device,
                requires_grad=grad,
            )
            for _ in range(3)
        ]
        wp.launch(
            _motion,
            batch,
            [grid, q, v, local[1], *local[3:]],
            motion,
            device=self.device,
        )
        count = n + 2 if include_inertia else 2
        forces = wp.empty(
            (batch, count, nodes),
            dtype=wp.vec3d,
            device=self.device,
            requires_grad=grad,
        )
        wp.launch(
            _wrench,
            forces.shape,
            [grid, models, jac, *motion],
            [forces],
            device=self.device,
        )
        outputs = tuple(
            wp.empty(shape, dtype=wp.float64, device=self.device, requires_grad=grad)
            if shape
            else None
            for shape in [
                (batch, n, n) if include_inertia else None,
                (batch, n),
                (batch, n),
            ]
        )
        if include_inertia:
            wp.launch(
                _project,
                (batch, n, count),
                [jac, forces],
                list(outputs),
                device=self.device,
            )
        else:
            wrenches = wp.empty_like(forces)
            wp.launch(
                _accumulate_wrenches,
                (batch, count),
                [local[1], forces],
                [wrenches],
                device=self.device,
            )
            wp.launch(
                _project_forces,
                (batch, n, count),
                [grid, q, local[1], local[2], wrenches],
                list(outputs[1:]),
                device=self.device,
            )
        return outputs, history if retain_kinematics else None

    def sample_into(self, nodes, locations, distances, poses, jac):
        """Write requested samples from a prepared or recorded chain.

        Args:
            nodes: Retained node poses and columns.
            locations: Fixed material locations or three absent arrays.
            distances: Runtime distances or None.
            poses: Optional planar poses.
            jac: Optional world Jacobians.

        Returns:
            None. Writes the requested quantities in material point order.
        """
        target = jac if poses is None else poses
        wp.launch(
            sample_cells,
            target.shape[:2],
            [self.geometry, self.grid.sampling_data, *nodes, distances, *locations],
            [poses, jac],
            device=self.device,
        )

    def sample(self, nodes, locations, *, pose_only):
        """Record fixed samples on the tape that produced the nodes.

        Args:
            nodes: Retained chain history.
            locations: Fixed sample indices and fractions.
            pose_only: Skip the Jacobian output.

        Returns:
            Planar poses and optional world Jacobians.
        """
        shape = (nodes.q.shape[0], locations.segments.size, 3)
        grad = wp._src.context.runtime.tape is not None
        poses = wp.empty(
            shape, dtype=wp.float64, device=self.device, requires_grad=grad
        )
        jac = (
            None
            if pose_only
            else wp.empty(
                (*shape, nodes.q.shape[1]),
                dtype=wp.float64,
                device=self.device,
                requires_grad=grad,
            )
        )
        self.sample_into(nodes, locations, None, poses, jac)
        return poses, jac

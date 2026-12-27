# ruff: noqa: UP018
"""Native SE(2) cell histories for material sampling and its Jets."""

from functools import cached_property
from typing import NamedTuple

import numpy as np
import warp as wp

from ..common.buffers import array
from ..common.magnus import (
    magnus_increment,
    magnus_jacobian_action,
    magnus_weights,
)
from ..common.recorded import recorded_descriptors
from ..common.se2 import (
    _constant_strain_operators,
    _load_planar_vector,
    _rotate_planar_vector,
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
        e: Batch row.
        node: Packed node.
        segment: Segment index.
        item: Basis row or minus one for a joint.

    Returns:
        The two strains at the Gauss nodes.
    """
    x = wp.vec3d(grid.reference[node, 0])
    y = wp.vec3d(grid.reference[node, 1])
    for i in range(grid.columns.shape[1]):
        a, b = _basis(grid, model, rows, node, segment, item, i)
        col = grid.columns[node, i]
        x += a * q[e, col]
        y += b * q[e, col]
    return x, y


@wp.kernel
def _local(
    grid: PlanarCellData,
    models: wp.array[PlanarCellParameters],
    rows: wp.array2d[wp.int32],
    widths: wp.array2d[wp.float64],
    q: wp.array2d[wp.float64],
    increments: wp.array2d[wp.vec3d],
    transforms: wp.array2d[wp.mat33d],
    columns: wp.array3d[wp.vec3d],
):
    """Evaluate full steps in parallel for material sampling.

    Args:
        grid: Packed chain in traversal order.
        models: Physical bindings by state.
        rows: Planar component of each link column.
        widths: Normalized cell widths.
        q: Configurations.
        increments: Integrated twists for pose reconstruction.
        transforms: Inverse adjoints.
        columns: Local body Jacobian columns.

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
    x, y = _strain_pair(grid, model, rows, q, e, node, segment, item)
    h, k = magnus_weights(length)
    omega = magnus_increment(x, y, h, k)
    increments[e, node] = omega
    if columns:
        X, T, _, _ = _constant_strain_operators(
            omega, wp.vec3d(), wp.float64(1.0), wp.float64(0.0), wp.float64(0.0)
        )
        transforms[e, node] = X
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
    """Bind the planar cell grid and sampling geometry shared with Jets."""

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

    def prepare_sampling(self, batch, *, jacobian):
        """Bind constants and a reusable primal workspace before graph capture.

        Args:
            batch: Number of states.
            jacobian: Retain the columns needed for Jacobian queries.

        Returns:
            Sampling workspace for a single consumer.
        """
        _ = self.geometry
        grid = self.grid.sampling_data
        nodes = grid.lengths.shape[0]
        n = self.grid.operands.num_velocities
        local = [
            wp.empty((batch, nodes), dtype=wp.vec3d, device=self.device),
            wp.empty((batch, nodes), dtype=wp.mat33d, device=self.device)
            if jacobian
            else None,
            wp.empty(
                (batch, nodes, grid.columns.shape[1]),
                dtype=wp.vec3d,
                device=self.device,
            )
            if jacobian
            else None,
        ]
        poses = wp.empty((batch, nodes + 1), dtype=wp.vec3d, device=self.device)
        jac = (
            wp.empty((batch, n, nodes + 1), dtype=wp.vec3d, device=self.device)
            if jacobian
            else None
        )
        return grid, local, poses, jac

    def nodes(self, workspace, models, q):
        """Propagate poses and body columns once for all samples.

        Args:
            workspace: Private arrays for this operation.
            models: Physical descriptor array.
            q: Planar configuration batch.

        Returns:
            Node history that can be sampled repeatedly.
        """
        grid, local, poses, jac = workspace
        wp.launch(
            _local,
            (q.shape[0], grid.lengths.shape[0]),
            [grid, models, self.rows, self.widths, q],
            local,
            device=self.device,
        )
        width = q.shape[1] + 1 if jac is not None else 1
        wp.launch(
            _chain,
            (q.shape[0], width),
            [grid, self.geometry.base, q, *local],
            [poses, jac],
            device=self.device,
        )
        return _History(models, q, poses, jac)

    def sample_into(self, nodes, locations, distances, poses, jac):
        """Write requested samples from a prepared chain.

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

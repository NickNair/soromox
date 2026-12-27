"""Per-segment material derivatives at fixed state and geometry."""

import warp as wp

from ..common.buffers import _require_forward_mode
from ..outputs import MaterialOperators
from ..rod.cells.grid import PlanarCellData
from ..rod.jets import J
from ..rod.jets.cells import planar as planar_cells
from ..rod.jets.common import model_at
from ..rod.jets.motion import planar, spatial
from ..rod.jets.points import planar as planar_points
from ..rod.jets.projection.planar import project_segment, segment_forces
from ..rod.jets.projection.spatial import apply_sectional_inertia
from ..rod.jets.spatial import SpatialRodJetData
from ._parameter_kernels import _DesignJVPData
from .parameters import RodDesignParametersBatch, _DesignJVPWorkspace

wp.set_module_options({"enable_backward": False, "max_unroll": 1})


@wp.func
def _store_density(
    world: int,
    segment: int,
    i: int,
    j: int,
    value: wp.float64,
    inertia: wp.array4d[wp.float64],
    bias: wp.array3d[wp.float64],
    gravity: wp.array3d[wp.float64],
):
    """Write a density contribution with the dynamics sign convention.

    Args:
        world: Batch row.
        segment: Density column.
        i: Generalized velocity row.
        j: Inertia column followed by bias and gravity.
        value: Projected force direction.
        inertia: Mass matrix derivatives.
        bias: Velocity bias derivatives.
        gravity: Signed gravity derivatives.

    Returns:
        None. Writes one operator entry.
    """
    n = bias.shape[2]
    if j < n:
        inertia[world, segment, i, j] = value
    elif j == n:
        bias[world, segment, i] = value
    else:
        gravity[world, segment, i] = -value


@wp.kernel
def _spatial_density(
    models: wp.array[SpatialRodJetData],
    history: wp.array3d[spatial.SpatialVectorJet],
    inertia: wp.array4d[wp.float64],
    bias: wp.array3d[wp.float64],
    gravity: wp.array3d[wp.float64],
):
    """Reduce each segment separately before the generalized force sum.

    Args:
        models: Shared or independent spatial rod operands.
        history: Jacobians and prepared wrenches from one motion sweep.
        inertia: Generalized inertia derivatives.
        bias: Velocity bias derivatives.
        gravity: Signed gravity derivatives.

    Returns:
        None. Writes every density column including masked full inertia rows.
    """
    world, i, j = wp.tid()
    model = model_at(models, world)
    segments = model.segment_lengths.shape[0]
    stride = history.shape[1] // segments
    for s in range(segments):
        total = wp.float64(0.0)
        for p in range(stride):
            k = s * stride + p
            y = history[world, k, i]
            f = history[world, k, j]
            if j < bias.shape[2]:
                f = apply_sectional_inertia(model, k, f)
            total += (wp.dot(y.w, f.w) + wp.dot(y.u, f.u)).grad[0]
        _store_density(world, s, i, j, total, inertia, bias, gravity)


@wp.kernel
def _planar_cell_density(
    models: wp.array[planar_cells.PlanarCellJetData],
    grid: PlanarCellData,
    history: wp.array3d[J.vec3],
    forces: wp.array3d[J.vec3],
    inertia: wp.array4d[wp.float64],
    bias: wp.array3d[wp.float64],
    gravity: wp.array3d[wp.float64],
):
    """Reduce planar cell wrenches in segment order, skipping omitted joints.

    Args:
        models: Planar cell descriptors in batch order.
        grid: Active node indices in joint and cell order.
        history: Body Jacobian columns.
        forces: Inertia, bias and gravity wrenches from the Jet sweep.
        inertia: Generalized inertia derivatives.
        bias: Velocity bias derivatives.
        gravity: Signed gravity derivatives.

    Returns:
        None. Writes each segment contribution before summation.
    """
    world, i, j = wp.tid()
    model = model_at(models, world)
    node = wp.int32(0)
    for segment in range(model.segment_lengths.shape[0]):
        total = wp.float64(0.0)
        while node < grid.sources.shape[0]:
            if grid.sources[node][0] // (model.cells + 1) != segment:
                break
            total += wp.dot(history[world, i, node], forces[world, j, node]).grad[0]
            node += 1
        _store_density(world, segment, i, j, total, inertia, bias, gravity)


@wp.kernel
def _planar_point_density(
    models: wp.array[planar_points.PlanarPointJetData],
    q: wp.array2d[J.scalar],
    operators: wp.array3d[planar.PlanarMotionJet],
    parent: wp.array3d[J.vec3],
    local: wp.array3d[J.vec3],
    inertia: wp.array4d[wp.float64],
    bias: wp.array3d[wp.float64],
    gravity: wp.array3d[wp.float64],
):
    """Propagate a single segment's reaction to its ancestors in SE(2).

    Args:
        models: Shared or independent planar operands.
        q: Configurations with zero state direction.
        operators: Segment motion maps.
        parent: Entrance reactions per quadrature point or segment.
        local: Forces in local strain coordinates.
        inertia: Generalized inertia derivatives.
        bias: Velocity bias derivatives.
        gravity: Signed gravity derivatives.

    Returns:
        None. Writes density columns for internal and floating coordinates.
    """
    world, column, j = wp.tid()
    model = model_at(models, world)
    samples = parent.shape[1] // model.indices.shape[0]
    last = model.points.shape[1] - 1
    # Only the segment whose density varies contributes local forces.
    parent_force, local_force = segment_forces(parent, local, samples, world, column, j)
    child = J.vec3()
    for r in range(column + 1):
        s = column - r
        tip = operators[world, s, last]
        wrench, child = project_segment(tip, child, parent_force, local_force)
        parent_force, local_force = J.vec3(), J.vec3()
        for k in range(3):
            i = model.indices[s, k]
            if i >= 0:
                value = model.scales[s, k] * wrench[k]
                _store_density(
                    world, column, i, j, value.grad[0], inertia, bias, gravity
                )
    if model.floating:
        angle = q[world, 0]
        base = planar.rotate(wp.cos(angle), wp.sin(angle), child)
        for k in range(3):
            _store_density(world, column, k, j, base[k].grad[0], inertia, bias, gravity)


@wp.kernel
def _material_matrices(
    rows: wp.array[_DesignJVPData],
    indices: wp.array[wp.int32],
    stiffness: wp.array3d[wp.float64],
    damping: wp.array3d[wp.float64],
    dstiffness: wp.array4d[wp.float64],
    ddamping: wp.array4d[wp.float64],
):
    """Project the constant passive operators and all their material columns.

    Args:
        rows: Section properties seeded with a unit Young's modulus direction.
        indices: Unique physical design index per world.
        stiffness: Ordinary internal stiffness matrices.
        damping: Ordinary internal damping matrices.
        dstiffness: Stiffness derivatives in material order.
        ddamping: Damping derivatives in material order.

    Returns:
        None. Fills the ordinary matrices and nonzero derivative blocks.
    """
    world, i, j = wp.tid()
    data = rows[indices[world]]
    rod = data.primal
    count = rod.length.shape[0]
    k = wp.float64(rod.joint_stiffness[i, j])
    c = wp.float64(rod.joint_damping[i, j])
    for s in range(count):
        a, b = rod.mapping[s, i], rod.mapping[s, j]
        if a >= 0 and b >= 0:
            e, g = rod.young_modulus[s], rod.shear_modulus[s]
            ke, kg, ce, cg, viscosity = (
                wp.float64(0.0),
                wp.float64(0.0),
                wp.float64(0.0),
                wp.float64(0.0),
                wp.float64(0.0),
            )
            for p in range(data.integration_weights.shape[1]):
                for axis in range(6):
                    weight = (
                        data.basis[s, p, axis, a].value
                        * data.basis[s, p, axis, b].value
                        * data.integration_weights[s, p].value
                    )
                    elastic = data.elastic_diag[s, p, axis]
                    viscous = data.viscous_diag[s, p, axis]
                    k += weight * elastic.value
                    c += weight * viscous.value
                    # Scaling E and G together preserves Poisson's ratio.
                    # Euler's homogeneous function identity therefore gives
                    # E K_E + G K_G = K and E C_E + G C_G = 0.
                    ke += weight * elastic.grad[0]
                    kg += weight * (elastic.value - e * elastic.grad[0]) / g
                    ce += weight * viscous.grad[0]
                    cg -= weight * e * viscous.grad[0] / g
                    # Unit viscosity follows the section law even at eta=0.
                    # Axial and bending modes use three times the geometric moment.
                    unit = elastic.value / g
                    if axis >= 1 and axis <= 3:
                        unit = wp.float64(3.0) * elastic.value / e
                    viscosity += weight * unit
            dstiffness[world, count + s, i, j] = ke
            dstiffness[world, 2 * count + s, i, j] = kg
            ddamping[world, count + s, i, j] = ce
            ddamping[world, 2 * count + s, i, j] = cg
            ddamping[world, 3 * count + s, i, j] = viscosity
    stiffness[world, i, j] = k
    damping[world, i, j] = c


class _MaterialJacobian:
    """Reusable operator Jacobian for worlds with a common topology."""

    def __init__(self, dynamics, batch):
        """Allocate one motion row per world and one section row per design.

        Args:
            dynamics: Prepared dense dynamics evaluator.
            batch: Physical designs in world order.

        Returns:
            None. Retains the workspaces and zero state directions.
        """
        owner = dynamics.owner
        model, device = owner.model, owner.device
        self.device = device
        worlds = owner.batch_size
        if (
            not isinstance(batch, RodDesignParametersBatch)
            or len(batch.parameters) != worlds
            or any(
                p is None or p.model is not model or p.device != device
                for p in batch.parameters
            )
        ):
            raise ValueError(
                "Provide one matching physical design per world on the evaluator device"
            )
        self.batch = batch
        self.work = _DesignJVPWorkspace(batch.unique)
        one = wp.ones_like(batch.unique[0].length, requires_grad=False)
        self.seeds = [{"density": one, "young_modulus": one} for _ in batch.unique]
        ids = {p: i for i, p in enumerate(batch.unique)}
        indices = [ids[p] for p in batch.parameters]
        self.indices = wp.array(indices, dtype=wp.int32, device=device)
        self.parameters = [self.work.outputs[i] for i in indices]
        self.push = dynamics._prepare_jvp(worlds, True)
        self.dq = wp.zeros(dynamics._q, dtype=wp.float64, device=device)
        self.dv = wp.zeros(dynamics._v, dtype=wp.float64, device=device)
        segments = batch.unique[0].segments
        n, internal = model.num_velocities, model.num_internal_dofs

        def allocate(*shape):
            """Allocate an output, initially zero for structurally absent entries.

            Args:
                shape: Dimensions after the leading world axis.

            Returns:
                Contiguous FP64 device array.
            """
            return wp.zeros((worlds, *shape), dtype=wp.float64, device=device)

        terms = self.push.results[0]
        self.values = MaterialOperators(
            terms.inertia,
            terms.bias,
            terms.gravity,
            allocate(internal, internal),
            allocate(internal, internal),
        )
        width = 4 * segments
        self.columns = MaterialOperators(
            allocate(width, n, n),
            allocate(width, n),
            allocate(width, n),
            allocate(width, internal, internal),
            allocate(width, internal, internal),
        )

        # The Jet sweep writes into persistent buffers. Only the input
        # descriptors can change when a caller replaces a physical array.
        buffers = self.push.projection_inputs
        rows = n
        if owner._planar_gvs:
            kernel = _planar_cell_density
            inputs = [owner._cell_grid.data, *buffers]
        elif model.is_planar:
            kernel = _planar_point_density
            rows = segments
            inputs = [self.push.inputs[0][1], *buffers]
        else:
            kernel = _spatial_density
            inputs = [buffers]
        self._density = wp.launch(
            kernel,
            (worlds, rows, n + 2),
            [None, *inputs, *self.columns[:3]],
            device=device,
            record_cmd=True,
        )
        self._matrices = wp.launch(
            _material_matrices,
            self.values.stiffness.shape,
            [None, self.indices, *self.values[3:], *self.columns[3:]],
            device=device,
            record_cmd=True,
        )

    def __call__(self, q, v):
        """Refresh all designs and project the motion once per state.

        Args:
            q: Configuration rows in world order.
            v: Generalized velocity rows in world order.

        Returns:
            Reusable pair of operator values and Jacobians. Treat both as read-only.
        """
        _require_forward_mode()
        if self.device.is_capturing:
            raise RuntimeError("Evaluate material Jacobians outside CUDA capture")
        self.batch.validate()
        self.work.evaluate(self.seeds, project_passive=False)
        self.push(q, v, self.dq, self.dv, parameters=self.parameters)
        self._density.set_param_at_index(0, self.push.bound)
        self._matrices.set_param_at_index(0, self.work.descriptors)
        self._density.launch()
        self._matrices.launch()
        return self.values, self.columns


def prepare_material_jacobian(dynamics, designs):
    """Prepare dense or heterogeneous material derivatives.

    Args:
        dynamics: Dynamics evaluator for one topology or a group.
        designs: Bound physical batch in world order.

    Returns:
        Prepared callable returning values and per-world material columns.
    """
    if not dynamics.owner._rods:
        return _MaterialJacobian(dynamics, designs)
    rows = designs.parameters
    plans = [
        _MaterialJacobian(child, RodDesignParametersBatch([p]))
        for child, p in zip(dynamics._children, rows, strict=True)
    ]

    def evaluate(q, v):
        """Evaluate different topologies in model order.

        Args:
            q: Configuration arrays in model order.
            v: Generalized velocity arrays in model order.

        Returns:
            Two lists of operator values and Jacobians.
        """
        results = [plan(x, y) for plan, x, y in zip(plans, q, v, strict=True)]
        return [a for a, _ in results], [b for _, b in results]

    return evaluate

# ruff: noqa: UP018
"""Ordered SE(2) cell Jets sharing body motion with planar quadrature points.

The source GVS descriptor retains the original six physical rows so that
designs have a single representation. Only (wz, vx, vy) enter the sweep.
"""

from typing import Any

import warp as wp

from ....common.magnus import magnus_weights
from ....derivative_method import (
    DERIVATIVE_METHOD_AUTODIFF,
    DerivativeMethod,
    derivative_method_code,
)
from ...cells.grid import PlanarCellData, RodCellGrid
from ..common import (
    InertiaAction,
    J,
    action_entry,
    model_at,
    physical_operand,
    seeded,
    write_projection,
)
from ..motion import planar
from ..projection.planar import apply_sectional_inertia, bias_wrench

wp.set_module_options({"enable_backward": False, "max_unroll": 1})


@wp.struct
class PlanarCellJetData:
    """Planar basis and physical arrays shared by dynamics and sampling.

    Attributes:
        cells: Padded cell count per segment.
        link_basis_rows: Planar component of each active column, or minus one.
        cell_widths: Normalized widths in segment order.
        segment_lengths: Current lengths in metres.
        link_basis_z1_values: First scaled basis samples.
        link_basis_z2_values: Second scaled basis samples.
        weighted_masses: Physical inertia rows in the original design layout.
        derivative_method: Method for differentiating convective acceleration.
    """

    cells: int
    link_basis_rows: wp.array2d[wp.int32]
    cell_widths: wp.array2d[wp.float64]
    segment_lengths: wp.array[J.scalar]
    link_basis_z1_values: wp.array2d[J.scalar]
    link_basis_z2_values: wp.array2d[J.scalar]
    weighted_masses: wp.array2d[J.scalar]
    derivative_method: int


def model_data(recorder, parameters, *, derivative_method=DerivativeMethod.AUTODIFF):
    """Bind planar geometry without creating a spatial dynamics recorder.

    Args:
        recorder: Shared planar cell bindings.
        parameters: Optional prepared physical Jets.
        derivative_method: Rule for local acceleration derivatives.

    Returns:
        Jet descriptor in the planar coordinate layout.
    """
    model = PlanarCellJetData()
    model.cells = recorder.cells
    model.link_basis_rows = recorder.rows
    model.cell_widths = recorder.widths
    model.derivative_method = derivative_method_code(derivative_method)
    for name in recorder.defaults._cls.vars:
        setattr(
            model,
            name,
            seeded(
                physical_operand(parameters, name, getattr(recorder.defaults, name))
            ),
        )
    return model


@wp.func
def basis_pair(
    model: Any, grid: PlanarCellData, node: int, segment: int, cell: int, local: int
):
    """Read both authored samples or the current length-dependent physical Jets.

    Args:
        model: Planar descriptor with physical inputs in the authored layout.
        grid: Planar joint and cell data in integration order.
        node: Packed node index.
        segment: Source segment index.
        cell: Cell within the segment, or minus one for the joint.
        local: Local basis column.

    Returns:
        Basis Jets at the two Gauss nodes.
    """
    first = J.constant_vec3(grid.basis[node, 0, local])
    second = J.constant_vec3(grid.basis[node, 1, local])
    if cell >= 0 and model.link_basis_rows[segment, local] >= 0:
        axis = model.link_basis_rows[segment, local]
        item = segment * model.cells + cell
        first[axis] = model.link_basis_z1_values[item, local]
        second[axis] = model.link_basis_z2_values[item, local]
    return first, second


@wp.func
def magnus_increment(x: J.vec3, y: J.vec3, half: J.scalar, k: J.scalar):
    """Integrate a full or partial planar cell with two Gauss samples.

    Args:
        x: Strain at the first node.
        y: Strain at the second node.
        half: Half the physical interval length.
        k: Weight of the Lie bracket.

    Returns:
        Integrated planar twist and its variation.
    """
    return half * (x + y) + k * planar.bracket(x, y)


@wp.func
def magnus_direction(
    x: J.vec3, y: J.vec3, b: J.vec3, c: J.vec3, half: J.scalar, k: J.scalar
):
    """Differentiate the planar Magnus increment along a rate or basis column.

    Args:
        x: Strain at the first node.
        y: Strain at the second node.
        b: Direction at the first node.
        c: Direction at the second node.
        half: Half the physical interval length.
        k: Weight of the Lie bracket.

    Returns:
        Directional derivative of the integrated twist as a Jet.
    """
    return half * (b + c) + k * (planar.bracket(b, y) + planar.bracket(x, c))


@wp.kernel
def _local(
    models: Any,
    grid: PlanarCellData,
    q: wp.array2d[J.scalar],
    v: wp.array2d[J.scalar],
    operators: wp.array2d[planar.PlanarMotionJet],
    rates: wp.array2d[J.vec3],
    columns: wp.array3d[J.vec3],
):
    """Differentiate both Gauss samples, including the second time derivative.

    Args:
        models: Physical descriptors for the state and direction rows.
        grid: Planar joint and cell data in integration order.
        q: Planar configurations and their directions.
        v: Planar velocities and their directions.
        operators: Local SE(2) motion operators for each node.
        rates: Integrated twist rates for each node.
        columns: Local basis columns of the integrated twist.

    Returns:
        None. Writes the motion operators, rates and basis columns.
    """
    e, node = wp.tid()
    model = model_at(models, e)
    source = grid.sources[node][0]
    segment = source // (model.cells + 1)
    cell = source % (model.cells + 1) - 1
    length = J.constant(wp.float64(1.0))
    if cell >= 0:
        length = model.segment_lengths[segment] * model.cell_widths[segment, cell]
    x = J.constant_vec3(grid.reference[node, 0])
    y = J.constant_vec3(grid.reference[node, 1])
    u, w = J.vec3(), J.vec3()
    for i in range(grid.columns.shape[1]):
        idx = grid.columns[node, i]
        a, b = basis_pair(model, grid, node, segment, cell, i)
        x += a * q[e, idx]
        y += b * q[e, idx]
        u += a * v[e, idx]
        w += b * v[e, idx]
    h, k = magnus_weights(length)
    omega = magnus_increment(x, y, h, k)
    rate = magnus_direction(x, y, u, w, h, k)
    curvature = wp.float64(2.0) * k * planar.bracket(u, w)
    coeff = planar.rotation_coefficients(
        omega[0].value,
        wp.float64(0.0),
        model.derivative_method == DERIVATIVE_METHOD_AUTODIFF,
    )
    op = planar.motion_operator(
        omega, rate, wp.float64(1.0), coeff, model.derivative_method
    )
    operators[e, node] = planar.PlanarMotionJet(
        op.transform, op.tangent, op.bias + op.tangent * curvature
    )
    rates[e, node] = rate
    for i in range(grid.columns.shape[1]):
        first, second = basis_pair(model, grid, node, segment, cell, i)
        columns[e, node, i] = magnus_direction(x, y, first, second, h, k)


@wp.kernel
def _propagate(
    models: Any,
    grid: PlanarCellData,
    q: wp.array2d[J.scalar],
    v: wp.array2d[J.scalar],
    operators: wp.array2d[planar.PlanarMotionJet],
    rates: wp.array2d[J.vec3],
    columns: wp.array3d[J.vec3],
    history: wp.array3d[J.vec3],
    forces: wp.array3d[J.vec3],
):
    """Propagate all body Jacobian columns, bias and gravity in parallel.

    Args:
        models: Physical descriptors for the state and direction rows.
        grid: Planar joint and cell data in integration order.
        q: Planar configurations and their directions.
        v: Planar velocities and their directions.
        operators: Local SE(2) motion operators for each node.
        rates: Integrated twist rates for each node.
        columns: Local basis columns of the integrated twist.
        history: Body columns at each node.
        forces: Inertial, bias and gravity wrenches at each node.

    Returns:
        None. Writes the body columns and the corresponding wrenches.
    """
    e, col = wp.tid()
    model = model_at(models, e)
    n = v.shape[1]
    value, acc = planar.initial_column(grid, q, v, e, col)
    span = wp.vec3i()
    base = 3 if grid.floating else 0
    if col >= base and col < n:
        span = grid.ranges[col - base]
    for node in range(operators.shape[1]):
        rate = J.vec3()
        if col == n:
            rate = rates[e, node]
        elif node >= span[0] and node < span[0] + span[1]:
            rate = columns[e, node, span[2]]
        value, acc = planar.propagate_motion(
            operators[e, node], value, acc, rate, col == n
        )
        item = grid.sources[node][1]
        force = apply_sectional_inertia(model, item, value)
        if col == n:
            force = bias_wrench(value, force, apply_sectional_inertia(model, item, acc))
        if col < n:
            history[e, col, node] = value
        forces[e, col, node] = force


@wp.kernel
def _project(
    models: Any,
    history: wp.array3d[J.vec3],
    forces: wp.array3d[J.vec3],
    action: InertiaAction,
    states: int,
    inertia: wp.array3d[wp.float64],
    bias: wp.array2d[wp.float64],
    gravity: wp.array2d[wp.float64],
    dinertia: wp.array3d[wp.float64],
    dbias: wp.array2d[wp.float64],
    dgravity: wp.array2d[wp.float64],
):
    """Contract body columns with each wrench, including optional inertia actions.

    Args:
        models: Physical descriptors for the state and direction rows.
        history: Body columns at each node.
        forces: Wrenches from the forward sweep.
        action: Optional generalized vector and its directions.
        states: Number of distinct states before broadcasting directions.
        inertia: Generalized inertia output, if requested.
        bias: Velocity bias output, if requested.
        gravity: Gravity or inertia action output.
        dinertia: Directional inertia output, if requested.
        dbias: Directional velocity bias output, if requested.
        dgravity: Directional gravity or inertia action output, if requested.

    Returns:
        None. Writes each requested projection.
    """
    index, i, slot = wp.tid()
    n = history.shape[1]
    row = index
    if not dgravity:
        row = index * (history.shape[0] // states)
    state = row // (history.shape[0] // states)
    col = slot
    if not inertia:
        col = n + slot
        if not bias:
            col = n + 1
    total = J.scalar()
    for node in range(history.shape[2]):
        wrench = J.vec3()
        if bias:
            wrench = forces[row, col, node]
        if col == n + 1 and action.vector:
            for j in range(n):
                wrench -= forces[row, j, node] * action_entry(action, state, row, j)
        total += wp.dot(history[row, i, node], wrench)
    write_projection(
        index, i, col, total, inertia, bias, gravity, dinertia, dbias, dgravity
    )


def schedule(
    record, model, q, v, outputs, states, *, grid: RodCellGrid, action, primal=None
):
    """Share the sampled motion across terms, products and implicit solves.

    Args:
        record: Append a launch with its bound descriptor.
        model: Planar descriptor with physical inputs in the authored layout.
        q: Planar configurations and their directions.
        v: Planar velocities and their directions.
        outputs: Term and derivative buffers.
        states: Number of distinct states before broadcasting directions.
        grid: Prepared cell grid with a planar view.
        action: Optional generalized vector and its directions.
        primal: Optional primal outputs and acceleration solve.

    Returns:
        Body columns and wrenches for physical parameter derivatives.
    """
    rows, n = v.shape
    data = grid.data
    nodes = data.lengths.shape[0]

    def allocate(dtype, *shape):
        """Allocate scratch space for every direction row.

        Args:
            dtype: Warp element type.
            *shape: Dimensions following the row axis.

        Returns:
            Private device storage for this plan.
        """
        return wp.empty((rows, *shape), dtype=dtype, device=q.device)

    ops = allocate(planar.PlanarMotionJet, nodes)
    rates = allocate(J.vec3, nodes)
    columns = allocate(J.vec3, nodes, data.columns.shape[1])
    history = allocate(J.vec3, n, nodes)
    forces = allocate(J.vec3, n + 2, nodes)
    record(_local, ops.shape, data, q, v, ops, rates, columns)
    record(_propagate, (rows, n + 2), data, q, v, ops, rates, columns, history, forces)
    if primal is not None:
        terms, solve = primal
        record(
            _project,
            (states, n, n + 2),
            history,
            forces,
            InertiaAction(),
            states,
            terms.inertia,
            terms.bias,
            terms.gravity,
            None,
            None,
            None,
        )
        record(solve)
    record(
        _project,
        (rows, n, outputs.columns),
        history,
        forces,
        action if action is not None else InertiaAction(),
        states,
        *outputs,
    )
    return history, forces

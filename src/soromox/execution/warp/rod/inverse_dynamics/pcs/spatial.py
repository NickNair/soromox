"""Spatial PCS inverse dynamics JVP from segment entrances.

A point at distance s has integrated twist s * xi. Only the tips participate
in the segment recurrence. Point motion and force work can therefore run
across the entire grid. Separate blocks in a launch perform independent
state and direction work. The next launch waits for both sets of results.

The SE(3) kernels evaluate local motion along each supplied direction.
This avoids storing a dense map for every point. After transport to the
entrance frame, the wrench at distance s contributes s times the transpose
of the left Jacobian applied to the wrench. At a tip, the downstream load
and any tip inertia contribute to that same projection.

1. Compute point transforms and local motion once per state.
2. Sweep segment entrances while differentiating local motion at each point.
3. Evaluate point forces while propagating entrance directions.
4. Accumulate downstream wrenches while differentiating point forces.
5. Propagate downstream wrench directions.
6. Project each point load and its direction.
7. Sum projections and apply the active strain scales.
"""

from collections.abc import Callable

import warp as wp

from ....common.floating_base import _root_rotation, _root_rotation_direction
from ....common.motion_subspace.se3 import local_motion_directional_derivatives
from ....common.se3 import _ad_action, _transport_motion, _transport_wrench
from ....common.spatial import (
    _load_spatial_vector,
    _rotate_spatial_vector,
    momentum_wrench,
)
from ....common.spatial_inertia import spatial_mass_action
from ...operands import SpatialPointOperands
from ..common import BLOCK_DIM, direction_rows, prepare_launch, validate_point_indices
from ..spatial_motion import (
    local_motion,
    project_wrench_and_direction,
    root_state,
    root_state_direction,
)

wp.set_module_options({"enable_backward": False})


@wp.struct
class SpatialPointJVPData:
    """Point data indexed by state or direction row, then flattened point.

    Entrance and child arrays use a segment index. Each state owns one
    copy of the primal terms. Consecutive rows hold its direction seeds.
    """

    floating: bool
    indices: wp.array2d[wp.int32]
    scales: wp.array2d[wp.float64]
    reference: wp.array2d[wp.float64]
    points: wp.array2d[wp.float64]
    masses: wp.array2d[wp.float64]
    gravity: wp.array[wp.float64]
    q: wp.array2d[wp.float64]
    v: wp.array2d[wp.float64]
    a: wp.array2d[wp.float64]
    dq: wp.array2d[wp.float64]
    dv: wp.array2d[wp.float64]
    da: wp.array2d[wp.float64]
    force: wp.array2d[wp.float64]
    force_jvp: wp.array2d[wp.float64]

    rotation: wp.array2d[wp.mat33d]
    translation: wp.array2d[wp.vec3d]
    omega: wp.array2d[wp.spatial_vectord]
    omega_dot: wp.array2d[wp.spatial_vectord]
    omega_ddot: wp.array2d[wp.spatial_vectord]
    local_velocity: wp.array2d[wp.spatial_vectord]
    local_acceleration: wp.array2d[wp.spatial_vectord]
    entrance_velocity: wp.array2d[wp.spatial_vectord]
    entrance_acceleration: wp.array2d[wp.spatial_vectord]
    pre_transport_acceleration: wp.array2d[wp.spatial_vectord]
    point_velocity: wp.array2d[wp.spatial_vectord]
    point_wrench: wp.array2d[wp.spatial_vectord]
    child_wrench: wp.array2d[wp.spatial_vectord]
    root_wrench: wp.array[wp.spatial_vectord]
    projection: wp.array2d[wp.spatial_vectord]

    domega: wp.array2d[wp.spatial_vectord]
    pose_direction: wp.array2d[wp.spatial_vectord]
    local_dv: wp.array2d[wp.spatial_vectord]
    local_da: wp.array2d[wp.spatial_vectord]
    entrance_dv: wp.array2d[wp.spatial_vectord]
    entrance_da: wp.array2d[wp.spatial_vectord]
    point_dwrench: wp.array2d[wp.spatial_vectord]
    child_dwrench: wp.array2d[wp.spatial_vectord]
    projection_direction: wp.array2d[wp.spatial_vectord]


@wp.func
def _directions(data: SpatialPointJVPData):
    """Count the directions associated with each state.

    Args:
        data: Configuration rows and their consecutive direction rows.

    Returns:
        Number of seed rows per state.
    """
    return data.dq.shape[0] // data.q.shape[0]


@wp.func
def _aligned(size: int):
    """Align the second task in a combined launch to a block boundary.

    Args:
        size: Number of threads needed by the first task.

    Returns:
        First thread index available to the second task.
    """
    # Match the block size in prepare_launch so each block has one task.
    return ((size + BLOCK_DIM - 1) // BLOCK_DIM) * BLOCK_DIM


@wp.func
def _twist(
    data: SpatialPointJVPData,
    node: int,
    row: int,
    q: wp.array2d[wp.float64],
    v: wp.array2d[wp.float64],
    a: wp.array2d[wp.float64],
    reference: wp.spatial_vectord,
):
    """Integrate strain and its time derivatives up to one point.

    Args:
        data: Segment distances, strain mapping and base layout.
        node: Flattened point index in segment order.
        row: Row shared by the three supplied arrays.
        q: Configurations or their directions.
        v: Velocities or their directions.
        a: Accelerations or their directions.
        reference: Reference strain for a state, or zero for a direction.

    Returns:
        Integrated twist and its first two time derivatives, each scaled by the
        distance from the segment entrance.
    """
    count = data.points.shape[1]
    segment = node // count
    distance = data.points[segment, node % count]
    xi = reference
    xid = wp.spatial_vectord()
    xidd = wp.spatial_vectord()
    for k in range(6):
        column = data.indices[segment, k]
        if column >= 0:
            scale = data.scales[segment, k]
            index = column + (6 if data.floating else 0)
            xi[k] += scale * q[row, index + int(data.floating)]
            xid[k] = scale * v[row, index]
            xidd[k] = scale * a[row, index]
    return distance * xi, distance * xid, distance * xidd


@wp.kernel
def _point_terms(data: SpatialPointJVPData):
    """Evaluate local motion once per state and point.

    Args:
        data: State rows, strain mapping and point distances.

    Returns:
        None. Stores transforms, integrated twists, rates, second derivatives and
        local motion for the entrance and force sweeps.
    """
    state, node = wp.tid()
    reference = _load_spatial_vector(data.reference, node // data.points.shape[1])
    omega, rate, acceleration = _twist(
        data, node, state, data.q, data.v, data.a, reference
    )
    rotation, translation, r, rho = local_motion(omega, rate, acceleration)
    data.rotation[state, node] = rotation
    data.translation[state, node] = translation
    data.omega[state, node] = omega
    data.omega_dot[state, node] = rate
    data.omega_ddot[state, node] = acceleration
    data.local_velocity[state, node] = r
    data.local_acceleration[state, node] = rho


@wp.func
def _motion(
    data: SpatialPointJVPData,
    state: int,
    node: int,
    v: wp.spatial_vectord,
    a: wp.spatial_vectord,
):
    """Transport motion from the segment entrance to a point.

    Args:
        data: Cached point transforms and local motion for this batch.
        state: Index of the primal state.
        node: Flattened point index in segment order.
        v: Entrance velocity.
        a: Entrance acceleration.

    Returns:
        Point velocity, point acceleration and the acceleration before transport
        needed by the directional sweep.
    """
    r = data.local_velocity[state, node]
    entry = a + data.local_acceleration[state, node] + _ad_action(v, r)
    rotation = data.rotation[state, node]
    translation = data.translation[state, node]
    return (
        _transport_motion(rotation, translation, v + r),
        _transport_motion(rotation, translation, entry),
        entry,
    )


@wp.func
def _motion_direction(
    data: SpatialPointJVPData,
    state: int,
    row: int,
    node: int,
    dv: wp.spatial_vectord,
    da: wp.spatial_vectord,
):
    """Differentiate motion transport using ``dX = -X ad(pose_direction)``.

    Args:
        data: Cached state, pose variations and local motion variations.
        state: Index of the primal state.
        row: Index of the direction row for this state.
        node: Flattened point index in segment order.
        dv: Variation of the entrance velocity.
        da: Variation of the entrance acceleration.

    Returns:
        Point velocity and acceleration variations in the point frame.
    """
    v = data.entrance_velocity[state, node // data.points.shape[1]]
    r = data.local_velocity[state, node]
    dr = data.local_dv[row, node]
    pose = data.pose_direction[row, node]
    rotation = data.rotation[state, node]
    translation = data.translation[state, node]
    entry_dv = dv + dr - _ad_action(pose, v + r)
    entry_da = (
        da
        + data.local_da[row, node]
        + _ad_action(dv, r)
        + _ad_action(v, dr)
        - _ad_action(pose, data.pre_transport_acceleration[state, node])
    )
    return _transport_motion(rotation, translation, entry_dv), _transport_motion(
        rotation, translation, entry_da
    )


@wp.func
def _entrances(data: SpatialPointJVPData, state: int):
    """Propagate motion between segment entrances through their tips.

    Args:
        data: Cached point transforms and local motion for this batch.
        state: Index of the primal state.

    Returns:
        None. Writes entrance velocities and accelerations and caches the acceleration
        before transport at each interior tip.
    """
    v = wp.spatial_vectord()
    a = wp.spatial_vectord()
    if data.floating:
        v, rotated, bias = root_state(data, state, _root_rotation(data.q, state))
        a = rotated + bias
    else:
        for k in range(6):
            a[k] = -data.gravity[k]
    for segment in range(data.points.shape[0]):
        data.entrance_velocity[state, segment] = v
        data.entrance_acceleration[state, segment] = a
        if segment + 1 < data.points.shape[0]:
            tip = (segment + 1) * data.points.shape[1] - 1
            v, a, entry = _motion(data, state, tip, v, a)
            data.pre_transport_acceleration[state, tip] = entry


@wp.kernel
def _entrances_and_local_directions(data: SpatialPointJVPData):
    """Sweep state entrances and differentiate local point motion in parallel.

    Args:
        data: State rows and direction seeds with their shared point terms.

    Returns:
        None. Stores entrance motion per state and twist, pose and local motion
        variations per direction and point.
    """
    job = wp.tid()
    states = data.q.shape[0]
    if job < states:
        _entrances(data, job)
    elif job >= _aligned(states):
        index = job - _aligned(states)
        nodes = data.omega.shape[1]
        row = index // nodes
        node = index % nodes
        state = row // _directions(data)
        dw, drate, dacc = _twist(
            data, node, row, data.dq, data.dv, data.da, wp.spatial_vectord()
        )
        pose, dr, drho = local_motion_directional_derivatives(
            data.omega[state, node],
            data.omega_dot[state, node],
            data.omega_ddot[state, node],
            dw,
            drate,
            dacc,
        )
        data.domega[row, node] = dw
        data.pose_direction[row, node] = pose
        data.local_dv[row, node] = dr
        data.local_da[row, node] = drho


@wp.func
def _entrance_directions(data: SpatialPointJVPData, row: int):
    """Propagate one direction through the segment tips.

    Args:
        data: Cached state, pose variations and local motion variations.
        row: Direction row whose state is determined by the seed count.

    Returns:
        None. Stores the velocity and acceleration variations at each segment
        entrance.
    """
    state = row // _directions(data)
    dv = wp.spatial_vectord()
    da = wp.spatial_vectord()
    if data.floating:
        rotation = _root_rotation(data.q, state)
        v, rotated, bias = root_state(data, state, rotation)
        angle, dv, da = root_state_direction(data, state, row, rotation, v, rotated)
    for segment in range(data.points.shape[0]):
        data.entrance_dv[row, segment] = dv
        data.entrance_da[row, segment] = da
        if segment + 1 < data.points.shape[0]:
            tip = (segment + 1) * data.points.shape[1] - 1
            dv, da = _motion_direction(data, state, row, tip, dv, da)


@wp.func
def _point_node(data: SpatialPointJVPData, item: int):
    """Map an inertia row to its point on the quadrature grid.

    Args:
        data: Point grid and weighted inertias, with optional tip masses.
        item: Flattened row in the weighted inertia array.

    Returns:
        Segment index and flattened point index, accounting for tips without inertia.
    """
    massive = data.masses.shape[0] // data.points.shape[0]
    segment = item // massive
    return segment, segment * data.points.shape[1] + item % massive


@wp.kernel
def _forces_and_entrance_directions(data: SpatialPointJVPData):
    """Evaluate point loads and propagate entrance variations in parallel.

    Args:
        data: Weighted inertias, entrance motion and local point variations.

    Returns:
        None. Writes point velocities, transported wrenches and entrance variations.
        Retains the acceleration cached at interior tips.
    """
    job = wp.tid()
    rows = data.dq.shape[0]
    if job < rows:
        _entrance_directions(data, job)
    elif job >= _aligned(rows):
        index = job - _aligned(rows)
        state = index // data.masses.shape[0]
        item = index % data.masses.shape[0]
        segment, node = _point_node(data, item)
        v, a, entry = _motion(
            data,
            state,
            node,
            data.entrance_velocity[state, segment],
            data.entrance_acceleration[state, segment],
        )
        mass = data.masses
        f = spatial_mass_action(mass, item, a) + momentum_wrench(
            v, spatial_mass_action(mass, item, v)
        )
        data.point_wrench[state, node] = _transport_wrench(
            data.rotation[state, node], data.translation[state, node], f
        )
        data.point_velocity[state, node] = v
        # Interior tips may carry an inertia. The entrance derivative reads
        # their cached entry acceleration concurrently, so never rewrite it.
        if (
            node + 1 != (segment + 1) * data.points.shape[1]
            or segment + 1 == data.points.shape[0]
        ):
            data.pre_transport_acceleration[state, node] = entry


@wp.func
def _wrenches(data: SpatialPointJVPData, state: int):
    """Accumulate point loads from the last segment back to the base.

    Args:
        data: Point wrenches in entrance frames and tip transforms.
        state: Index of the primal state.

    Returns:
        None. Stores the downstream wrench at each tip. For a floating base, also
        caches the root wrench in body axes and writes the base effort in world axes.
    """
    count = data.points.shape[1]
    massive = data.masses.shape[0] // data.points.shape[0]
    wrench = wp.spatial_vectord()
    for offset in range(data.points.shape[0]):
        segment = data.points.shape[0] - 1 - offset
        tip = (segment + 1) * count - 1
        if offset > 0:
            wrench = _transport_wrench(
                data.rotation[state, tip], data.translation[state, tip], wrench
            )
        data.child_wrench[state, segment] = wrench
        for point in range(massive):
            wrench += data.point_wrench[state, segment * count + point]
    if data.floating:
        data.root_wrench[state] = wrench
        world = _rotate_spatial_vector(
            wp.transpose(_root_rotation(data.q, state)), wrench
        )
        for k in range(6):
            data.force[state, k] = world[k]


@wp.kernel
def _wrenches_and_force_directions(data: SpatialPointJVPData):
    """Accumulate state wrenches and differentiate point loads in parallel.

    Args:
        data: Point motion, inertias, transported loads and entrance variations.

    Returns:
        None. Writes downstream state wrenches and the variation of each transported
        point wrench.
    """
    job = wp.tid()
    states = data.q.shape[0]
    if job < states:
        _wrenches(data, job)
    elif job >= _aligned(states):
        index = job - _aligned(states)
        row = index // data.masses.shape[0]
        state = row // _directions(data)
        item = index % data.masses.shape[0]
        segment, node = _point_node(data, item)
        dv, da = _motion_direction(
            data,
            state,
            row,
            node,
            data.entrance_dv[row, segment],
            data.entrance_da[row, segment],
        )
        v = data.point_velocity[state, node]
        mass = data.masses
        df = (
            spatial_mass_action(mass, item, da)
            + momentum_wrench(dv, spatial_mass_action(mass, item, v))
            + momentum_wrench(v, spatial_mass_action(mass, item, dv))
        )
        data.point_dwrench[row, node] = _transport_wrench(
            data.rotation[state, node], data.translation[state, node], df
        ) + momentum_wrench(
            data.pose_direction[row, node], data.point_wrench[state, node]
        )


@wp.kernel
def _wrench_directions(data: SpatialPointJVPData):
    """Sweep wrench variations back to the base for each direction.

    Args:
        data: Tip transforms, downstream wrenches and point load variations.

    Returns:
        None. Writes downstream wrench variations and, for a floating base, the
        variation of the base effort in world axes.
    """
    row = wp.tid()
    state = row // _directions(data)
    count = data.points.shape[1]
    massive = data.masses.shape[0] // data.points.shape[0]
    dw = wp.spatial_vectord()
    for offset in range(data.points.shape[0]):
        segment = data.points.shape[0] - 1 - offset
        tip = (segment + 1) * count - 1
        if offset > 0:
            dw = _transport_wrench(
                data.rotation[state, tip], data.translation[state, tip], dw
            ) + momentum_wrench(
                data.pose_direction[row, tip], data.child_wrench[state, segment]
            )
        data.child_dwrench[row, segment] = dw
        for point in range(massive):
            dw += data.point_dwrench[row, segment * count + point]
    if data.floating:
        angle = _root_rotation_direction(data.q, data.dq, state, row)
        world = _rotate_spatial_vector(
            wp.transpose(_root_rotation(data.q, state)),
            dw + _ad_action(angle, data.root_wrench[state]),
        )
        for k in range(6):
            data.force_jvp[row, k] = world[k]


@wp.kernel
def _project(data: SpatialPointJVPData):
    """Project point and downstream tip loads onto segment strain.

    Args:
        data: Point distances, twists, loads and their directional variations.

    Returns:
        None. Stores each distance-weighted projection once per state and its
        variation once per direction.
    """
    row, node = wp.tid()
    directions = _directions(data)
    state = row // directions
    count = data.points.shape[1]
    segment = node // count
    point = node % count
    wrench = wp.spatial_vectord()
    dw = wp.spatial_vectord()
    if point < data.masses.shape[0] // data.points.shape[0]:
        wrench = data.point_wrench[state, node]
        dw = data.point_dwrench[row, node]
    if point == count - 1:
        wrench += data.child_wrench[state, segment]
        dw += data.child_dwrench[row, segment]
    value, tangent = project_wrench_and_direction(
        data.omega[state, node], data.domega[row, node], wrench, dw
    )
    distance = data.points[segment, point]
    if row % directions == 0:
        data.projection[state, node] = distance * value
    data.projection_direction[row, node] = distance * tangent


@wp.kernel
def _coordinates(data: SpatialPointJVPData):
    """Sum point projections and apply the active strain scales.

    Args:
        data: Segment strain indices, scales and point projections for all rows.

    Returns:
        None. Writes internal effort columns in ``force`` and ``force_jvp``. Only the
        first direction writes the primal result.
    """
    row, segment = wp.tid()
    directions = _directions(data)
    state = row // directions
    value = wp.spatial_vectord()
    tangent = wp.spatial_vectord()
    for point in range(data.points.shape[1]):
        node = segment * data.points.shape[1] + point
        if row % directions == 0:
            value += data.projection[state, node]
        tangent += data.projection_direction[row, node]
    for k in range(6):
        index = data.indices[segment, k]
        if index >= 0:
            column = index + (6 if data.floating else 0)
            scale = data.scales[segment, k]
            if row % directions == 0:
                data.force[state, column] = scale * value[k]
            data.force_jvp[row, column] = scale * tangent[k]


def prepare_inertial_force_and_jvp(
    operands: SpatialPointOperands, batch_size: int, device, *, directions: int = 1
) -> Callable[..., None]:
    """Bind the spatial PCS recurrence and allocate a private workspace.

    Args:
        operands: Segment data and weighted point inertias on the target device.
        batch_size: Number of independent states.
        device: Target Warp device.
        directions: Consecutive direction rows per state.

    Returns:
        Launch taking q, v, a, dq, dv, da and disjoint force and JVP outputs.
        A floating base adds seven configuration and six velocity columns.
    """
    rows = direction_rows(batch_size, directions)
    device = wp.get_device(device)
    segments, count = operands.points.shape
    nodes = segments * count
    items, width = operands.masses.shape
    if items not in (nodes, nodes - segments) or width not in (6, 36):
        raise ValueError(
            "Expected one diagonal or dense inertia per point, with optional tips"
        )
    if operands.gravity.shape != (6,) or any(
        field.shape != (segments, 6) for field in (operands.scales, operands.reference)
    ):
        raise ValueError(
            "Expected six gravity components and six strain entries per segment"
        )
    validate_point_indices(operands)
    data = SpatialPointJVPData()
    data.floating = operands.floating
    for name in ("indices", "scales", "reference", "points", "masses", "gravity"):
        values = getattr(operands, name)
        if values.device != device:
            raise ValueError(f"Expected spatial {name} on {device}")
        setattr(data, name, values)

    def workspace(size, width, dtype=wp.spatial_vectord):
        """Allocate a workspace for one field of the spatial recurrence.

        Args:
            size: Number of state or direction rows.
            width: Number of points or segments per row.
            dtype: Warp element type of the field.

        Returns:
            An array of shape ``(size, width)`` with adjacent rows contiguous along
            the first axis on CUDA.
        """
        # CUDA chain sweeps advance many states or directions at the same
        # point. CPU sweeps visit consecutive points within a single row.
        if device.is_cuda:
            return wp.empty((width, size), dtype=dtype, device=device).transpose()
        return wp.empty((size, width), dtype=dtype, device=device)

    data.rotation = workspace(batch_size, nodes, wp.mat33d)
    data.translation = workspace(batch_size, nodes, wp.vec3d)
    if data.floating:
        data.root_wrench = wp.empty(batch_size, dtype=wp.spatial_vectord, device=device)
    for name in (
        "omega",
        "omega_dot",
        "omega_ddot",
        "local_velocity",
        "local_acceleration",
        "pre_transport_acceleration",
        "point_velocity",
        "point_wrench",
        "projection",
    ):
        setattr(data, name, workspace(batch_size, nodes))
    for name in ("entrance_velocity", "entrance_acceleration", "child_wrench"):
        setattr(data, name, workspace(batch_size, segments))
    for name in (
        "domega",
        "pose_direction",
        "local_dv",
        "local_da",
        "point_dwrench",
        "projection_direction",
    ):
        setattr(data, name, workspace(rows, nodes))
    for name in ("entrance_dv", "entrance_da", "child_dwrench"):
        setattr(data, name, workspace(rows, segments))

    stages = (
        (_point_terms, (batch_size, nodes)),
        (_entrances_and_local_directions, _aligned(batch_size) + rows * nodes),
        (_forces_and_entrance_directions, _aligned(rows) + batch_size * items),
        (_wrenches_and_force_directions, _aligned(batch_size) + rows * items),
        (_wrench_directions, rows),
        (_project, (rows, nodes)),
        (_coordinates, (rows, segments)),
    )
    nv = operands.num_velocities
    return prepare_launch(
        data, stages, device, batch_size, rows, nv + int(data.floating), nv
    )

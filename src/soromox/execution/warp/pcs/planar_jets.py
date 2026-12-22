"""SE(2) forward derivatives for fixed and floating planar constant strain rods.

Each direction shares one set of local operators across the inertia columns,
velocity bias and gravity. Force projections use a sweep back to the mount,
so a force-only evaluation needs no generalized Jacobian or mass matrix.
"""

import warp as wp

from ..common.lie_algebra.jacobian_coefficients import (
    planar_left_jacobian_coefficients,
    planar_left_jacobian_derivatives,
    planar_left_jacobian_second_derivatives,
)
from ..rod.jets import DynamicsJVP, J, seeded, write_projection

wp.set_module_options({"enable_backward": False, "max_unroll": 1})


@wp.struct
class _Rod:
    """Read-only views of planar constants with global velocity indices.

    The optional base pose holds a fixed mount. Floating rods take their
    angle and translation from the first three configuration entries.
    """

    floating: bool
    indices: wp.array2d[wp.int32]
    scales: wp.array2d[wp.float64]
    points: wp.array2d[wp.float64]
    masses: wp.array2d[wp.mat33d]
    reference: wp.array[wp.vec3d]
    gravity: wp.array[wp.vec3d]
    base: wp.array[wp.vec3d]
    eps: wp.array[wp.float64]


def _model_data(data, parameters):
    """Bind the same segment geometry and masses used by the planar recorder."""
    if parameters is not None:
        raise NotImplementedError("PlanarPCS supports state directions only")
    rod = _Rod()
    for name in _Rod.vars:
        setattr(rod, name, getattr(data, name))
    return rod


@wp.func
def _strain(m: _Rod, values: wp.array2d[J.scalar], e: int, i: int):
    """Gather the active components of a segment strain or strain rate."""
    result = J.vec3()
    for k in range(3):
        col = m.indices[i, k]
        if col >= 0:
            result[k] = m.scales[i, k] * values[e, col]
    return result


@wp.func
def _rotate(c: J.scalar, s: J.scalar, x: J.vec3):
    """Rotate the last two entries of a planar vector."""
    return J.make_vec3(x[0], c * x[1] - s * x[2], s * x[1] + c * x[2])


@wp.func
def _step(x: J.vec3, length: wp.float64, cutoff: wp.float64):
    """Return the relative pose and body tangent for the integrated strain x.

    The SE(2) right Jacobian is I - cosc ad(x) + tanc ad(x)^2. Keep the
    coefficient slopes for the convective acceleration at the same point.
    """
    z = x[0]
    a = planar_left_jacobian_coefficients(z.value, cutoff)
    da = planar_left_jacobian_derivatives(z.value, a)
    dx = wp.float64(2.0) * z.value * z.grad[0]
    sinc = J.directional(a[0], wp.float64(0.5) * (a[2] - a[1]) * dx)
    cosc = J.directional(a[1], da[0] * dx)
    tanc = J.directional(a[2], da[1] * dx)
    b = z * cosc
    zero = J.scalar()
    pose = J.make_vec3(z, sinc * x[1] - b * x[2], b * x[1] + sinc * x[2])
    tangent = (
        J.make_mat33(
            J.make_vec3(
                J.constant(wp.float64(1.0)),
                z * tanc * x[1] - cosc * x[2],
                cosc * x[1] + z * tanc * x[2],
            ),
            J.make_vec3(zero, sinc, -b),
            J.make_vec3(zero, b, sinc),
        )
        * length
    )
    return pose, tangent, a, da, tanc


@wp.func
def _bracket(a: J.vec3, b: J.vec3):
    """Planar twist bracket in body coordinates."""
    return J.make_vec3(J.scalar(), a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


@wp.struct
class _Motion:
    """Local inverse adjoint, strain tangent and convective acceleration."""

    transform: J.mat33
    tangent: J.mat33
    bias: J.vec3


@wp.kernel
def _operators(
    m: _Rod, q: wp.array2d[J.scalar], v: wp.array2d[J.scalar], out: wp.array3d[_Motion]
):
    """Evaluate each quadrature point and segment tip once per direction."""
    e, i, p = wp.tid()
    length = m.points[i, p]
    cutoff = length * wp.max(m.eps[0], m.eps[1])
    x = length * (_strain(m, q, e, i) + J.constant_vec3(m.reference[i]))
    rate = length * _strain(m, v, e, i)
    pose, tangent, a, da, tanc = _step(x, length, cutoff)
    z = x[0]
    c, s = wp.cos(z), wp.sin(z)
    zero = J.scalar()
    transform = J.make_mat33(
        J.make_vec3(
            J.constant(wp.float64(1.0)),
            s * pose[1] - c * pose[2],
            c * pose[1] + s * pose[2],
        ),
        J.make_vec3(zero, c, -s),
        J.make_vec3(zero, s, c),
    )
    # Time derivative of the right Jacobian applied to rate. ad(rate) rate = 0.
    second = planar_left_jacobian_second_derivatives(z.value, a, da, cutoff)
    dz2 = wp.float64(2.0) * z.value * z.grad[0]
    speed = wp.float64(2.0) * z * rate[0]
    dc = J.directional(da[0], second[0] * dz2) * speed
    dt = J.directional(da[1], second[1] * dz2) * speed
    cross = _bracket(x, rate)
    bias = dt * _bracket(x, cross) - dc * cross + tanc * _bracket(rate, cross)
    out[e, i, p] = _Motion(transform, tangent, bias)


@wp.func
def _momentum(vel: J.vec3, h: J.vec3):
    """Velocity product in body coordinates, including off-axis tip masses."""
    return J.make_vec3(vel[1] * h[2] - vel[2] * h[1], -vel[0] * h[2], vel[0] * h[1])


@wp.kernel
def _project(
    m: _Rod,
    q: wp.array2d[J.scalar],
    v: wp.array2d[J.scalar],
    ops: wp.array3d[_Motion],
    parent: wp.array3d[J.vec3],
    local: wp.array3d[J.vec3],
    inertia: wp.array3d[wp.float64],
    bias: wp.array2d[wp.float64],
    gravity: wp.array2d[wp.float64],
    di: wp.array3d[wp.float64],
    db: wp.array2d[wp.float64],
    dg: wp.array2d[wp.float64],
):
    """Transport each velocity column outward, then project its forces inward."""
    e, j = wp.tid()
    n = v.shape[1]
    col = j
    if not inertia:
        col += n
    motion = col == n
    y, acc = J.vec3(), J.vec3()
    if col > n:
        y = J.constant_vec3(m.gravity[0])
    if m.floating:
        if motion:
            y = J.make_vec3(v[e, 0], v[e, 1], v[e, 2])
        elif col < 3:
            y[col] = J.constant(wp.float64(1.0))
        angle = q[e, 0]
        y = _rotate(wp.cos(angle), -wp.sin(angle), y)
        if motion:
            acc = J.make_vec3(J.scalar(), y[0] * y[2], -y[0] * y[1])

    count = m.indices.shape[0]
    last = m.points.shape[1] - 1
    for i in range(count):
        rate = J.vec3()
        if motion:
            rate = _strain(m, v, e, i)
        elif col < n:
            for k in range(3):
                index = m.indices[i, k]
                if index == col:
                    rate[k] = J.constant(m.scales[i, k])
        base_force, segment_force = J.vec3(), J.vec3()
        for p in range(m.points.shape[1]):
            op = ops[e, i, p]
            transported = op.transform * y
            relative = op.tangent * rate
            velocity = transported + relative
            acceleration = J.vec3()
            if motion:
                acceleration = (
                    op.transform * acc + op.bias + _bracket(transported, relative)
                )
            if p < m.masses.shape[1]:
                mass = m.masses[i, p]
                force = mass * velocity
                if motion:
                    force = mass * acceleration + _momentum(velocity, force)
                base_force += wp.transpose(op.transform) * force
                segment_force += wp.transpose(op.tangent) * force
            if p == last:
                y, acc = velocity, acceleration
        parent[e, i, j] = base_force
        local[e, i, j] = segment_force

    child = J.vec3()
    for r in range(count):
        i = count - r - 1
        tip = ops[e, i, last]
        wrench = local[e, i, j] + wp.transpose(tip.tangent) * child
        child = parent[e, i, j] + wp.transpose(tip.transform) * child
        for k in range(3):
            index = m.indices[i, k]
            if index >= 0:
                write_projection(
                    e,
                    index,
                    col,
                    m.scales[i, k] * wrench[k],
                    inertia,
                    bias,
                    gravity,
                    di,
                    db,
                    dg,
                )
    if m.floating:
        angle = q[e, 0]
        world = _rotate(wp.cos(angle), wp.sin(angle), child)
        for k in range(3):
            write_projection(e, k, col, world[k], inertia, bias, gravity, di, db, dg)


class PlanarJVP(DynamicsJVP):
    """Share prepared state seeding and result ownership with spatial rods."""

    _model_data = staticmethod(_model_data)

    def _schedule(self, record, qs, vs, args):
        """Store two wrenches per segment and requested column."""
        batch, n = vs.shape
        columns = n + 2 if args[0] is not None else 2
        ops = wp.empty(
            (batch, *self.model.points.shape), dtype=_Motion, device=vs.device
        )
        scratch = [
            wp.empty(
                (batch, self.recorder.count, columns), dtype=J.vec3, device=vs.device
            )
            for _ in range(2)
        ]
        record(_operators, ops.shape, qs, vs, ops)
        record(_project, (batch, columns), qs, vs, ops, *scratch, *args)


@wp.func
def _endpoint(
    m: _Rod, q: wp.array2d[J.scalar], e: int, i: int, length: wp.float64, start: J.vec3
):
    """Accumulate an unwrapped world pose and local body tangent."""
    x = length * (_strain(m, q, e, i) + J.constant_vec3(m.reference[i]))
    delta, tangent, _values, _slopes, _tanc = _step(x, length, length * m.eps[0])
    return start + _rotate(wp.cos(start[0]), wp.sin(start[0]), delta), tangent


@wp.kernel
def _boundaries(
    m: _Rod,
    q: wp.array2d[J.scalar],
    poses: wp.array2d[J.vec3],
    tangents: wp.array2d[J.mat33],
):
    """Share all complete segment contributions across samples in one row."""
    e = wp.tid()
    if m.floating:
        pose = J.make_vec3(q[e, 0], q[e, 1], q[e, 2])
    else:
        pose = J.constant_vec3(m.base[0])
    poses[e, 0] = pose
    for i in range(m.indices.shape[0]):
        pose, tangent = _endpoint(m, q, e, i, m.points[i, m.points.shape[1] - 1], pose)
        poses[e, i + 1] = pose
        tangents[e, i] = tangent


@wp.func
def _lever(origin: J.vec3, sample: J.vec3, twist: J.vec3):
    """Shift a world velocity from a segment end to a downstream point."""
    return J.make_vec3(
        twist[0],
        twist[1] - twist[0] * (sample[2] - origin[2]),
        twist[2] + twist[0] * (sample[1] - origin[1]),
    )


@wp.kernel
def _samples(
    m: _Rod,
    q: wp.array2d[J.scalar],
    boundaries: wp.array2d[J.vec3],
    tangents: wp.array2d[J.mat33],
    segments: wp.array[wp.int32],
    distances: wp.array[wp.float64],
    poses: wp.array3d[wp.float64],
    jac: wp.array4d[wp.float64],
    dposes: wp.array3d[wp.float64],
    djac: wp.array4d[wp.float64],
):
    """Write planar poses and inertial Jacobian columns in public coordinates."""
    e, s = wp.tid()
    end = segments[s]
    point, partial = _endpoint(m, q, e, end, distances[s], boundaries[e, end])
    for r in range(3):
        poses[e, s, r] = point.value[r]
        dposes[e, s, r] = point.grad[r, 0]
    if m.floating:
        for k in range(3):
            basis = wp.vec3d()
            basis[k] = wp.float64(1.0)
            base = _lever(boundaries[e, 0], point, J.constant_vec3(basis))
            for r in range(3):
                jac[e, s, r, k] = base.value[r]
                djac[e, s, r, k] = base.grad[r, 0]
    for i in range(m.indices.shape[0]):
        origin = boundaries[e, i + 1]
        tangent = tangents[e, i]
        if i == end:
            origin = point
            tangent = partial
        c, sn = wp.cos(origin[0]), wp.sin(origin[0])
        for k in range(3):
            index = m.indices[i, k]
            if index >= 0:
                column = J.vec3()
                if i <= end:
                    basis = wp.vec3d()
                    basis[k] = m.scales[i, k]
                    twist = _rotate(c, sn, tangent * basis)
                    column = _lever(origin, point, twist)
                for r in range(3):
                    jac[e, s, r, index] = column.value[r]
                    djac[e, s, r, index] = column.grad[r, 0]


def launch_samples(data, locations, q, dq, outputs, tangents, parameters):
    """Evaluate sample derivatives without a spatial transform or quaternion."""
    m = _model_data(data, parameters)
    rows = q.shape[0]
    state = seeded(q, dq)
    poses = wp.empty((rows, data.count + 1), dtype=J.vec3, device=q.device)
    columns = wp.empty((rows, data.count), dtype=J.mat33, device=q.device)
    args = [m, state, poses, columns]
    wp.launch(_boundaries, rows, args, device=q.device)
    wp.launch(
        _samples,
        (rows, locations[0].size),
        [*args, *locations, *outputs, *tangents],
        device=q.device,
    )

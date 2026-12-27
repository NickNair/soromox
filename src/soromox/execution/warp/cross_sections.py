"""Differentiable FP64 sectional mechanics for Warp-native rod models.

Specialize on validated geometry and constitutive choices once, then evaluate
runtime dimensions and Poisson ratios in caller-owned buffers. These kernels
belong to parameter preparation, before the kinematics/dynamics time loop.
They use the same unit-material convention as RodConstitutiveLaw.material_diagonals.
"""

from functools import cache

import warp as wp

from soromox.execution.warp import _ellipse_surrogate as ellipse_surrogate
from soromox.execution.warp.common.complex import (
    complex_derivative_pullback,
    complex_divide,
    complex_multiply,
)
from soromox.execution.warp.common.fixed_coefficients import linear_function
from soromox.systems.components import _ellipse_reduction as ellipse_reduction
from soromox.systems.components.cross_sections import CrossSectionGeometry
from soromox.systems.components.rod_constitutive_laws import (
    RodConstitutiveLaw,
    TorsionRodModel,
    TransverseShearRodModel,
)

__all__ = [
    "rod_section_values",
    "rod_section_function",
    "rod_section_kernel",
    "project_rod_material_kernel",
]


_PI = wp.constant(wp.float64(3.141592653589793))


def _make_ellipse_integral():
    """Build the Warp integral using the same reduced bases and nodes as JAX."""
    pairs = ellipse_reduction.MODE_PAIRS
    size = ellipse_reduction.REDUCED_SIZE
    data = ellipse_reduction.QUADRATURE_DATA
    quadrature = len(data[0])
    Vector = wp.types.vector(length=size, dtype=wp.float64)
    Matrix = wp.types.matrix(shape=(size, size), dtype=wp.float64)
    ModeData = wp.types.matrix(shape=(pairs, 3), dtype=wp.float64)
    QuadratureVector = wp.types.vector(length=quadrature, dtype=wp.float64)
    cosines = wp.constant(QuadratureVector(*data[0]))
    sines = wp.constant(QuadratureVector(*data[1]))
    weights = wp.constant(QuadratureVector(*data[2]))
    RawVector = wp.types.vector(length=2 * pairs, dtype=wp.float64)
    shear_project = linear_function(ellipse_reduction.SHEAR_BASIS)
    torsion_project = linear_function(ellipse_reduction.TORSION_BASIS)

    @wp.func
    def polynomial(z: wp.vec2d, ratio: wp.float64, scale: wp.float64, torsion: bool):
        """Evaluate all selected polynomials and derivatives in one recurrence.

        Args:
            z: Scaled complex coordinate.
            ratio: Outer ellipticity (a-b)/(a+b).
            scale: Coordinate derivative scale 2/(a+b).
            torsion: Select even degrees; otherwise select odd degrees.

        Returns:
            Rows of selected polynomial values and scaled derivative real/imaginary pairs.
        """
        result = ModeData(wp.float64(0.0))
        previous = wp.vec2d(wp.float64(2.0), wp.float64(0.0))
        current = z
        dprevious = wp.vec2d(wp.float64(0.0))
        derivative = wp.vec2d(wp.float64(1.0), wp.float64(0.0))
        for degree in range(1, 2 * pairs + 1):
            if degree > 1:
                following = complex_multiply(z, current) - ratio * previous
                dfollowing = (
                    current + complex_multiply(z, derivative) - ratio * dprevious
                )
                previous, current = current, following
                dprevious, derivative = derivative, dfollowing
            if (degree % 2 == 0) == torsion:
                row = (degree - 1) // 2
                result[row, 0] = current[0]
                if torsion:
                    result[row, 0] = current[1]
                result[row, 1] = scale * derivative[0]
                result[row, 2] = scale * derivative[1]
        return result

    @wp.func_grad(polynomial)
    def polynomial_grad(
        z: wp.vec2d,
        ratio: wp.float64,
        scale: wp.float64,
        torsion: bool,
        adj_result: ModeData,
    ):
        """Accumulate exact coordinate/shape adjoints with one derivative recurrence.

        Args:
            z: Scaled complex coordinate.
            ratio: Outer ellipticity.
            scale: Coordinate derivative scale.
            torsion: Forward degree-parity selector.
            adj_result: Incoming adjoints of polynomial/derivative rows.

        Returns:
            None. Accumulates adjoints into z, ratio and scale.
        """
        p0 = wp.vec2d(wp.float64(2.0), wp.float64(0.0))
        p = z
        d0 = wp.vec2d(wp.float64(0.0))
        d = wp.vec2d(wp.float64(1.0), wp.float64(0.0))
        dd0, dd = wp.vec2d(wp.float64(0.0)), wp.vec2d(wp.float64(0.0))
        r0, r = wp.vec2d(wp.float64(0.0)), wp.vec2d(wp.float64(0.0))
        dr0, dr = wp.vec2d(wp.float64(0.0)), wp.vec2d(wp.float64(0.0))
        for degree in range(1, 2 * pairs + 1):
            if degree > 1:
                pn = complex_multiply(z, p) - ratio * p0
                dn = p + complex_multiply(z, d) - ratio * d0
                ddn = wp.float64(2.0) * d + complex_multiply(z, dd) - ratio * dd0
                rn = complex_multiply(z, r) - ratio * r0 - p0
                drn = r + complex_multiply(z, dr) - ratio * dr0 - d0
                p0, p = p, pn
                d0, d = d, dn
                dd0, dd = dd, ddn
                r0, r = r, rn
                dr0, dr = dr, drn
            if (degree % 2 == 0) == torsion:
                row = (degree - 1) // 2
                ap = wp.vec2d(adj_result[row, 0], wp.float64(0.0))
                if torsion:
                    ap = wp.vec2d(wp.float64(0.0), adj_result[row, 0])
                ad = wp.vec2d(adj_result[row, 1], adj_result[row, 2])
                wp.adjoint[z] += complex_derivative_pullback(
                    d, ap
                ) + scale * complex_derivative_pullback(dd, ad)
                wp.adjoint[ratio] += wp.dot(ap, r) + scale * wp.dot(ad, dr)
                wp.adjoint[scale] += wp.dot(ad, d)

    @wp.func
    def inverse(q: wp.vec2d, root: wp.vec2d, torsion: bool):
        """Evaluate all inverse modes by successive multiplication by q squared.

        Args:
            q: Inner-ellipse conformal coordinate.
            root: Complex coordinate derivative denominator.
            torsion: Select even degrees; otherwise select odd degrees.

        Returns:
            Rows of selected inverse values and derivative real/imaginary pairs.
        """
        result = ModeData(wp.float64(0.0))
        step = complex_multiply(q, q)
        value = q
        if torsion:
            value = step
        for k in range(pairs):
            degree = 2 * k + 1
            if torsion:
                degree += 1
            derivative = -wp.float64(degree) * complex_divide(value, root)
            result[k, 0] = value[0]
            if torsion:
                result[k, 0] = value[1]
            result[k, 1] = derivative[0]
            result[k, 2] = derivative[1]
            value = complex_multiply(value, step)
        return result

    @wp.func_grad(inverse)
    def inverse_grad(q: wp.vec2d, root: wp.vec2d, torsion: bool, adj_result: ModeData):
        """Accumulate exact derivatives of the inverse-mode recurrence.

        Args:
            q: Forward conformal coordinate.
            root: Forward derivative denominator.
            torsion: Forward degree-parity selector.
            adj_result: Incoming adjoints of mode/derivative rows.

        Returns:
            None. Accumulates adjoints into q and root.
        """
        step = complex_multiply(q, q)
        previous = wp.vec2d(wp.float64(1.0), wp.float64(0.0))
        if torsion:
            previous = q
        for k in range(pairs):
            degree = 2 * k + 1
            if torsion:
                degree += 1
            value = complex_multiply(previous, q)
            dv = wp.float64(degree) * previous
            dq = -wp.float64(degree) * complex_divide(dv, root)
            dr = wp.float64(degree) * complex_divide(
                value, complex_multiply(root, root)
            )
            av = wp.vec2d(adj_result[k, 0], wp.float64(0.0))
            if torsion:
                av = wp.vec2d(wp.float64(0.0), adj_result[k, 0])
            ad = wp.vec2d(adj_result[k, 1], adj_result[k, 2])
            wp.adjoint[q] += complex_derivative_pullback(
                dv, av
            ) + complex_derivative_pullback(dq, ad)
            wp.adjoint[root] += complex_derivative_pullback(dr, ad)
            previous = complex_multiply(previous, step)

    @wp.func
    def modes(outer: wp.vec2d, inner: wp.vec2d, side: int, point: int, torsion: bool):
        """Evaluate trial functions and normal derivatives at one boundary node.

        Args:
            outer: Normalized outer semiaxes.
            inner: Normalized cavity semiaxes.
            side: Zero for the outer contour, one for the cavity.
            point: Quadrature-node index.
            torsion: Select the torsional trial space.

        Returns:
            Coordinates, weighted normal components, trial values and normal derivatives.
        """
        boundary, orientation = outer, wp.float64(1.0)
        if side == 1:
            boundary, orientation = inner, wp.float64(-1.0)
        x, y = boundary[0] * cosines[point], boundary[1] * sines[point]
        nx, ny = (
            orientation * boundary[1] * cosines[point],
            orientation * boundary[0] * sines[point],
        )
        z = wp.vec2d(x, y)
        scale = wp.float64(2.0) / (outer[0] + outer[1])
        ratio = (outer[0] - outer[1]) / (outer[0] + outer[1])
        root, q = wp.vec2d(wp.float64(0.0)), wp.vec2d(wp.float64(0.0))
        if side == 1:
            root = wp.vec2d(inner[1] * cosines[point], inner[0] * sines[point])
            q = wp.vec2d(cosines[point], -sines[point])
        else:
            focus = inner[0] * inner[0] - inner[1] * inner[1]
            w = wp.vec2d(wp.float64(1.0), wp.float64(0.0)) - complex_divide(
                wp.vec2d(focus, wp.float64(0.0)), complex_multiply(z, z)
            )
            sr = wp.sqrt((wp.length(w) + w[0]) / wp.float64(2.0))
            root = complex_multiply(z, wp.vec2d(sr, w[1] / (wp.float64(2.0) * sr)))
            q = complex_divide(wp.vec2d(inner[0] + inner[1], wp.float64(0.0)), z + root)
        poly, inv = (
            polynomial(scale * z, ratio, scale, torsion),
            inverse(q, root, torsion),
        )
        h, dn = RawVector(wp.float64(0.0)), RawVector(wp.float64(0.0))
        for k in range(pairs):
            hp, hi = poly[k, 0], inv[k, 0]
            dp, di = poly[k, 1] * nx - poly[k, 2] * ny, inv[k, 1] * nx - inv[k, 2] * ny
            if torsion:
                dp, di = (
                    poly[k, 2] * nx + poly[k, 1] * ny,
                    inv[k, 2] * nx + inv[k, 1] * ny,
                )
            h[k] = hp
            h[k + pairs] = hi
            dn[k] = dp
            dn[k + pairs] = di
        if torsion:
            return x, y, nx, ny, torsion_project(h), torsion_project(dn)
        return x, y, nx, ny, shear_project(h), shear_project(dn)

    @wp.func
    def solve(g: Matrix, rhs: Vector):
        """Solve the equilibrated positive-definite reduced section system.

        Args:
            g: Symmetric section energy matrix.
            rhs: Section forcing vector.

        Returns:
            Coefficients in the original trial-space scaling.
        """
        diagonal, lower = Vector(wp.float64(0.0)), Matrix(wp.float64(0.0))
        for i in range(size):
            diagonal[i] = wp.sqrt(g[i, i])
        for i in range(size):
            for j in range(i + 1):
                value = g[i, j] / (diagonal[i] * diagonal[j])
                for k in range(j):
                    value -= lower[i, k] * lower[j, k]
                if i == j:
                    lower[i, j] = wp.sqrt(value)
                else:
                    lower[i, j] = value / lower[j, j]
        forward, result = Vector(wp.float64(0.0)), Vector(wp.float64(0.0))
        for i in range(size):
            value = rhs[i] / diagonal[i]
            for k in range(i):
                value -= lower[i, k] * forward[k]
            forward[i] = value / lower[i, i]
        for reverse in range(size):
            i = size - 1 - reverse
            value = forward[i]
            for k in range(i + 1, size):
                value -= lower[k, i] * result[k]
            result[i] = value / lower[i, i]
        for i in range(size):
            result[i] = result[i] / diagonal[i]
        return result

    @wp.func_grad(solve)
    def solve_grad(g: Matrix, rhs: Vector, adj_result: Vector):
        """Differentiate the reduced linear system implicitly.

        Args:
            g: Forward energy matrix.
            rhs: Forward forcing vector.
            adj_result: Incoming coefficient adjoints.

        Returns:
            None. Accumulates matrix and forcing adjoints.
        """
        x, y = solve(g, rhs), solve(g, adj_result)
        wp.adjoint[rhs] += y
        wp.adjoint[g] -= wp.outer(y, x)

    @wp.func
    def assemble(outer: wp.vec2d, inner: wp.vec2d, nu: wp.float64, torsion: bool):
        """Assemble the boundary integrals for one shear or torsion problem.

        Args:
            outer: Normalized outer semiaxes.
            inner: Normalized cavity semiaxes.
            nu: Poisson ratio for shear; unused for torsion.
            torsion: Select torsional energy instead of the shear warping moment.

        Returns:
            Symmetric energy matrix, load vector, and shear moment vector.
        """
        g = Matrix(wp.float64(0.0))
        rhs, moment = Vector(wp.float64(0.0)), Vector(wp.float64(0.0))
        for side in range(2):
            for point in range(quadrature):
                x, y, nx, ny, h, dn = modes(outer, inner, side, point, torsion)
                weight = weights[point]
                g += weight * wp.outer(h, dn)
                if torsion:
                    rhs += weight * (y * nx - x * ny) * h
                else:
                    rhs += (
                        weight
                        * (
                            x * x * nx
                            + nu * ((x * x - y * y) * nx / wp.float64(2.0) + x * y * ny)
                        )
                        * h
                    )
                    moment += weight * (
                        x * x * nx / wp.float64(2.0) * h
                        - x * x * x / wp.float64(6.0) * dn
                    )
        return (g + wp.transpose(g)) / wp.float64(2.0), rhs, moment

    @wp.func
    def integral(outer: wp.vec2d, inner: wp.vec2d, nu: wp.float64, torsion: bool):
        """Solve the assembled problem in a separate call for Warp loop replay.

        Args:
            outer: Normalized outer semiaxes.
            inner: Normalized cavity semiaxes.
            nu: Poisson ratio for shear.
            torsion: Select torsional energy instead of the shear moment.

        Returns:
            Normalized warping energy or moment.
        """
        g, rhs, moment = assemble(outer, inner, nu, torsion)
        coefficients = solve(g, rhs)
        value = wp.dot(rhs, coefficients)
        if not torsion:
            value = wp.dot(moment, coefficients) - _PI / wp.float64(24.0) * (
                wp.pow(outer[0], wp.float64(5.0)) * outer[1]
                - wp.pow(inner[0], wp.float64(5.0)) * inner[1]
            )
        return value

    return integral


_reduced_ellipse_integral = _make_ellipse_integral()


@wp.func
def solid_ellipse_shear_factor(a: wp.float64, b: wp.float64, nu: wp.float64):
    """Compute the solid-ellipse Cowper factor in one transverse direction.

    Args:
        a: Outer semiaxis along the applied shear direction, in metres.
        b: Outer semiaxis perpendicular to the applied shear direction, in metres.
        nu: Elastic Poisson ratio.

    Returns:
        Dimensionless effective shear factor for the direction along a.
    """
    scale = wp.max(a, b)
    aa, bb = a / scale, b / scale
    a2, b2 = aa * aa, bb * bb
    return (
        wp.float64(12.0)
        * (wp.float64(1.0) + nu)
        * a2
        * (wp.float64(3.0) * a2 + b2)
        / (
            (wp.float64(40.0) + wp.float64(37.0) * nu) * a2 * a2
            + (wp.float64(16.0) + wp.float64(10.0) * nu) * a2 * b2
            + nu * b2 * b2
        )
    )


@wp.func
def _harmonic_shear_factor(
    moment: wp.float64,
    other: wp.float64,
    area: wp.float64,
    warping: wp.float64,
    nu: wp.float64,
):
    """Compute the Cowper factor for one direction from normalized section data."""
    return (
        wp.float64(2.0)
        * (wp.float64(1.0) + nu)
        * moment
        * moment
        / (area * warping - nu / wp.float64(2.0) * moment * (moment - other))
    )


@wp.func
def _section_properties(geometry: int, outer: wp.vec2d, inner: wp.vec2d) -> wp.vec4d:
    """Return the area and second moments of a centred section.

    Args:
        geometry: CrossSectionGeometry value: 0 for circular, 1 for rectangular,
            or 2 for elliptical sections. The caller validates this value.
        outer: Outer dimensions [m]: radius in the first slot for circles,
            height/width for rectangles, or elliptical semi-axes along y/z.
        inner: Centred cavity dimensions [m], in the same order as ``outer``.
            Use zero dimensions for solids.

    Returns:
        Vector ``(Ix, Iy, Iz, area)``. The first three entries are second moments
        [m^4], with ``Ix = Iy + Iz``; the last entry is material area [m^2].
    """
    a, b = outer[0], outer[1]
    c, d = inner[0], inner[1]
    area = wp.float64(0.0)
    iy = wp.float64(0.0)
    iz = wp.float64(0.0)
    pi = wp.float64(3.141592653589793)
    if geometry == 0:
        area = pi * (a * a - c * c)
        iy = pi * ((a * a * a * a) - (c * c * c * c)) / wp.float64(4.0)
        iz = iy
    elif geometry == 1:
        area = a * b - c * d
        iy = (a * (b * b * b) - c * (d * d * d)) / wp.float64(12.0)
        iz = (b * (a * a * a) - d * (c * c * c)) / wp.float64(12.0)
    else:
        area = pi * (a * b - c * d)
        iy = pi * (a * (b * b * b) - c * (d * d * d)) / wp.float64(4.0)
        iz = pi * ((a * a * a) * b - (c * c * c) * d) / wp.float64(4.0)
    return wp.vec4d(iy + iz, iy, iz, area)


@wp.func
def _harmonic_ellipse_properties(outer: wp.vec2d, inner: wp.vec2d, nu: wp.float64):
    """Return shear areas and torsion from one harmonic trial space.

    Args:
        outer: Outer ellipse semiaxes in consistent length units.
        inner: Nested cavity semiaxes in the same axis order and units.
        nu: Poisson ratio for the Cowper shear reduction.

    Returns:
        Vector of two shear areas [length squared] and torsion [length to the fourth power].
    """
    length = wp.sqrt(outer[0] * outer[1])
    o, i = outer / length, inner / length
    props = _section_properties(2, o, i)
    polar, iy, iz, area = props[0], props[1], props[2], props[3]
    wy = _reduced_ellipse_integral(o, i, nu, False)
    wz = _reduced_ellipse_integral(
        wp.vec2d(o[1], o[0]), wp.vec2d(i[1], i[0]), nu, False
    )
    correction = _reduced_ellipse_integral(o, i, wp.float64(0.0), True)
    scale = length * length
    return wp.vec3d(
        scale * area * _harmonic_shear_factor(iz, iy, area, wy, nu),
        scale * area * _harmonic_shear_factor(iy, iz, area, wz, nu),
        scale * scale * (polar - correction),
    )


@wp.func
def _blend_ellipse(a: wp.vec3d, b: wp.vec3d, weight: wp.float64):
    """Blend reciprocal shear areas and torsional stiffness linearly.

    Args:
        a: First factor or property vector.
        b: Second factor or property vector.
        weight: Interpolation weight for the first property vector.

    Returns:
        Interpolated shear areas and torsion in the same units as the inputs.
    """
    other = wp.float64(1.0) - weight
    return wp.vec3d(
        wp.float64(1.0) / (weight / a[0] + other / b[0]),
        wp.float64(1.0) / (weight / a[1] + other / b[1]),
        weight * a[2] + other * b[2],
    )


@wp.func
def hollow_ellipse_properties(outer: wp.vec2d, inner: wp.vec2d, nu: wp.float64):
    """Evaluate all three hollow-ellipse stiffness properties together.

    Args:
        outer: Outer ellipse semiaxes in consistent length units.
        inner: Nested cavity semiaxes in the same axis order and units.
        nu: Poisson ratio for the Cowper shear reduction.

    Returns:
        Vector of two effective shear areas and the torsion constant.
    """
    weight = ellipse_surrogate.weight(outer, inner)
    general = wp.vec3d(wp.float64(0.0))
    if weight > wp.float64(0.0):
        v = ellipse_surrogate.values(outer, inner, nu)
        scale = outer[0] * outer[1]
        area = _PI * (scale - inner[0] * inner[1])
        general = wp.vec3d(area * v[0], area * v[1], scale * scale * v[2])
    if weight < wp.float64(1.0):
        full = _harmonic_ellipse_properties(outer, inner, nu)
        if weight == wp.float64(0.0):
            general = full
        else:
            general = _blend_ellipse(general, full, weight)
    return general


@wp.func
def _rectangular_shear_area(
    depth: wp.float64,
    breadth: wp.float64,
    inner_depth: wp.float64,
    inner_breadth: wp.float64,
) -> wp.float64:
    """Compute a rectangular effective shear area from Jourawski stress energy.

    Three-point Gauss quadrature integrates Q²/b exactly within each strip of
    constant material breadth, including both symmetric halves of the section.

    Args:
        depth: Outer dimension along the applied shear direction [m].
        breadth: Outer dimension perpendicular to that direction [m].
        inner_depth: Centred cavity dimension along the shear direction [m].
            Use zero for a solid section.
        inner_breadth: Centred cavity dimension perpendicular to the shear [m].
            Use zero for a solid section. The caller validates that both cavity
            dimensions are smaller than their outer dimensions.

    Returns:
        Effective shear area [m^2] obtained by matching the energy of the
        assumed Jourawski shear field.
    """
    half = depth / wp.float64(2.0)
    inner_half = inner_depth / wp.float64(2.0)
    strip = half - inner_half
    central_breadth = breadth - inner_breadth
    energy = wp.float64(0.0)
    for i in range(3):
        node = wp.float64(0.0)
        weight = wp.float64(8.0) / wp.float64(9.0)
        if i != 1:
            node = wp.float64(i - 1) * wp.sqrt(wp.float64(3.0) / wp.float64(5.0))
            weight = wp.float64(5.0) / wp.float64(9.0)
        central_u = inner_half * (wp.float64(1.0) + node) / wp.float64(2.0)
        central_q = (
            central_breadth * (inner_half - central_u) * (inner_half + central_u)
            + breadth * strip * (half + inner_half)
        ) / wp.float64(2.0)
        outer_u = inner_half + strip * (wp.float64(1.0) + node) / wp.float64(2.0)
        outer_q = breadth * (half - outer_u) * (half + outer_u) / wp.float64(2.0)
        energy += weight * (
            inner_half * central_q * central_q / central_breadth
            + strip * outer_q * outer_q / breadth
        )
    moment = (
        breadth * (depth * depth * depth)
        - inner_breadth * (inner_depth * inner_depth * inner_depth)
    ) / wp.float64(12.0)
    return moment * moment / energy


@wp.func
def _section_diagonals(props: wp.vec4d, elastic: wp.vec3d):
    """Assemble inertia and unit material contributions.

    Args:
        props: Polar moment, principal area moments and material area.
        elastic: Effective shear areas and torsion constant.

    Returns:
        Inertia, Young modulus, shear modulus and viscosity diagonals.
    """
    polar, iy, iz, area = props[0], props[1], props[2], props[3]
    sy, sz, torsion = elastic[0], elastic[1], elastic[2]
    zero = wp.float64(0.0)
    inertia = wp.spatial_vectord(polar, iy, iz, area, area, area)
    young = wp.spatial_vectord(zero, iy, iz, area, zero, zero)
    shear = wp.spatial_vectord(torsion, zero, zero, zero, sy, sz)
    damping = wp.spatial_vectord(
        torsion,
        wp.float64(3.0) * iy,
        wp.float64(3.0) * iz,
        wp.float64(3.0) * area,
        sy,
        sz,
    )
    return inertia, young, shear, damping


@wp.func
def rod_section_values(
    geometry_id: int,
    effective: bool,
    saint_venant: bool,
    hollow: bool,
    outer: wp.vec2d,
    inner: wp.vec2d,
    nu: wp.float64,
):
    """Evaluate section properties for runtime or compile-time topology choices.

    Args:
        geometry_id: Validated circular (0), rectangular (1), or elliptical (2) family.
        effective: Whether to use effective rather than geometric shear areas.
        saint_venant: Whether to use the Saint-Venant torsion model.
        hollow: Whether inner dimensions define a centered cavity.
        outer: Radius, height/width, or ellipse semi-axes [m].
        inner: Cavity dimensions in the same layout [m]; ignored for solid sections.
        nu: Poisson ratio, used by circular and elliptical effective shear; must be in
            (-1, 0.5].

    Returns:
        Four ``wp.spatial_vectord`` diagonals for inertia, unit Young's modulus,
        unit shear modulus and unit viscosity. Angular entries have units of
        m^4 and precede the three linear entries in m^2.
    """
    cavity = wp.vec2d(wp.float64(0.0))
    if hollow:
        cavity = inner
    props = _section_properties(geometry_id, outer, cavity)
    polar, iy, iz, area = props[0], props[1], props[2], props[3]
    torsion = polar
    if saint_venant and geometry_id == 1:
        thickness = wp.min(outer[0], outer[1]) / wp.float64(2.0)
        if hollow:
            thickness = (outer[0] - cavity[0]) / wp.float64(2.0)
        mid_h, mid_w = outer[0] - thickness, outer[1] - thickness
        perimeter = wp.float64(2.0) * (mid_h + mid_w)
        mid_area = mid_h * mid_w
        torsion = wp.float64(4.0) * thickness * (
            mid_area * mid_area
        ) / perimeter + perimeter * (thickness * thickness * thickness) / wp.float64(
            3.0
        )
    elif saint_venant and geometry_id == 2 and not hollow:
        torsion = wp.float64(4.0) * iy * iz / (iy + iz)

    sy, sz = area, area
    if effective and geometry_id == 0:
        ratio2 = (cavity[0] / outer[0]) * (cavity[0] / outer[0])
        ratio_term = (wp.float64(1.0) + ratio2) * (wp.float64(1.0) + ratio2)
        factor = (
            wp.float64(6.0)
            * (wp.float64(1.0) + nu)
            * ratio_term
            / (
                (wp.float64(7.0) + wp.float64(6.0) * nu) * ratio_term
                + (wp.float64(20.0) + wp.float64(12.0) * nu) * ratio2
            )
        )
        sy, sz = area * factor, area * factor
    elif effective and geometry_id == 1:
        sy = _rectangular_shear_area(outer[0], outer[1], cavity[0], cavity[1])
        sz = _rectangular_shear_area(outer[1], outer[0], cavity[1], cavity[0])
    elif effective and geometry_id == 2:
        if hollow:
            elastic = hollow_ellipse_properties(outer, cavity, nu)
            sy, sz, torsion = elastic[0], elastic[1], elastic[2]
        else:
            sy = area * solid_ellipse_shear_factor(outer[0], outer[1], nu)
            sz = area * solid_ellipse_shear_factor(outer[1], outer[0], nu)
    return _section_diagonals(props, wp.vec3d(sy, sz, torsion))


@cache
def rod_section_function(
    geometry: CrossSectionGeometry,
    law: RodConstitutiveLaw = RodConstitutiveLaw(),
    *,
    hollow: bool = False,
) -> wp.Function:
    """Build a differentiable Warp function for one rod section.

    The cache key contains geometry, law and cavity choices. Dimensions and
    elastic Poisson ratio remain runtime inputs. The caller validates finite
    positive dimensions, strictly interior cavities, a uniform rectangular
    wall, and ``-1 < nu <= 0.5`` for Cowper shear before launching.

    Args:
        geometry: Circular, rectangular or elliptical section family.
        law: Independent transverse-shear and torsion choices.
        hollow: Whether inner dimensions describe a centred cavity.

    Returns:
        Specialized function ``section(outer, inner, nu)`` returning
        ``(inertia, young, shear, damping)`` in angular-linear strain order.
        Multiply inertia by density, form stiffness as ``E * young + G * shear``,
        and form Kelvin–Voigt damping as ``eta * damping``. The returned
        function's docstring describes its arguments, component units and outputs.

    Raises:
        ValueError: If the geometry value or geometry/law/cavity combination
            is unsupported.
    """
    geometry = CrossSectionGeometry(geometry)
    law.validate_geometry(geometry, hollow)
    geometry_id = int(geometry)
    effective = law.transverse_shear == TransverseShearRodModel.EFFECTIVE_AREA
    saint_venant = law.torsion == TorsionRodModel.SAINT_VENANT

    @wp.func
    def section(outer: wp.vec2d, inner: wp.vec2d, nu: wp.float64):
        """Evaluate sectional inertia and unit-material constitutive diagonals.

        Geometry, law and cavity topology are fixed by the enclosing factory.

        Args:
            outer: Outer dimensions [m]: circle radius in slot zero (slot one is
                unused), rectangle height/width, or ellipse semi-axes along y/z.
            inner: Centred cavity dimensions [m], ordered like ``outer``. Solid
                specializations use zero cavity dimensions independently of this input.
            nu: Elastic Poisson ratio, dimensionless. Cowper shear requires
                ``-1 < nu <= 0.5`` and uses the same value for stiffness and damping.
                Other shear laws are independent of this input.

        Returns:
            Tuple ``(inertia, young, shear, damping)`` of six-vectors in angular-linear
            x/y/z order. ``inertia`` is ``(Ix, Iy, Iz, A, A, A)``, with moments [m^4]
            and area [m^2]. ``young`` is ``(0, Iy, Iz, A, 0, 0)``; ``shear`` is
            ``(J, 0, 0, 0, As_y, As_z)``; ``damping`` is
            ``(J, 3*Iy, 3*Iz, 3*A, As_y, As_z)``. J has units [m^4] and the
            effective shear areas have units [m^2]. Rotational mass inertia uses
            the polar moment Ix independently of the torsion constant J.
        """
        return rod_section_values(
            wp.static(geometry_id),
            wp.static(effective),
            wp.static(saint_venant),
            wp.static(hollow),
            outer,
            inner,
            nu,
        )

    return section


@wp.func_native(
    """
#if defined(__CUDA_ARCH__)
    return 1;
#else
    return count < 32 ? count : 32;
#endif
    """,
    adj_snippet=" ",
)
def _ellipse_group_size(count: int) -> int:
    """Group adjacent CPU samples for forward evaluation only.

    Args:
        count: Number of input sections.

    Returns:
        CPU group size, or one for CUDA and reverse replay. Replay evaluates
        every section independently so gradients never couple equal shapes.
    """
    ...


@wp.func_replay(_ellipse_group_size)
def _replay_ellipse_group_size(count: int):
    """Replay each row using its own shape and material.

    Args:
        count: Number of input sections.

    Returns:
        One row per thread so each section has independent adjoints.
    """
    return 1


@wp.func
def _similar_ellipse(a: wp.vec2d, b: wp.vec2d, o: wp.vec2d, i: wp.vec2d):
    """Check if two ellipses differ only by a uniform length scale.

    Args:
        a: Reference outer semiaxes.
        b: Reference inner semiaxes.
        o: Current outer semiaxes.
        i: Current inner semiaxes.

    Returns:
        True if the three remaining dimensions scale within eight FP64 epsilons.
    """
    scale = o[0] / a[0]
    tol = wp.float64(1.7763568394002505e-15)
    return (
        wp.abs(o[1] - a[1] * scale) <= tol * o[1]
        and wp.abs(i[0] - b[0] * scale) <= tol * i[0]
        and wp.abs(i[1] - b[1] * scale) <= tol * i[1]
    )


@cache
def rod_section_kernel(
    geometry: CrossSectionGeometry,
    law: RodConstitutiveLaw = RodConstitutiveLaw(),
    *,
    hollow: bool = False,
) -> wp.Kernel:
    """Build a batched kernel for the selected rod section law.

    Samples may span links or worlds sharing the static choices, including
    samples of tapered profiles. Allocate and retain input/output buffers before
    launching or capturing a CUDA graph. Launch the returned kernel with ``dim=N``.

    Args:
        geometry: Circular, rectangular or elliptical section family.
        law: Independent transverse-shear and torsion choices.
        hollow: Whether sections have a centred cavity.

    Returns:
        Specialized kernel ``evaluate(outer, inner, nu, inertia, young, shear,
        damping)`` that writes four arrays of shape ``(N, 6)``. Its docstring
        specifies every input and output buffer, component units and mutation.

    Raises:
        ValueError: If the geometry value or geometry/law/cavity combination
            is unsupported.
    """
    section = rod_section_function(geometry, law, hollow=hollow)
    group_ellipses = hollow and geometry == CrossSectionGeometry.ELLIPTICAL

    @wp.kernel
    def evaluate(
        outer: wp.array[wp.vec2d],
        inner: wp.array[wp.vec2d],
        nu: wp.array[wp.float64],
        inertia: wp.array2d[wp.float64],
        young: wp.array2d[wp.float64],
        shear: wp.array2d[wp.float64],
        damping: wp.array2d[wp.float64],
    ):
        """Write the sectional inertia and material diagonals for a batch of samples.

        Launch with ``dim=N``. Geometry and law choices come from the enclosing
        factory. Each CUDA thread writes one row. On CPU a thread may own
        a contiguous group of rows to reuse a common normalized shape.

        Args:
            outer: Outer dimensions [m], shape ``(N,)`` of two-component vectors.
                Store circle radius in slot zero, rectangle height/width, or ellipse
                semi-axes along material y/z.
            inner: Cavity dimensions [m], shape ``(N,)`` in the same vector layout.
                Solid specializations are independent of these values.
            nu: Elastic Poisson ratios, dimensionless, shape ``(N,)``. Used by
                Cowper shear in both stiffness and damping.
            inertia: Output unit-density inertia diagonals, shape ``(N, 6)``:
                ``(Ix, Iy, Iz, A, A, A)``, with angular entries [m^4] and linear
                entries [m^2].
            young: Output unit-Young's-modulus diagonals, shape ``(N, 6)``:
                ``(0, Iy, Iz, A, 0, 0)``. Moments are [m^4] and area is [m^2].
            shear: Output unit-shear-modulus diagonals, shape ``(N, 6)``:
                ``(J, 0, 0, 0, As_y, As_z)``. J is [m^4]; effective areas are [m^2].
            damping: Output unit-damping diagonals, shape ``(N, 6)``:
                ``(J, 3*Iy, 3*Iz, 3*A, As_y, As_z)``. Angular entries are [m^4]
                and linear entries are [m^2].

        Returns:
            None. Overwrites ``inertia``, ``young``, ``shear`` and ``damping`` in place.
        """
        sample = wp.tid()
        if wp.static(group_ellipses):
            width = _ellipse_group_size(outer.shape[0])
            if width > 1:
                if sample % width != 0:
                    return
                # A CPU group owns a disjoint range. Its first row supplies
                # dimensionless shear and torsion for similar sections.
                a, b, v = outer[sample], inner[sample], nu[sample]
                reference = hollow_ellipse_properties(a, b, v)
                reusable = ellipse_surrogate.weight(a, b) == wp.float64(1.0)
                base_area = _PI * (a[0] * a[1] - b[0] * b[1])
                for index in range(sample, wp.min(sample + width, outer.shape[0])):
                    o, i = outer[index], inner[index]
                    props = _section_properties(2, o, i)
                    if index == sample:
                        elastic = reference
                    elif reusable and nu[index] == v and _similar_ellipse(a, b, o, i):
                        area = props[3]
                        ratio = (o[0] * o[1]) / (a[0] * a[1])
                        elastic = wp.vec3d(
                            reference[0] * (area / base_area),
                            reference[1] * (area / base_area),
                            reference[2] * ratio * ratio,
                        )
                    else:
                        elastic = hollow_ellipse_properties(o, i, nu[index])
                    m, e, g, d = _section_diagonals(props, elastic)
                    for row in range(6):
                        inertia[index, row] = m[row]
                        young[index, row] = e[row]
                        shear[index, row] = g[row]
                        damping[index, row] = d[row]
                return

        m, e, g, d = section(outer[sample], inner[sample], nu[sample])
        for row in range(6):
            inertia[sample, row] = m[row]
            young[sample, row] = e[row]
            shear[sample, row] = g[row]
            damping[sample, row] = d[row]

    return evaluate


@wp.kernel
def project_rod_material_kernel(
    offsets: wp.array[wp.int32],
    basis: wp.array3d[wp.float64],
    weights: wp.array[wp.float64],
    young: wp.array2d[wp.float64],
    shear: wp.array2d[wp.float64],
    damping: wp.array2d[wp.float64],
    young_operators: wp.array3d[wp.float64],
    shear_operators: wp.array3d[wp.float64],
    damping_operators: wp.array3d[wp.float64],
):
    """Project sectional material diagonals through GVS strain bases.

    Launch over ``(num_links, max_dof, max_dof)``. Each thread integrates one
    matrix entry of ``B.T @ diag(c) @ B`` over a link's contiguous sample range.
    Links may use different quadrature counts and sectional laws. The kernel
    supports reverse-mode differentiation through its floating-point inputs.

    Args:
        offsets: Sample boundaries, shape ``(num_links + 1,)``. Link i uses
            samples ``offsets[i]:offsets[i + 1]``.
        basis: Strain bases, shape ``(num_samples, 6, max_dof)``, including
            the model's rotational length scaling and zero-padded coordinates.
            Each row maps generalized coordinates to angular strain [1/m] or
            dimensionless linear strain in angular-linear x/y/z order.
        weights: Physical quadrature weights [m], shape ``(num_samples,)``,
            including each link's length.
        young: Unit-Young's-modulus diagonals, shape ``(num_samples, 6)``:
            ``(0, Iy, Iz, A, 0, 0)``, with moments [m^4] and area [m^2].
        shear: Unit-shear-modulus diagonals, shape ``(num_samples, 6)``:
            ``(J, 0, 0, 0, As_y, As_z)``, with J [m^4] and shear areas [m^2].
        damping: Unit-damping diagonals, shape ``(num_samples, 6)``:
            ``(J, 3*Iy, 3*Iz, 3*A, As_y, As_z)``, with angular entries [m^4]
            and linear entries [m^2].
        young_operators: Output unit-Young's-modulus matrices, shape
            ``(num_links, max_dof, max_dof)``.
        shear_operators: Output unit-shear-modulus matrices, same shape.
            Form generalized stiffness as ``E * young_operators + G * shear_operators``.
        damping_operators: Output unit-damping matrices, same shape.
            Form generalized damping as ``eta * damping_operators``.

    Returns:
        None. Overwrites all three output operator arrays in place. Their units
        follow the supplied generalized-coordinate basis and sectional diagonals.
    """
    link, row, column = wp.tid()
    e, g, d = wp.float64(0.0), wp.float64(0.0), wp.float64(0.0)
    for sample in range(offsets[link], offsets[link + 1]):
        for strain in range(6):
            factor = (
                weights[sample]
                * basis[sample, strain, row]
                * basis[sample, strain, column]
            )
            e += factor * young[sample, strain]
            g += factor * shear[sample, strain]
            d += factor * damping[sample, strain]
    young_operators[link, row, column] = e
    shear_operators[link, row, column] = g
    damping_operators[link, row, column] = d

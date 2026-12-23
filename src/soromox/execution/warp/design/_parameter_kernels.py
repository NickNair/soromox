"""Native Warp preparation of length, section, inertia and constitutive operands."""

import warp as wp

from soromox.execution.warp.common.jets import J
from soromox.execution.warp.common.recorded import make_recorded_kernel
from soromox.execution.warp.cross_sections import rod_section_values


@wp.func
def _profile(
    coeff: wp.array2d[wp.float64],
    starts: wp.array2d[wp.int32],
    counts: wp.array2d[wp.int32],
    segment: int,
    dimension: int,
    x: wp.float64,
) -> wp.float64:
    """Evaluate a constant or linear section dimension on a segment.

    Args:
        coeff: Section-profile coefficients (segments, packed coefficients), in
            meters.
        starts: Starting coefficient indices (segments, dimensions); negative
            entries denote absent dimensions.
        counts: Coefficient counts per segment/dimension: one constant or two
            endpoints.
        segment: Segment whose section profile is evaluated.
        dimension: Outer dimension, wall thickness or inner semiaxis slot.
        x: Normalized position along the segment in [0, 1].

    Returns:
        result (wp.float64): Section dimension in meters, or zero when the dimension is
            absent.
    """
    start = starts[segment, dimension]
    value = wp.float64(0.0)
    if start >= 0:
        value = coeff[segment, start]
        if counts[segment, dimension] == 2:
            value += x * (coeff[segment, start + 1] - value)
    return value


@wp.func
def _segment_start(length: wp.array[wp.float64], segment: int) -> wp.float64:
    """Sum physical lengths preceding one segment.

    Args:
        length: Positive segment lengths [m].
        segment: Segment index whose start position is requested.

    Returns:
        result (wp.float64): Arc-length position [m] of the segment start.
    """
    value = wp.float64(0.0)
    for i in range(segment):
        value += length[i]
    return value


@wp.struct
class _DesignData:
    """Physical leaves, fixed model metadata and retained preparation buffers.

    S, Q, L and I denote segments, padded interior quadrature points, padded local
    basis columns and internal DOFs. Leaves are read-only during recording; derived
    outputs are disjoint arena views.

    Attributes:
        cross_section_coefficients: Input packed constant/linear section dimensions
            (S, coefficients) [m].
        profile_starts: Starting coefficient index per segment and dimension, or -1
            for absent dimensions.
        profile_counts: One or two coefficients per populated profile dimension.
        geometry: CrossSectionGeometry integer per segment.
        hollow: Per-segment cavity mode: 0 solid, 1 wall, 2 explicit inner axes.
        shear_law: Per-segment flag selecting effective-area rather than uniform
            shear.
        torsion_law: Per-segment flag selecting Saint-Venant rather than polar-
            moment torsion.
        normalized_points: Fixed interior quadrature positions (S, Q) on [0, 1].
        young_modulus: Input Young's modulus per segment [Pa].
        shear_modulus: Input shear modulus per segment [Pa].
        material_damping: Input Kelvin–Voigt viscosity per segment [Pa s].
        mass_diag: Writable unit-density section diagonals (S, Q, 6).
        elastic_diag: Writable stiffness diagonals (S, Q, 6).
        damping_diag: Writable viscous diagonals (S, Q, 6).
        raw_z1: Fixed unscaled first-endpoint sparse basis values (S * cells, L).
        raw_z2: Fixed unscaled second-endpoint sparse basis values (S * cells, L).
        rows: Spatial row occupied by each segment-local sparse column (S, L).
        length: Input segment lengths (S,) [m].
        cells: Cells per segment, including the two endpoint intervals.
        scale_rotations: Whether rotational basis rows are divided by segment
            length.
        z1: Writable scaled first-endpoint sparse basis values.
        z2: Writable scaled second-endpoint sparse basis values.
        raw_basis: Fixed unscaled interior basis (S, Q, 6, L).
        basis: Writable scaled interior basis (S, Q, 6, L).
        normalized_weights: Fixed quadrature weights (S, Q) on the normalized
            segment.
        physical: Writable physical arc-length positions (S, Q) [m].
        integration_weights: Writable physical quadrature weights (S, Q) [m].
        density: Input material density per segment [kg/m^3].
        sectional_inertia: Explicit sectional inertia (S, Q, D, D), with D equal
            to three for planar rods and six for spatial rods.
        inertia_mask: Flag selecting explicit rather than geometry-derived sectional
            inertia per segment.
        tip_inertia: Inertia attached to each segment tip (S, D, D).
        has_full_inertia: Whether to store full matrices and include tip entries.
        masses: Weighted inertias, (S * Q, D) for diagonal storage or
            (S * (Q + 1), D * D) for full storage.
        mapping: Internal to segment-local coordinate map (S, I), with negative
            entries for absent coordinates.
        joint_stiffness: Fixed authored joint contribution (I, I).
        joint_damping: Fixed authored joint viscous contribution (I, I).
        stiffness: Output projected passive stiffness (I, I).
        damping_matrix: Output projected passive damping (I, I).
    """

    cross_section_coefficients: wp.array2d[wp.float64]
    profile_starts: wp.array2d[wp.int32]
    profile_counts: wp.array2d[wp.int32]
    geometry: wp.array[wp.int32]
    hollow: wp.array[wp.int32]
    shear_law: wp.array[wp.int32]
    torsion_law: wp.array[wp.int32]
    normalized_points: wp.array2d[wp.float64]
    young_modulus: wp.array[wp.float64]
    shear_modulus: wp.array[wp.float64]
    material_damping: wp.array[wp.float64]
    mass_diag: wp.array3d[wp.float64]
    elastic_diag: wp.array3d[wp.float64]
    damping_diag: wp.array3d[wp.float64]
    raw_z1: wp.array2d[wp.float64]
    rows: wp.array2d[wp.int32]
    length: wp.array[wp.float64]
    cells: int
    scale_rotations: bool
    z1: wp.array2d[wp.float64]
    raw_basis: wp.array4d[wp.float64]
    basis: wp.array4d[wp.float64]
    normalized_weights: wp.array2d[wp.float64]
    physical: wp.array2d[wp.float64]
    integration_weights: wp.array2d[wp.float64]
    density: wp.array[wp.float64]
    sectional_inertia: wp.array4d[wp.float64]
    inertia_mask: wp.array[wp.int32]
    tip_inertia: wp.array3d[wp.float64]
    has_full_inertia: bool
    masses: wp.array2d[wp.float64]
    mapping: wp.array2d[wp.int32]
    joint_stiffness: wp.array2d[wp.float64]
    joint_damping: wp.array2d[wp.float64]
    stiffness: wp.array2d[wp.float64]
    damping_matrix: wp.array2d[wp.float64]
    raw_z2: wp.array2d[wp.float64]
    z2: wp.array2d[wp.float64]


_SectionInputs = wp.types.vector(length=7, dtype=wp.float64)


@wp.func
def _section_inputs(design: _DesignData, segment: int, fraction: wp.float64):
    """Sample the section dimensions and material properties.

    Args:
        design: Physical leaves and section profile metadata.
        segment: Segment index.
        fraction: Normalized arc length in this segment.

    Returns:
        Four profile dimensions, Young and shear moduli, and material damping.
    """
    x = _SectionInputs()
    for i in range(4):
        x[i] = _profile(
            design.cross_section_coefficients,
            design.profile_starts,
            design.profile_counts,
            segment,
            i,
            fraction,
        )
    x[4] = design.young_modulus[segment]
    x[5] = design.shear_modulus[segment]
    x[6] = design.material_damping[segment]
    return x


@wp.func
def _section_diagonals(
    x: _SectionInputs, geometry: int, shear: int, torsion: int, hollow: int
):
    """Evaluate the common section law for a sampled profile.

    Args:
        x: Four profile dimensions, two moduli and the damping coefficient.
        geometry: Section geometry code.
        shear: Shear correction law.
        torsion: Torsion correction law.
        hollow: Solid, wall thickness or explicit inner dimensions.

    Returns:
        Inertia and unit Young, shear and viscosity diagonals.
    """
    a, b, t = x[0], x[1], x[2]
    ai, bi = wp.float64(0.0), wp.float64(0.0)
    if hollow == 2:
        ai = t
        bi = x[3]
    elif hollow != 0:
        wall = wp.float64(2.0) * t if geometry == 1 else t
        ai, bi = a - wall, b - wall
    nu = x[4] / (wp.float64(2.0) * x[5]) - wp.float64(1.0)
    return rod_section_values(
        geometry,
        shear != 0,
        torsion != 0,
        hollow != 0,
        wp.vec2d(a, b),
        wp.vec2d(ai, bi),
        nu,
    )


@wp.func
def _section_values_at(design: _DesignData, segment: int, x: wp.float64):
    """Evaluate the section law for preparation and physical validation.

    Args:
        design: Physical inputs and section metadata for one rod.
        segment: Segment containing the sample.
        x: Fraction of the segment length measured from its base.

    Returns:
        Inertia and unit Young, shear and viscosity diagonals at the sample.
    """
    return _section_diagonals(
        _section_inputs(design, segment, x),
        design.geometry[segment],
        design.shear_law[segment],
        design.torsion_law[segment],
        design.hollow[segment],
    )


@wp.func
def _sections(design: _DesignData, index: int):
    """Evaluate physical section and constitutive diagonals at one point.

    Args:
        design: One rod's physical inputs, fixed topology and retained derived
            arrays.
        index: Flattened (segment, interior quadrature point) index.

    Returns:
        result (None): Writes mass_diag, elastic_diag and damping_diag at that point.
    """
    points = design.normalized_points
    young = design.young_modulus
    shear_mod = design.shear_modulus
    damping = design.material_damping
    mass_diag = design.mass_diag
    elastic_diag = design.elastic_diag
    damping_diag = design.damping_diag
    segment, point = index // points.shape[1], index % points.shape[1]
    x = points[segment, point]
    md, unit_young, unit_shear, unit_damping = _section_values_at(design, segment, x)
    kd = young[segment] * unit_young + shear_mod[segment] * unit_shear
    dd = damping[segment] * unit_damping
    for row in range(6):
        mass_diag[segment, point, row] = md[row]
        elastic_diag[segment, point, row] = kd[row]
        damping_diag[segment, point, row] = dd[row]


@wp.func
def _scale_sparse(design: _DesignData, index: int):
    """Apply length scaling to one sparse cell-basis endpoint value.

    Args:
        design: One rod's physical inputs, fixed topology and retained derived
            arrays.
        index: Flattened (endpoint, cell, local column) index, with endpoint
            selecting z1 or z2.

    Returns:
        result (None): Writes z1 or z2; only rotational rows are divided by length when
            configured.
    """
    size = design.raw_z1.shape[0] * design.raw_z1.shape[1]
    item, local = (
        (index % size) // design.raw_z1.shape[1],
        index % design.raw_z1.shape[1],
    )
    segment = item // design.cells
    value = wp.float64(0.0)
    if index < size:
        value = design.raw_z1[item, local]
    else:
        value = design.raw_z2[item, local]
    if (
        design.scale_rotations
        and design.rows[segment, local] >= 0
        and design.rows[segment, local] < 3
    ):
        value /= design.length[segment]
    if index < size:
        design.z1[item, local] = value
    else:
        design.z2[item, local] = value


@wp.func
def _scale_basis(design: _DesignData, index: int):
    """Apply length scaling to one dense quadrature-basis entry.

    Args:
        design: One rod's physical inputs, fixed topology and retained derived
            arrays.
        index: Flattened (segment, point, spatial row, local column) index.

    Returns:
        result (None): Writes basis at the selected entry.
    """
    raw = design.raw_basis
    length = design.length
    scale = design.scale_rotations
    result = design.basis
    segment = index // (raw.shape[1] * 6 * raw.shape[3])
    point, row, local = (
        (index // (6 * raw.shape[3])) % raw.shape[1],
        (index // raw.shape[3]) % 6,
        index % raw.shape[3],
    )
    value = raw[segment, point, row, local]
    if scale and row < 3:
        value /= length[segment]
    result[segment, point, row, local] = value


@wp.func
def _quadrature(design: _DesignData, index: int):
    """Convert normalized quadrature positions and weights to physical values.

    Args:
        design: One rod's physical inputs, fixed topology and retained derived
            arrays.
        index: Flattened (segment, interior point) index.

    Returns:
        result (None): Writes physical arc-length positions and integration_weights.
    """
    length = design.length
    points = design.normalized_points
    weights = design.normalized_weights
    physical = design.physical
    integration_weights = design.integration_weights
    segment, point = index // points.shape[1], index % points.shape[1]
    physical[segment, point] = (
        _segment_start(length, segment) + length[segment] * points[segment, point]
    )
    integration_weights[segment, point] = length[segment] * weights[segment, point]


@wp.func
def _inertias(design: _DesignData, index: int):
    """Form one weighted sectional or tip-inertia entry.

    Args:
        design: One rod's physical inputs, fixed topology and retained derived
            arrays.
        index: Flattened (inertia item, stored element) index; elements have
            diagonal or full layout.

    Returns:
        None. Writes weighted inertia entries and any attached tip inertia.
    """
    diagonal = design.mass_diag
    density = design.density
    weights = design.integration_weights
    custom = design.sectional_inertia
    mask = design.inertia_mask
    tip = design.tip_inertia
    result = design.masses
    item, element = index // result.shape[1], index % result.shape[1]
    points = weights.shape[1]
    stride = points
    if design.has_full_inertia:
        stride += 1
    segment = item // stride
    point = item % stride
    row = element
    col = element
    if design.has_full_inertia:
        row = element // tip.shape[1]
        col = element % tip.shape[1]
    value = wp.float64(0.0)
    if point < points:
        if row == col:
            value = (
                diagonal[segment, point, row + int(tip.shape[1] == 3) * 2]
                * density[segment]
            )
        if mask[segment] != 0:
            value = custom[segment, point, row, col]
        value *= weights[segment, point]
    else:
        value = tip[segment, row, col]
    result[item, element] = value


@wp.func
def _project_passive(design: _DesignData, index: int):
    """Project section constitutive diagonals into one passive matrix entry.

    Args:
        design: One rod's physical inputs, fixed topology and retained derived
            arrays.
        index: Flattened (internal coordinate row, internal coordinate column)
            index.

    Returns:
        result (None): Writes stiffness and damping_matrix, including the authored joint
            contributions.
    """
    basis = design.basis
    weights = design.integration_weights
    mapping = design.mapping
    elastic = design.elastic_diag
    viscosity = design.damping_diag
    joint_k = design.joint_stiffness
    joint_d = design.joint_damping
    stiffness = design.stiffness
    damping = design.damping_matrix
    i, j = index // stiffness.shape[1], index % stiffness.shape[1]
    k = joint_k[i, j]
    d = joint_d[i, j]
    for segment in range(mapping.shape[0]):
        li = mapping[segment, i]
        lj = mapping[segment, j]
        if li >= 0 and lj >= 0:
            for point in range(weights.shape[1]):
                for row in range(6):
                    b = (
                        basis[segment, point, row, li]
                        * basis[segment, point, row, lj]
                        * weights[segment, point]
                    )
                    k += b * elastic[segment, point, row]
                    d += b * viscosity[segment, point, row]
    stiffness[i, j] = k
    damping[i, j] = d


_KERNELS = tuple(
    make_recorded_kernel(function, _DesignData)
    for function in (
        _sections,
        _scale_sparse,
        _scale_basis,
        _quadrature,
        _inertias,
        _project_passive,
    )
)


@wp.kernel(enable_backward=False)
def _refresh_forward_inputs(
    source: wp.array[_DesignData],
    target: wp.array[_DesignData],
):
    """Refresh physical input bindings and stable lengths for each unique object.

    Args:
        source: Validated current physical leaves, including replacement arrays.
        target: Persistent preparation descriptors with stable output allocations.

    Returns:
        None. Copies lengths in place and updates input descriptors on the device.
    """
    i = wp.tid()
    src, dst = source[i], target[i]
    for s in range(src.length.shape[0]):
        dst.length[s] = src.length[s]
    dst.density = src.density
    dst.cross_section_coefficients = src.cross_section_coefficients
    dst.young_modulus = src.young_modulus
    dst.shear_modulus = src.shear_modulus
    dst.material_damping = src.material_damping
    dst.sectional_inertia = src.sectional_inertia
    dst.tip_inertia = src.tip_inertia
    target[i] = dst


@wp.func
def _section_coefficient(
    x: _SectionInputs, geometry: int, shear: int, torsion: int, hollow: int, entry: int
):
    """Select one section coefficient for local differentiation.

    Args:
        x: Four profile dimensions, two moduli and the damping coefficient.
        geometry: Section geometry code.
        shear: Shear correction law.
        torsion: Torsion correction law.
        hollow: Solid, wall thickness or explicit inner dimensions.
        entry: Index into the three consecutive six-component diagonals.

    Returns:
        One inertia, stiffness or damping coefficient.
    """
    md, yd, sd, dd = _section_diagonals(x, geometry, shear, torsion, hollow)
    if entry < 6:
        return md[entry]
    if entry < 12:
        return x[4] * yd[entry - 6] + x[5] * sd[entry - 6]
    return x[6] * dd[entry - 12]


@wp.struct
class _DesignJVPData:
    """Inputs and output buffers for one rod design and one JVP seed.

    Attributes:
        primal: Physical values and fixed model metadata.
        seed: Physical input directions with the same metadata.
        mass_diag: Section inertia coefficients before density weighting.
        elastic_diag: Section stiffness coefficients.
        viscous_diag: Section damping coefficients.
        segment_lengths: Physical lengths.
        z1: Scaled strain basis at the first Magnus node.
        z2: Scaled strain basis at the second Magnus node.
        basis: Scaled strain basis at the quadrature points.
        physical_points: Quadrature distances from the rod base.
        integration_weights: Quadrature weights scaled by segment length.
        masses: Weighted inertias, including any tip inertias.
        stiffness: Generalized stiffness matrix.
        damping: Generalized damping matrix.
    """

    primal: _DesignData
    seed: _DesignData
    mass_diag: wp.array3d[J.scalar]
    elastic_diag: wp.array3d[J.scalar]
    viscous_diag: wp.array3d[J.scalar]
    segment_lengths: wp.array[J.scalar]
    z1: wp.array2d[J.scalar]
    z2: wp.array2d[J.scalar]
    basis: wp.array4d[J.scalar]
    physical_points: wp.array2d[J.scalar]
    integration_weights: wp.array2d[J.scalar]
    masses: wp.array2d[J.scalar]
    stiffness: wp.array2d[J.scalar]
    damping: wp.array2d[J.scalar]


@wp.kernel(enable_backward=False, module="unique")
def _sections_jvp(designs: wp.array[_DesignJVPData]):
    """Contract each section gradient with the supplied physical direction.

    The local gradient reuses the section laws and their custom adjoints,
    including the hollow ellipse solve.

    Args:
        designs: Physical inputs and Jet destinations by world and direction.

    Returns:
        None. Writes a scalar Jet for each section coefficient.
    """
    row_index, segment, point, entry = wp.tid()
    data = designs[row_index]
    if (
        segment >= data.primal.length.shape[0]
        or point >= data.primal.normalized_points.shape[1]
    ):
        return
    primal = data.primal
    seed = data.seed
    mass_diag = data.mass_diag
    elastic_diag = data.elastic_diag
    viscous_diag = data.viscous_diag
    fraction = primal.normalized_points[segment, point]
    x, dx = (
        _section_inputs(primal, segment, fraction),
        _section_inputs(seed, segment, fraction),
    )
    val = _section_coefficient(
        x,
        primal.geometry[segment],
        primal.shear_law[segment],
        primal.torsion_law[segment],
        primal.hollow[segment],
        entry,
    )
    grad, g1, g2, g3, g4, g5 = wp.grad(_section_coefficient)(
        x,
        primal.geometry[segment],
        primal.shear_law[segment],
        primal.torsion_law[segment],
        primal.hollow[segment],
        entry,
    )
    jet = J.directional(val, wp.dot(grad, dx))
    if entry < 6:
        mass_diag[segment, point, entry] = jet
    elif entry < 12:
        elastic_diag[segment, point, entry - 6] = jet
    else:
        viscous_diag[segment, point, entry - 12] = jet


@wp.kernel(enable_backward=False, module="unique")
def _material_sections_jvp(designs: wp.array[_DesignJVPData]):
    """Evaluate a fixed profile once per quadrature point for all 18 entries.

    Args:
        designs: Batched physical inputs without profile directions or effective
            elliptical shear. Inertia density is applied later by _inertias_jvp.

    Returns:
        None. Writes geometry, elasticity and viscosity Jets.
    """
    index, segment, point = wp.tid()
    data = designs[index]
    primal = data.primal
    if segment >= primal.length.shape[0] or point >= primal.normalized_points.shape[1]:
        return
    x = _section_inputs(primal, segment, primal.normalized_points[segment, point])
    geometry = primal.geometry[segment]
    shear = primal.shear_law[segment]
    hollow = primal.hollow[segment]
    mass, young, shear_area, viscous = _section_diagonals(
        x, geometry, shear, primal.torsion_law[segment], hollow
    )
    de = data.seed.young_modulus[segment]
    dg = data.seed.shear_modulus[segment]
    dv = data.seed.material_damping[segment]
    # Cowper's circular shear area depends on E and G through 1 + nu.
    # For fixed radius ratio it is proportional to w / (a + b*w).
    area_direction = wp.float64(0.0)
    if shear != 0 and geometry == 0:
        ratio = wp.float64(0.0)
        if hollow != 0:
            ratio = (x[0] - x[2]) / x[0]
        r2 = ratio * ratio
        one = wp.float64(1.0)
        t = (one + r2) * (one + r2)
        a = t + wp.float64(8.0) * r2
        b = wp.float64(6.0) * t + wp.float64(12.0) * r2
        w = x[4] / (wp.float64(2.0) * x[5])
        dw = (de - w * wp.float64(2.0) * dg) / (wp.float64(2.0) * x[5])
        den = a + b * w
        area_direction = mass[3] * wp.float64(6.0) * t * a * dw / (den * den)
    for k in range(6):
        ds = area_direction if k >= 4 else wp.float64(0.0)
        data.mass_diag[segment, point, k] = J.constant(mass[k])
        data.elastic_diag[segment, point, k] = J.directional(
            x[4] * young[k] + x[5] * shear_area[k],
            de * young[k] + dg * shear_area[k] + x[5] * ds,
        )
        data.viscous_diag[segment, point, k] = J.directional(
            x[6] * viscous[k], dv * viscous[k] + x[6] * ds
        )


@wp.kernel(enable_backward=False, module="unique")
def _geometry_jvp(designs: wp.array[_DesignJVPData], vary_length: bool):
    """Convert normalized samples and angular bases to physical coordinates.

    Args:
        designs: Physical inputs and Jet destinations by world and direction.
        vary_length: Whether any row varies the segment lengths.

    Returns:
        None. Writes scaled basis and quadrature Jets for one segment.
    """
    row_index, segment = wp.tid()
    data = designs[row_index]
    if segment >= data.primal.length.shape[0]:
        return
    primal = data.primal
    seed = data.seed
    segment_lengths = data.segment_lengths
    z1 = data.z1
    z2 = data.z2
    basis = data.basis
    physical_points = data.physical_points
    integration_weights = data.integration_weights
    length = J.constant(primal.length[segment])
    if vary_length:
        length = J.directional(primal.length[segment], seed.length[segment])
    segment_lengths[segment] = length
    start = J.constant(wp.float64(0.0))
    for i in range(segment):
        if vary_length:
            start += J.directional(primal.length[i], seed.length[i])
        else:
            start += J.constant(primal.length[i])
    for point in range(physical_points.shape[1]):
        physical_points[segment, point] = (
            start + length * primal.normalized_points[segment, point]
        )
        integration_weights[segment, point] = (
            length * primal.normalized_weights[segment, point]
        )
        for row in range(6):
            for local in range(basis.shape[3]):
                b = J.constant(primal.raw_basis[segment, point, row, local])
                if primal.scale_rotations and row < 3:
                    b = (
                        b / length
                        if vary_length
                        else J.constant(b.value / length.value)
                    )
                basis[segment, point, row, local] = b
    for cell in range(primal.cells):
        item = segment * primal.cells + cell
        for local in range(z1.shape[1]):
            a, b2 = (
                J.constant(primal.raw_z1[item, local]),
                J.constant(primal.raw_z2[item, local]),
            )
            if (
                primal.scale_rotations
                and primal.rows[segment, local] >= 0
                and primal.rows[segment, local] < 3
            ):
                if vary_length:
                    a = a / length
                    b2 = b2 / length
                else:
                    a = J.constant(a.value / length.value)
                    b2 = J.constant(b2.value / length.value)
            z1[item, local] = a
            z2[item, local] = b2


@wp.kernel(enable_backward=False, module="unique")
def _inertias_jvp(designs: wp.array[_DesignJVPData]):
    """Form one entry of the weighted spatial inertia and its derivative.

    Args:
        designs: Physical inputs and Jet destinations by world and direction.

    Returns:
        None. Includes a tip entry when the layout uses full spatial inertia.
    """
    row_index, item, index = wp.tid()
    data = designs[row_index]
    if item >= data.masses.shape[0] or index >= data.masses.shape[1]:
        return
    primal = data.primal
    seed = data.seed
    mass_diag = data.mass_diag
    integration_weights = data.integration_weights
    masses = data.masses
    stride = integration_weights.shape[1] + int(primal.has_full_inertia)
    segment, point = item // stride, item % stride
    row, column = index, index
    if primal.has_full_inertia:
        row = index // primal.tip_inertia.shape[1]
        column = index % primal.tip_inertia.shape[1]
    value = J.constant(wp.float64(0.0))
    if point == integration_weights.shape[1]:
        value = J.directional(
            primal.tip_inertia[segment, row, column],
            seed.tip_inertia[segment, row, column],
        )
    else:
        if primal.inertia_mask[segment] != 0:
            value = J.directional(
                primal.sectional_inertia[segment, point, row, column],
                seed.sectional_inertia[segment, point, row, column],
            )
        elif row == column:
            value = mass_diag[
                segment, point, row + int(primal.tip_inertia.shape[1] == 3) * 2
            ] * J.directional(primal.density[segment], seed.density[segment])
        value = value * integration_weights[segment, point]
    masses[item, index] = value


@wp.kernel(enable_backward=False, module="unique")
def _passive_jvp(designs: wp.array[_DesignJVPData]):
    """Project sectional stiffness and damping into generalized coordinates.

    Args:
        designs: Physical inputs and Jet destinations by world and direction.

    Returns:
        None. Writes the projected operators and their directional derivatives.
    """
    row_index, i, j = wp.tid()
    data = designs[row_index]
    if i >= data.stiffness.shape[0] or j >= data.stiffness.shape[1]:
        return
    primal = data.primal
    basis = data.basis
    integration_weights = data.integration_weights
    elastic_diag = data.elastic_diag
    viscous_diag = data.viscous_diag
    stiffness = data.stiffness
    damping = data.damping
    k, c = (
        J.constant(primal.joint_stiffness[i, j]),
        J.constant(primal.joint_damping[i, j]),
    )
    for segment in range(integration_weights.shape[0]):
        a, b = primal.mapping[segment, i], primal.mapping[segment, j]
        if a >= 0 and b >= 0:
            for point in range(integration_weights.shape[1]):
                for row in range(6):
                    product = (
                        basis[segment, point, row, a]
                        * basis[segment, point, row, b]
                        * integration_weights[segment, point]
                    )
                    k += product * elastic_diag[segment, point, row]
                    c += product * viscous_diag[segment, point, row]
    stiffness[i, j] = k
    damping[i, j] = c


@wp.struct
class _PrimalField:
    """Pair a flattened Jet output with its persistent FP64 destination."""

    source: wp.array[J.scalar]
    target: wp.array[wp.float64]


@wp.kernel(enable_backward=False, module="unique")
def _publish_primal_fields(fields: wp.array[_PrimalField]):
    """Copy the primal part of each Jet field for ordinary simulation.

    Args:
        fields: Source and destination arrays of equal length per field.

    Returns:
        None. Each lane writes a disjoint subset of one field.
    """
    row, lane = wp.tid()
    field = fields[row]
    for i in range(lane, field.target.shape[0], 128):
        field.target[i] = field.source[i].value

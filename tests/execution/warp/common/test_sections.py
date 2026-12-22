# ruff: noqa: E402
"""Native rod sections: law coverage, limits, material projection and adjoints."""

import itertools
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

wp = pytest.importorskip("warp")

from soromox.execution.warp.cross_sections import (
    project_rod_material_kernel,
    rod_section_function,
    rod_section_kernel,
)
from soromox.systems.components.cross_sections import (
    CrossSectionGeometry as Geometry,
)
from soromox.systems.components.cross_sections import (
    section_properties,
)
from soromox.systems.components.rod_constitutive_laws import (
    RodConstitutiveLaw,
)
from soromox.systems.components.rod_constitutive_laws import (
    TorsionRodModel as Torsion,
)
from soromox.systems.components.rod_constitutive_laws import (
    TransverseShearRodModel as Shear,
)

jax.config.update("jax_enable_x64", True)

CASES = list(itertools.product(Geometry, Shear, Torsion, [False, True]))
VALID = [
    (geometry, RodConstitutiveLaw(shear, torsion), hollow)
    for geometry, shear, torsion, hollow in CASES
    if (
        not hollow
        or (shear == Shear.EFFECTIVE_AREA and torsion == Torsion.SAINT_VENANT)
    )
]


def device():
    """Select the CPU or explicitly requested CUDA test device.

    Returns:
        CUDA device alias when SOROMOX_TEST_CUDA=1, otherwise the CPU alias.
    """
    return "cuda:0" if os.environ.get("SOROMOX_TEST_CUDA") == "1" else "cpu"


def samples(geometry, hollow):
    """Build tapered sections spanning auxetic materials and cavity limits.

    Args:
        geometry: Cross-section family used to construct cavity dimensions.
        hollow: Whether samples contain a centred cavity.

    Returns:
        Outer dimensions [m], inner dimensions [m], and dimensionless Poisson
        ratios, with shapes ``(6, 2)``, ``(6, 2)`` and ``(6,)`` respectively.
    """
    scale = np.array([1.0, 0.8, 0.7, 0.6, 0.9, 1.1])
    outer = scale[:, None] * np.array([[0.04, 0.07]])
    inner = np.zeros_like(outer)
    if hollow:
        # Thin walls, moderate walls and near cavity closure, for nonsquare tubes.
        fraction = np.array([1e-4, 0.05, 0.3, 0.7, 0.999, 1 - 1e-7])
        if geometry == Geometry.CIRCULAR:
            inner[:, 0] = outer[:, 0] * (1 - fraction)
        else:
            inner = outer - fraction[:, None] * np.min(outer, axis=1)[:, None]
    nu = np.array([-0.5, 0.0, 0.3, 0.45, 0.49, 0.5])
    return outer, inner, nu


def reference(geometry, law, hollow, outer, inner, nu):
    """Evaluate the sectional inertia and material diagonals in JAX.

    Args:
        geometry: Cross-section family.
        law: Selected shear and torsion models.
        hollow: Whether inner dimensions represent a cavity.
        outer: Outer dimensions [m], shape ``(N, 2)``.
        inner: Cavity dimensions [m], shape ``(N, 2)``.
        nu: Elastic Poisson ratios, dimensionless, shape ``(N,)``.

    Returns:
        Tuple of unit inertia, Young's, shear and damping arrays, each shape
        ``(N, 6)``, in angular-linear x/y/z order.
    """
    dims = outer[:, :1] if geometry == Geometry.CIRCULAR else outer
    cavity = inner[:, :1] if geometry == Geometry.CIRCULAR else inner
    cavity = cavity if hollow else None
    polar, iy, iz, area = section_properties(geometry, dims, cavity)
    inertia = jnp.stack((polar, iy, iz, area, area, area), axis=-1)
    return (inertia, *law.material_diagonals(geometry, dims, cavity, poisson_ratio=nu))


def buffers(outer, inner, nu, *, grad=False):
    """Allocate native section inputs and caller-owned output buffers.

    Args:
        outer: Outer section dimensions [m], shape ``(N, 2)``.
        inner: Cavity dimensions [m], shape ``(N, 2)``.
        nu: Elastic Poisson ratios, dimensionless, shape ``(N,)``.
        grad: Whether inputs and outputs require Warp gradients.

    Returns:
        Input array list ``[outer, inner, nu]`` and output array list
        ``[inertia, young, shear, damping]`` for the section kernel.
    """
    inputs = [
        wp.array(a, dtype=dtype, device=device(), requires_grad=grad)
        for a, dtype in zip(
            (outer, inner, nu), (wp.vec2d, wp.vec2d, wp.float64), strict=True
        )
    ]
    outputs = [
        wp.empty((len(nu), 6), dtype=wp.float64, device=device(), requires_grad=grad)
        for _ in range(4)
    ]
    return inputs, outputs


@pytest.mark.parametrize("geometry,law,hollow", VALID)
def test_section_values_and_parameter_updates(geometry, law, hollow):
    """Verify sectional values and runtime geometry updates against JAX.

    Args:
        geometry: Cross-section family under test.
        law: Supported shear and torsion law combination.
        hollow: Whether the section contains a centred cavity.

    Returns:
        None. Numerical or compatibility assertions must pass.
    """
    outer, inner, nu = samples(geometry, hollow)
    kernel = rod_section_kernel(geometry, law, hollow=hollow)
    assert kernel is rod_section_kernel(geometry, law, hollow=hollow)
    inputs, outputs = buffers(outer, inner, nu)
    for scale in (1.0, 1.3):
        inputs[0].assign(outer * scale)
        inputs[1].assign(inner * scale)
        for out in outputs:
            out.fill_(np.nan)
        wp.launch(kernel, dim=len(nu), inputs=inputs, outputs=outputs, device=device())
        expected = reference(geometry, law, hollow, outer * scale, inner * scale, nu)
        for actual, target in zip(outputs, expected, strict=True):
            np.testing.assert_allclose(actual.numpy(), target, rtol=2e-11, atol=1e-20)


@pytest.mark.parametrize("geometry,shear,torsion,hollow", CASES)
def test_static_choices_validate_before_compilation(geometry, shear, torsion, hollow):
    """Reject unsupported static section choices before Warp compilation.

    Args:
        geometry: Cross-section family under test.
        shear: Transverse-shear model in the compatibility sweep.
        torsion: Torsion model in the compatibility sweep.
        hollow: Whether the section contains a centred cavity.

    Returns:
        None. Numerical or compatibility assertions must pass.
    """
    law = RodConstitutiveLaw(shear, torsion)
    if (geometry, law, hollow) in VALID:
        assert rod_section_function(geometry, law, hollow=hollow) is not None
    else:
        with pytest.raises(ValueError):
            rod_section_kernel(geometry, law, hollow=hollow)


@pytest.mark.parametrize("geometry,law,hollow", VALID)
def test_section_adjoints_match_jax(geometry, law, hollow):
    """Compare all native sectional input adjoints with JAX.

    Args:
        geometry: Cross-section family under test.
        law: Supported shear and torsion law combination.
        hollow: Whether the section contains a centred cavity.

    Returns:
        None. Numerical or compatibility assertions must pass.
    """
    outer, inner, nu = samples(geometry, hollow)
    # Derivatives away from geometric endpoints; compare all output channels.
    outer, inner, nu = outer[2:3], inner[2:3], nu[2:3]
    _assert_section_adjoints(geometry, law, hollow, outer, inner, nu)


def _assert_section_adjoints(geometry, law, hollow, outer, inner, nu):
    """Compare native sectional adjoints with JAX.

    Args:
        geometry: Cross-section family under test.
        law: Static shear and torsion choices.
        hollow: Whether inner dimensions define a cavity.
        outer: Outer dimensions in metres, shape (N, 2).
        inner: Cavity dimensions in metres, shape (N, 2).
        nu: Elastic Poisson ratio, shape (N,).

    Returns:
        None. Assertions verify the expected numerical values or validation behavior.
    """
    inputs, outputs = buffers(outer, inner, nu, grad=True)
    kernel = rod_section_kernel(geometry, law, hollow=hollow)
    rng = np.random.default_rng(22)
    seeds = [rng.normal(size=(len(nu), 6)) for _ in outputs]
    with wp.Tape() as tape:
        wp.launch(kernel, dim=len(nu), inputs=inputs, outputs=outputs, device=device())
    tape.backward(
        grads={
            out: wp.array(seed, dtype=wp.float64, device=device())
            for out, seed in zip(outputs, seeds, strict=True)
        }
    )
    expected_values, pullback = jax.vjp(
        lambda a, b, n: reference(geometry, law, hollow, a, b, n),
        jnp.asarray(outer),
        jnp.asarray(inner),
        jnp.asarray(nu),
    )
    for actual, target in zip(outputs, expected_values, strict=True):
        np.testing.assert_allclose(actual.numpy(), target, rtol=2e-11, atol=1e-20)
    expected = pullback(tuple(jnp.asarray(s) for s in seeds))
    for actual, target in zip(inputs, expected, strict=True):
        np.testing.assert_allclose(actual.grad.numpy(), target, rtol=2e-10, atol=2e-14)


def test_scaled_ellipse_batch_adjoints():
    """Check independent sensitivities in full and partial CPU groups.

    Returns:
        None. Values and gradients must agree across both backends.
    """
    scale = np.linspace(0.9, 1.1, 35)[:, None]
    outer = scale * [2.0, 1.0]
    inner = scale * [0.8, 0.7]
    nu = np.full(len(scale), 0.3)
    law = RodConstitutiveLaw(Shear.EFFECTIVE_AREA, Torsion.SAINT_VENANT)
    _assert_section_adjoints(Geometry.ELLIPTICAL, law, True, outer, inner, nu)
    # A different shape and a different material inside an otherwise
    # similar group must each use their own solution.
    inner[2, 1] *= 0.8
    nu[33] = 0.2
    _assert_section_adjoints(Geometry.ELLIPTICAL, law, True, outer, inner, nu)


@pytest.mark.parametrize(
    "outer,inner",
    [
        ([1.0, 1.0], [0.7, 0.7]),
        ([1.00000001, 1.0], [0.70000001, 0.7]),
        ([2.0, 1.0], [0.8, 0.7]),
        ([1.55, 1.0], [1e-5, 2e-5]),
        ([1.55, 1.0], [1.5345, 0.9845]),
        ([1.85, 1.0], [1.813, 0.963]),
        ([5.1, 1.0], [2.04, 0.7]),
        ([2.0, 1.0], [0.015, 0.6]),
    ],
)
def test_ellipse_independent_axis_adjoints(outer, inner):
    """Check native derivatives for circular and independent elliptical axes.

    Args:
        outer: Outer semiaxes in metres, ordered along material y/z.
        inner: Cavity semiaxes in metres in the same order.

    Returns:
        None. Assertions verify the expected numerical values or validation behavior.
    """
    _assert_section_adjoints(
        Geometry.ELLIPTICAL,
        RodConstitutiveLaw(Shear.EFFECTIVE_AREA, Torsion.SAINT_VENANT),
        True,
        np.array([outer]),
        np.array([inner]),
        np.array([0.3]),
    )


def test_projection_values_and_adjoints():
    """Verify projection values and adjoints for mixed sample counts and padded bases.

    Returns:
        None. Numerical or compatibility assertions must pass.
    """
    rng = np.random.default_rng(17)
    offsets = np.array([0, 5, 8], np.int32)
    basis = rng.normal(size=(8, 6, 7))
    basis[5:, :, 4:] = 0.0
    weights = rng.uniform(0.001, 0.1, size=8)
    diagonals = [rng.uniform(0.01, 0.8, size=(8, 6)) for _ in range(3)]
    arrays = [
        wp.array(a, dtype=wp.float64, device=device(), requires_grad=True)
        for a in [basis, weights, *diagonals]
    ]
    offset_array = wp.array(offsets, dtype=wp.int32, device=device())
    outputs = [
        wp.empty((2, 7, 7), dtype=wp.float64, device=device(), requires_grad=True)
        for _ in range(3)
    ]
    with wp.Tape() as tape:
        wp.launch(
            project_rod_material_kernel,
            dim=(2, 7, 7),
            inputs=[offset_array, *arrays],
            outputs=outputs,
            device=device(),
        )

    def ref(basis, weights, *diagonals):
        """Project packed sectional diagonals into link operators using JAX.

        Args:
            basis: Sampled strain bases, shape ``(8, 6, 7)``.
            weights: Physical quadrature weights [m], shape ``(8,)``.
            diagonals: Three unit-material diagonal arrays, each shape ``(8, 6)``.

        Returns:
            Tuple of three projected operator arrays, each shape ``(2, 7, 7)``.
        """
        return tuple(
            jnp.stack(
                [
                    jnp.einsum(
                        "p,pri,pr,prj->ij",
                        weights[a:b],
                        basis[a:b],
                        diagonal[a:b],
                        basis[a:b],
                    )
                    for a, b in zip(offsets[:-1], offsets[1:], strict=True)
                ]
            )
            for diagonal in diagonals
        )

    expected, pullback = jax.vjp(
        ref, *[jnp.asarray(a) for a in [basis, weights, *diagonals]]
    )
    seeds = [rng.normal(size=(2, 7, 7)) for _ in outputs]
    tape.backward(
        grads={
            out: wp.array(seed, dtype=wp.float64, device=device())
            for out, seed in zip(outputs, seeds, strict=True)
        }
    )
    for actual, target in zip(outputs, expected, strict=True):
        np.testing.assert_allclose(actual.numpy(), target, rtol=2e-13, atol=2e-15)
    for actual, target in zip(
        arrays, pullback(tuple(jnp.asarray(s) for s in seeds)), strict=True
    ):
        np.testing.assert_allclose(actual.grad.numpy(), target, rtol=2e-12, atol=2e-14)


def test_mixed_gvs_material_projection():
    """Reproduce tapered mixed-geometry GVS material operators with native kernels.

    Returns:
        None. Numerical or compatibility assertions must pass.
    """
    from soromox.systems.gvs.construction import (
        _strain_basis_at_points,
        material_operators_from_params,
        section_dimensions_at_points,
    )
    from soromox.utils.integration import gauss_quadrature
    from tests.systems.test_gvs_hollow_links import link_spec, model

    system = model(
        link_spec("circular", tapered=True),
        link_spec("rectangular", tapered=True),
        link_spec("elliptical", wall=None),
    )
    params, structure = system.params, system.structure
    poisson = np.array([0.3, 0.2, 0.4])
    expected = material_operators_from_params(
        params, structure, poisson_ratios=jnp.asarray(poisson)
    )
    bases, weights, sectional = [], [], [[], [], []]
    offsets = [0]
    for index, segment in enumerate(structure.segments):
        points, quadrature, _ = gauss_quadrature(segment.num_gauss_points)
        basis = _strain_basis_at_points(segment.basis, points, system.max_dof)
        length = params.segments[index].link.length
        if structure.scale_rotational_basis_by_length:
            basis = basis.at[:, :3, :].divide(length)
        bases.append(np.asarray(basis))
        weights.append(np.asarray(length * quadrature))
        outer, inner = section_dimensions_at_points(
            params.segments[index].link.cross_section_coefficients, segment.link, points
        )
        hollow = inner is not None
        outer = np.asarray(outer)
        inner = np.asarray(inner) if hollow else np.zeros_like(outer)
        if outer.shape[-1] == 1:
            outer, inner = (
                np.pad(outer, ((0, 0), (0, 1))),
                np.pad(inner, ((0, 0), (0, 1))),
            )
        inputs, outputs = buffers(outer, inner, np.full(len(points), poisson[index]))
        wp.launch(
            rod_section_kernel(
                segment.link.cross_section_geometry,
                segment.link.constitutive_law,
                hollow=hollow,
            ),
            dim=len(points),
            inputs=inputs,
            outputs=outputs,
            device=device(),
        )
        for collected, output in zip(sectional, outputs[1:], strict=True):
            collected.append(output.numpy())
        offsets.append(offsets[-1] + len(points))
    inputs = [wp.array(offsets, dtype=wp.int32, device=device())] + [
        wp.array(np.concatenate(a), dtype=wp.float64, device=device())
        for a in [bases, weights, *sectional]
    ]
    outputs = [
        wp.empty(target.shape, dtype=wp.float64, device=device()) for target in expected
    ]
    wp.launch(
        project_rod_material_kernel,
        dim=expected[0].shape,
        inputs=inputs,
        outputs=outputs,
        device=device(),
    )
    for actual, target in zip(outputs, expected, strict=True):
        np.testing.assert_allclose(actual.numpy(), target, rtol=3e-12, atol=1e-20)


@pytest.mark.parametrize("geometry", [Geometry.CIRCULAR, Geometry.RECTANGULAR])
@pytest.mark.parametrize("aspect", [1.0, 2.0, 10.0])
def test_cavity_closure_and_thin_wall_limits(geometry, aspect):
    """Verify solid-limit continuity and independent thin-wall formulas.

    Args:
        geometry: Cross-section family under test.
        aspect: Ratio of outer width to height for rectangular sections.

    Returns:
        None. Numerical or compatibility assertions must pass.
    """
    law = RodConstitutiveLaw(Shear.EFFECTIVE_AREA, Torsion.SAINT_VENANT)
    outer = np.array([[0.04, 0.04 * aspect]])
    nu = np.array([0.3])
    solid_inputs, solid_outputs = buffers(outer, np.zeros_like(outer), nu)
    wp.launch(
        rod_section_kernel(geometry, law),
        dim=1,
        inputs=solid_inputs,
        outputs=solid_outputs,
        device=device(),
    )
    if geometry == Geometry.CIRCULAR:
        inner = np.array([[outer[0, 0] * 1e-8, 0]])
    else:
        inner = outer - outer.min() * (1 - 1e-10)
    inputs, outputs = buffers(outer, inner, nu)
    kernel = rod_section_kernel(geometry, law, hollow=True)
    wp.launch(kernel, dim=1, inputs=inputs, outputs=outputs, device=device())
    for actual, target in zip(outputs, solid_outputs, strict=True):
        np.testing.assert_allclose(
            actual.numpy(), target.numpy(), rtol=4e-9, atol=1e-20
        )
    # Independent limiting shear factors for circles, exact 5/6 for solid rectangles.
    factor = 6 * 1.3 / (7 + 6 * 0.3) if geometry == Geometry.CIRCULAR else 5 / 6
    np.testing.assert_allclose(
        solid_outputs[2].numpy()[0, 4:] / solid_outputs[0].numpy()[0, 3],
        factor,
        rtol=1e-13,
    )
    if geometry == Geometry.CIRCULAR:
        inner = np.array([[outer[0, 0] * (1 - 1e-6), 0]])
        inputs[1].assign(inner)
        wp.launch(kernel, dim=1, inputs=inputs, outputs=outputs, device=device())
        np.testing.assert_allclose(
            outputs[2].numpy()[0, 4:] / outputs[0].numpy()[0, 3],
            2 * 1.3 / (4 + 3 * 0.3),
            rtol=1e-11,
        )
    else:
        thickness = outer.min() * 1e-4
        inputs[1].assign(outer - 2 * thickness)
        wp.launch(kernel, dim=1, inputs=inputs, outputs=outputs, device=device())
        mid = outer[0] - thickness
        bredt = 4 * thickness * np.prod(mid) ** 2 / (2 * mid.sum())
        np.testing.assert_allclose(outputs[2].numpy()[0, 0] / bredt, 1, rtol=5e-8)


@pytest.mark.skipif(
    os.environ.get("SOROMOX_TEST_CUDA") != "1", reason="requires CUDA graph capture"
)
def test_section_cuda_graph_reuses_runtime_inputs():
    """Verify graph replay uses updated geometry in retained input buffers.

    Returns:
        None. Numerical or compatibility assertions must pass.
    """
    law = RodConstitutiveLaw(Shear.EFFECTIVE_AREA, Torsion.SAINT_VENANT)
    outer, inner, nu = samples(Geometry.RECTANGULAR, True)
    inputs, outputs = buffers(outer, inner, nu)
    kernel = rod_section_kernel(Geometry.RECTANGULAR, law, hollow=True)
    wp.launch(kernel, dim=len(nu), inputs=inputs, outputs=outputs, device=device())
    with wp.ScopedCapture(device=device()) as capture:
        wp.launch(kernel, dim=len(nu), inputs=inputs, outputs=outputs, device=device())
    inputs[0].assign(outer * 1.2)
    inputs[1].assign(inner * 1.2)
    wp.capture_launch(capture.graph)
    expected = reference(Geometry.RECTANGULAR, law, True, outer * 1.2, inner * 1.2, nu)
    for actual, target in zip(outputs, expected, strict=True):
        np.testing.assert_allclose(actual.numpy(), target, rtol=2e-11, atol=1e-20)


@pytest.mark.parametrize("tapered", [False, True])
@pytest.mark.parametrize("explicit_inner", [False, True])
def test_hollow_ellipse_native_gvs_preparation_and_geometry_gradients(
    tapered, explicit_inner
):
    """Check native GVS packing, updates, and elliptical geometry derivatives.

    Args:
        tapered: Whether the section dimensions vary linearly along the link.
        explicit_inner: Whether the cavity is given by inner axes instead of a wall
            offset.

    Returns:
        None. Assertions verify the expected numerical values or validation behavior.
    """
    from systems.test_gvs_hollow_links import (
        DAMPING,
        MATERIAL,
        SHEAR,
        YOUNG,
        link_spec,
        model,
    )

    from soromox.execution.warp import RodDesignParameters
    from soromox.systems import LinearProfile

    wall = LinearProfile(0.012, 0.008) if tapered else 0.012
    if explicit_inner:
        from systems.test_gvs_hollow_links import explicit_ellipse

        inner = (
            (LinearProfile(0.018, 0.017), LinearProfile(0.008, 0.007))
            if tapered
            else (0.018, 0.008)
        )
        robot = model(explicit_ellipse(inner_semiaxes=inner, tapered=tapered))
    else:
        robot = model(link_spec("elliptical", wall=wall, tapered=tapered))
    design = RodDesignParameters(
        robot,
        young_modulus=YOUNG,
        shear_modulus=SHEAR,
        material_damping=DAMPING,
        device=device(),
    )
    coefficients = design.cross_section_coefficients.numpy().copy()
    coefficients[0, -1] += 0.0003
    design.cross_section_coefficients.assign(coefficients)
    design.validate()
    updated = robot.update_link_params(
        cross_section_coefficients=jnp.asarray(coefficients)
    ).with_isotropic_material(MATERIAL)
    with wp.Tape() as tape:
        prepared = design.prepare()
    np.testing.assert_allclose(
        prepared.stiffness.numpy(), updated.K, rtol=1e-10, atol=1e-12
    )
    np.testing.assert_allclose(
        prepared.damping.numpy(), updated.D_active, rtol=1e-10, atol=1e-12
    )
    np.testing.assert_allclose(
        prepared.weighted_masses.numpy(),
        updated.weighted_inertias.reshape((-1, 6)),
        rtol=1e-10,
        atol=1e-14,
    )
    tape.backward(
        grads={
            prepared.stiffness: wp.ones_like(prepared.stiffness),
            prepared.weighted_masses: wp.ones_like(prepared.weighted_masses),
        }
    )

    def objective(coeff):
        """Evaluate a scalar objective for native/JAX gradient comparison.

        Args:
            coeff: Packed cross-section coefficients with shape (1, coefficient_count).

        Returns:
            Sum of generalized stiffness and weighted inertia entries after a geometry
            update.
        """
        m = robot.update_link_params(
            cross_section_coefficients=coeff
        ).with_isotropic_material(MATERIAL)
        return jnp.sum(m.K) + jnp.sum(m.weighted_inertias)

    expected = jax.grad(objective)(jnp.asarray(coefficients))
    np.testing.assert_allclose(
        design.cross_section_coefficients.grad.numpy(), expected, rtol=1e-9, atol=1e-10
    )
    coefficients[0, -1] = 0.03
    design.cross_section_coefficients.assign(coefficients)
    with pytest.raises(ValueError, match="positive cavity|strictly inside"):
        design.validate()


def test_native_ellipse_rejects_nonpositive_auxetic_reduction():
    """Reject nonpositive elliptical Cowper properties in native validation.

    Returns:
        None. Assertions verify the expected numerical values or validation behavior.
    """
    from dataclasses import replace

    from systems.test_gvs_hollow_links import link_spec, model

    from soromox.execution.warp import RodDesignParameters

    spec = replace(
        link_spec("elliptical", wall=None),
        cross_section_coefficients=(5.0, 1.0),
        constitutive_law=RodConstitutiveLaw(Shear.EFFECTIVE_AREA, Torsion.SAINT_VENANT),
    )
    robot = model(spec)
    design = RodDesignParameters(
        robot, young_modulus=1e6, shear_modulus=4e5, device=device()
    )
    design.shear_modulus.assign(np.full(design.shear_modulus.shape, 1e6))
    with pytest.raises(ValueError, match="finite and positive"):
        design.validate()

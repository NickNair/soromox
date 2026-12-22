"""Physical parameter preparation agrees with independently rebuilt GVS models."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import warp as wp
from numpy.testing import assert_allclose

from soromox.execution.warp import WarpEvaluator
from soromox.execution.warp.gvs import GVSDesignParameters, GVSDesignParametersBatch
from soromox.systems import (
    GVS,
    FixedBasisStrainParameterization,
    GVSSegment,
    JointSpec,
    LinkSpec,
)
from soromox.systems.components import (
    IsotropicMaterialParams,
    LinearProfile,
    RodConstitutiveLaw,
    TorsionRodModel,
    TransverseShearRodModel,
)

jax.config.update("jax_enable_x64", True)


def make_design_model(geometry, scale):
    """Build a tapered two-segment model for physical-parameter checks.

    Args:
        geometry (str): Section/law case name, including effective-shear and hollow
            variants.
        scale (bool): Whether rotational strain bases are scaled by segment length.

    Returns:
        result (GVS): Canonical JAX GVS model with an internal active joint and unequal
            quadrature counts.
    """
    law = RodConstitutiveLaw()
    dims = {"radius": LinearProfile(0.018, 0.013)}
    constructor = LinkSpec.circular
    if geometry.startswith("rectangular"):
        constructor = LinkSpec.rectangular
        dims = {
            "height": LinearProfile(0.036, 0.029),
            "width": LinearProfile(0.025, 0.020),
        }
    elif geometry.startswith("elliptical"):
        constructor = LinkSpec.elliptical
        dims = {
            "semi_major": LinearProfile(0.018, 0.014),
            "semi_minor": LinearProfile(0.013, 0.010),
        }
    if "effective" in geometry or "hollow" in geometry:
        law = RodConstitutiveLaw(
            transverse_shear=TransverseShearRodModel.EFFECTIVE_AREA,
            torsion=TorsionRodModel.SAINT_VENANT,
        )
    elif geometry == "elliptical":
        law = RodConstitutiveLaw(torsion=TorsionRodModel.SAINT_VENANT)
    if "hollow" in geometry:
        dims["wall_thickness"] = LinearProfile(0.003, 0.002)
    segments = tuple(
        GVSSegment(
            link=constructor(
                length=length,
                density=1040.0,
                young_modulus=2.5e5,
                shear_modulus=9e4,
                material_damping_coefficient=0.02,
                reference_strain=[0, 0, 0, 1, 0, 0],
                constitutive_law=law,
                **dims,
            ),
            joint=JointSpec.revolute(axis="y", stiffness=[[0.1]], damping=[[0.01]])
            if i == 1
            else JointSpec.fixed(),
            strain_parameterization=FixedBasisStrainParameterization(
                family="legendre",
                strain_components=(
                    "kappa_x",
                    "kappa_y",
                    "kappa_z",
                    "sigma_x",
                    "sigma_y",
                    "sigma_z",
                ),
                order=(0, 0, 0, 0, 0, 0),
            ),
            num_gauss_points=5 + 2 * i,
        )
        for i, length in enumerate((0.12, 0.09))
    )
    return GVS.from_segments(
        segments, scale_rotational_basis_by_length=scale, backend="jax"
    )


def reference(model, values):
    """Rebuild physical properties independently using canonical model updates.

    Args:
        model (GVS): Reference GVS topology and authored joint properties.
        values (dict[str, np.ndarray]): Mapping from physical parameter names to host arrays.

    Returns:
        result (tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]): Host-array tuple of
            weighted inertias, stiffness, damping and first-endpoint scaled basis
            values.
    """
    updated = model.update_link_params(
        length=jnp.asarray(values["length"]),
        density=jnp.asarray(values["density"]),
        cross_section_coefficients=jnp.asarray(values["cross_section_coefficients"]),
    )
    updated = updated.with_isotropic_material(
        IsotropicMaterialParams(
            young_modulus=jnp.asarray(values["young_modulus"]),
            shear_modulus=jnp.asarray(values["shear_modulus"]),
            material_damping_coefficient=jnp.asarray(values["material_damping"]),
        )
    )
    return (
        np.asarray(updated.weighted_inertias).reshape(
            -1, updated.weighted_inertias.shape[-1]
        ),
        np.asarray(updated.K),
        np.asarray(updated.D_active),
        np.asarray(updated.scaled_B_Z1_values).reshape(
            updated.num_segments * (updated.max_num_integration_points - 1), -1
        ),
    )


@pytest.mark.parametrize(
    "geometry",
    [
        "circular",
        "circular_effective",
        "circular_hollow",
        "rectangular",
        "rectangular_effective",
        "rectangular_hollow",
        "elliptical",
        "elliptical_hollow",
    ],
)
@pytest.mark.parametrize("scale", [False, True])
def test_physical_parameter_gradients(geometry, scale, native_warp_device):
    """Compare prepared operands and physical gradients with rebuilt models.

    Args:
        geometry (str): Parametrized cross-section and constitutive-law case.
        scale (bool): Whether rotational basis scaling is enabled.
        native_warp_device: Warp device selected by the CPU or CUDA fixture.

    Returns:
        result (None): Checks values and directional derivatives for all six
            geometry/material leaves.
    """
    model = make_design_model(geometry, scale)
    parameters = GVSDesignParameters(
        model,
        young_modulus=2.5e5,
        shear_modulus=9e4,
        material_damping=0.02,
        device=native_warp_device,
    )
    names = parameters.parameter_names[:6]
    values = {n: getattr(parameters, n).numpy().copy() for n in names}
    keys = ("weighted_masses", "stiffness", "damping", "link_basis_z1_values")
    with wp.Tape() as tape:
        prepared = parameters.prepare()
    expected = reference(model, values)
    rng = np.random.default_rng(37)
    seeds = [rng.normal(size=x.shape) / max(np.linalg.norm(x), 1e-12) for x in expected]
    for key, target in zip(keys, expected, strict=True):
        assert_allclose(getattr(prepared, key).numpy(), target, rtol=2e-10, atol=2e-11)
    tape.backward(
        grads={
            getattr(prepared, k): wp.array(
                seed, dtype=wp.float64, device=parameters.device
            )
            for k, seed in zip(keys, seeds, strict=True)
            if k != "link_basis_z1_values" or scale
        }
    )
    for name in names:
        variable = getattr(parameters, name)
        direction = values[name] * rng.uniform(-1, 1, size=values[name].shape)
        analytical = np.sum(variable.grad.numpy() * direction)
        losses = []
        for sign in (-1, 1):
            perturbed = {**values, name: values[name] + sign * 1e-5 * direction}
            losses.append(
                sum(
                    np.sum(x * seed)
                    for x, seed in zip(reference(model, perturbed), seeds, strict=True)
                )
            )
        assert_allclose(
            analytical, (losses[1] - losses[0]) / 2e-5, rtol=3e-5, atol=2e-7
        )


@pytest.mark.parametrize(
    "geometry", ["circular", "rectangular_hollow", "elliptical_hollow", "full"]
)
def test_material_direction(geometry, native_warp_device):
    """Check the directional derivative against a reverse gradient contraction.

    Args:
        geometry: Section profile or explicit sectional and tip inertia.
        native_warp_device: CPU or CUDA device.

    Returns:
        None. Checks the physical operands, the adjoint identity and invalid seeds.
    """
    model = make_design_model("circular" if geometry == "full" else geometry, True)
    if geometry == "full":
        model = model.update_link_params(
            sectional_inertia=jnp.asarray(model.inner_mass_matrices),
            tip_inertia=jnp.tile(jnp.eye(6) * 0.01, (model.num_segments, 1, 1)),
        )
    device = native_warp_device
    parameters = GVSDesignParameters(
        model,
        device=device,
        young_modulus=2.5e5,
        shear_modulus=9e4,
        material_damping=0.02,
    )
    dyn = WarpEvaluator(model, device=device).prepare_dynamics_terms()
    rng = np.random.default_rng(18)

    def array(x):
        """Copy physical data to the model device.

        Args:
            x: Host values or seed components.

        Returns:
            Contiguous FP64 Warp array.
        """
        return wp.array(x, dtype=wp.float64, device=device)

    q, v = (
        array(rng.uniform(-0.05, 0.05, (1, model.num_coordinates))) for _ in range(2)
    )
    seeds = {
        name: array(
            getattr(parameters, name).numpy()
            * rng.normal(size=getattr(parameters, name).shape)
        )
        for name in (
            parameters.parameter_names
            if parameters.full
            else parameters.parameter_names[:6]
        )
    }
    operands = parameters.prepare_jvp(**seeds)
    primal, tangent = dyn.jvp(
        q, v, wp.zeros_like(q), wp.zeros_like(v), parameters=operands
    )
    action = dyn.prepare_inertia_action_jvp()
    momentum, variation = action(q, v, wp.zeros_like(q), parameters=operands)
    for product, terms in ((momentum, primal), (variation, tangent)):
        expected = np.einsum("bij,bj->bi", terms.inertia.numpy(), v.numpy())
        assert_allclose(product.numpy(), expected, rtol=1e-9, atol=1e-11)
    with wp.Tape() as tape:
        ref = dyn.record(q, v, parameters=parameters.prepare())
    cotangents = {}
    lhs = 0.0
    for name in ("inertia", "bias", "gravity"):
        x = getattr(ref, name)
        assert_allclose(getattr(primal, name).numpy(), x.numpy(), rtol=1e-9, atol=1e-11)
        cotangents[x] = array(rng.normal(size=x.shape))
        lhs += np.sum(getattr(tangent, name).numpy() * cotangents[x].numpy())
    tape.backward(grads=cotangents)
    rhs = sum(
        np.sum(getattr(parameters, name).grad.numpy() * seed.numpy())
        for name, seed in seeds.items()
    )
    assert_allclose(lhs, rhs, rtol=1e-8, atol=1e-10)
    with pytest.raises(ValueError, match="direction"):
        parameters.prepare_jvp(unknown=v)
    with pytest.raises(ValueError, match="contiguous"):
        dyn.jvp(q, v, parameters.length, v)


def test_invalid_physical_dimensions_are_rejected():
    """Reject a wall thickness that closes the section cavity.

    Returns:
        result (None): Asserts that physical validation raises ValueError.
    """
    model = make_design_model("circular_hollow", False)
    parameters = GVSDesignParameters(
        model, young_modulus=2.5e5, shear_modulus=9e4, material_damping=0.02
    )
    coefficients = parameters.cross_section_coefficients.numpy().copy()
    coefficients[:, 2:] = 0.1
    parameters.cross_section_coefficients.assign(coefficients)
    with pytest.raises(ValueError, match="cavity"):
        parameters.validate()


def test_full_inertia_inputs(native_warp_device):
    """Check explicit sectional and tip-inertia preparation and gradients.

    Args:
        native_warp_device: Warp device selected by the CPU or CUDA fixture.

    Returns:
        result (None): Checks weighted inertia values and finite differences for inertia,
            length and density leaves.
    """
    model = make_design_model("circular", True)
    custom = np.asarray(model.inner_mass_matrices).copy()
    tip = np.tile(
        np.diag([1e-5, 2e-5, 3e-5, 0.01, 0.01, 0.01]), (model.num_segments, 1, 1)
    )
    model = model.update_link_params(
        sectional_inertia=jnp.asarray(custom), tip_inertia=jnp.asarray(tip)
    )
    parameters = GVSDesignParameters(
        model,
        young_modulus=2.5e5,
        shear_modulus=9e4,
        material_damping=0.02,
        device=native_warp_device,
    )
    batch = GVSDesignParametersBatch([parameters])
    with wp.Tape() as tape:
        retained, forward = batch.prepare_and_refresh()
        prepared = retained[0]
    expected = np.asarray(model.weighted_inertias).reshape(-1, 36)
    assert_allclose(prepared.weighted_masses.numpy(), expected, rtol=1e-12, atol=1e-14)
    assert_allclose(
        forward[0].weighted_masses.numpy(), expected, rtol=1e-12, atol=1e-14
    )
    seed = np.random.default_rng(74).normal(size=expected.shape)
    tape.backward(
        grads={
            prepared.weighted_masses: wp.array(
                seed, dtype=wp.float64, device=parameters.device
            )
        }
    )
    for name in ("sectional_inertia", "tip_inertia", "length", "density"):
        variable = getattr(parameters, name)
        original = variable.numpy().copy()
        direction = original * np.random.default_rng(75).uniform(
            -1, 1, size=original.shape
        )
        analytical = np.sum(variable.grad.numpy() * direction)
        losses = []
        for sign in (-1, 1):
            variable.assign(original + sign * 1e-5 * direction)
            losses.append(np.sum(parameters.prepare().weighted_masses.numpy() * seed))
        variable.assign(original)
        assert_allclose(
            analytical, (losses[1] - losses[0]) / 2e-5, rtol=1e-6, atol=1e-10
        )


@pytest.fixture(scope="module")
def validation_parameters(native_warp_device):
    """Build heterogeneous physical inputs for batched validation and refresh checks.

    Args:
        native_warp_device: Warp device selected by the CPU or CUDA fixture.

    Returns:
        Pair of independent circular and rectangular hollow parameter objects.
    """
    return tuple(
        GVSDesignParameters(
            make_design_model(geometry, True),
            young_modulus=2.5e5,
            shear_modulus=9e4,
            material_damping=0.02,
            device=native_warp_device,
        )
        for geometry in ("circular_hollow", "rectangular_hollow")
    )


def test_batched_validation_checks_current_leaves(validation_parameters):
    """Reject invalid values and contracts after descriptor caches are populated.

    Args:
        validation_parameters: Two parameter objects with different section layouts.

    Returns:
        None. Checks every leaf family, cavity/Poisson constraints, replacements and None/shared entries.
    """
    first, second = validation_parameters
    batch = GVSDesignParametersBatch([first, None, second, first])
    batch.validate()
    for parameter in (first, second):
        for name in parameter.parameter_names:
            original = getattr(parameter, name)
            values = original.numpy().copy()
            invalid = values.copy()
            invalid.reshape(-1)[-1] = np.nan
            replacement = wp.array(
                invalid,
                dtype=wp.float64,
                device=parameter.device,
                requires_grad=original.requires_grad,
            )
            setattr(parameter, name, replacement)
            with pytest.raises(ValueError, match=f"{name} must be finite"):
                batch.validate()
            replacement.assign(values)
            batch.validate()
            setattr(parameter, name, original)
        for name in (
            "length",
            "density",
            "young_modulus",
            "shear_modulus",
            "material_damping",
        ):
            variable = getattr(parameter, name)
            original = variable.numpy().copy()
            for invalid in (0.0, -1.0) if name != "material_damping" else (-1.0,):
                variable.fill_(invalid)
                with pytest.raises(ValueError, match="positive|nonnegative"):
                    batch.validate()
            variable.assign(original)
        variable = parameter.cross_section_coefficients
        original = variable.numpy().copy()
        starts, counts, _, _ = parameter._profile_layout
        for message, index, value in (
            ("positive", starts[0, 0], 0.0),
            ("cavity", starts[0, 2], 0.1),
        ):
            invalid = original.copy()
            invalid[0, index + counts[0, 2 if message == "cavity" else 0] - 1] = value
            variable.assign(invalid)
            with pytest.raises(ValueError, match=message):
                batch.validate()
        variable.assign(original)
    original = first.young_modulus.numpy().copy()
    first.young_modulus.assign(3.0 * first.shear_modulus.numpy())
    batch.validate()  # The incompressible limit is valid.
    first.young_modulus.assign(3.01 * first.shear_modulus.numpy())
    with pytest.raises(ValueError, match="Poisson"):
        batch.validate()
    first.young_modulus.assign(original)
    # A later contract failure must not leave earlier replacement bindings stale.
    saved_density = first.density
    first.density = wp.full(
        saved_density.shape, np.nan, dtype=wp.float64, device=first.device
    )
    original = second.length
    second.length = wp.ones(original.size + 1, dtype=wp.float64, device=second.device)
    with pytest.raises(ValueError, match="shape and device"):
        batch.validate()
    with pytest.raises(ValueError, match="shape and device"):
        GVSDesignParametersBatch([first, second]).prepare()
    second.length = original
    with pytest.raises(ValueError, match="density must be finite"):
        batch.validate()
    first.density = saved_density
    batch.validate()
    GVSDesignParametersBatch([None]).validate()


def test_persistent_parameter_refresh(validation_parameters):
    """Update changed and replaced leaves while keeping all forward addresses stable.

    Args:
        validation_parameters: Independent parameter objects with heterogeneous profiles.

    Returns:
        None. Checks shared ownership, fresh-preparation parity, stable addresses and Tape rejection.
    """
    first, second = validation_parameters
    batch = GVSDesignParametersBatch([first, None, second, first])
    original = [
        {name: getattr(p, name) for name in p.parameter_names} for p in (first, second)
    ]
    forward = batch.refresh()
    assert forward[0] is forward[3] and forward[1] is None
    addresses = [
        {name: value.ptr for name, value in bundle.as_operands().items()}
        for bundle in (forward[0], forward[2])
    ]
    try:
        for iteration in range(2):
            for p, leaves in zip((first, second), original, strict=True):
                for name in p.parameter_names[:6]:
                    values = leaves[name].numpy() * (1.01 + 0.01 * iteration)
                    setattr(
                        p,
                        name,
                        wp.array(
                            values,
                            dtype=wp.float64,
                            device=p.device,
                            requires_grad=True,
                        ),
                    )
            refreshed = batch.refresh()
            prepared = batch.prepare()
            for index, pointers in zip((0, 2), addresses, strict=True):
                actual = refreshed[index].as_operands()
                assert {name: value.ptr for name, value in actual.items()} == pointers
                for name, value in prepared[index].as_operands().items():
                    assert_allclose(
                        actual[name].numpy(), value.numpy(), rtol=2e-12, atol=1e-13
                    )
            with wp.Tape(), pytest.raises(RuntimeError, match="outside a Warp Tape"):
                batch.refresh()
    finally:
        for p, leaves in zip((first, second), original, strict=True):
            for name, value in leaves.items():
                setattr(p, name, value)
    assert GVSDesignParametersBatch([None]).refresh() == [None]


def test_prepared_views_are_lazy_and_keep_storage_alive(validation_parameters):
    """Expose only requested prepared arrays while keeping earlier recordings intact.

    Args:
        validation_parameters: Heterogeneous physical objects with packed native leaves.

    Returns:
        None. Checks deferred array creation, shared storage, gradients, reset and retention.
    """
    parameter = validation_parameters[0]
    leaves = [getattr(parameter, name) for name in parameter.parameter_names[:6]]
    assert all(value._ref is parameter._leaf_storage for value in leaves)
    with wp.Tape() as tape:
        first = parameter.prepare()
        assert "weighted_masses" not in first.__dict__
        retained = first.binding("weighted_masses")
        assert first.binding("weighted_masses") is retained
        assert "weighted_masses" not in first.__dict__
        masses = first.weighted_masses
        assert retained.array().ptr == masses.ptr
        assert first.binding("weighted_masses") is masses
        assert first.weighted_masses is masses
        assert "link_basis" not in first.__dict__
        second = parameter.prepare()
        other = second.weighted_masses
    np.testing.assert_array_equal(masses.numpy(), other.numpy())
    assert masses.ptr != other.ptr
    tape.backward(grads={masses: wp.ones_like(masses, requires_grad=False)})
    assert np.any(parameter.density.grad.numpy())
    assert parameter._leaf_storage in tape.gradients
    assert all(value not in tape.gradients for value in leaves)
    tape.reset()
    for value in leaves:
        np.testing.assert_array_equal(value.grad.numpy(), 0.0)
    # Accessing a previously unused output remains valid after reset and a newer recording.
    assert_allclose(first.link_basis.numpy(), second.link_basis.numpy())


def test_packed_preparation_falls_back_for_replaced_leaves(validation_parameters):
    """Preserve shared physical gradients when a leaf or its adjoint is replaced.

    Args:
        validation_parameters: Heterogeneous physical objects with packed native leaves.

    Returns:
        None. Checks packed/general layout parity, shared accumulation and fresh reset.
    """
    first, second = validation_parameters
    batch = GVSDesignParametersBatch([first, None, second, first])
    original = first.density
    gradient = original.grad
    expected = None
    try:
        for mode in ("packed", "gradient", "leaf", "restored"):
            if mode == "gradient":
                original.grad = wp.zeros_like(original, requires_grad=False)
            elif mode == "leaf":
                first.density = wp.clone(original, requires_grad=True)
            elif mode == "restored":
                first.density = original
                original.grad = gradient
            with wp.Tape() as tape:
                prepared = batch.prepare()
            assert prepared[0] is prepared[3] and prepared[1] is None
            seeds = {
                p.weighted_masses: wp.ones_like(p.weighted_masses, requires_grad=False)
                for p in (prepared[0], prepared[2])
            }
            tape.backward(grads=seeds)
            actual = [
                getattr(p, name).grad.numpy().copy()
                for p in (first, second)
                for name in p.parameter_names[:6]
            ]
            if expected is None:
                expected = actual
            else:
                for left, right in zip(actual, expected, strict=True):
                    assert_allclose(left, right, rtol=1e-12, atol=1e-14)
            tape.reset()
            for p in (first, second):
                for name in p.parameter_names[:6]:
                    np.testing.assert_array_equal(getattr(p, name).grad.numpy(), 0.0)
    finally:
        first.density = original
        original.grad = gradient


def test_combined_preparation_preserves_tapes_and_forward_addresses(
    validation_parameters,
):
    """Publish recorded physical values without overwriting prior Tape intermediates.

    Args:
        validation_parameters: Independent heterogeneous physical objects.

    Returns:
        None. Checks shared/None entries, repeated recordings, replaced leaves,
        stable forward storage and restoration of the active Tape after validation failure.
    """
    first, second = validation_parameters
    batch = GVSDesignParametersBatch([None, first, second, first])
    forward = batch.refresh()
    addresses = {name: value.ptr for name, value in forward[1].as_operands().items()}
    with wp.Tape() as tape:
        retained, updated = batch.prepare_and_refresh()
    assert retained[0] is None and retained[1] is retained[3]
    assert updated is forward
    snapshot = retained[1].weighted_masses.numpy().copy()
    with wp.Tape() as other:
        later, _ = batch.prepare_and_refresh()
    assert retained[1].weighted_masses.ptr != later[1].weighted_masses.ptr
    np.testing.assert_array_equal(retained[1].weighted_masses.numpy(), snapshot)
    for bundle, recording in ((retained[1], tape), (later[1], other)):
        recording.backward(
            grads={
                bundle.weighted_masses: wp.ones_like(
                    bundle.weighted_masses, requires_grad=False
                )
            }
        )
        assert np.any(first.density.grad.numpy())
        expected_length = first.length.grad.numpy().copy()
        recording.reset()
        np.testing.assert_array_equal(first.density.grad.numpy(), 0.0)
    original_gradient = first.length.grad
    first.length.grad = wp.zeros_like(first.length, requires_grad=False)
    try:
        with wp.Tape() as replacement:
            retained, _ = batch.prepare_and_refresh()
        replacement.backward(
            grads={
                retained[1].weighted_masses: wp.ones_like(
                    retained[1].weighted_masses, requires_grad=False
                )
            }
        )
        assert_allclose(
            first.length.grad.numpy(), expected_length, rtol=1e-12, atol=1e-14
        )
        replacement.reset()
        np.testing.assert_array_equal(first.length.grad.numpy(), 0.0)
    finally:
        first.length.grad = original_gradient
    original = first.density
    try:
        first.density = wp.array(
            1.05 * original.numpy(),
            dtype=wp.float64,
            device=first.device,
            requires_grad=True,
        )
        with wp.Tape() as tape:
            retained, updated = batch.prepare_and_refresh()
        assert {
            name: value.ptr for name, value in updated[1].as_operands().items()
        } == addresses
        for i in (1, 2):
            for name, value in retained[i].as_operands().items():
                assert_allclose(
                    value.numpy(),
                    getattr(updated[i], name).numpy(),
                    rtol=1e-12,
                    atol=1e-14,
                )
        tape.reset()
        first.density.fill_(float("nan"))
        with wp.Tape() as failed:
            with pytest.raises(ValueError, match="density must be finite"):
                batch.prepare_and_refresh()
            assert wp._src.context.runtime.tape is failed
    finally:
        first.density = original
    assert GVSDesignParametersBatch([None]).prepare_and_refresh() == ([None], [None])


def test_recorded_gvs_physical_parameters_and_heterogeneous_fields(
    make_gvs_model, native_gvs_device
):
    """Packed fields share physical leaves and retain native parameter adjoints.

    Args:
        make_gvs_model: Factory for the GVS model and its backend configuration.
        native_gvs_device: Warp device active for this GVS evaluation.

    Returns:
        None.
    """

    from soromox.execution.warp.gvs import (
        DifferentiableGVSMaterial,
        GVSMaterialOperands,
    )
    from soromox.execution.warp.gvs import recording as gvs_recording
    from soromox.execution.warp.recording.dynamics import RecordedDynamicsBatch

    models = [
        make_gvs_model("jax", strain=kind)
        for kind in ("linear", "sigmoid", "gaussian", "mixed")
    ]
    designs = [
        GVSDesignParameters(
            m,
            young_modulus=2.5e5,
            shear_modulus=9.0e4,
            material_damping=0.02,
            device=native_gvs_device,
        )
        for m in models
    ]
    prepare = GVSDesignParametersBatch(designs)
    runners = [gvs_recording.dynamics(m, native_gvs_device) for m in models]
    batch = RecordedDynamicsBatch(runners)
    materials = [
        DifferentiableGVSMaterial(
            GVSMaterialOperands.from_model(m), device=native_gvs_device
        )
        for m in models
    ]
    qs = [jnp.linspace(-0.12, 0.31, m.num_coordinates) for m in models]
    vs = [jnp.linspace(0.08, -0.06, m.num_velocities) for m in models]
    qw = [
        wp.array(np.asarray(q)[None], dtype=wp.float64, requires_grad=True) for q in qs
    ]
    vw = [
        wp.array(np.asarray(v)[None], dtype=wp.float64, requires_grad=True) for v in vs
    ]
    with wp.Tape() as tape:
        physical = prepare.prepare()
        results = batch.evaluate(qw, vw, parameters=physical)
        responses = [
            m.evaluate(q, parameters=p)
            for m, q, p in zip(materials, qw, physical, strict=True)
        ]
    for model, q, v, result in zip(models, qs, vs, results, strict=True):
        for actual, expected in zip(result, model.dynamics_terms(q, v), strict=True):
            assert_allclose(actual.numpy()[0], expected, rtol=3e-8, atol=3e-9)
    from soromox.systems.gvs._constitutive import material_response

    for model, q, result in zip(models, qs, responses, strict=True):
        for actual, kind in zip(result, ("energy", "force", "damping"), strict=True):
            assert_allclose(
                actual.numpy()[0],
                material_response(model, q, kind=kind),
                rtol=3e-8,
                atol=3e-9,
            )
    all_outputs = [a for row in (*results, *responses) for a in row]
    rng = np.random.default_rng(291)
    seeds = [rng.normal(size=a.shape) for a in all_outputs]
    assert all(a.device == native_gvs_device for a in all_outputs)
    tape.backward(
        grads={
            a: wp.array(seed, dtype=wp.float64, device=native_gvs_device)
            for a, seed in zip(all_outputs, seeds, strict=True)
        }
    )
    for design in designs:
        for name in (
            "length",
            "density",
            "cross_section_coefficients",
            "young_modulus",
            "shear_modulus",
            "material_damping",
        ):
            leaf = getattr(design, name)
            initial = leaf.numpy().copy()
            derivative = leaf.grad.numpy().copy()
            direction = rng.normal(size=initial.shape) * np.maximum(
                np.abs(initial), 0.01
            )

            def objective(delta, leaf=leaf, initial=initial, direction=direction):
                """Recompute dynamics and material terms after a parameter perturbation.

                Args:
                    delta: Signed step along the test direction.
                    leaf: Physical parameter array being perturbed.
                    initial: Unperturbed values of the physical parameter.
                    direction: Perturbation direction in parameter space.

                Returns:
                    Seeded scalar loss for the directional derivative.
                """
                leaf.assign(initial + delta * direction)
                p = prepare.prepare()
                dynamics = batch.evaluate(qw, vw, parameters=p)
                material = [
                    m.evaluate(q, parameters=pi)
                    for m, q, pi in zip(materials, qw, p, strict=True)
                ]
                outputs = [a for row in (*dynamics, *material) for a in row]
                return sum(
                    float(np.vdot(a.numpy(), seed))
                    for a, seed in zip(outputs, seeds, strict=True)
                )

            for h in (2e-4, 1e-4):
                finite = (objective(h) - objective(-h)) / (2 * h)
                leaf.assign(initial)
                assert_allclose(
                    np.vdot(derivative, direction),
                    finite,
                    rtol=3e-6,
                    atol=2e-6,
                    err_msg=name,
                )


def test_design_reuses_length_independent_basis(make_gvs_model, native_gvs_device):
    """Batch fixed and moving fields and change their lengths on a second update.

    Args:
        make_gvs_model: Factory for the GVS model and its backend configuration.
        native_gvs_device: Warp device active for this GVS evaluation.

    Returns:
        None.
    """

    from soromox.systems import SigmoidStrainParameterization

    moving = GVS.from_segments(
        [
            GVSSegment(
                link=LinkSpec.circular(
                    length=0.1,
                    radius=0.02,
                    density=1000.0,
                    young_modulus=2.5e5,
                    shear_modulus=9e4,
                    reference_strain=[0, 0, 0, 1, 0, 0],
                ),
                joint=JointSpec.fixed(),
                strain_parameterization=SigmoidStrainParameterization(
                    strain_components=("sigma_y",)
                ),
                num_gauss_points=7,
            )
        ],
        scale_rotational_basis_by_length=True,
        backend="jax",
    )
    designs = [
        GVSDesignParameters(
            model, young_modulus=2.5e5, shear_modulus=9e4, device=native_gvs_device
        )
        for model in (moving, make_gvs_model("jax"))
    ]
    batch = GVSDesignParametersBatch(designs)
    first, fixed = batch.prepare()
    assert first.link_basis is designs[0].raw_basis
    assert first.link_basis_z1_values is designs[0].raw_z1
    assert first.link_basis_z2_values is designs[0].raw_z2
    for design in designs:
        design.length.assign(2 * design.length.numpy())
    again, scaled = batch.prepare()
    assert again.link_basis is first.link_basis
    assert_allclose(
        again.integration_weights.numpy(), 2 * first.integration_weights.numpy()
    )
    assert_allclose(again.stiffness.numpy(), np.zeros((3, 3)))
    assert np.any(fixed.link_basis.numpy()[:, :, :3] != 0)
    assert_allclose(
        scaled.link_basis.numpy()[:, :, :3], fixed.link_basis.numpy()[:, :, :3] / 2
    )
    assert_allclose(
        scaled.link_basis.numpy()[:, :, 3:], fixed.link_basis.numpy()[:, :, 3:]
    )
    # Replacing a leaf switches to the general bindings. A combined update
    # must still share the constant bases and refresh the scaled bases.
    designs[0].length = wp.clone(designs[0].length, requires_grad=True)
    with wp.Tape() as tape:
        recorded, forward = batch.prepare_and_refresh()
    for bundles in (recorded, forward):
        assert bundles[0].link_basis is designs[0].raw_basis
        assert bundles[0].link_basis_z1_values is designs[0].raw_z1
        assert bundles[0].link_basis_z2_values is designs[0].raw_z2
        assert_allclose(bundles[1].link_basis.numpy(), scaled.link_basis.numpy())
    weights = recorded[0].integration_weights
    tape.backward(grads={weights: wp.ones_like(weights)})
    assert_allclose(
        designs[0].length.grad.numpy(),
        designs[0].normalized_weights.numpy().sum(axis=1),
    )

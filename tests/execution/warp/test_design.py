"""Physical designs for dense and heterogeneous Warp rod batches."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import warp as wp
from numpy.testing import assert_allclose

from soromox.autodiff import custom_jvp_mode
from soromox.execution.warp import (
    PlanarGVS,
    RodDesignParameters,
    RodDesignParametersBatch,
    WarpEvaluator,
)
from soromox.execution.warp.derivative_method import (
    DerivativeMethod,
    derivative_method_code,
)
from soromox.execution.warp.rod.forward_dynamics import JetAccelerationJVP
from soromox.execution.warp.rod.inverse_dynamics import JetInverseDynamicsJVP

from ._equivalence import jax_dynamics_terms, jax_material_samples, planar_gvs_inputs


def _design(model, device):
    """Create a design matching the Warp test rods.

    Args:
        model: Rod topology.
        device: Target Warp device.

    Returns:
        Differentiable physical parameters.
    """
    return RodDesignParameters(
        model,
        young_modulus=2.5e5,
        shear_modulus=9e4,
        material_damping=0.02,
        device=device,
    )


@pytest.mark.parametrize(
    "family", ["planar_pcs", "planar_gvs", "pcs", "gvs", "sigmoid"]
)
def test_physical_directions(request, family, native_warp_device):
    """Check two worlds and two physical directions per world against independent references.

    Args:
        request: Fixture lookup for each rod family.
        family: Rod or nonlinear GVS strain case.
        native_warp_device: CPU or CUDA test device.

    Returns:
        None. Checks values, directional derivatives and reverse contractions.
    """
    device = native_warp_device
    if family == "planar_gvs":
        model = request.getfixturevalue("make_planar_gvs_model")(
            "jax", lengths=(0.12, 0.09)
        )
    elif family == "sigmoid":
        model = request.getfixturevalue("make_gvs_model")("jax", strain="sigmoid")
    else:
        model = request.getfixturevalue(f"make_{family}_model")("jax")
    rng = np.random.default_rng(43)
    designs = [_design(model, device) for _ in range(2)]
    designs[1].length.assign(np.array([0.15, 0.07]))
    designs[1].density.assign(np.array([780.0, 910.0]))
    batch = RodDesignParametersBatch(designs)
    owner = WarpEvaluator(model, batch_size=2, device=device)
    dyn = owner.dynamics()
    kin = owner.kinematics(material_points=[0.04, 0.17])
    mat = owner.material_response()

    def array(x):
        """Copy host values to contiguous FP64 buffers.

        Args:
            x: Input array.

        Returns:
            Native Warp values.
        """
        return wp.array(x, dtype=wp.float64, device=device)

    q, v = [
        array(rng.uniform(0.02, 0.18, (2, model.num_internal_dofs))) for _ in range(2)
    ]
    dq, dv = [
        array(rng.uniform(-0.1, 0.1, (4, model.num_internal_dofs))) for _ in range(2)
    ]
    names = designs[0].parameter_names[:6]
    seeds = [
        [
            {
                k: array(getattr(d, k).numpy() * rng.normal(size=getattr(d, k).shape))
                for k in names
            }
            for _ in range(2)
        ]
        for d in designs
    ]
    params = batch.jvp(dparameters=seeds)
    values, dots = dyn.prepare_jvp(directions=2)(q, v, dq=dq, dv=dv, parameters=params)
    samples, dsamples = kin.jvp(q, dq=dq, parameters=params)
    response, dresponse = mat.jvp(q, dq=dq, parameters=params)

    def arrays(t, s, m):
        """Flatten all physical outputs.

        Args:
            t: Dynamics terms.
            s: Kinematic samples.
            m: Material response.

        Returns:
            Tuple of native arrays.
        """
        return (t.inertia, t.bias, t.gravity, *s, *m)

    primal = arrays(values, samples, response)
    tangent = arrays(dots, dsamples, dresponse)

    def evaluate(x, y):
        """Evaluate the edited designs outside a tape.

        Args:
            x: Configuration array.
            y: Velocity array.

        Returns:
            Independent snapshots of the outputs.
        """
        operands = batch.evaluate()
        t, s = dyn.allocate_outputs(), kin.allocate_outputs()
        dyn.evaluate(x, y, t, parameters=operands)
        kin.evaluate(x, s, parameters=operands)
        return [
            a.numpy().copy() for a in arrays(t, s, mat.evaluate(x, parameters=operands))
        ]

    reference = evaluate(q, v)
    x = jnp.asarray(q.numpy()[0])
    source = model.spatial if isinstance(model, PlanarGVS) else model
    jax_values = (
        *jax_dynamics_terms(model, x, jnp.asarray(v.numpy()[0])),
        *jax_material_samples(model, x, [0.04, 0.17]),
        source.elastic_force(x),
        source.damping_matrix(x),
    )
    for actual, expected in zip(
        [*reference[:5], *reference[6:]], jax_values, strict=True
    ):
        assert_allclose(actual[0], expected, rtol=2e-7, atol=1e-9)
    # Rebuild the second world from its physical leaves. The samples follow
    # fixed fractions of 0.12 m and 0.09 m in the original two segments.
    updated = source.update_link_params(
        length=jnp.array([0.15, 0.07]), density=jnp.array([780.0, 910.0])
    )
    x = jnp.asarray(q.numpy()[1])
    if isinstance(model, PlanarGVS):
        updated = PlanarGVS(updated)
    changed = (
        *jax_dynamics_terms(updated, x, jnp.asarray(v.numpy()[1])),
        *jax_material_samples(updated, x, [0.15 / 3, 0.15 + 0.07 * 5 / 9]),
    )
    for actual, expected in zip(reference[:5], changed, strict=True):
        assert_allclose(actual[1], expected, rtol=2e-7, atol=1e-9)
    for actual, expected in zip(primal, reference, strict=True):
        assert_allclose(
            actual.numpy(), np.repeat(expected, 2, axis=0), rtol=1e-7, atol=1e-9
        )
    q.requires_grad = v.requires_grad = True
    with wp.Tape() as tape:
        prepared = batch.record()
        t = dyn.record(q, v, parameters=prepared, retain_kinematics=True)
        recorded = arrays(t, kin.record_from(t), mat.evaluate(q, parameters=prepared))
    gradients = {a: array(rng.normal(size=a.shape)) for a in recorded}
    tape.backward(grads=gradients)
    for a, b in zip(recorded, reference, strict=True):
        assert_allclose(a.numpy(), b, rtol=1e-8, atol=1e-10)
    original = [{k: getattr(d, k).numpy().copy() for k in names} for d in designs]
    for i in range(2):
        direction = slice(i, None, 2)
        lhs = sum(
            np.sum(a.numpy()[direction] * b.numpy())
            for a, b in zip(tangent, gradients.values(), strict=True)
        )
        rhs = sum(
            np.sum(a.grad.numpy() * da.numpy()[direction])
            for a, da in ((q, dq), (v, dv))
        )
        rhs += sum(
            np.sum(getattr(d, k).grad.numpy() * seeds[e][i][k].numpy())
            for e, d in enumerate(designs)
            for k in names
        )
        assert_allclose(lhs, rhs, rtol=2e-7, atol=1e-9)
        perturbed = []
        for h in (-1.0e-5, 1.0e-5):
            for e, d in enumerate(designs):
                for k in names:
                    getattr(d, k).assign(original[e][k] + h * seeds[e][i][k].numpy())
            perturbed.append(
                evaluate(
                    array(q.numpy() + h * dq.numpy()[direction]),
                    array(v.numpy() + h * dv.numpy()[direction]),
                )
            )
        for a, lo, hi in zip(tangent, *perturbed, strict=True):
            assert_allclose(
                a.numpy()[direction], (hi - lo) / 2.0e-5, rtol=3e-5, atol=1e-8
            )


@pytest.mark.parametrize("physical", [False, True], ids=["state", "physical"])
def test_inverse_dynamics_jvp_matches_jax(rod_jvp_case, physical, native_warp_device):
    """Compare the analytical rule with Warp Jets and JAX through force projection.

    Args:
        rod_jvp_case: Rod, states and three directions per state.
        physical: Include length and density directions.
        native_warp_device: CPU or CUDA device.

    Returns:
        None. Checks inertial effort and its derivative for every direction.
    """
    model, (q, v, a), (dq, dv, da) = rod_jvp_case
    directions = dq.shape[0] // q.shape[0]
    design = _design(model, native_warp_device)
    length, density = design.length.numpy(), design.density.numpy()
    rng = np.random.default_rng(29)
    d_length, d_density = (
        rng.normal(size=(dq.shape[0], *x.shape)) * x * physical
        for x in (length, density)
    )
    d_length[0::directions], d_density[0::directions] = 0.0, 0.0
    parameters = None
    if physical:
        dq[1::directions] = 0.0
        parameters = design.jvp(
            dparameters=[
                {
                    "length": wp.array(x, device=native_warp_device),
                    "density": wp.array(y, device=native_warp_device),
                }
                for x, y in zip(d_length, d_density, strict=True)
            ]
        )
    dyn = WarpEvaluator(
        model, device=native_warp_device, batch_size=q.shape[0]
    ).dynamics()
    state = tuple(wp.array(x, device=native_warp_device) for x in (q, v, a))
    directions_wp = {
        "dq": wp.array(dq, device=native_warp_device),
        "dv": wp.array(dv, device=native_warp_device),
        "da": wp.array(da, device=native_warp_device),
        "parameters": parameters,
    }
    # Exercise the local analytical rule composed with Jet design directions.
    local = JetInverseDynamicsJVP(
        dyn, directions=directions, derivative_method=DerivativeMethod.ANALYTICAL
    )
    jets = dyn.prepare_inverse_dynamics_jvp(directions=directions)
    effort, d_effort = local(*state, **directions_wp)
    jet_effort, jet_d_effort = jets(*state, **directions_wp)

    def inertial_effort(q, v, a, length, density):
        """Evaluate M a + bias + gravity with the perturbed design."""
        m, c, g = jax_dynamics_terms(model, q, v, length=length, density=density)
        return m @ a + c + g

    rows = np.repeat(np.arange(q.shape[0]), directions)
    primals = (
        *(t[rows] for t in (q, v, a)),
        *(np.tile(x, (rows.size, 1)) for x in (length, density)),
    )
    tangents = (dq, dv, da, d_length, d_density)
    with custom_jvp_mode(False):
        value, direction = jax.vmap(lambda x, dx: jax.jvp(inertial_effort, x, dx))(
            tuple(map(jnp.asarray, primals)), tuple(map(jnp.asarray, tangents))
        )

    effort, d_effort = effort.numpy(), d_effort.numpy()
    assert_allclose(effort, jet_effort.numpy(), rtol=1e-12, atol=1e-14)
    assert_allclose(d_effort, jet_d_effort.numpy(), rtol=1e-12, atol=1e-14)
    assert_allclose(effort, value[::directions], rtol=1e-10, atol=1e-12)
    assert_allclose(d_effort, direction, rtol=1e-10, atol=1e-12)
    assert not d_effort[0::directions].any()
    assert d_effort[1::directions].any()


def test_mixed_designs(
    make_planar_pcs_model, make_pcs_model, make_gvs_model, native_warp_device
):
    """Exercise shared leaves, mixed bases and unequal rod topologies together.

    Args:
        make_planar_pcs_model: Planar fixture.
        make_pcs_model: Spatial PCS fixture.
        make_gvs_model: GVS fixture.
        native_warp_device: CPU or CUDA device.

    Returns:
        None. Verifies repeated design gradients and direction ordering.
    """
    device = native_warp_device
    planar = make_planar_pcs_model("jax")
    planar = type(planar)(planar.params, floating_base=True)
    tip = jnp.tile(jnp.eye(3) * 0.001, (2, 1, 1))
    planar = planar.update_link_params(tip_inertia=tip)
    models = [
        planar,
        make_pcs_model("jax"),
        make_gvs_model("jax", num_segments=1),
        planar,
    ]
    a, b, c = [_design(m, device) for m in models[:3]]
    designs = [a, b, c, a]
    batch = RodDesignParametersBatch(designs)
    owner = WarpEvaluator.from_models(models, device=device)
    dyn = owner.dynamics()
    kin = owner.kinematics(material_points=[[0.06]] * 4)
    mat = owner.material_response()
    q = [
        wp.full((1, m.num_coordinates), 0.04, dtype=wp.float64, device=device)
        for m in models
    ]
    v = [
        wp.zeros((1, m.num_velocities), dtype=wp.float64, device=device) for m in models
    ]
    x = [
        wp.full((1, m.num_internal_dofs), 0.04, dtype=wp.float64, device=device)
        for m in models
    ]
    dq, dv, dx = [
        [wp.zeros((2, u.shape[1]), dtype=wp.float64, device=device) for u in rows]
        for rows in (q, v, x)
    ]
    seeds = [[{"density": d.density}, {"length": d.length}] for d in designs]
    seeds[-1][0] = {"tip_inertia": a.tip_inertia}
    directions = batch.jvp(seeds)
    primal, tangent = dyn.prepare_jvp(directions=2)(
        q, v, dq=dq, dv=dv, parameters=directions
    )
    points, dpoints = kin.jvp(q, dq=dq, parameters=directions)
    materials, _ = mat.jvp(x, dq=dx, parameters=directions)
    terms, samples = dyn.allocate_outputs(), kin.allocate_outputs()
    params = batch.evaluate()
    dyn.evaluate(q, v, terms, parameters=params)
    kin.evaluate(q, samples, parameters=params)
    response = mat.evaluate(x, parameters=params)
    with wp.Tape() as tape:
        prepared = batch.record()
        recorded = dyn.record(q, v, parameters=prepared, retain_kinematics=True)
        nodes = kin.record_from(recorded)
    tape.backward(
        grads={
            u: wp.ones_like(u)
            for t, s in zip(recorded, nodes, strict=True)
            for u in (t.inertia, s.poses)
        }
    )
    for i in range(4):
        assert_allclose(
            terms[i].inertia.numpy()[0], primal[i].inertia.numpy()[0], atol=1e-10
        )
        assert_allclose(
            samples[i].poses.numpy()[0], points[i].poses.numpy()[0], atol=1e-10
        )
        assert_allclose(
            response[i][1].numpy()[0], materials[i][1].numpy()[0], atol=1e-10
        )
    for leaf, index in ((a.length, 1), (a.tip_inertia, 0)):
        actual = np.sum(leaf.grad.numpy() * leaf.numpy())
        expected = sum(
            tangent[i].inertia.numpy()[index].sum()
            + dpoints[i].poses.numpy()[index].sum()
            for i in (0, 3)
        )
        if index == 0:
            expected = 2 * tangent[-1].inertia.numpy()[index].sum()
        assert_allclose(actual, expected, rtol=1e-8, atol=1e-10)


def test_design_validation(make_planar_pcs_model):
    """Reject invalid physical inputs and incomplete direction batches.

    Args:
        make_planar_pcs_model: Planar fixture.

    Returns:
        None. Checks shape and physical domain errors before launching mechanics.
    """
    model = make_planar_pcs_model("jax")
    d = _design(model, "cpu")
    with pytest.raises(ValueError, match="positive"):
        RodDesignParameters(model, young_modulus=-1.0, shear_modulus=9e4)
    with pytest.raises(ValueError, match="FP64"):
        d.jvp(length=wp.zeros(1, dtype=wp.float64, device="cpu"))
    with pytest.raises(ValueError, match="nonempty"):
        d.jvp(dparameters=[])
    with pytest.raises(ValueError, match="either"):
        d.jvp(dparameters={"density": d.density}, length=d.length)
    rows = wp.zeros((2, model.num_coordinates), dtype=wp.float64, device="cpu")
    op = WarpEvaluator(model, batch_size=2, device="cpu").dynamics()
    with pytest.raises(ValueError, match="per world"):
        op.jvp(rows, rows, dq=rows, dv=rows, parameters=[d.record()])
    with pytest.raises(ValueError, match="per world"):
        op.evaluate(rows, rows, op.allocate_outputs(), parameters=[d.record()])


@pytest.mark.parametrize("family", ["planar_pcs", "pcs", "gvs", "planar_gvs"])
def test_shared_design_directions(request, family, native_warp_device):
    """Check repeated physical operands and rebinding of a reusable plan.

    Args:
        request: Fixture lookup for the rod family.
        family: Rod family to test.
        native_warp_device: CPU or CUDA device.

    Returns:
        None. Checks independent seeds for a shared physical design.
    """
    model = request.getfixturevalue(f"make_{family}_model")("jax")
    device = native_warp_device
    design = _design(model, device)
    owner = WarpEvaluator(model, batch_size=2, device=device)
    dyn = owner.dynamics()
    q = wp.zeros((2, model.num_coordinates), dtype=wp.float64, device=device)
    dq = wp.zeros((4, model.num_coordinates), dtype=wp.float64, device=device)
    push = dyn.prepare_jvp(directions=2)
    for factor in (1.0, 2.0):
        design.density.fill_(1040.0 * factor)
        seeds = design.jvp(dparameters=[{"density": design.density}, {}])
        values, dots = push(q, q, dq=dq, dv=dq, parameters=[seeds, seeds[::-1]])
        terms = dyn.allocate_outputs()
        dyn.evaluate(q, q, terms, parameters=design.evaluate())
        assert_allclose(
            values.inertia.numpy(),
            np.repeat(terms.inertia.numpy(), 2, axis=0),
            atol=1e-10,
        )
        assert_allclose(dots.inertia.numpy()[[0, 3]], terms.inertia.numpy(), atol=1e-10)
        assert_allclose(dots.inertia.numpy()[1:3], 0, atol=1e-10)
        # A single seed broadcasts to every row, including the second world.
        _, dots = push(q, q, dq=dq, dv=dq, parameters=seeds[0])
        assert_allclose(
            dots.inertia.numpy(),
            np.repeat(terms.inertia.numpy(), 2, axis=0),
            atol=1e-10,
        )
    _, dots = push(q, q, dq=dq, dv=dq)
    assert_allclose(dots.inertia.numpy(), 0, atol=1e-10)


@pytest.mark.parametrize("family", ["planar_pcs", "pcs", "gvs", "planar_gvs"])
def test_prepared_design_jvp(request, family, native_warp_device):
    """Compare reuse with fresh preparation after edits, rebindings and zero seeds.

    Args:
        request: Fixture lookup for each rod family.
        family: Rod model to exercise.
        native_warp_device: Target CPU or CUDA device.

    Returns:
        None. Checks persistent addresses and all ordinary and Jet fields.
    """
    device = native_warp_device
    model = request.getfixturevalue(f"make_{family}_model")("jax")
    first, second = [_design(model, device) for _ in range(2)]
    batch = RodDesignParametersBatch([first, None, second, first])
    reference = RodDesignParametersBatch([first, second])
    seed = wp.ones_like(first.density, requires_grad=False)
    snapshots = {}
    refresh = batch.prepare_jvp()
    forward = batch.prepare_evaluation()
    for step in range(4):
        if step == 1:
            seed.fill_(7.0)
            first.density.fill_(843.0)
        elif step == 2:
            seed = wp.full_like(seed, 2.0)
            first.length = wp.full_like(first.length, 0.17)
        directions = (
            {first: {"density": seed}, second: {"length": seed}} if step < 3 else {}
        )
        jets, ordinary = refresh(directions, forward=forward)
        assert jets[0] is jets[3] and ordinary[0] is ordinary[3]
        assert jets[1] is ordinary[1] is None
        expected = reference.jvp([directions.get(p, {}) for p in (first, second)])
        primal = reference.evaluate()
        for i, j in enumerate([0, 2]):
            for actual, target in ((jets[j], expected[i]), (ordinary[j], primal[i])):
                for name in actual.__dataclass_fields__:
                    x, y = getattr(actual, name), getattr(target, name)
                    key = (j, name, actual is jets[j])
                    assert snapshots.setdefault(key, x.ptr) == x.ptr
                    assert_allclose(
                        x.numpy().view(np.float64),
                        y.numpy().view(np.float64),
                        rtol=1.0e-11,
                        atol=1.0e-11,
                    )
    jets = refresh({})
    assert jets[0] is jets[3]
    with wp.Tape(), pytest.raises(RuntimeError, match="tape"):
        refresh({})
    with pytest.raises(ValueError):
        refresh({first: {"invalid": seed}})
    with pytest.raises(ValueError):
        refresh({second: {"density": wp.zeros(1, dtype=wp.float64, device=device)}})
    first.density.fill_(-1.0)
    with pytest.raises(ValueError, match="density"):
        refresh({})


@pytest.mark.parametrize("family", ["planar_pcs", "pcs", "gvs", "planar_gvs"])
@pytest.mark.parametrize("use_default", [True, False], ids=["default", "independent"])
def test_sample_design_replay(make_rod_model, family, use_default, native_warp_device):
    """Replay sampling with fresh lengths and seeds in two independent worlds.

    Args:
        make_rod_model: Factory for fixed basis rods.
        family: Geometry and strain model under test.
        use_default: Use the authored model in the second world.
        native_warp_device: CPU or CUDA device.

    Returns:
        None. Compares every value and direction with fresh, uncaptured calls.
    """
    device = wp.get_device(native_warp_device)
    model = make_rod_model(family)
    first = _design(model, device)
    second = None if use_default else _design(model, device)
    refresh = RodDesignParametersBatch([first, second]).prepare_jvp()
    kin = WarpEvaluator(model, device=device, batch_size=2).kinematics(
        material_points=[0.015, float(model.length) * 0.85]
    )
    push = kin.prepare_jvp()
    q = wp.full((2, model.num_coordinates), 0.11, dtype=wp.float64, device=device)
    dq = wp.zeros_like(q)
    seed = wp.ones_like(first.length, requires_grad=False)
    params = refresh({first: {"length": seed}})
    result = push(q, dq=dq, parameters=params)
    if device.is_cuda:
        with wp.ScopedCapture(device=device) as capture:
            result = push(q, dq=dq, parameters=params)

    for scale in (0.5, 0.25):
        seed.fill_(scale)
        first.length.fill_(0.1 + 0.1 * scale)
        params = refresh({first: {"length": seed}})
        reference = kin.jvp(q, dq=dq, parameters=params)
        if device.is_cuda:
            wp.capture_launch(capture.graph)
        else:
            result = push(q, dq=dq, parameters=params)
        for got, expected in zip(result, reference, strict=True):
            for actual, wanted in zip(got, expected, strict=True):
                assert_allclose(actual.numpy(), wanted.numpy(), rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("family", ["planar_pcs", "pcs", "gvs", "planar_gvs"])
def test_live_jet_bindings(request, family, native_warp_device):
    """Check mutable seeds, changed geometry and replaced physical bundles.

    Args:
        request: Model fixture lookup.
        family: Rod family under test.
        native_warp_device: CPU or CUDA device.

    Returns:
        None. Compares reusable material derivatives with general profile Jets.
    """
    device = native_warp_device
    model = request.getfixturevalue(f"make_{family}_model")("jax")
    designs = [_design(model, device) for _ in range(2)]
    batch = RodDesignParametersBatch(designs)
    dyn = WarpEvaluator(model, batch_size=2, device=device).dynamics()
    push = dyn.prepare_jvp()
    q = wp.full((2, model.num_internal_dofs), 0.11, dtype=wp.float64, device=device)
    zero = wp.zeros_like(q)
    rows = [
        {
            k: wp.ones_like(getattr(p, k), requires_grad=False)
            for k in ("density", "young_modulus", "shear_modulus", "material_damping")
        }
        for p in designs
    ]
    refresh = batch.prepare_jvp()
    for step in range(4):
        if step == 1:
            designs[0].length.fill_(0.16)
            rows[1]["density"].fill_(13.0)
        if step == 2:
            rows[0] = {"length": wp.ones_like(designs[0].length, requires_grad=False)}
        if step == 3:
            rows[0] = {}
        jets = refresh(dict(zip(designs, rows, strict=True)))
        current = push(q, q, dq=zero, dv=zero, parameters=jets)
        if step == 0:
            bound = push.kernel.bound
        assert push.kernel.bound is bound
        # A zero profile direction forces the general section derivative.
        ref = batch.jvp(
            [
                dict(
                    row,
                    cross_section_coefficients=wp.zeros_like(
                        p.cross_section_coefficients, requires_grad=False
                    ),
                )
                for row, p in zip(rows, designs, strict=True)
            ]
        )
        fresh = dyn.prepare_jvp()(q, q, dq=zero, dv=zero, parameters=ref)
        for x, y in zip(current, fresh, strict=True):
            for key in ("inertia", "bias", "gravity"):
                assert_allclose(
                    getattr(x, key).numpy(),
                    getattr(y, key).numpy(),
                    rtol=1e-11,
                    atol=1e-12,
                )
        for x, y in zip(jets, ref, strict=True):
            for key in ("stiffness", "damping", "weighted_masses"):
                assert_allclose(
                    getattr(x, key).numpy().view(np.float64),
                    getattr(y, key).numpy().view(np.float64),
                    rtol=1e-11,
                    atol=1e-12,
                )
    push(q, q, dq=zero, dv=zero, parameters=ref)
    assert push.kernel.bound is not bound


@pytest.mark.parametrize(
    "derivative_method", list(DerivativeMethod), ids=lambda m: m.value
)
def test_derivative_method_survives_design_binding(
    rod_jvp_case, derivative_method, native_warp_device
):
    """Check the requested method before and after binding one design per direction.

    Args:
        rod_jvp_case: Rod, states and directions.
        derivative_method: Method requested for all three operations.
        native_warp_device: CPU or CUDA device.

    Returns:
        None. Checks the descriptors read by each kernel since both methods
        should give the same numerical results.
    """
    device = native_warp_device
    model, states, tangents = rod_jvp_case
    design = _design(model, device)
    dyn = WarpEvaluator(model, device=device, batch_size=1).dynamics()
    directions = 2
    length = design.length.numpy()
    parameters = design.jvp(
        dparameters=[
            {"length": wp.array(scale * length, device=device)} for scale in (0.1, 0.2)
        ]
    )
    # Use the generic pose and its two nonzero directions.
    q, v, a = (wp.array(x[-1:], device=device) for x in states)
    dq, dv, da = (wp.array(x[-directions:], device=device) for x in tangents)
    options = {"directions": directions, "derivative_method": derivative_method}
    terms = dyn.prepare_jvp(**options)
    inverse = JetInverseDynamicsJVP(dyn, **options)
    solve = JetAccelerationJVP(dyn, **options)
    plans = (terms.kernel, inverse.project, solve._residual)
    expected = derivative_method_code(derivative_method)
    for plan in plans:
        assert plan.bound.derivative_method == expected

    terms(q, v, dq=dq, dv=dv, parameters=parameters)
    inverse(q, v, a, dq=dq, dv=dv, da=da, parameters=parameters)
    solve(q, v, dq=dq, dv=dv, applied_force=a, dapplied_force=da, parameters=parameters)
    for plan in plans:
        assert (
            plan.bound.numpy()["derivative_method"].tolist() == [expected] * directions
        )


@pytest.mark.parametrize("floating", [False, True], ids=["fixed", "floating"])
@pytest.mark.parametrize("family", ["planar_pcs", "pcs", "gvs", "planar_gvs"])
def test_acceleration_jvp_rows_match_single_solves(
    request, family, floating, native_warp_device
):
    """Solve each physical direction of a batch alone and compare its row.

    Args:
        request: Fixture provider.
        family: Rod topology.
        floating: Whether the rod has a free base.
        native_warp_device: CPU or CUDA device.

    Returns:
        None. The first direction of every state reuses the primal sweep, so
        each row must read its own physical Jets.
    """
    factory = request.getfixturevalue(f"make_{family}_model")
    if family == "gvs":
        model = factory("jax", floating_base=floating, fixed_mount=floating)
    elif family == "planar_gvs":
        model = factory("jax", floating_base=floating)
    else:
        model = factory("jax")
        if floating:
            model = type(model)(model.params, floating_base=True)
    device = native_warp_device
    batch_size, directions = 2, 3
    rng = np.random.default_rng(47)
    q = rng.normal(size=(batch_size, model.num_coordinates)) * 0.3
    if floating and not model.is_planar:
        q[:, :4] /= np.linalg.norm(q[:, :4], axis=1, keepdims=True)
    v, f = rng.normal(size=(2, batch_size, model.num_velocities)) * 0.3
    design = _design(model, device)
    seeds = [
        {
            k: wp.array(
                getattr(design, k).numpy() * rng.normal(size=getattr(design, k).shape),
                device=device,
            )
            for k in ("length", "density")
        }
        for _ in range(batch_size * directions)
    ]

    def solve(rows, seeds, directions):
        """Return the acceleration directions for the selected states."""
        dyn = WarpEvaluator(model, device=device, batch_size=len(rows)).dynamics()
        jvp = dyn.prepare_acceleration_jvp(directions=directions)
        _, da = jvp(
            *(wp.array(x[rows], device=device) for x in (q, v)),
            applied_force=wp.array(f[rows], device=device),
            parameters=design.jvp(dparameters=seeds),
        )
        return da.numpy()

    batched = solve([0, 1], seeds, directions)
    for row, seed in enumerate(seeds):
        single = solve([row // directions], [seed], 1)[0]
        # Batching reorders CUDA sums, so compare at the scale of each row.
        scale = np.abs(single).max()
        assert_allclose(batched[row], single, rtol=1e-10, atol=1e-13 * scale)


@pytest.mark.parametrize("family", ["planar_pcs", "pcs", "gvs", "planar_gvs"])
def test_bound_operations(request, family, native_warp_device):
    """Compare named directions, shared operands, recordings and reusable outputs.

    Args:
        request: Fixture provider.
        family: Rod topology.
        native_warp_device: CPU or CUDA.

    Returns:
        None. Checks refreshed physical inputs and adjoint identities.
    """
    model = request.getfixturevalue(f"make_{family}_model")("jax")
    device = native_warp_device
    p = _design(model, device)
    rod = WarpEvaluator(model, device=device, design_parameters=p)
    dyn, kin, mat = (
        rod.dynamics(),
        rod.kinematics(material_points=[0.04, 0.15]),
        rod.material_response(),
    )
    q = wp.full(
        (1, model.num_internal_dofs),
        0.14,
        dtype=wp.float64,
        device=device,
        requires_grad=True,
    )
    v = wp.full_like(q, 0.04)
    w = wp.ones_like(v, requires_grad=False)
    seed = {"density": p.density}
    direct = dyn.jvp(q, v, dparameters=seed)
    push = dyn.prepare_jvp()
    first = push(q, v, dparameters=seed)
    assert_allclose(first[1].inertia.numpy(), direct[1].inertia.numpy(), atol=1e-12)
    assert_allclose(first[1].gravity.numpy(), first[0].gravity.numpy(), atol=1e-11)
    zero = push(q, v)[1]
    assert_allclose(zero.gravity.numpy(), 0, atol=1e-12)
    assert_allclose(direct[1].gravity.numpy(), direct[0].gravity.numpy(), atol=1e-11)
    with pytest.raises(ValueError, match="either"):
        push(q, v, parameters=p.jvp(**seed), dparameters=seed)
    gradient = dyn.prepare_vjp()
    for density in [820.0, 1120.0]:
        p.density.fill_(density)
        base = dyn.evaluate(q, v)
        with wp.Tape() as tape:
            recorded = dyn.evaluate(q, v)
        tape.backward(grads={recorded.gravity: w})
        assert_allclose(recorded.gravity.numpy(), base.gravity.numpy(), atol=1e-10)
        assert_allclose(
            np.dot(p.density.numpy(), p.density.grad.numpy()),
            base.gravity.numpy().sum(),
            atol=1e-10,
        )
        gq = q.grad.numpy().copy()
        tape.zero()
        assert_allclose(gradient(q, v, gravity=w)[0].numpy(), gq, atol=1e-10)
        assert_allclose(dyn.vjp(q, v, gravity=w)[0].numpy(), gq, atol=1e-10)
    params = p.jvp(dparameters={"length": p.length})
    prepared = p.prepare_jvp()(length=p.length)
    assert_allclose(
        prepared.segment_lengths.numpy()["grad"], params.segment_lengths.numpy()["grad"]
    )
    for operation in (mat, kin):
        expected = operation.jvp(q, parameters=params)
        evaluate = operation.prepare_jvp()
        for _ in range(2):
            got = evaluate(q, dparameters={"length": p.length})
            for x, y in zip(got[1], expected[1], strict=True):
                assert_allclose(x.numpy(), y.numpy(), atol=1.0e-10)
        normal = operation.evaluate(q)
        with wp.Tape() as tape:
            recorded = operation.evaluate(q)
        tape.backward(
            grads={recorded[0]: wp.ones_like(recorded[0], requires_grad=False)}
        )
        assert_allclose(normal[0].numpy(), recorded[0].numpy(), atol=1e-10)
        assert_allclose(
            np.dot(p.length.numpy(), p.length.grad.numpy()),
            expected[1][0].numpy().sum(),
            rtol=1e-8,
            atol=1e-9,
        )
        tape.zero()
    rows = [{"density": p.density}, {"length": p.length}]
    terms, dots = dyn.jvp(q, v, dparameters=rows)
    assert terms.gravity.shape[0] == 2
    solve = dyn.prepare_acceleration_jvp(directions=2)
    a, da = solve(q, v, applied_force=w, dparameters=rows)
    inverse = dyn.prepare_inverse_dynamics_jvp(directions=2)
    f, df = inverse(q, v, a, da=da, dparameters=rows)
    assert_allclose(f.numpy(), w.numpy(), atol=1e-7)
    assert_allclose(df.numpy(), 0, atol=1e-7)


def test_analytical_inverse_dynamics_jvp_rejects_bound_design(
    make_pcs_model, native_warp_device
):
    """Reject designs whose updates the analytical workspace cannot track."""
    model = make_pcs_model("jax")
    design = _design(model, native_warp_device)
    dyn = WarpEvaluator(
        model, device=native_warp_device, batch_size=1, design_parameters=design
    ).dynamics()
    with pytest.raises(NotImplementedError, match="bound design"):
        dyn.prepare_inverse_dynamics_jvp(derivative_method=DerivativeMethod.ANALYTICAL)
    with pytest.raises(NotImplementedError, match="bound design"):
        dyn.prepare_acceleration_jvp(derivative_method=DerivativeMethod.ANALYTICAL)


def test_planar_gvs_physical_derivatives(
    planar_gvs_model, make_planar_gvs_model, native_warp_device
):
    """Differentiate segment densities and the geometry on the original rod.

    Args:
        planar_gvs_model: Planar GVS rod with a fixed or floating base.
        make_planar_gvs_model: Factory for the two-link planar GVS model.
        native_warp_device: CPU or CUDA device under test.

    Returns:
        None. Checks derivatives with respect to link density and length.
    """
    device = native_warp_device
    design = _design(planar_gvs_model, device)
    rod = WarpEvaluator(planar_gvs_model, device=device, design_parameters=design)
    q, v, *_ = planar_gvs_inputs(planar_gvs_model, device, worlds=1)
    x, y = (jnp.asarray(z.numpy()[0]) for z in (q, v))

    def assemble(density, length):
        """Evaluate planar dynamics at a trial design.

        Args:
            density: Density per link.
            length: Length per link.

        Returns:
            Projected inertia, bias and gravity at the fixed test state.
        """
        return jax_dynamics_terms(
            planar_gvs_model, x, y, density=density, length=length
        )

    rho = jnp.array([840.0, 960.0])
    length = jnp.array([0.26, 0.17])
    design.density.assign(np.asarray(rho))
    design.length.assign(np.asarray(length))
    dr, dl = jnp.array([12.0, -30.0]), jnp.array([0.03, -0.02])
    with custom_jvp_mode(False):
        values, dots = jax.jvp(assemble, (rho, length), (dr, dl))
        ref = jax.jacfwd(assemble)(rho, length)
    dyn = rod.dynamics()
    state = dyn.evaluate(q, v)
    jets, tangents = dyn.prepare_jvp()(
        q,
        v,
        dparameters={
            "density": wp.array(np.asarray(dr), device=device),
            "length": wp.array(np.asarray(dl), device=device),
        },
    )
    operators, columns = dyn.prepare_material_jacobian()(q, v)
    for i, name in enumerate(("inertia", "bias", "gravity")):
        for obj in (state, jets, operators):
            assert_allclose(
                getattr(obj, name).numpy()[0], values[i], rtol=2e-8, atol=1e-9
            )
        assert_allclose(
            getattr(tangents, name).numpy()[0], dots[i], rtol=2e-8, atol=1e-9
        )
        assert_allclose(
            getattr(columns, name).numpy()[0, :2],
            jnp.moveaxis(ref[i], -1, 0),
            rtol=2e-8,
            atol=1e-9,
        )
    with wp.Tape() as tape:
        terms = dyn.evaluate(q, v)
    tape.backward(
        grads={terms.gravity: wp.ones_like(terms.gravity, requires_grad=False)}
    )
    assert_allclose(
        design.density.grad.numpy(), ref[2].sum(axis=0), rtol=2e-8, atol=1e-10
    )

    tape.zero()
    # The reduced reverse sweep projects local wrenches without body Jacobians.
    with wp.Tape() as tape:
        forces = dyn.record(q, v, include_inertia=False)
    tape.backward(
        grads={
            term: wp.ones_like(term, requires_grad=False)
            for term in (forces.bias, forces.gravity)
        }
    )
    force_derivative = design.density.grad.numpy() @ np.asarray(
        dr
    ) + design.length.grad.numpy() @ np.asarray(dl)
    assert_allclose(
        force_derivative, dots[1].sum() + dots[2].sum(), rtol=2e-8, atol=1e-10
    )

    tape.zero()
    internal = x[-planar_gvs_model.num_internal_dofs :]
    energy, force, damping = rod.material_response().evaluate(
        wp.array(np.asarray(internal[None]), device=device)
    )
    # Rebuild the authored passive matrices at the new segment lengths.
    updated = make_planar_gvs_model(
        "jax", floating_base=planar_gvs_model.floating_base, lengths=(0.26, 0.17)
    )
    source = updated.spatial
    assert_allclose(force.numpy()[0], source.K @ internal, atol=1e-9)
    assert_allclose(energy.numpy()[0], 0.5 * internal @ source.K @ internal, atol=1e-9)
    assert_allclose(damping.numpy()[0], source.D_active, atol=1e-9)
    # Fixed material samples follow the change in each segment length.
    kin = rod.kinematics(material_points=[0.125, 0.345])
    expected = jax_material_samples(updated, x, [0.13, 0.345])
    sampled, delta = kin.prepare_jvp()(q, dparameters={"length": design.length})
    for result in (kin.evaluate(q), sampled):
        for actual, reference in zip(result, expected, strict=True):
            assert_allclose(actual.numpy()[0], reference, atol=1e-9)
    with wp.Tape() as tape:
        poses = kin.evaluate(q).poses
    tape.backward(grads={poses: wp.ones_like(poses, requires_grad=False)})
    # Compare only the sampling contribution to the length adjoint.
    assert_allclose(
        design.length.numpy() @ design.length.grad.numpy(),
        delta.poses.numpy().sum(),
        atol=1e-9,
    )

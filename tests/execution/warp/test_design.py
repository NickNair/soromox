"""Physical designs for dense and heterogeneous Warp rod batches."""

import jax.numpy as jnp
import numpy as np
import pytest
import warp as wp
from numpy.testing import assert_allclose

from soromox.execution.warp import (
    RodDesignParameters,
    RodDesignParametersBatch,
    WarpEvaluator,
)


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


@pytest.mark.parametrize("family", ["planar_pcs", "pcs", "gvs", "sigmoid"])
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
    if family == "sigmoid":
        model = request.getfixturevalue("make_gvs_model")("jax", strain="sigmoid")
    else:
        model = request.getfixturevalue(f"make_{family}_model")("jax")
    rng = np.random.default_rng(43)
    designs = [_design(model, device) for _ in range(2)]
    designs[1].length.assign(np.array([0.15, 0.07]))
    designs[1].density.assign(np.array([780.0, 910.0]))
    batch = RodDesignParametersBatch(designs)
    owner = WarpEvaluator(model, batch_size=2, device=device)
    dyn = owner.prepare_dynamics_terms()
    kin = owner.prepare_kinematics(material_points=[0.04, 0.17])
    mat = owner.prepare_material_response()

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
    params = batch.prepare_jvp(seeds)
    values, dots = dyn.prepare_jvp(directions=2)(q, v, dq, dv, parameters=params)
    samples, dsamples = kin.jvp(q, dq, parameters=params)
    response, dresponse = mat.jvp(q, dq, parameters=params)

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
        operands = batch.refresh()
        t, s = dyn.allocate_outputs(), kin.allocate_outputs()
        dyn.launch(x, y, t, parameters=operands)
        kin.launch(x, s, parameters=operands)
        return [
            a.numpy().copy() for a in arrays(t, s, mat.evaluate(x, parameters=operands))
        ]

    reference = evaluate(q, v)
    x = jnp.asarray(q.numpy()[0])
    jax_values = (
        *model.dynamics_terms(x, jnp.asarray(v.numpy()[0]), backend="jax"),
        *model.forward_kinematics_and_jacobian_inertialframe_abscissa_batched(
            x, jnp.array([0.04, 0.17]), backend="jax"
        ),
        model.elastic_force(x),
        model.damping_matrix(x),
    )
    for actual, expected in zip(
        [*reference[:5], *reference[6:]], jax_values, strict=True
    ):
        assert_allclose(actual[0], expected, rtol=2e-7, atol=1e-9)
    # Rebuild the second world from its physical leaves. The samples follow
    # fixed fractions of 0.12 m and 0.09 m in the original two segments.
    updated = model.update_link_params(
        length=jnp.array([0.15, 0.07]), density=jnp.array([780.0, 910.0])
    )
    x = jnp.asarray(q.numpy()[1])
    changed = (
        *updated.dynamics_terms(x, jnp.asarray(v.numpy()[1]), backend="jax"),
        *updated.forward_kinematics_and_jacobian_inertialframe_abscissa_batched(
            x, jnp.array([0.15 / 3, 0.15 + 0.07 * 5 / 9]), backend="jax"
        ),
    )
    for actual, expected in zip(reference[:5], changed, strict=True):
        assert_allclose(actual[1], expected, rtol=2e-7, atol=1e-9)
    for actual, expected in zip(primal, reference, strict=True):
        assert_allclose(
            actual.numpy(), np.repeat(expected, 2, axis=0), rtol=1e-7, atol=1e-9
        )
    q.requires_grad = v.requires_grad = True
    with wp.Tape() as tape:
        prepared = batch.prepare()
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
    dyn = owner.prepare_dynamics_terms()
    kin = owner.prepare_kinematics(material_points=[[0.06]] * 4)
    mat = owner.prepare_material_response()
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
    directions = batch.prepare_jvp(seeds)
    primal, tangent = dyn.prepare_jvp(directions=2)(q, v, dq, dv, parameters=directions)
    points, dpoints = kin.jvp(q, dq, parameters=directions)
    materials, _ = mat.jvp(x, dx, parameters=directions)
    terms, samples = dyn.allocate_outputs(), kin.allocate_outputs()
    params = batch.refresh()
    dyn.launch(q, v, terms, parameters=params)
    kin.launch(q, samples, parameters=params)
    response = mat.evaluate(x, parameters=params)
    with wp.Tape() as tape:
        prepared = batch.prepare()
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
        d.prepare_jvp(length=wp.zeros(1, dtype=wp.float64, device="cpu"))
    with pytest.raises(ValueError, match="nonempty"):
        d.prepare_jvp(directions=[])
    rows = wp.zeros((2, model.num_coordinates), dtype=wp.float64, device="cpu")
    op = WarpEvaluator(model, batch_size=2, device="cpu").prepare_dynamics_terms()
    with pytest.raises(ValueError, match="per world"):
        op.jvp(rows, rows, rows, rows, parameters=[d.prepare()])
    with pytest.raises(ValueError, match="per world"):
        op.launch(rows, rows, op.allocate_outputs(), parameters=[d.prepare()])


@pytest.mark.parametrize("family", ["planar_pcs", "pcs", "gvs"])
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
    dyn = owner.prepare_dynamics_terms()
    q = wp.zeros((2, model.num_coordinates), dtype=wp.float64, device=device)
    dq = wp.zeros((4, model.num_coordinates), dtype=wp.float64, device=device)
    push = dyn.prepare_jvp(directions=2)
    for factor in (1.0, 2.0):
        design.density.fill_(1040.0 * factor)
        seeds = design.prepare_jvp(directions=[{"density": design.density}, {}])
        values, dots = push(q, q, dq, dq, parameters=[seeds, seeds[::-1]])
        terms = dyn.allocate_outputs()
        dyn.launch(q, q, terms, parameters=design.refresh())
        assert_allclose(
            values.inertia.numpy(),
            np.repeat(terms.inertia.numpy(), 2, axis=0),
            atol=1e-10,
        )
        assert_allclose(dots.inertia.numpy()[[0, 3]], terms.inertia.numpy(), atol=1e-10)
        assert_allclose(dots.inertia.numpy()[1:3], 0, atol=1e-10)
        # A single seed broadcasts to every row, including the second world.
        _, dots = push(q, q, dq, dq, parameters=seeds[0])
        assert_allclose(
            dots.inertia.numpy(),
            np.repeat(terms.inertia.numpy(), 2, axis=0),
            atol=1e-10,
        )
    _, dots = push(q, q, dq, dq)
    assert_allclose(dots.inertia.numpy(), 0, atol=1e-10)

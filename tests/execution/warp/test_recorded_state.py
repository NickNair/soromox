"""Compare native recorded state gradients with independent JAX system methods."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

try:
    import warp as wp
except ImportError:
    pytest.skip("Warp is required for native evaluator tests", allow_module_level=True)

from soromox.autodiff import custom_jvp_mode
from soromox.execution.warp import WarpEvaluator
from soromox.execution.warp.common.recorded import RecordedGraph

from ._equivalence import jax_dynamics_terms, jax_material_samples, planar_gvs_inputs


@pytest.mark.parametrize(
    "family, constant_segments",
    [
        ("planar_pcs", ()),
        ("pcs", ()),
        ("gvs", ()),
        ("planar_gvs", (1,)),
        pytest.param("gvs", (0, 1), id="gvs-constant"),
        pytest.param("gvs", (0,), id="gvs-mixed"),
    ],
)
@pytest.mark.parametrize("floating", [False, True])
def test_recorded_state(
    make_rod_model, family, constant_segments, floating, native_warp_device
):
    """Compare Warp and JAX with identical cotangents on all five outputs.

    Args:
        make_rod_model: Reference rod factory.
        family: Rod family.
        constant_segments: GVS links with order zero on every active row.
        floating: Include base coordinates and velocities.
        native_warp_device: CPU or CUDA device for the Warp evaluation.

    Returns:
        None. Checks the full configuration and velocity gradients of both rows.
    """
    model = make_rod_model(
        family, floating_base=floating, constant_segments=constant_segments
    )
    device = native_warp_device
    rng = np.random.default_rng(125)
    q = rng.uniform(-0.21, 0.23, (2, model.num_coordinates))
    v = rng.uniform(-0.6, 0.6, (2, model.num_velocities))
    q[0, -model.num_internal_dofs :] = 0
    if floating and not model.is_planar:
        q[:, :4] /= np.linalg.norm(q[:, :4], axis=1, keepdims=True)
    # Exercise the zero-angle convention and rotations beyond a full turn.
    if model.is_planar:
        if floating:
            q[0, 0] = 0.0
        q[1, 0] += 7.0
    points = np.array([0.0, 0.073, 0.12, 0.19, float(model.length)])
    rod = WarpEvaluator(model, device=device, batch_size=2)
    dyn = rod.dynamics()
    kin = rod.kinematics(material_points=points)
    assert rod.supports_recording and dyn.supports_recording and kin.supports_recording
    inputs = [
        wp.array(x, dtype=wp.float64, device=device, requires_grad=True) for x in (q, v)
    ]
    with wp.Tape() as tape:
        terms = dyn.record(*inputs, retain_kinematics=True)
        samples = kin.record_from(terms)
    outputs = (terms.inertia, terms.bias, terms.gravity, *samples)
    if family in ("gvs", "planar_gvs"):
        mask = rod._cell_grid.operands.link_constant_strain
        np.testing.assert_array_equal(
            np.asarray(mask), np.isin(np.arange(model.num_segments), constant_segments)
        )
    seeds = tuple(rng.normal(size=x.shape) for x in outputs)
    cotangents = {
        x: wp.array(seed, dtype=wp.float64, device=device)
        for x, seed in zip(outputs, seeds, strict=True)
    }
    tape.backward(grads=cotangents)

    def values(qi, vi):
        """Evaluate the JAX reference at a single state.

        Args:
            qi: Generalized configuration.
            vi: Generalized velocity.

        Returns:
            Inertia, bias, gravity, sample poses and inertial Jacobians.
        """
        terms = jax_dynamics_terms(model, qi, vi)
        samples = jax_material_samples(model, qi, points)
        if family == "planar_pcs" and floating:
            # The floating JAX pose extracts a principal angle from a rotation.
            # Integrate curvature for the continuous angle and its derivative
            # at zero and across complete turns, as in dense planar recordings.
            _, internal = model.split_configuration(qi)
            curvature = model.strain(internal).reshape(-1, 3)[:, 0]
            starts = jnp.cumsum(model.L) - model.L
            lengths = jnp.clip(jnp.asarray(points)[:, None] - starts, 0, model.L)
            angles = qi[0] + lengths @ curvature
            samples = (samples[0].at[:, 0].set(angles), samples[1])
        return (*terms, *samples)

    @jax.jit
    def reference(q, v, seeds):
        """Apply the JAX pullback to the same seeds as the Warp tape.

        Args:
            q: Batch of generalized configurations.
            v: Batch of generalized velocities.
            seeds: Cotangents for the five output arrays in evaluation order.

        Returns:
            Batched outputs and gradients with respect to q and v.
        """
        result, pullback = jax.vjp(jax.vmap(values), q, v)
        return result, pullback(seeds)

    expected, grads = reference(q, v, seeds)
    for actual, want in zip(outputs, expected, strict=True):
        assert_allclose(actual.numpy(), want, rtol=2e-8, atol=2e-9)
    for x, want in zip(inputs, grads, strict=True):
        assert_allclose(x.grad.numpy(), want, rtol=2e-8, atol=2e-9)

    graph = RecordedGraph(tape, grads=cotangents)
    for sign in (1.0, -1.0):
        for seed, cotangent in zip(seeds, cotangents.values(), strict=True):
            cotangent.assign(sign * seed)
        graph.launch()
        for x, want in zip(inputs, grads, strict=True):
            assert_allclose(x.grad.numpy(), sign * want, rtol=2e-8, atol=2e-9)


def test_planar_gvs_reverse_dynamics(planar_gvs_model, native_warp_device):
    """Compare both recorded graphs to JAX, including multiple adjoint seeds.

    Args:
        planar_gvs_model: Planar GVS rod with a fixed or floating base.
        native_warp_device: CPU or CUDA device under test.

    Returns:
        None. Checks the configuration and velocity gradients.
    """
    device = native_warp_device
    rod = WarpEvaluator(planar_gvs_model, device=device)
    assert rod.supports_recording
    q, v, _, db, dg, _ = planar_gvs_inputs(planar_gvs_model, device, worlds=1)
    d = rod.dynamics()
    pull = d.prepare_vjp(directions=2)
    weights = wp.array(np.einsum("bi,bj->bij", db.numpy(), dg.numpy()), device=device)
    x, y = (jnp.asarray(z.numpy()[0]) for z in (q, v))
    with custom_jvp_mode(False):
        _, reverse = jax.vjp(
            lambda a, b: jax_dynamics_terms(planar_gvs_model, a, b), x, y
        )
    for seed in (None, weights, None):
        dm = np.zeros_like(weights.numpy()) if seed is None else weights.numpy()
        expected = jax.vmap(reverse)((dm, db.numpy(), dg.numpy()))
        actual = pull(q, v, inertia=seed, bias=db, gravity=dg)
        for got, ref in zip(actual, expected, strict=True):
            assert_allclose(got.numpy(), ref, rtol=2e-8, atol=1e-9)


def test_planar_gvs_reverse_samples(planar_gvs_model, native_warp_device):
    """Reuse the recorded nodes for a loss on poses and Jacobians.

    Args:
        planar_gvs_model: Planar GVS rod with a fixed or floating base.
        native_warp_device: CPU or CUDA device under test.

    Returns:
        None. Compares the configuration gradient with JAX.
    """
    device = native_warp_device
    points = np.array([0.07, 0.28, 0.44, float(planar_gvs_model.length)])
    rod = WarpEvaluator(planar_gvs_model, device=device)
    q, v, *_ = planar_gvs_inputs(planar_gvs_model, device, worlds=1)
    q.requires_grad = True
    kin = rod.kinematics(material_points=points)

    def loss(x):
        """Contract sampled values with the two test seeds.

        Args:
            x: Configuration of one rod.

        Returns:
            Scalar objective for the JAX gradient.
        """
        pose, jac = jax_material_samples(planar_gvs_model, x, points)
        return pose.sum() + jac.sum()

    expected = jax.grad(loss)(jnp.asarray(q.numpy()[0]))
    for retain in (True, False):
        with wp.Tape() as tape:
            if retain:
                terms = rod.dynamics().evaluate(q, v, retain_kinematics=True)
                out = kin.record_from(terms)
            else:
                out = kin.evaluate(q)
        tape.backward(grads={a: wp.ones_like(a, requires_grad=False) for a in out})
        assert_allclose(q.grad.numpy()[0], expected, rtol=2e-8, atol=1e-9)
        tape.zero()

    for index, field in enumerate(("pose", "jacobian")):
        selected = rod.kinematics(material_points=points, outputs=field)
        with wp.Tape():
            sample = selected.evaluate(q)
        assert sample[1 - index] is None
        assert_allclose(sample[index].numpy(), out[index].numpy(), atol=1e-10)

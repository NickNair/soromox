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

from soromox.execution.warp import WarpEvaluator
from soromox.execution.warp.common.recorded import RecordedGraph


@pytest.mark.parametrize(
    "factory, constant_segments",
    [
        ("make_planar_pcs_model", ()),
        ("make_pcs_model", ()),
        ("make_gvs_model", ()),
        pytest.param("make_gvs_model", (0, 1), id="gvs-constant"),
        pytest.param("make_gvs_model", (0,), id="gvs-mixed"),
    ],
)
@pytest.mark.parametrize("floating", [False, True])
def test_recorded_state(
    request, factory, constant_segments, floating, native_warp_device
):
    """Compare Warp and JAX with identical cotangents on all five outputs.

    Args:
        request: Fixture resolver.
        factory: Model factory name.
        constant_segments: GVS links with order zero on every active row.
        floating: Include base coordinates and velocities.
        native_warp_device: CPU or CUDA device for the Warp evaluation.

    Returns:
        None. Checks the full configuration and velocity gradients of both rows.
    """
    make = request.getfixturevalue(factory)
    if factory == "make_gvs_model":
        model = make("jax", floating_base=floating, constant_segments=constant_segments)
    else:
        model = make("jax")
        if floating:
            model = type(model)(model.params, floating_base=True)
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
    dyn = rod.prepare_dynamics_terms()
    kin = rod.prepare_kinematics(material_points=points)
    assert rod.supports_recording and dyn.supports_recording and kin.supports_recording
    inputs = [
        wp.array(x, dtype=wp.float64, device=device, requires_grad=True) for x in (q, v)
    ]
    with wp.Tape() as tape:
        terms = dyn.record(*inputs, retain_kinematics=True)
        samples = kin.record_from(terms)
    outputs = (terms.inertia, terms.bias, terms.gravity, *samples)
    if factory == "make_gvs_model":
        mask = rod._recorders[0].arrays["link_constant_strain"]
        np.testing.assert_array_equal(
            mask.numpy(), np.isin(np.arange(model.num_segments), constant_segments)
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
        terms = model.dynamics_terms(qi, vi, backend="jax")
        samples = model.forward_kinematics_and_jacobian_inertialframe_abscissa_batched(
            qi, jnp.asarray(points), backend="jax"
        )
        if model.is_planar and floating:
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

"""Check recorded GVS dynamics, kinematics and material gradients against JAX and finite differences."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import warp as wp
from numpy.testing import assert_allclose

from soromox.execution.warp import RodDesignParameters
from soromox.execution.warp.gvs import (
    GVSFloatingOperands,
    GVSOperands,
)
from soromox.execution.warp.gvs import recording as gvs_recording
from soromox.execution.warp.recording.dynamics import RecordedDynamicsBatch
from soromox.execution.warp.recording.kinematics import RecordedKinematicsBatch


def _check_gradients(tape, outputs, variables, evaluate, rng, *, rtol, atol):
    """Compare a seeded Warp backward pass with centered directional differences.

    Args:
        tape: Warp tape holding the evaluation to differentiate.
        outputs: Recorded arrays to seed in the reverse pass.
        variables: Inputs to perturb independently along random directions.
        evaluate: Callable that recomputes the outputs using the current inputs.
        rng: Generator for the seeds and perturbation directions.
        rtol: Relative tolerance for directional derivatives.
        atol: Absolute tolerance near zero derivatives.

    Returns:
        None. Checks each seeded directional derivative against a centered difference.
    """
    seeds = [rng.normal(size=output.shape) for output in outputs]
    tape.backward(
        grads={
            output: wp.array(seed, dtype=wp.float64, device=output.device)
            for output, seed in zip(outputs, seeds, strict=True)
        }
    )
    for variable in variables:
        original = variable.numpy().copy()
        direction = rng.normal(size=original.shape)
        analytical = np.sum(variable.grad.numpy() * direction)
        values = []
        try:
            for sign in (1, -1):
                variable.assign(original + sign * 1e-6 * direction)
                values.append(
                    sum(
                        np.sum(output.numpy() * seed)
                        for output, seed in zip(evaluate(), seeds, strict=True)
                    )
                )
        finally:
            variable.assign(original)
        assert_allclose(
            analytical, (values[0] - values[1]) / 2e-6, rtol=rtol, atol=atol
        )


@pytest.mark.parametrize("floating", [False, True])
@pytest.mark.parametrize("full", [False, True])
def test_dynamics_native_gradients(make_gvs_model, floating, full, native_gvs_device):
    """Check dynamics values and native adjoints across repeated evaluations.

    Args:
        make_gvs_model (Callable): Fixture constructing a general-joint GVS model.
        floating (bool): Whether to include a spatial floating base.
        full (bool): Whether to use full rather than diagonal sectional inertia.
        native_gvs_device: Warp device active for this GVS evaluation.

    Returns:
        result (None): Asserts JAX value parity and directional finite-difference gradients.
    """
    model = make_gvs_model("jax", floating_base=floating)
    if full:
        model = model.update_link_params(
            sectional_inertia=model.inner_mass_matrices[:, 0]
        )
    device = native_gvs_device
    evaluator = gvs_recording.dynamics(model, device)
    rng = np.random.default_rng(42)
    q = rng.uniform(-0.03, 0.03, model.num_coordinates)
    if floating:
        q[:4] = [0.1, -0.2, 0.05, 1.0]
        q[:4] /= np.linalg.norm(q[:4])
        if full:
            # Exercise normalization and its derivative away from unit length.
            q[:4] *= 1.7
    v = rng.uniform(-0.1, 0.1, model.num_velocities)
    inputs = [
        wp.array(x[None], dtype=wp.float64, device=device, requires_grad=True)
        for x in (q, v)
    ]
    with wp.Tape() as tape:
        outputs = evaluator.evaluate(*inputs)
        # A second evaluation on the same Tape must preserve the first call's
        # intermediates, including when its own outputs receive no seed.
        evaluator.evaluate(
            wp.array((0.9 * q)[None], dtype=wp.float64, device=device),
            wp.array((1.3 * v)[None], dtype=wp.float64, device=device),
        )
    expected = model.dynamics_terms(jnp.asarray(q), jnp.asarray(v), backend="jax")
    for actual, reference in zip(outputs, expected, strict=True):
        assert_allclose(actual.numpy()[0], reference, rtol=2e-8, atol=2e-10)
    primal = [a.numpy().copy() for a in outputs]
    _check_gradients(
        tape,
        outputs,
        inputs,
        lambda: evaluator.evaluate(*inputs),
        rng,
        rtol=2e-5,
        atol=2e-8,
    )
    for value, output in zip(primal, outputs, strict=True):
        np.testing.assert_array_equal(output.numpy(), value)
    if floating:
        # Scaling the quaternion leaves the base orientation unchanged.
        assert_allclose(inputs[0].grad.numpy()[0, :4] @ q[:4], 0.0, atol=1e-10)


def test_full_inertia_projection_gradients(make_gvs_model, native_gvs_device):
    """Check independent sectional and tip inertia derivatives with a nonsymmetric seed.

    Args:
        make_gvs_model: Factory for the GVS model and its backend configuration.
        native_gvs_device: Warp device active for this GVS evaluation.

    Returns:
        None.
    """
    model = make_gvs_model("jax", floating_base=True)
    model = model.update_link_params(
        sectional_inertia=model.inner_mass_matrices,
        tip_inertia=jnp.tile(jnp.eye(6) * 0.01, (model.num_segments, 1, 1)),
    )
    device = native_gvs_device
    design = RodDesignParameters(
        model, device=device, young_modulus=2.5e5, shear_modulus=9e4
    )
    evaluator = gvs_recording.dynamics(model, device)
    batch = RecordedDynamicsBatch([evaluator], retain_kinematics=True)
    rng = np.random.default_rng(71)
    q = rng.uniform(-0.1, 0.1, (1, model.num_coordinates))
    q[0, :4] = [0.1, 0.2, -0.1, 1.0]
    q = wp.array(q, dtype=wp.float64, device=device)
    v = wp.zeros((1, model.num_velocities), dtype=wp.float64, device=device)
    with wp.Tape() as tape:
        prepared = design.prepare()
        inertia, _, _, jac, _, _ = batch.evaluate([q], [v], parameters=[prepared])[0]
    seed = rng.normal(size=inertia.shape)
    tape.backward(grads={inertia: wp.array(seed, dtype=wp.float64, device=device)})

    # Each mass point contributes J.T @ I @ J. Drop the root and each joint
    # from the node history to recover the quadrature points and segment tips.
    nodes = jac.numpy()[1:].reshape(model.num_segments, -1, 6, model.num_velocities)
    J = nodes[:, 1:]
    expected = J @ seed[0] @ J.swapaxes(-1, -2)
    weights = prepared.integration_weights.numpy()
    assert_allclose(
        design.sectional_inertia.grad.numpy(),
        expected[:, :-1] * weights[..., None, None],
        rtol=1e-9,
        atol=1e-11,
    )
    assert_allclose(
        design.tip_inertia.grad.numpy(), expected[:, -1], rtol=1e-9, atol=1e-11
    )


@pytest.mark.parametrize("floating", [False, True])
@pytest.mark.parametrize("strain", ["linear", "mixed"])
@pytest.mark.parametrize("rest", [False, True])
def test_recorded_samples(make_gvs_model, floating, strain, rest, native_gvs_device):
    """Check sampled values and derivatives of state and segment lengths.

    Args:
        make_gvs_model: Factory for general-joint, multi-segment rods.
        floating: Whether the model includes a spatial floating base.
        strain: Linear basis or nonlinear native strain field.
        rest: Whether to evaluate zero internal deformation.
        native_gvs_device: Warp device active for this GVS evaluation.

    Returns:
        None. Asserts JAX value parity and centered finite-difference gradients.
    """
    model = make_gvs_model("jax", floating_base=floating, strain=strain)
    device = native_gvs_device
    rng = np.random.default_rng(27)
    coordinates = (
        np.zeros(model.num_coordinates)
        if rest
        else rng.uniform(-0.025, 0.025, model.num_coordinates)
    )
    if floating:
        coordinates[:4] = [0.1, -0.05, 0.08, 1.0]
        coordinates[:4] /= np.linalg.norm(coordinates[:4])
    q = wp.array(coordinates[None], dtype=wp.float64, device=device, requires_grad=True)
    v = wp.zeros((1, model.num_velocities), dtype=wp.float64, device=device)
    evaluator = gvs_recording.dynamics(model, device)
    batch = RecordedDynamicsBatch([evaluator], retain_kinematics=True)
    lengths = np.asarray(model.segment_lengths)
    samples = np.array(
        [lengths.sum(), 0.37 * lengths.sum(), lengths[0], 0.0, 0.81 * lengths.sum()]
    )
    kinematics = gvs_recording.kinematics(model, samples, evaluator)
    parameters = RodDesignParameters(
        model,
        device=device,
        young_modulus=2.5e5,
        shear_modulus=9e4,
        material_damping=0.02,
    )

    def evaluate():
        """Evaluate material samples with current physical leaves.

        Returns:
            Pose and inertial Jacobian arrays for all samples.
        """
        prepared = parameters.prepare()
        terms = batch.evaluate([q], [v], parameters=[prepared])[0]
        return kinematics.evaluate(q, terms[3:], parameters=prepared)

    with wp.Tape() as tape:
        outputs = evaluate()
    reference = jax.vmap(
        lambda s: model.forward_kinematics_and_jacobian_inertialframe(
            jnp.asarray(coordinates), s, backend="jax"
        )
    )(jnp.asarray(samples))
    for actual, expected in zip(outputs, reference, strict=True):
        assert_allclose(actual.numpy()[0], expected, rtol=3e-8, atol=2e-9)
    _check_gradients(
        tape, outputs, (q, parameters.length), evaluate, rng, rtol=3e-5, atol=2e-7
    )


@pytest.mark.parametrize("shared", [False, True])
def test_heterogeneous_recorded_samples(make_gvs_model, shared, native_gvs_device):
    """Check packed histories and shared or independent geometry gradients.

    Args:
        make_gvs_model: Factory for general-joint models with native strain fields.
        shared: Reuse physical leaves for repeated instances of each model.
        native_gvs_device: Warp device active for this GVS evaluation.

    Returns:
        None. Verifies sample values, heterogeneous layouts, and state/length VJPs.
    """
    device = native_gvs_device
    models = [
        make_gvs_model("jax", constant_segments=(0,)),
        make_gvs_model("jax", floating_base=True, strain="mixed"),
    ]
    models = models + models
    evaluators, kinematics, parameters, q, v = [], [], [], [], []
    rng = np.random.default_rng(57)
    for i, model in enumerate(models):
        coordinates = rng.uniform(-0.02, 0.02, model.num_coordinates)
        if model.floating_base:
            coordinates[:4] = [0.1, -0.05, 0.02, 1.0]
            coordinates[:4] /= np.linalg.norm(coordinates[:4])
        q.append(
            wp.array(
                coordinates[None], dtype=wp.float64, device=device, requires_grad=True
            )
        )
        v.append(wp.zeros((1, model.num_velocities), dtype=wp.float64, device=device))
        evaluator = gvs_recording.dynamics(model, device)
        evaluators.append(evaluator)
        samples = np.asarray(model.segment_lengths).sum() * np.linspace(0.0, 1.0, i + 2)
        kinematics.append(gvs_recording.kinematics(model, samples, evaluator))
        parameters.append(
            parameters[i - 2]
            if shared and i >= 2
            else RodDesignParameters(
                model,
                device=device,
                young_modulus=2.5e5,
                shear_modulus=9e4,
                material_damping=0.02,
            )
        )
    dynamics = RecordedDynamicsBatch(evaluators, retain_kinematics=True)
    batch = RecordedKinematicsBatch(kinematics)

    def evaluate(coordinates):
        """Evaluate kinematics with current parameter ownership.

        Args:
            coordinates: Per-rod generalized configurations.

        Returns:
            Flattened pose and Jacobian arrays for all rod instances.
        """
        prepared = [p.prepare() for p in parameters]
        terms = dynamics.evaluate(coordinates, v, parameters=prepared)
        return [
            a
            for row in batch.evaluate(
                coordinates, [t[3:] for t in terms], parameters=prepared
            )
            for a in row
        ]

    with wp.Tape() as tape:
        outputs = evaluate(q)
        originals = [a.numpy().copy() for a in outputs]
        # A second evaluation must neither overwrite the first nor reuse its adjoints.
        other = [wp.array(a.numpy() * 0.9, dtype=wp.float64, device=device) for a in q]
        evaluate(other)
    for a, expected in zip(outputs, originals, strict=True):
        np.testing.assert_array_equal(a.numpy(), expected)
    physical = parameters[:2] if shared else parameters
    _check_gradients(
        tape,
        outputs,
        [*q, *(p.length for p in physical)],
        lambda: evaluate(q),
        rng,
        rtol=4e-5,
        atol=5e-7,
    )


@pytest.mark.parametrize(
    "strain,full",
    [
        ("linear", False),
        ("sigmoid", False),
        ("gaussian", False),
        ("mixed", False),
        ("mixed", True),
    ],
)
@pytest.mark.parametrize("floating", [False, True])
def test_native_strain_dynamics_and_recorded_gradients(
    make_gvs_model, strain, floating, full, native_gvs_device
):
    """Shared native dynamics cover fields, floating bases and retained evaluations.

    Args:
        make_gvs_model: Factory for the GVS model and its backend configuration.
        strain: Strain parameterization used to build the model.
        floating: Whether to include the six base velocities.
        full: Whether to supply full sectional inertia matrices.
        native_gvs_device: Warp device active for this GVS evaluation.

    Returns:
        None.
    """

    from soromox.execution.warp.gvs.executor import execute_dynamics_terms

    model = make_gvs_model("jax", floating_base=floating, strain=strain)
    if full:
        model = model.update_link_params(
            sectional_inertia=model.inner_mass_matrices[:, 0]
        )
    q = jnp.linspace(-0.12, 0.31, model.num_coordinates)
    if floating:
        q = model.normalize_configuration(
            q.at[:7].set(jnp.array([1.0, 0.02, -0.03, 0.04, 0.1, 0.2, 0.3]))
        )
    v = jnp.linspace(0.08, -0.06, model.num_velocities)
    operands = (GVSFloatingOperands if floating else GVSOperands).from_model(
        model, block_dim=1
    )
    expected = model.dynamics_terms(q, v, backend="jax")
    actual = execute_dynamics_terms(operands, q[None], v[None])
    for a, e in zip(actual, expected, strict=True):
        assert_allclose(a[0], e, rtol=3e-8, atol=3e-9)
    runner = gvs_recording.dynamics(model, native_gvs_device)
    # A CPU work item computes the full cell, including wide sums of fields.
    if native_gvs_device.is_cpu:
        assert runner.cell_lanes == 1
    qw = wp.array(np.asarray(q)[None], dtype=wp.float64, requires_grad=True)
    vw = wp.array(np.asarray(v)[None], dtype=wp.float64, requires_grad=True)
    with wp.Tape() as tape:
        result = runner.evaluate(qw, vw)
        runner.evaluate(
            qw, vw
        )  # A second evaluation must not overwrite retained state.
    for a, e in zip(result, expected, strict=True):
        assert_allclose(a.numpy()[0], e, rtol=3e-8, atol=3e-9)
    rng = np.random.default_rng(917)
    seeds = [rng.normal(size=a.shape) for a in result]
    assert all(a.device == native_gvs_device for a in result)
    tape.backward(
        grads={
            a: wp.array(seed, dtype=wp.float64, device=native_gvs_device)
            for a, seed in zip(result, seeds, strict=True)
        }
    )

    def objective(x, v):
        """Contract the JAX dynamics terms with the recorded output seeds.

        Args:
            x: Generalized configuration at which to evaluate the loss.
            v: Generalized velocity at which to evaluate the loss.

        Returns:
            Scalar loss for the configuration and velocity gradients.
        """
        return sum(
            jnp.vdot(a, seed[0])
            for a, seed in zip(
                model.dynamics_terms(x, v, backend="jax"), seeds, strict=True
            )
        )

    dq, dv = jax.grad(objective, argnums=(0, 1))(q, v)
    assert_allclose(qw.grad.numpy()[0], dq, rtol=3e-7, atol=3e-8)
    assert_allclose(vw.grad.numpy()[0], dv, rtol=3e-7, atol=3e-8)
    direction_q = rng.normal(size=q.shape)
    direction_v = rng.normal(size=v.shape)
    derivative = dq @ direction_q + dv @ direction_v
    for h in (2e-5, 1e-5):
        finite = (
            objective(q + h * direction_q, v + h * direction_v)
            - objective(q - h * direction_q, v - h * direction_v)
        ) / (2 * h)
        assert_allclose(derivative, finite, rtol=2e-5, atol=2e-7)


@pytest.mark.parametrize("strain", ["sigmoid", "gaussian", "mixed"])
def test_native_sectional_material(make_gvs_model, strain, native_gvs_device):
    """Energy, elastic force, damping and their adjoints use the same sampler.

    Args:
        make_gvs_model: Factory for the GVS model and its backend configuration.
        strain: Strain parameterization used to build the model.
        native_gvs_device: Warp device active for this GVS evaluation.

    Returns:
        None.
    """

    from soromox.execution.warp.gvs.material import (
        DifferentiableGVSMaterial,
        GVSMaterialOperands,
        execute_material_response,
    )
    from soromox.systems.gvs._constitutive import material_response

    model = make_gvs_model("jax", strain=strain)
    q = jnp.linspace(-0.2, 0.4, model.num_coordinates)
    operands = GVSMaterialOperands.from_model(model)
    assert operands.elastic is model.sectional_elastic
    assert operands.viscous is model.sectional_viscous
    actual = execute_material_response(operands, q_internal=q[None])
    expected = [
        material_response(model, q, kind=k) for k in ("energy", "force", "damping")
    ]
    for a, e in zip(actual, expected, strict=True):
        assert_allclose(a[0], e, rtol=2e-10, atol=1e-10)
    runner = DifferentiableGVSMaterial(operands, device=native_gvs_device)
    qw = wp.array(np.asarray(q)[None], dtype=wp.float64, requires_grad=True)
    with wp.Tape() as tape:
        result = runner.evaluate(q_internal=qw)
    tape.backward(grads={a: wp.ones_like(a) for a in result})
    expected_grad = jax.grad(
        lambda x: sum(
            jnp.sum(material_response(model, x, kind=k))
            for k in ("energy", "force", "damping")
        )
    )(q)
    assert_allclose(qw.grad.numpy()[0], expected_grad, rtol=2e-9, atol=1e-9)


@pytest.mark.parametrize("strain", ["sigmoid", "mixed"])
def test_recorded_gvs_cuda_graph_updates_state_and_fields(make_gvs_model, strain):
    """Replay reads updated numeric leaves at stable device addresses.

    Args:
        make_gvs_model: Factory for the GVS model and its backend configuration.
        strain: Strain parameterization used to build the model.

    Returns:
        None.
    """
    if not wp.is_cuda_available():
        pytest.skip("CUDA graph replay requires a CUDA device.")

    from soromox.execution.warp.common.recorded import RecordedGraph

    model = make_gvs_model("jax", strain=strain)
    runner = gvs_recording.dynamics(model, "cuda:0")
    q = np.linspace(-0.12, 0.31, model.num_coordinates)[None]
    v = 0.1 * q
    qw, vw = [
        wp.array(a, dtype=wp.float64, device="cuda:0", requires_grad=True)
        for a in (q, v)
    ]
    with wp.Tape() as tape:
        outputs = runner.evaluate(qw, vw)
    graph = RecordedGraph(tape, grads={a: wp.ones_like(a) for a in outputs})
    for scale in (1.0, 0.8, 1.1):
        qw.assign(scale * q)
        # Retain the dense mixing pattern while changing numeric field weights.
        runner.strain.weights.assign(
            scale * np.asarray(runner.operands.strain_parameterization.weights)
        )
        graph.launch()
        actual_values = [a.numpy().copy() for a in outputs]
        actual_gradient = qw.grad.numpy().copy()
        tape.zero()
        with wp.Tape() as fresh:
            reference = runner.evaluate(qw, vw)
        fresh.backward(grads={a: wp.ones_like(a) for a in reference})
        for a, b in zip(actual_values, reference, strict=True):
            assert_allclose(a, b.numpy(), rtol=3e-8, atol=3e-9)
        assert_allclose(actual_gradient, qw.grad.numpy(), rtol=3e-7, atol=3e-8)

"""Analytical PCS rules must preserve the current model and execution contracts."""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from numpy.testing import assert_allclose

from soromox.actuation import ThreadlikeActuator, ThreadlikeImpedance, ThreadlikeRouting
from soromox.actuation.core import EffortModel
from soromox.actuation.friction import ThreadlikeFriction
from soromox.autodiff import custom_jvp_mode
from soromox.systems import PCS, LinkSpec, PCSStructure, SoftRobot, _inertia_derivatives

jax.config.update("jax_enable_x64", True)


def _model(kind="standard"):
    actuators = None
    if kind == "friction":
        routing = ThreadlikeRouting.linear(
            intercept=jnp.array([[0.0, 0.01, 0.0]]),
            slope=jnp.zeros((1, 3)),
            start_segment_index=(0,),
            end_segment_index=(0,),
        )
        actuators = ThreadlikeActuator.tendons(
            routing, friction=ThreadlikeFriction.capstan(coefficient=0.3)
        )
    model = PCS.from_links(
        [
            LinkSpec.circular(
                length=0.1,
                radius=0.02,
                density=1000.0,
                young_modulus=2e3,
                shear_modulus=1e3,
                reference_strain=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            )
        ],
        structure=PCSStructure(
            num_gauss_points=3,
            strain_components=("kappa_z", "sigma_x"),
        ),
        actuators=actuators,
        floating_base=kind == "floating",
        backend="jax",
    )
    if kind == "inertia":
        model = model.update_link_params(tip_inertia=0.01 * jnp.eye(6)[None])
    return model


def _inputs(model):
    q = jnp.full((model.num_coordinates,), 0.02)
    if model.floating_base:
        q = q.at[:4].set(jnp.array([0.0, 0.0, 0.0, 1.0]))
    v = jnp.full((model.num_velocities,), 0.01)
    y = model.pack_state(q, v)
    u = jnp.full((model.num_actuators,), 0.03)
    force = jnp.full((model.num_velocities,), 0.01)
    return y, u, force


@pytest.mark.parametrize("kind", ["floating", "inertia", "friction"])
@pytest.mark.usefixtures("analytical_derivatives")
def test_extended_physics_preserves_dynamics_derivatives(kind):
    model = _model(kind)
    assert model._supports_analytical_dynamics_derivatives()
    y, u, force = _inputs(model)
    direction = jnp.linspace(-0.01, 0.02, y.size)

    def reference(state):
        return model._forward_dynamics(0.0, state, (u, force))

    def public(state):
        return model.forward_dynamics(0.0, state, (u, force))

    expected = jax.jvp(reference, (y,), (direction,))
    actual = jax.jit(lambda state: jax.jvp(public, (state,), (direction,)))(y)
    assert_allclose(actual, expected, rtol=1e-7, atol=1e-8)
    cotangent = jnp.linspace(-0.1, 0.2, y.size)
    assert_allclose(
        jax.grad(lambda state: cotangent @ public(state))(y),
        jax.grad(lambda state: cotangent @ reference(state))(y),
        rtol=1e-7,
        atol=1e-8,
    )
    assert_allclose(
        model.forward_dynamics_state_jacobian(0.0, y, (u, force)),
        jax.jacfwd(reference)(y),
        rtol=1e-7,
        atol=1e-8,
    )
    jax.clear_caches()


@pytest.mark.usefixtures("analytical_derivatives")
def test_input_and_external_tangents_skip_state_recurrence(monkeypatch):
    model = _model()
    y, u, force = _inputs(model)

    def forbidden(*args, **kwargs):
        raise AssertionError("An input tangent must not evaluate the state recurrence")

    monkeypatch.setattr(PCS, "_dynamics_terms_with_state_pushforward", forbidden)
    monkeypatch.setattr(_inertia_derivatives, "inertial_state_directions", forbidden)
    directions = (jnp.ones_like(u), jnp.ones_like(force))
    expected = jax.jvp(
        lambda control, external: model._forward_dynamics(0.0, y, (control, external)),
        (u, force),
        directions,
    )
    actual = jax.jvp(
        lambda control, external: model.forward_dynamics(0.0, y, (control, external)),
        (u, force),
        directions,
    )
    assert_allclose(actual, expected, rtol=1e-8, atol=1e-8)


def test_forward_dynamics_validates_explicit_backend():
    model = _model()
    y, u, force = _inputs(model)
    with pytest.raises(ValueError):
        model.forward_dynamics(0.0, y, (u, force), backend="invalid")


@pytest.mark.parametrize("operation", ["forward", "inverse", "terms"])
def test_unconfigured_dynamics_use_autodiff(operation, monkeypatch):
    from soromox import custom_jvp_enabled
    from soromox.systems.pcs import _derivatives

    assert custom_jvp_enabled() is False
    model = _model()
    y, u, force = _inputs(model)
    q, v = model.split_state(y)[:2]

    def forbidden(*args, **kwargs):
        raise AssertionError("default mode entered analytical dynamics composition")

    for name in ("terms_jvp", "forward_dynamics_jvp", "inverse_dynamics_jvp"):
        monkeypatch.setattr(_derivatives, name, forbidden)
    point = y if operation == "forward" else q

    def output(x, public):
        if operation == "forward":
            fn = model.forward_dynamics if public else model._forward_dynamics
            return fn(0.0, x, (u, force))
        if operation == "inverse":
            fn = model.inverse_dynamics if public else model._inverse_dynamics
            return fn(x, v, v)
        fn = model.dynamics_terms if public else model._assemble_dynamics_terms
        return fn(x, v)

    def public(x):
        return output(x, True)

    def raw(x):
        return output(x, False)

    for transform in (jax.jacfwd, jax.jacrev):
        actual, expected = (
            jax.jit(transform(public))(point),
            jax.jit(transform(raw))(point),
        )
        for a, b in zip(
            jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
        ):
            assert_allclose(a, b, rtol=1e-7, atol=1e-8)
    jax.clear_caches()


class NonlinearEffort(EffortModel):
    def effort(self, control, coordinate, velocity):
        return control**2 + coordinate + velocity**2


class NonlinearImpedance(ThreadlikeImpedance):
    def elastic_force(self, robot, q):
        return super().elastic_force(robot, q) + q**3


@pytest.mark.parametrize("kind", ["standard", "friction", "effort", "passive"])
@pytest.mark.parametrize("custom_enabled", [False, True])
def test_explicit_jacobians_follow_mode_and_component_dispatch(
    kind, custom_enabled, monkeypatch
):
    """The selected mode controls assembly for every installed force law."""
    model = _model(kind)
    if kind == "effort":
        model = eqx.tree_at(
            lambda m: m.actuators[0]._effort_model, model, NonlinearEffort()
        )
    elif kind == "passive":
        routing = ThreadlikeRouting.linear(
            intercept=jnp.array([[0.0, 0.01, 0.0]]),
            slope=jnp.zeros((1, 3)),
            start_segment_index=(0,),
            end_segment_index=(0,),
        )
        model = eqx.tree_at(
            lambda m: m.passive_elements,
            model,
            (
                NonlinearImpedance(
                    routing=routing,
                    stiffness=jnp.array([10.0]),
                    damping=jnp.array([0.1]),
                    rest_length=jnp.array([0.09]),
                ),
            ),
        )
    assert model._supports_analytical_dynamics_derivatives()
    y, u, force = _inputs(model)
    with custom_jvp_mode(False):
        expected = jax.jit(
            jax.jacfwd(
                lambda state, control, external: model._forward_dynamics(
                    0.0, state, (control, external)
                ),
                argnums=(0, 1, 2),
            )
        )(y, u, force)
    jax.clear_caches()
    calls = []
    original = PCS._inverse_dynamics_jacobian_forward_pass

    def observed(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    def forbidden(*args, **kwargs):
        raise AssertionError("Explicit Jacobians must use direct inertial assembly")

    monkeypatch.setattr(PCS, "_inverse_dynamics_jacobian_forward_pass", observed)
    if custom_enabled:
        monkeypatch.setattr(PCS, "_forward_dynamics", forbidden)
    else:
        monkeypatch.setattr(PCS, "_inertial_force_jacobians", forbidden)
    monkeypatch.setattr(PCS, "_inertial_force_state_pushforward", forbidden)
    with custom_jvp_mode(custom_enabled):
        actual = model.forward_dynamics_jacobians(0.0, y, (u, force))
        state_only = model.forward_dynamics_state_jacobian(0.0, y, (u, force))
    assert bool(calls) is custom_enabled
    for actual_block, expected_block in zip(actual, expected, strict=True):
        assert_allclose(actual_block, expected_block, rtol=1e-7, atol=1e-8)
    assert_allclose(state_only, expected[0], rtol=1e-7, atol=1e-8)
    jax.clear_caches()


@pytest.mark.parametrize("kind", ["standard", "floating", "inertia"])
def test_forward_avoids_dense_mass_and_preserves_physics(monkeypatch, kind):
    """Check primal physics and forbid dense assembly in both CPU modes.

    Args:
        monkeypatch: Pytest method patch fixture.
        kind: Physical model variant.

    Returns:
        None.
    """
    m = _model(kind)
    y, u, external = _inputs(m)
    expected = SoftRobot._dense_forward_dynamics(m, 0.0, y, (u, external))

    def forbidden(*args, **kwargs):
        """Reject dense dynamics assembly.

        Args:
            args: Unused positional inputs.
            kwargs: Unused keyword inputs.

        Returns:
            Never returns; raises an assertion failure.
        """
        raise AssertionError("CPU forward dynamics assembled dense inertia")

    for enabled in (False, True):
        with custom_jvp_mode(enabled):
            actual = eqx.filter_jit(m.forward_dynamics)(0.0, y, (u, external))
            assert_allclose(actual, expected, rtol=1e-7, atol=2e-5)
    monkeypatch.setattr(PCS, "_assemble_dynamics_terms", forbidden)
    assert_allclose(
        m._forward_dynamics_with_spatial_inertia_solver(0.0, y, (u, external)),
        expected,
        rtol=1e-7,
        atol=2e-5,
    )
    jax.clear_caches()


def test_spatial_forward_parameter_direction_matches_autodiff():
    """Preserve the model-parameter fallback through the spatial equation.

    Args:
        None.

    Returns:
        None.
    """
    model = _model()
    y, u, external = _inputs(model)

    def dynamics(density):
        """Evaluate dynamics with an updated density.

        Args:
            density: Per-link density array.

        Returns:
            Packed state derivative.
        """
        updated = model.update_link_params(density=density)
        return updated.forward_dynamics(0.0, y, (u, external))

    density = model.params.link.density
    direction = 0.01 * density
    with custom_jvp_mode(False):
        expected = jax.jvp(dynamics, (density,), (direction,))
    with custom_jvp_mode(True):
        actual = jax.jvp(dynamics, (density,), (direction,))
    for a, b in zip(actual, expected, strict=True):
        assert_allclose(a, b, rtol=1e-7, atol=2e-5)
    jax.clear_caches()

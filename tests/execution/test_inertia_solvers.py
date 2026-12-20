"""Solver selection must agree across primal, transformed, and explicit APIs."""

import jax
import jax.numpy as jnp
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from soromox import InertiaSolver, custom_jvp_mode
from soromox.execution import InertiaSolver as ExecutionInertiaSolver
from soromox.execution.inertia_solvers import dispatch_inertia_solver
from soromox.execution.transforms import _assemble_dense_forward_dynamics
from soromox.systems import (
    GVS,
    PCS,
    FixedBasisStrainParameterization,
    GVSSegment,
    JointSpec,
    LinkSpec,
    PCSStructure,
    PlanarPCS,
)

jax.config.update("jax_enable_x64", True)


@pytest.fixture(autouse=True)
def clear_trace_caches():
    """Derivative settings are captured at trace time."""
    jax.clear_caches()
    yield
    jax.clear_caches()


def model(family, solver="auto", *, backend="jax", floating=False):
    """Build a small PCS or genuinely variable-strain GVS model."""
    link = LinkSpec.circular(
        length=0.1,
        radius=0.02,
        density=1000.0,
        young_modulus=2000.0,
        shear_modulus=1000.0,
        material_damping_coefficient=0.01,
        reference_strain=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    )
    if family == "pcs":
        return PCS.from_links(
            [link],
            structure=PCSStructure(num_gauss_points=5),
            backend=backend,
            floating_base=floating,
            inertia_solver=solver,
        )
    return GVS.from_segments(
        [
            GVSSegment(
                link=link,
                joint=JointSpec(type="fixed"),
                strain_parameterization=FixedBasisStrainParameterization(
                    family="legendre", strain_components=("kappa_z", "sigma_x"), order=1
                ),
                num_gauss_points=5,
            )
        ],
        backend=backend,
        floating_base=floating,
        inertia_solver=solver,
    )


def inputs(m):
    """Produce nonzero states, controls, and external forces."""
    q = jnp.full(m.num_coordinates, 0.01)
    if m.floating_base:
        q = q.at[:4].set(jnp.array([0.0, 0.0, 0.0, 1.0]))
    y = m.pack_state(q, jnp.full(m.num_velocities, -0.02))
    return y, jnp.full(m.num_actuators, 0.003), jnp.full(m.num_velocities, 0.002)


def reference(m, y, u, force):
    """Call a named primal implementation without automatic routing."""
    spatial = m.inertia_solver == "spatial" or (
        m.inertia_solver == "auto" and jax.default_backend() == "cpu"
    )
    if spatial:
        return m._forward_dynamics_with_spatial_inertia_solver(0.0, y, (u, force))
    return _assemble_dense_forward_dynamics(
        m, 0.0, y, (u, force), backend="jax", capabilities=None
    )


@pytest.mark.parametrize("family", ["pcs", "gvs"])
@pytest.mark.parametrize("solver", ["auto", "dense", "spatial"])
@pytest.mark.parametrize("enabled", [False, True])
def test_primal_state_input_and_explicit_jacobians(family, solver, enabled):
    """Every derivative entry point follows the same solver and force convention."""
    m = model(family, solver)
    y, u, force = inputs(m)
    direction = jnp.linspace(-0.03, 0.04, y.size)
    cotangent = jnp.linspace(-0.02, 0.01, y.size)
    with custom_jvp_mode(False):
        expected = jax.jit(lambda yy: reference(m, yy, u, force))(y)
        jac = jax.jit(
            jax.jacfwd(lambda yy, uu, ff: reference(m, yy, uu, ff), argnums=(0, 1, 2))
        )(y, u, force)
    jax.clear_caches()
    with custom_jvp_mode(enabled):

        def fn(yy):
            return m.forward_dynamics(0.0, yy, (u, force), backend="jax")

        actual = jax.jit(fn)(y)
        assert_allclose(actual, expected, rtol=1e-7, atol=2e-5)
        assert_allclose(
            jax.jit(lambda yy: jax.jvp(fn, (yy,), (direction,))[1])(y),
            jac[0] @ direction,
            rtol=1e-7,
            atol=2e-5,
        )
        assert_allclose(
            jax.jit(lambda yy: jax.vjp(fn, yy)[1](cotangent)[0])(y),
            cotangent @ jac[0],
            rtol=1e-7,
            atol=2e-5,
        )
        assert_allclose(jax.jit(jax.jacfwd(fn))(y), jac[0], rtol=1e-7, atol=2e-5)
        assert_allclose(jax.jit(jax.jacrev(fn))(y), jac[0], rtol=1e-7, atol=2e-5)
        for got, want in zip(
            m.forward_dynamics_jacobians(0.0, y, (u, force)), jac, strict=True
        ):
            assert_allclose(got, want, rtol=1e-7, atol=2e-5)
        assert_allclose(
            m.forward_dynamics_state_jacobian(0.0, y, (u, force)),
            jac[0],
            rtol=1e-7,
            atol=2e-5,
        )
        q, v, _ = m.split_state(y)
        da_du, da_df = m.forward_dynamics_input_derivatives(q, u, v)
        assert_allclose(da_du, jac[1][m.num_coordinates :], rtol=1e-7, atol=2e-5)
        assert_allclose(da_df, jac[2][m.num_coordinates :], rtol=1e-7, atol=2e-5)
        # Distinct states exercise the residual-state batching rule.
        ys = jnp.stack((y, y + 1e-4))
        assert_allclose(
            jax.jit(jax.vmap(jax.jacrev(fn)))(ys),
            jax.jit(jax.vmap(jax.jacfwd(lambda yy: reference(m, yy, u, force))))(ys),
            rtol=1e-7,
            atol=2e-5,
        )


@pytest.mark.parametrize("family", ["pcs", "gvs"])
@pytest.mark.parametrize("solver", ["auto", "dense", "spatial"])
def test_parameter_fallback_and_rollout_gradient(family, solver):
    """Physical parameters retain AD through the selected solver, including rollouts."""
    m = model(family, solver)
    y, u, force = inputs(m)

    def objective(scale, initial, public):
        mm = m.update_link_params(
            density=(
                m.params._pack(m.structure).link
                if hasattr(m.params, "segments")
                else m.params.link
            ).density
            * scale
        )

        def step(state, _):
            rate = (
                mm.forward_dynamics(0.0, state, (u, force), backend="jax")
                if public
                else reference(mm, state, u, force)
            )
            return state + 1e-4 * rate, None

        final, _ = jax.lax.scan(step, initial, None, length=3)
        return jnp.mean(final**2)

    with custom_jvp_mode(False):
        expected = jax.jit(
            jax.grad(lambda s, yy: objective(s, yy, False), argnums=(0, 1))
        )(jnp.array(1.0), y)
    jax.clear_caches()
    with custom_jvp_mode(True):
        actual = jax.jit(
            jax.grad(lambda s, yy: objective(s, yy, True), argnums=(0, 1))
        )(jnp.array(1.0), y)
    for got, want in zip(actual, expected, strict=True):
        assert_allclose(got, want, rtol=1e-7, atol=2e-5)
    assert (
        m.update_link_params(
            density=(
                m.params._pack(m.structure).link
                if hasattr(m.params, "segments")
                else m.params.link
            ).density
            * 1.1
        ).inertia_solver
        == solver
    )


@pytest.mark.parametrize("family", ["pcs", "gvs"])
@pytest.mark.parametrize("solver", ["dense", "spatial"])
def test_explicit_choice_does_not_trace_other_primal(monkeypatch, family, solver):
    """An explicit choice bypasses the other algorithm, even under jit."""
    m = model(family, solver, floating=True)
    y, u, force = inputs(m)
    expected = reference(m, y, u, force)

    def forbidden(*args, **kwargs):
        raise AssertionError("Unselected solver was traced")

    if solver == "dense":
        monkeypatch.setattr(
            type(m), "_forward_dynamics_with_spatial_inertia_solver", forbidden
        )
        monkeypatch.setattr(type(m), "_prepare_spatial_inertia_solver", forbidden)
    else:
        monkeypatch.setattr(type(m), "_assemble_dynamics_terms", forbidden)
    with custom_jvp_mode(False):
        assert_allclose(
            jax.jit(lambda yy: m.forward_dynamics(0.0, yy, (u, force)))(y),
            expected,
            rtol=1e-7,
            atol=2e-5,
        )


@pytest.mark.parametrize("family", ["pcs", "gvs"])
def test_static_selection_errors_and_capability_independence(monkeypatch, family):
    """Validate settings without tying solver support to analytical AD support."""
    assert InertiaSolver is ExecutionInertiaSolver
    m = model(family)
    assert m.inertia_solver == "auto"
    changed = m.with_inertia_solver("dense")
    assert m.inertia_solver == "auto" and changed.inertia_solver == "dense"
    for invalid in (None, "bad", 1):
        with pytest.raises(ValueError, match="inertia_solver"):
            model(family, invalid)
        with pytest.raises(ValueError, match="inertia_solver"):
            m.with_inertia_solver(invalid)
    with pytest.raises(ValueError, match="backend"):
        model(family, "spatial", backend="warp")
    spatial = m.with_inertia_solver("spatial")
    y, u, force = inputs(spatial)
    with pytest.raises(ValueError, match="backend"):
        spatial.forward_dynamics(0.0, y, (u, force), backend="warp")
    monkeypatch.setattr(
        type(m), "_supports_analytical_inertia_derivatives", lambda self: False
    )
    assert spatial._supports_spatial_inertia_solver()
    with custom_jvp_mode(True):
        actual = jax.jit(
            jax.jacfwd(lambda yy: spatial.forward_dynamics(0.0, yy, (u, force)))
        )(y)
        expected = jax.jit(jax.jacfwd(lambda yy: reference(spatial, yy, u, force)))(y)
        assert_allclose(actual, expected, rtol=1e-7, atol=2e-5)


@pytest.mark.parametrize("family", ["pcs", "gvs"])
def test_auto_device_policy_and_inherited_equations(family):
    """Auto uses spatial on CPU and dense elsewhere; subclasses stay dense."""
    m = model(family)
    actual = jax.jit(
        lambda x: dispatch_inertia_solver(m, lambda x: x + 1, lambda x: x + 2, x)
    )(jnp.array(0.0))
    assert_array_equal(actual, 2.0 if jax.default_backend() == "cpu" else 1.0)
    cls = type(m)

    class Inherited(cls):
        pass

    subclass = Inherited(
        params=m.params,
        backend="jax",
        structure=m.structure if family == "gvs" else None,
    )
    assert_array_equal(dispatch_inertia_solver(subclass, lambda: 1, lambda: 2), 1)
    y, u, force = inputs(subclass)
    if family == "gvs":
        spatial = subclass.with_inertia_solver("spatial")
        assert_allclose(
            spatial.forward_dynamics(0.0, y, (u, force)),
            reference(subclass.with_inertia_solver("dense"), y, u, force),
            rtol=1e-7,
            atol=2e-5,
        )
    else:
        with pytest.raises(ValueError, match="unsupported"):
            subclass.with_inertia_solver("spatial")
    with custom_jvp_mode(True):
        assert_allclose(
            jax.jit(lambda yy: subclass.forward_dynamics(0.0, yy, (u, force)))(y),
            reference(subclass.with_inertia_solver("dense"), y, u, force),
            rtol=1e-7,
            atol=2e-5,
        )


def test_planar_pcs_preserves_dense_fallback():
    """The shared configuration leaves unsupported model families on dense AD."""
    link = LinkSpec.circular(
        length=0.1,
        radius=0.02,
        density=1000.0,
        young_modulus=2000.0,
        shear_modulus=1000.0,
        reference_strain=[0.0, 1.0, 0.0],
    )
    m = PlanarPCS.from_links([link], backend="jax")
    dense = m.with_inertia_solver("dense")
    y, u, force = inputs(m)
    with custom_jvp_mode(True):
        for candidate in (m, dense):
            actual = jax.jit(
                jax.jacfwd(
                    lambda yy, candidate=candidate: candidate.forward_dynamics(
                        0.0, yy, (u, force)
                    )
                )
            )(y)
            expected = jax.jit(jax.jacfwd(lambda yy: reference(dense, yy, u, force)))(y)
            assert_allclose(actual, expected, rtol=1e-7, atol=2e-5)
    with pytest.raises(ValueError, match="unsupported"):
        m.with_inertia_solver("spatial")
    with pytest.raises(ValueError, match="unsupported"):
        PlanarPCS.from_links([link], inertia_solver="spatial")

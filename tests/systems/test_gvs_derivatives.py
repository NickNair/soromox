"""Analytical GVS dynamics must agree with independent primal differentiation."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gvs_strain_cases import STRAIN_EDGE_CASES, strain_sample_points
from numpy.testing import assert_allclose

from soromox import custom_jvp_mode
from soromox.actuation import ThreadlikeActuator, ThreadlikeImpedance, ThreadlikeRouting
from soromox.systems import (
    GVS,
    PCS,
    FixedBasisStrainParameterization,
    GaussianPulseStrainParameterization,
    GVSSegment,
    IsotropicMaterial,
    JointSpec,
    LinearProfile,
    LinkSpec,
    PCSStructure,
    SigmoidStrainParameterization,
    SoftRobot,
    StrainParameterization,
    SumStrainParameterization,
    _dynamics,
    _inertia_derivatives,
)
from soromox.systems.components.inertia import spatial_inertia
from soromox.systems.gvs import _dynamics as gvs_dynamics
from soromox.systems.gvs import _magnus, _sampling, construction
from soromox.systems.gvs import core as gvs_core
from soromox.utils.lie_algebra import se3

jax.config.update("jax_enable_x64", True)


def _model(kind="variable", *, scaled=False, fixed_joint=False):
    """Construct the GVS model used by derivative regression checks.

    Args:
        kind: Model variant selecting joint, basis, inertia, or actuation features.
        scaled: Whether rotational basis values are scaled by segment length.
        fixed_joint: Whether to use a fixed root joint, avoiding redundant floating-base
            DOFs.

    Returns:
        Configured GVS model for the requested test variant.
    """
    segments = [
        GVSSegment(
            link=LinkSpec.circular(
                length=0.2,
                radius=LinearProfile(0.02, 0.016),
                density=1000.0,
                young_modulus=2e3,
                shear_modulus=1e3,
                material_damping_coefficient=0.01,
                reference_strain=[0.1, -0.05, 0.03, 1.0, 0.02, 0.0],
            ),
            joint=JointSpec(type="fixed") if fixed_joint else JointSpec.spherical(),
            strain_parameterization=FixedBasisStrainParameterization(
                family="legendre",
                strain_components=("kappa_y", "kappa_z", "sigma_x"),
                order=(
                    1,
                    1,
                    0,
                ),
            ),
            num_gauss_points=5,
        )
    ]
    if kind == "heterogeneous":
        segments.append(
            GVSSegment(
                link=LinkSpec.rectangular(
                    length=0.13,
                    height=0.025,
                    width=0.018,
                    density=950.0,
                    young_modulus=2e3,
                    shear_modulus=1e3,
                    material_damping_coefficient=0.02,
                    reference_strain=[0.0, 0.1, 0.0, 1.0, 0.0, 0.0],
                ),
                joint=JointSpec.prismatic(axis="x"),
                strain_parameterization=FixedBasisStrainParameterization(
                    family="monomial", strain_components=("kappa_x", "sigma_y"), order=1
                ),
                num_gauss_points=6,
            )
        )
    components = {}
    if kind == "threadlike":
        routing = ThreadlikeRouting.linear(
            intercept=jnp.array([[0.0, 0.01, 0.0], [0.0, -0.01, 0.0]]),
            slope=jnp.zeros((2, 3)),
            start_segment_index=(0, 0),
            end_segment_index=(0, 0),
        )
        components = {
            "actuators": ThreadlikeActuator.tendons(routing),
            "passive_elements": (
                ThreadlikeImpedance(
                    routing=routing,
                    stiffness=jnp.array([10.0, 20.0]),
                    damping=jnp.array([0.1, 0.2]),
                    rest_length=jnp.array([0.19, 0.2]),
                ),
            ),
        }
    model = GVS.from_segments(
        segments,
        backend="jax",
        scale_rotational_basis_by_length=scaled,
        floating_base=kind == "floating",
        gravity=jnp.array([1.2, -2.0, -9.5]),
        base_pose=jnp.array([0.0, 0.0, 0.2, jnp.sqrt(0.96), 0.2, 0.0, 0.0]),
        **components,
    )
    if kind == "inertia":
        sectional = spatial_inertia(
            jnp.array(1.1), jnp.array([0.0, 0.003, -0.002]), 0.002 * jnp.eye(3)
        )
        model = model.update_link_params(
            sectional_inertia=sectional[None], tip_inertia=0.01 * jnp.eye(6)[None]
        )
    return model


def _inputs(model):
    q = jnp.linspace(-0.025, 0.035, model.num_coordinates)
    if model.floating_base:
        q = q.at[:4].set(jnp.array([0.0, 0.0, 0.0, 1.0]))
    v = jnp.linspace(0.04, -0.03, model.num_velocities)
    dq = jnp.linspace(-0.12, 0.15, q.size)
    dv = jnp.linspace(0.05, -0.1, v.size)
    return q, v, dq, dv


def _assert_tree(actual, expected, *, rtol=2e-7, atol=2e-9):
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        assert_allclose(a, b, rtol=rtol, atol=atol)


@pytest.mark.parametrize("kind", ["variable", "heterogeneous", "inertia"])
@pytest.mark.parametrize("scaled", [False, True])
def test_terms_state_pushforward_matches_autodiff_and_finite_difference(kind, scaled):
    model = _model(kind, scaled=scaled)
    q, v, dq, dv = _inputs(model)
    eps = 1e-5
    for position in (jnp.zeros_like(q), q):
        actual = model._dynamics_terms_with_state_pushforward(position, v, dq, dv)
        values, directions = jax.jvp(
            model._assemble_dynamics_terms, (position, v), (dq, dv)
        )
        _assert_tree(actual, (*values, *directions))
        plus = model._assemble_dynamics_terms(position + eps * dq, v + eps * dv)
        minus = model._assemble_dynamics_terms(position - eps * dq, v - eps * dv)
        _assert_tree(
            actual[3:],
            jax.tree.map(lambda p, m: (p - m) / (2 * eps), plus, minus),
            rtol=2e-5,
            atol=2e-8,
        )
    jax.clear_caches()


@pytest.mark.parametrize("kind", ["variable", "heterogeneous", "inertia"])
def test_inertial_force_jacobians_and_direction_columns(kind):
    model = _model(kind)
    q, v, dq, dv = _inputs(model)
    a = jnp.linspace(-0.03, 0.02, v.size)

    def effort(q, v, a):
        mass, bias, gravity = model._assemble_dynamics_terms(q, v)
        return mass @ a + bias + gravity

    expected = jax.jacfwd(effort, argnums=(0, 1, 2))(q, v, a)
    _assert_tree(model._inertial_force_jacobians(q, v, a), expected[:2])
    assert_allclose(model.inertia_matrix(q), expected[2], rtol=1e-9, atol=1e-11)
    q_seeds = jnp.stack((dq, q), axis=1)
    v_seeds = jnp.stack((dv, v), axis=1)
    _assert_tree(
        model._inertial_force_state_pushforward(q, v, a, q_seeds, v_seeds),
        expected[0] @ q_seeds + expected[1] @ v_seeds,
    )
    jax.clear_caches()


def test_explicit_inertial_jacobian_does_not_use_directional_sweeps(monkeypatch):
    model = _model("heterogeneous", scaled=True)
    q, v, _, _ = _inputs(model)
    acceleration = jnp.linspace(-0.03, 0.04, v.size)
    jax.clear_caches()

    def forbidden(*args, **kwargs):
        raise AssertionError("Explicit Jacobians must assemble derivative blocks")

    monkeypatch.setattr(GVS, "_recursive_dynamics_state_pushforward", forbidden)
    monkeypatch.setattr(GVS, "_inertial_force_state_pushforward", forbidden)
    monkeypatch.setattr(SoftRobot, "_inertial_force_jacobians", forbidden)
    actual = model._inertial_force_jacobians(q, v, acceleration)

    def effort(position, velocity):
        mass, bias, gravity = model._assemble_dynamics_terms(position, velocity)
        return mass @ acceleration + bias + gravity

    _assert_tree(actual, jax.jacfwd(effort, argnums=(0, 1))(q, v))
    jax.clear_caches()


@pytest.mark.usefixtures("analytical_derivatives")
@pytest.mark.parametrize("kind", ["variable", "threadlike"])
def test_forward_dynamics_jacobians_include_inputs_and_passive_forces(kind):
    model = _model(kind)
    q, v, _, _ = _inputs(model)
    y = model.pack_state(q, v)
    u = jnp.linspace(0.03, 0.05, model.num_actuators)
    force = jnp.linspace(-0.01, 0.015, v.size)

    def reference(state, control, external):
        return model._forward_dynamics(0.0, state, (control, external))

    expected = jax.jacfwd(reference, argnums=(0, 1, 2))(y, u, force)
    _assert_tree(model.forward_dynamics_jacobians(0.0, y, (u, force)), expected)
    _assert_tree(model.forward_dynamics_state_jacobian(0.0, y, (u, force)), expected[0])
    _assert_tree(
        model.forward_dynamics_input_derivatives(q, u, v),
        (expected[1][q.size :], expected[2][q.size :]),
    )
    a = reference(y, u, force)[q.size :]
    _assert_tree(
        model.forward_dynamics_derivatives(q, v, a, u),
        (expected[0][q.size :, : q.size], expected[0][q.size :, q.size :]),
    )
    jax.clear_caches()


@pytest.mark.usefixtures("analytical_derivatives")
@pytest.mark.parametrize(
    ("operation", "solver"),
    [
        ("terms", "auto"),
        ("forward", "auto"),
        ("forward", "dense"),
        ("forward", "spatial"),
        ("inverse", "auto"),
    ],
)
@pytest.mark.parametrize("field_kind", ["linear", "sigmoid", "gaussian", "sum"])
def test_custom_state_jvp_and_vjp_use_the_recurrence(
    operation, solver, field_kind, monkeypatch
):
    model = _model() if field_kind == "linear" else _parameterized_model(field_kind)
    model = model.with_inertia_solver(solver)
    q, v, _, _ = (
        _inputs(model)
        if field_kind == "linear"
        else _parameterized_inputs(model, field_kind)
    )
    point = model.pack_state(q, v)
    u = jnp.full((model.num_actuators,), 0.02)
    force = jnp.full_like(v, 0.01)
    if operation == "terms":

        def public(state):
            return model.dynamics_terms(*jnp.split(state, 2))

        def raw(state):
            return model._assemble_dynamics_terms(*jnp.split(state, 2))
    elif operation == "forward":

        def public(state):
            return model.forward_dynamics(0.0, state, (u, force))

        def raw(state):
            return model._forward_dynamics(0.0, state, (u, force))
    else:

        def public(state):
            return model.inverse_dynamics(*jnp.split(state, 2), v)

        def raw(state):
            return model._inverse_dynamics(*jnp.split(state, 2), v)

    rng = np.random.default_rng(172)
    points = [point]
    if operation == "forward" and field_kind != "linear":
        # Shape and amplitude remain nonzero; vary both position and velocity.
        points += [
            point + jnp.asarray(rng.uniform(-0.04, 0.04, point.shape)) for _ in range(2)
        ]
    reference_jvp = jax.jit(lambda x, d: jax.jvp(raw, (x,), (d,)))
    reference_vjp = jax.jit(lambda x, c: jax.vjp(raw, x)[1](c))
    cases = []
    # Disable analytical rules in nested public force/energy calls as well.
    with custom_jvp_mode(False):
        for point in points:
            direction = jnp.asarray(rng.normal(size=point.shape))
            expected = reference_jvp(point, direction)
            cotangent = jax.tree.map(
                lambda leaf: jnp.asarray(rng.normal(size=leaf.shape)), expected[0]
            )
            expected_reverse = reference_vjp(point, cotangent)
            for leaf in jax.tree.leaves((expected, expected_reverse)):
                assert np.isfinite(leaf).all()
            cases.append((point, direction, cotangent, expected, expected_reverse))

    def forbidden(*args, **kwargs):
        raise AssertionError("State derivatives must use the analytical recurrence")

    monkeypatch.setattr(_dynamics, "ad_terms_jvp", forbidden)
    if operation != "terms":
        # Dynamics state products must contract acceleration directly, rather
        # than constructing mass-matrix derivatives as an intermediate.
        monkeypatch.setattr(GVS, "_dynamics_terms_with_state_pushforward", forbidden)
    if operation == "inverse":
        monkeypatch.setattr(GVS, "_assemble_dynamics_terms", forbidden)
    analytical_jvp = jax.jit(lambda x, d: jax.jvp(public, (x,), (d,)))
    analytical_vjp = jax.jit(lambda x, c: jax.vjp(public, x)[1](c))
    for point, direction, cotangent, expected, expected_reverse in cases:
        _assert_tree(analytical_jvp(point, direction), expected)
        _assert_tree(analytical_vjp(point, cotangent), expected_reverse)
    jax.clear_caches()


@pytest.mark.usefixtures("analytical_derivatives")
def test_model_parameter_and_floating_state_directions_match_autodiff(monkeypatch):
    model = _model()
    q, v, dq, dv = _inputs(model)
    rho = model.params._pack(model.structure).link.density

    def parameterized(density, position, velocity, public):
        updated = model.update_link_params(density=density)
        fn = updated.dynamics_terms if public else updated._assemble_dynamics_terms
        return fn(position, velocity)

    primals, tangents = (rho, q, v), (0.01 * rho, dq, dv)
    _assert_tree(
        jax.jvp(lambda *x: parameterized(*x, True), primals, tangents),
        jax.jvp(lambda *x: parameterized(*x, False), primals, tangents),
    )
    floating = _model("floating")
    assert floating._supports_analytical_inertia_derivatives()

    def forbidden(*args, **kwargs):
        raise AssertionError("Floating state directions used the inertia AD fallback")

    monkeypatch.setattr(_dynamics, "ad_terms_jvp", forbidden)
    q, v, dq, dv = _inputs(floating)
    _assert_tree(
        jax.jvp(floating.dynamics_terms, (q, v), (dq, dv)),
        jax.jvp(floating._assemble_dynamics_terms, (q, v), (dq, dv)),
    )
    jax.clear_caches()


def test_default_mode_optional_inputs_and_float32():
    """Check default differentiation, optional inputs, and float32 accuracy.

    Args:
        None.

    Returns:
        None; assertions verify derivatives and expected input errors.
    """
    model = _model()
    q, v, dq, dv = _inputs(model)
    y = model.pack_state(q, v)
    with custom_jvp_mode(False):
        _assert_tree(
            jax.jvp(model.dynamics_terms, (q, v), (dq, dv)),
            jax.jvp(model._assemble_dynamics_terms, (q, v), (dq, dv)),
        )
    reference = jax.jacfwd(lambda state: model._forward_dynamics(0.0, state))(y)
    _assert_tree(model.forward_dynamics_state_jacobian(0.0, y), reference)
    with pytest.raises(ValueError, match="length 1 or 2"):
        model.forward_dynamics_jacobians(0.0, y, ())
    single = jax.tree.map(
        lambda value: (
            value.astype(jnp.float32) if eqx.is_inexact_array(value) else value
        ),
        model,
    )
    # Compare full float32 arithmetic with the float64 reference on every device.
    with jax.default_matmul_precision("highest"):
        actual = single._dynamics_terms_with_state_pushforward(
            *(x.astype(jnp.float32) for x in (q, v, dq, dv))
        )
        expected = model._dynamics_terms_with_state_pushforward(q, v, dq, dv)
    for value in actual:
        assert value.dtype == jnp.float32
    _assert_tree(actual, expected, rtol=2e-4, atol=2e-6)
    jax.clear_caches()


def test_constant_basis_state_derivatives_match_pcs():
    link = LinkSpec.circular(
        length=0.2,
        radius=0.02,
        density=1000.0,
        young_modulus=2e3,
        shear_modulus=1e3,
        reference_strain=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    )
    variable = GVS.from_segments(
        [
            GVSSegment(
                link=link,
                joint=JointSpec.fixed(),
                strain_parameterization=FixedBasisStrainParameterization(
                    family="monomial",
                    strain_components=(
                        "kappa_x",
                        "kappa_y",
                        "kappa_z",
                        "sigma_x",
                        "sigma_y",
                        "sigma_z",
                    ),
                    order=0,
                ),
                num_gauss_points=5,
            )
        ],
        backend="jax",
    )
    constant = PCS.from_links(
        [link], structure=PCSStructure(num_gauss_points=5), backend="jax"
    )
    arguments = _inputs(variable)
    _assert_tree(
        variable._dynamics_terms_with_state_pushforward(*arguments),
        constant._dynamics_terms_with_state_pushforward(*arguments),
        rtol=1e-8,
        atol=1e-10,
    )
    jax.clear_caches()


@pytest.mark.usefixtures("analytical_derivatives")
def test_state_rules_support_second_derivatives():
    model = _model()
    q, v, dq, dv = _inputs(model)
    y = model.pack_state(q, v)
    direction = jnp.concatenate((dq, dv))

    def loss(state, public):
        position, velocity = jnp.split(state, 2)
        fn = model.dynamics_terms if public else model._assemble_dynamics_terms
        mass, bias, gravity = fn(position, velocity)
        return jnp.sum(mass) + 0.01 * jnp.sum(bias) + 0.1 * jnp.sum(gravity)

    def hessian_product(public):
        gradient = jax.grad(lambda state: loss(state, public))
        return jax.jit(lambda state, seed: jax.jvp(gradient, (state,), (seed,))[1])(
            y, direction
        )

    _assert_tree(hessian_product(True), hessian_product(False), rtol=2e-6, atol=2e-8)
    jax.clear_caches()


@pytest.mark.parametrize("kind", ["variable", "heterogeneous", "floating", "inertia"])
def test_recursive_mass_action_and_articulated_solve(kind):
    """Check spatial inertia actions and solves across supported model layouts.

    Args:
        kind: Parametrized variable-basis, heterogeneous, floating, or full-inertia
            layout.

    Returns:
        None; assertions compare physical mass actions and recovered accelerations.
    """
    from soromox.systems.gvs import _dynamics as spatial

    # A massless spherical root joint plus a floating base has redundant DOFs.
    model = _model(kind, fixed_joint=kind == "floating")
    q, v, _, _ = _inputs(model)
    acceleration = jnp.linspace(-0.3, 0.4, model.num_velocities)
    nodes, initial, _ = spatial._prepare(model, q, v)
    mass, _, _ = spatial._assemble_prepared(model, nodes, initial)
    action = spatial.inertia_action(model, nodes, initial[0], acceleration)
    assert_allclose(action, mass @ acceleration, rtol=2e-12, atol=2e-12)
    solve = spatial.prepare_inertia_solver(model, q)
    assert_allclose(solve(action), acceleration, rtol=2e-9, atol=2e-9)
    columns = jnp.stack((action, -2 * action), axis=1)
    assert_allclose(
        jax.vmap(solve, in_axes=1, out_axes=1)(columns),
        jnp.stack((acceleration, -2 * acceleration), axis=1),
        rtol=2e-9,
        atol=2e-9,
    )
    jax.clear_caches()


@pytest.mark.skipif(jax.default_backend() != "cpu", reason="CPU articulated solve")
def test_long_gvs_jacobians_against_extended_precision_reference():
    """Check all mode/direction combinations and independent reference entries for a long rod.

    Args:
        None.

    Returns:
        None; assertions use the benchmark tolerance and extended-precision reference
        values.
    """
    from soromox.systems.components import (
        RodConstitutiveLaw,
        TorsionRodModel,
        TransverseShearRodModel,
    )

    segment = GVSSegment(
        link=LinkSpec.circular(
            constitutive_law=RodConstitutiveLaw(
                transverse_shear=TransverseShearRodModel.UNIFORM,
                torsion=TorsionRodModel.POLAR_MOMENT,
            ),
            young_modulus=1e6,
            shear_modulus=1e6 / 2.9,
            density=980.0,
            material_damping_coefficient=2.5e3,
            length=0.25,
            radius=0.02,
            reference_strain=[0, 0, 0, 1, 0, 0],
        ),
        joint=JointSpec(type="fixed"),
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
            order=0,
        ),
        num_gauss_points=5,
    )
    model = GVS.from_segments(
        [segment] * 32, gravity=jnp.array([0.0, 0.0, 9.81]), backend="jax"
    )
    keys = jax.random.split(jax.random.PRNGKey(0), 4)
    q = 1e-3 * jax.random.normal(keys[0], (model.num_coordinates,))
    v = 1e-3 * jax.random.normal(keys[1], (model.num_velocities,))
    state = model.pack_state(q, v)
    control = jnp.zeros(model.num_actuators)
    rows = jnp.array([206, 199, 200, 199, 198, 234, 235])
    columns = jnp.array([88, 71, 82, 14, 37, 61, 8])
    reference = jnp.array(
        [
            4.041654678941109607,
            48.754412317687523017,
            4.5070921906596491022,
            -0.49937699057786431582,
            -0.544687026555876071,
            -32.851369825660952456,
            7.0778314178446678943e-5,
        ]
    )
    jacobians = []
    for enabled in (False, True):
        with custom_jvp_mode(enabled):

            def dynamics(value):
                """Evaluate forward dynamics with the captured fixed control.

                Args:
                    value: Packed configuration and velocity.

                Returns:
                    Packed state derivative with the same shape as value.
                """
                return model.forward_dynamics(0.0, value, (control,))

            for transform in (jax.jacfwd, jax.jacrev):
                jacobian = jax.jit(transform(dynamics))(state)
                assert_allclose(
                    jacobian[rows, columns], reference, rtol=1e-7, atol=2e-5
                )
                jacobians.append(jacobian)
    for jacobian in jacobians[1:]:
        assert_allclose(jacobian, jacobians[0], rtol=1e-7, atol=2e-5)
    jax.clear_caches()


class _CustomStrain(StrainParameterization):
    coefficient: jax.Array

    @property
    def num_coordinates(self):
        return 2

    @property
    def coordinate_names(self):
        return ("bend", "stretch")

    def increment(self, s_normalized, q):
        return jnp.array(
            [
                0.0,
                self.coefficient * jnp.sin(q[0]) * s_normalized,
                0.0,
                q[1] + 0.1 * q[1] ** 3,
                0.0,
                0.0,
            ]
        )


@pytest.mark.parametrize("kind", ["sigmoid", "gaussian", "sum", "custom"])
@pytest.mark.parametrize("s", [0.0, 0.43, 1.0])
def test_local_motion_actions(kind, s):
    fields = {
        "sigmoid": SigmoidStrainParameterization(
            strain_components=("kappa_z", "sigma_x")
        ),
        "gaussian": GaussianPulseStrainParameterization(strain_components=("kappa_y",)),
        "sum": SumStrainParameterization(
            FixedBasisStrainParameterization(strain_components=("sigma_x",), order=1),
            SigmoidStrainParameterization(strain_components=("kappa_y",)),
            GaussianPulseStrainParameterization(strain_components=("kappa_y",)),
        ),
        "custom": _CustomStrain(jnp.array(0.7)),
    }
    field = fields[kind]
    q = jnp.linspace(0.3, 1.7, field.num_coordinates)
    v = jnp.linspace(-0.2, 0.3, q.size)
    dq, dv = v * 0.7, v[::-1]
    reference = jnp.array([0.0, 0.1, 0.0, 1.0, 0.0, 0.0])
    dr = reference * 0.13
    s = jnp.array(s)

    def evaluate(p, r, s, q, v, scale):
        return _sampling.evaluate_strain_motion(p, r, s, q, v, angular_scale=scale)

    dp = (
        _CustomStrain(jnp.array(0.2))
        if kind == "custom"
        else jax.tree.map(lambda _: None, field)
    )

    # Ordinary dynamics contracts strain curvature before assembling the cell.
    # Differentiate the public increment independently, including numeric custom
    # parameters, moving abscissa, reference strain and angular scaling.
    def contracted_reference(p, r, x, c, v, scale):
        def strain(c):
            return r + p.increment(x, c).at[:3].multiply(scale)

        gradient, rate = jax.jvp(jax.jacfwd(strain), (c,), (v,))
        return _sampling.StrainKinematics(strain(c), gradient, gradient @ v, rate @ v)

    primals = (field, reference, s, q, v, jnp.array(1.3))
    tangents = (dp, dr, jnp.array(0.17), dq, dv, jnp.array(-0.21))
    contracted = eqx.filter_jvp(
        lambda p, r, x, c, v, scale: _sampling.strain_kinematics(
            p, r, x, c, v, angular_scale=scale
        ),
        primals,
        tangents,
    )
    _assert_tree(
        contracted,
        eqx.filter_jvp(contracted_reference, primals, tangents),
        rtol=1e-10,
        atol=1e-11,
    )
    expected = eqx.filter_jvp(
        evaluate,
        (field, reference, s, q, v, jnp.array(1.3)),
        (dp, dr, jnp.array(0.17), dq, dv, jnp.array(-0.21)),
    )
    actual = _sampling.strain_motion_jvp(
        field,
        reference,
        s,
        q,
        v,
        dp,
        dr,
        jnp.array(0.17),
        dq,
        dv,
        angular_scale=1.3,
        angular_scale_direction=-0.21,
    )
    _assert_tree(actual, expected, rtol=1e-10, atol=1e-11)
    with custom_jvp_mode(True):
        value_action = eqx.filter_jvp(
            lambda p, r, x, c, scale: _sampling.evaluate_strain(
                p, r, x, c, angular_scale=scale
            ),
            (field, reference, s, q, jnp.array(1.3)),
            (dp, dr, jnp.array(0.17), dq, jnp.array(-0.21)),
        )
    _assert_tree(
        value_action, (expected[0].strain, expected[1].strain), rtol=1e-10, atol=1e-11
    )

    # Differentiate the analytical action again: no stopped primals or tangents.
    def analytical(q):
        return _sampling.strain_motion_jvp(
            field, reference, s, q, v, None, jnp.zeros(6), jnp.array(0.0), dq, dv
        )[1]

    def ordinary(q):
        return jax.jvp(
            lambda q, v: evaluate(field, reference, s, q, v, 1.0), (q, v), (dq, dv)
        )[1]

    _assert_tree(
        jax.jvp(analytical, (q,), (dq,)), jax.jvp(ordinary, (q,), (dq,)), rtol=1e-9
    )


@pytest.mark.parametrize("kind", ["sigmoid", "gaussian"])
@pytest.mark.parametrize(
    "name,coordinates", STRAIN_EDGE_CASES, ids=[c[0] for c in STRAIN_EDGE_CASES]
)
def test_local_motion_at_degenerate_and_localized_shapes(kind, name, coordinates):
    """Compare analytical motion, including third derivatives, with raw AD."""
    field_type = (
        SigmoidStrainParameterization
        if kind == "sigmoid"
        else GaussianPulseStrainParameterization
    )
    child = field_type(strain_components=("kappa_z",))
    rng = np.random.default_rng(391)
    field = SumStrainParameterization(child, child) if name == "overlapping" else child
    q = jnp.asarray(coordinates * (2 if name == "overlapping" else 1))
    v, dq, dv = (jnp.asarray(rng.normal(size=q.size)) * 0.1 for _ in range(3))
    # Include the feature center and its flanks, even at extreme widths.
    points = jnp.array(strain_sample_points(coordinates))

    def raw(s, q, v):
        gradient = jax.jacfwd(field.increment, argnums=1)
        jacobian, rate = jax.jvp(lambda q: gradient(s, q), (q,), (v,))
        return _sampling.StrainMotion(field.increment(s, q), jacobian, rate)

    def compare(s):
        primals, tangents = (s, q, v), (jnp.array(0.13), dq, dv)
        expected = jax.jvp(raw, primals, tangents)
        actual = _sampling.strain_motion_jvp(
            field, jnp.zeros(6), s, q, v, None, jnp.zeros(6), *tangents
        )
        motion = _sampling.strain_kinematics(field, jnp.zeros(6), s, q, v)
        return actual, expected, motion

    actual, expected, motion = jax.jit(jax.vmap(compare))(points)
    for leaf in jax.tree.leaves((actual, expected, motion)):
        assert np.isfinite(leaf).all(), name
    _assert_tree(actual, expected, rtol=2e-9, atol=2e-9)
    assert_allclose(motion.velocity, expected[0].jacobian @ v, rtol=2e-10, atol=2e-10)
    assert_allclose(
        motion.acceleration_bias,
        expected[0].jacobian_rate @ v,
        rtol=2e-9,
        atol=2e-9,
    )
    jax.clear_caches()


def _parameterized_model(
    kind="sigmoid", *, floating=False, mixed=False, repeats=1, **components
):
    """Exercise the normal GVS interface with amplitude and shape coordinates."""
    field = {
        "fixed": FixedBasisStrainParameterization(
            strain_components=("kappa_z",), order=2
        ),
        "sigmoid": SigmoidStrainParameterization(strain_components=("kappa_z",)),
        "gaussian": GaussianPulseStrainParameterization(strain_components=("kappa_z",)),
        "custom": _CustomStrain(jnp.array(0.7)),
        "sum": SumStrainParameterization(
            FixedBasisStrainParameterization(strain_components=("sigma_x",)),
            GaussianPulseStrainParameterization(strain_components=("kappa_z",)),
        ),
    }[kind]

    def segment(field, joint, count):
        return GVSSegment(
            joint=joint,
            link=LinkSpec.circular(
                length=0.3,
                radius=0.02,
                density=1000.0,
                reference_strain=[0.02, 0.03, -0.01, 1.0, 0.0, 0.0],
                material=IsotropicMaterial(
                    young_modulus=2000.0,
                    poisson_ratio=0.3,
                    material_damping_coefficient=0.02,
                ),
            ),
            strain_parameterization=field,
            num_gauss_points=count,
        )

    segments = [segment(field, JointSpec.fixed(), 5)] * repeats
    if mixed:
        segments.append(
            segment(
                FixedBasisStrainParameterization(
                    strain_components=("kappa_y", "sigma_x")
                ),
                JointSpec.revolute(axis="z"),
                6,
            )
        )
    return GVS.from_segments(
        segments,
        backend="jax",
        floating_base=floating,
        scale_rotational_basis_by_length=True,
        **components,
    )


def _parameterized_inputs(model, kind="sigmoid"):
    """Keep amplitude and shape nonzero so the inertia remains identifiable."""
    internal = (
        jnp.array([0.45, 2.3, 0.4]) if kind != "custom" else jnp.array([0.3, 0.1])
    )
    if kind == "sum":
        internal = jnp.array([0.02, 0.45, 2.3, 0.4])
    if model.num_internal_dofs > internal.size:
        internal = jnp.concatenate((internal, jnp.array([0.05, 0.02, -0.1])))
    q = (
        jnp.concatenate((jnp.array([0.1, -0.2, 0.05, 0.97, 0.1, 0.2, 0.3]), internal))
        if model.floating_base
        else internal
    )
    v = jnp.linspace(-0.12, 0.13, model.num_velocities)
    return q, v, jnp.linspace(0.11, -0.07, q.size), v[::-1] * 0.3


@pytest.mark.parametrize("kind", ["fixed", "sigmoid", "gaussian", "sum"])
def test_builtin_dynamics_requires_no_autodiff_transforms(kind, monkeypatch):
    """Normal dynamics uses analytical motion and prepared material quadrature."""
    model = _parameterized_model(kind, mixed=True, repeats=2)
    q, v, _, _ = _parameterized_inputs(model, kind)
    width = model.params.segments[0].strain_parameterization.num_coordinates
    q = jnp.concatenate((q[:width], q))
    state = model.pack_state(q, v)
    expected = model.forward_dynamics(0.0, state)
    assert_allclose(
        model._passive_force(q, v),
        model._elastic_force(q) + model.damping_matrix(q) @ v,
        rtol=1e-10,
        atol=1e-11,
    )
    jax.clear_caches()

    def forbidden(*args, **kwargs):
        raise AssertionError("Ordinary built-in dynamics requested an AD transform")

    def quadrature_forbidden(*args, **kwargs):
        raise AssertionError("Ordinary dynamics regenerated prepared quadrature")

    with monkeypatch.context() as context:
        context.setattr(construction, "gauss_quadrature", quadrature_forbidden)
        context.setattr(gvs_core, "gauss_quadrature", quadrature_forbidden)
        for name in ("jvp", "vjp", "jacfwd", "jacrev", "grad", "hessian"):
            context.setattr(jax, name, forbidden)
        with custom_jvp_mode(False):
            actual = jax.jit(lambda y: model.forward_dynamics(0.0, y))(state)
    assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)
    jax.clear_caches()


@pytest.mark.parametrize(
    "kind,floating,mixed",
    [
        ("sigmoid", False, False),
        ("gaussian", False, True),
        ("sigmoid", True, False),
        ("custom", False, False),
        ("sum", False, False),
    ],
)
def test_inertial_actions_and_shared_columns(kind, floating, mixed):
    model = _parameterized_model(kind, floating=floating, mixed=mixed)
    if kind == "custom":
        sectional = spatial_inertia(
            jnp.array(1.1), jnp.array([0.0, 0.003, -0.002]), 0.002 * jnp.eye(3)
        )
        model = model.update_link_params(
            sectional_inertia=sectional[None], tip_inertia=0.01 * jnp.eye(6)[None]
        )
    q, v, dq, dv = _parameterized_inputs(model, kind)

    def histories(q, v, parallel):
        nodes, initial, _ = gvs_dynamics._prepare(model, q, v)
        return (gvs_dynamics._parallel_motion if parallel else gvs_dynamics._motion)(
            nodes, initial
        )

    _assert_tree(
        jax.jit(lambda q, v: histories(q, v, True))(q, v),
        jax.jit(lambda q, v: histories(q, v, False))(q, v),
    )
    a = v * 0.2

    def effort(q, v, a):
        return gvs_dynamics.inverse_dynamics(model, q, v, a)

    expected = jax.jvp(effort, (q, v, a), (dq, dv, dv * 0.4))

    def assembled_effort(q, v, a):
        mass, bias, gravity = gvs_dynamics.assemble_dynamics_terms(model, q, v)
        return mass @ a + bias + gravity

    _assert_tree(jax.jvp(assembled_effort, (q, v, a), (dq, dv, dv * 0.4)), expected)
    _assert_tree(
        jax.vjp(assembled_effort, q, v, a)[1](v),
        jax.vjp(effort, q, v, a)[1](v),
    )
    value, direction = _inertia_derivatives.dynamics_pushforward(
        model, q, v, dq, dv, a, dv * 0.4
    )
    _assert_tree((value[:, 0], direction[:, 0]), expected)
    actual_columns = _inertia_derivatives.inertial_force_with_directions(
        model, q, v, a, dq[:, None], dv[:, None], (dv * 0.4)[:, None]
    )
    _assert_tree((actual_columns[0], actual_columns[1][:, 0]), expected)
    expected_pullback = jax.vjp(effort, q, v, a)[1](v)
    _assert_tree(
        _inertia_derivatives.inertial_force_pullback(model, q, v, a, v),
        expected_pullback,
    )
    jax.clear_caches()


def _terms_from_inverse_dynamics(model, q, v):
    """Recover M, Cv and G through the separate backward force recurrence."""
    zero = jnp.zeros(model.num_velocities, dtype=q.dtype)

    def effort(acceleration):
        return gvs_dynamics.inverse_dynamics(model, q, v, acceleration)

    gravity = gvs_dynamics.inverse_dynamics(model, q, zero, zero)
    return jax.jacfwd(effort)(zero), effort(zero) - gravity, gravity


@pytest.mark.parametrize("kind", ["sigmoid", "gaussian", "sum"])
def test_batched_inertial_terms_match_inverse_dynamics(kind):
    model = _parameterized_model(kind, mixed=True)
    q, v, dq, dv = _parameterized_inputs(model, kind)
    offsets = jnp.linspace(-0.1, 0.1, 32)
    configurations = q + offsets[:, None] * dq
    velocities = v + offsets[:, None] * dv
    velocities = velocities.at[-1].set(0)
    actual = jax.jit(lambda q, v: model.dynamics_terms(q, v))(
        configurations, velocities
    )
    expected = jax.jit(
        jax.vmap(lambda q, v: _terms_from_inverse_dynamics(model, q, v))
    )(configurations, velocities)
    _assert_tree(actual, expected, rtol=2e-9, atol=1e-11)
    # The packed vmap path used by callers must agree with direct batch inputs.
    packed = jax.vmap(model.pack_state)(configurations, velocities)

    def query(state):
        q, v, _ = model.split_state(state)
        return model.dynamics_terms(q, v)

    _assert_tree(jax.jit(jax.vmap(query))(packed), expected, rtol=2e-9, atol=1e-11)
    jax.clear_caches()


@pytest.mark.parametrize(
    ("kind", "repeats"),
    [("sigmoid", 17), ("sigmoid", 32), ("sigmoid", 33), ("fixed", 32)],
)
def test_inertial_terms_for_large_chain(kind, repeats):
    # 51/96/99 coordinates cross the CPU and CUDA projection limits; the
    # 96-coordinate fixed basis also checks the larger shared CUDA path.
    model = _parameterized_model(kind, repeats=repeats)
    q = jnp.tile(jnp.array([0.45, 2.3, 0.4]), repeats)
    v = jnp.linspace(-0.12, 0.13, model.num_velocities)
    actual = jax.jit(lambda q, v: model.dynamics_terms(q, v))(q, v)
    expected = jax.jit(lambda q, v: _terms_from_inverse_dynamics(model, q, v))(q, v)
    _assert_tree(actual, expected, rtol=2e-9, atol=1e-11)

    # Check the acceleration solve through the independent force recurrence.
    # Large strain-coordinate inertia matrices can amplify assembly rounding,
    # so compare the equation residual rather than two rounded accelerations.
    state = model.pack_state(q, v)
    acceleration = jax.jit(lambda y: model.forward_dynamics(0.0, y))(state)[
        model.num_coordinates : model.num_coordinates + model.num_velocities
    ]
    residual = jax.jit(lambda a: model.inverse_dynamics(q, v, a))(acceleration)
    mass, bias, gravity = actual
    rhs = -model.passive_force(q, v) - bias - gravity
    scale = jnp.linalg.norm(mass) * jnp.linalg.norm(acceleration) + jnp.linalg.norm(rhs)
    assert jnp.linalg.norm(residual) < 1e-12 * scale
    jax.clear_caches()


@pytest.mark.parametrize("floating", [False, True])
def test_public_dynamics_force_energy_and_higher_order(floating):
    model = _parameterized_model(floating=floating)
    q, v, dq, dv = _parameterized_inputs(model)
    y, dy = model.pack_state(q, v), model.pack_state(dq, dv)

    def ordinary(state):
        return model._forward_dynamics(0.0, state)

    with custom_jvp_mode(False):
        expected = jax.jit(
            lambda state, direction: jax.jvp(ordinary, (state,), (direction,))
        )(y, dy)
        expected_reverse = jax.jit(
            jax.grad(lambda state: jnp.vdot(ordinary(state), dy))
        )(y)
        expected_passive = jax.jit(jax.jacfwd(model._passive_force, argnums=(0, 1)))(
            q, v
        )
        expected_energy = jax.jvp(model.total_energy, (q, v), (dq, dv))
    jax.clear_caches()
    with custom_jvp_mode(True):

        def public(state):
            return model.forward_dynamics(0.0, state)

        actual = jax.jit(
            lambda state, direction: jax.jvp(public, (state,), (direction,))
        )(y, dy)
        reverse = jax.jit(jax.grad(lambda state: jnp.vdot(public(state), dy)))(y)
        _assert_tree(actual, expected, rtol=3e-6, atol=2e-7)
        _assert_tree(reverse, expected_reverse, rtol=3e-6, atol=2e-7)
        _assert_tree(model.passive_force_jacobians(q, v), expected_passive)
        _assert_tree(jax.jvp(model.total_energy, (q, v), (dq, dv)), expected_energy)
        explicit = model.forward_dynamics_state_jacobian(0.0, y)
        assert_allclose(explicit @ dy, expected[1], rtol=3e-6, atol=2e-7)
        assert_allclose(explicit.T @ dy, expected_reverse, rtol=3e-6, atol=2e-7)

        # Higher-order inverse dynamics avoids amplifying numerical differences
        # through a poorly conditioned sigmoid inertia solve.
        def first(position):
            return jax.jvp(
                lambda x: model.inverse_dynamics(x, v, v * 0.2), (position,), (dq,)
            )[1]

        actual_second = jax.jit(lambda x: jax.jvp(first, (x,), (dq,))[1])(q)
    jax.clear_caches()
    with custom_jvp_mode(False):

        def first(position):
            return jax.jvp(
                lambda x: model._inverse_dynamics(x, v, v * 0.2), (position,), (dq,)
            )[1]

        expected_second = jax.jit(lambda x: jax.jvp(first, (x,), (dq,))[1])(q)
    _assert_tree(actual_second, expected_second, rtol=2e-6, atol=2e-8)
    jax.clear_caches()


@pytest.mark.parametrize("floating", [False, True])
def test_routed_actuation_and_passive_hessians(floating):
    routing = ThreadlikeRouting.linear(
        intercept=jnp.array([[0.0, 0.01, 0.0]]),
        slope=jnp.array([[0.0, 0.002, 0.001]]),
        start_segment_index=(0,),
        end_segment_index=(0,),
    )
    model = _parameterized_model(
        "gaussian",
        floating=floating,
        actuators=ThreadlikeActuator.tendons(routing),
        passive_elements=(
            ThreadlikeImpedance(
                routing=routing,
                stiffness=jnp.array([2.0]),
                damping=jnp.array([0.1]),
                rest_length=jnp.array([0.28]),
            ),
        ),
    )
    q, v, dq, dv = _parameterized_inputs(model, "gaussian")
    u = jnp.array([0.3])

    def lengths(x):
        return routing.path_lengths(model, x)

    expected = (lengths(q), jax.jacfwd(lengths)(q), jax.jacfwd(jax.jacfwd(lengths))(q))
    if not floating:
        _assert_tree(routing.path_length_derivatives(model, q), expected)
    with custom_jvp_mode(False):
        force = jax.jacfwd(
            lambda q, v, u: model._actuation_force(q, u, v), argnums=(0, 1, 2)
        )(q, v, u)
        passive = jax.jacfwd(model._passive_force, argnums=(0, 1))(q, v)
    jax.clear_caches()

    with custom_jvp_mode(True):
        _assert_tree(model.actuation_force_jacobians(q, v, u), force)
        _assert_tree(model.passive_force_jacobians(q, v), passive)
    jax.clear_caches()


def test_parameter_and_rollout_gradients_with_custom_field():
    model = _parameterized_model("custom")
    q, v, _, _ = _parameterized_inputs(model, "custom")
    y = model.pack_state(q, v)

    def objective(parameters):
        segment = model.params.segments[0]
        link = segment.link.replace(
            length=parameters[0],
            material=segment.link.material.replace(young_modulus=parameters[1]),
        )
        robot = model.with_params(
            model.params.replace(
                segments=(
                    segment.replace(
                        link=link, strain_parameterization=_CustomStrain(parameters[2])
                    ),
                )
            )
        )
        state = y
        for _ in range(2):
            state = state + 1e-4 * robot.forward_dynamics(0.0, state)
        return jnp.sum(state**2)

    parameters = jnp.array([0.3, 2000.0, 0.7])
    with custom_jvp_mode(False):
        expected = jax.jit(jax.value_and_grad(objective))(parameters)
    jax.clear_caches()
    with custom_jvp_mode(True):
        actual = jax.jit(jax.value_and_grad(objective))(parameters)
    _assert_tree(actual, expected, rtol=2e-7, atol=1e-10)
    direction = jnp.array([0.02, 10.0, 0.03])
    eps = 1e-4
    finite = (
        objective(parameters + eps * direction)
        - objective(parameters - eps * direction)
    ) / (2 * eps)
    assert_allclose(actual[1] @ direction, finite, rtol=2e-5, atol=1e-8)
    jax.clear_caches()


@pytest.mark.parametrize("straight", [False, True])
def test_cached_cell_motion_against_pose_derivatives(straight):
    """Cached contractions retain state and sample derivatives, including padding."""
    model = _model()
    rows = jnp.array([5, 1, 2, 1, 0, 3, 4, -1])
    q = jnp.linspace(-0.2, 0.3, rows.size)
    v = jnp.linspace(0.13, -0.07, rows.size)
    first = jnp.linspace(0.4, 1.1, rows.size)
    second = first[::-1] * 0.8
    reference = jnp.array([0.02, -0.03, 0.04, 1.0, 0.01, -0.02])
    if straight:
        q = jnp.zeros_like(q)
        reference = reference.at[:3].set(0.0)
    h = jnp.array(0.07)

    def actual(h, q, v, first, second, reference):
        operators = _magnus.fixed_basis_kinematics(
            h, q, v, rows, first, second, reference, reference * 1.03
        )
        return gvs_dynamics._cell_motion(model, *operators, v)

    def expected(h, q, v, first, second, reference):
        # Reconstruct dense samples independently, then differentiate the pose.
        # Padding deliberately carries nonzero values and coordinates.
        selector = jnp.eye(6)[:, jnp.maximum(rows, 0)] * (rows >= 0)[None, :]
        b1, b2 = selector * first, selector * second

        def pose(c):
            twist = _magnus.magnus_value(
                h, b1 @ c + reference, b2 @ c + reference * 1.03
            )
            # A matrix-exponential series retains third derivatives exactly
            # at zero rotation, independent of the production angle branch.
            matrix = se3.hat(twist)
            result = term = jnp.eye(4, dtype=q.dtype)
            for order in range(1, 15):
                term = term @ matrix / order
                result = result + term
            return result

        def body_columns(c):
            g = pose(c)
            derivatives = jax.jacfwd(pose)(c)

            def column(dg):
                rotation = g[:3, :3].T
                angular = rotation @ dg[:3, :3]
                return jnp.concatenate(
                    (
                        jnp.array([angular[2, 1], angular[0, 2], angular[1, 0]]),
                        rotation @ dg[:3, 3],
                    )
                )

            return jax.vmap(column, in_axes=2, out_axes=1)(derivatives)

        g = pose(q)
        subspace, rate = jax.jvp(body_columns, (q,), (v,))
        return g, se3.adjoint_inverse(g), subspace, subspace @ v, rate @ v

    primals = (h, q, v, first, second, reference)
    directions = tuple(jnp.ones_like(x) * 0.017 for x in primals)
    computed = jax.jit(lambda *xs: jax.jvp(actual, xs, directions))(*primals)
    reference = jax.jit(lambda *xs: jax.jvp(expected, xs, directions))(*primals)
    _assert_tree(computed, reference, rtol=2e-9, atol=2e-11)
    jax.clear_caches()


def test_segment_sampling_preserves_numeric_parameters_and_directions(monkeypatch):
    """Batched layouts retain each segment's parameters, ordering and derivatives."""
    fields = (
        _CustomStrain(jnp.array(0.7)),
        SigmoidStrainParameterization(strain_components=("kappa_z",)),
        _CustomStrain(jnp.array(1.3)),
        _CustomStrain(jnp.array(0.9)),
    )
    arguments = []
    for i, field in enumerate(fields):
        points = jnp.linspace(0.0, 1.0, 4 if i < 3 else 6)
        q = jnp.linspace(0.2, 0.6, field.num_coordinates) + 0.05 * i
        v = jnp.linspace(-0.1, 0.2, field.num_coordinates)
        reference = jnp.array([0.01, -0.02, 0.03, 1.0, 0.0, 0.0])
        arguments.append((field, reference, points, q, v, jnp.array(2.0 + i)))
    tangents = jax.tree.map(lambda x: jnp.full_like(x, 0.03), arguments)

    def sample(field, reference, points, q, v, scale):
        return jax.vmap(
            lambda point: _sampling.strain_kinematics(
                field, reference, point, q, v, angular_scale=scale
            )
        )(points)

    def reference(args):
        return [sample(*entry) for entry in args]

    expected = eqx.filter_jit(
        lambda args, directions: eqx.filter_jvp(reference, (args,), (directions,))
    )(arguments, tangents)
    # Exercise grouping on CPU CI too; the helper's numerical operations are
    # device-independent. CUDA runs execute the same comparison natively.
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")

    def grouped(args):
        return _sampling.map_strain_segments(sample, args)

    actual = eqx.filter_jit(
        lambda args, directions: eqx.filter_jvp(grouped, (args,), (directions,))
    )(arguments, tangents)
    _assert_tree(actual, expected, rtol=2e-12, atol=2e-12)
    weights = jax.tree.map(jnp.ones_like, expected[0])
    _assert_tree(
        eqx.filter_jit(lambda args: eqx.filter_vjp(grouped, args)[1](weights))(
            arguments
        ),
        eqx.filter_jit(lambda args: eqx.filter_vjp(reference, args)[1](weights))(
            arguments
        ),
        rtol=2e-12,
        atol=2e-12,
    )
    # A weak scalar parameter must not acquire another segment's strong dtype.
    weak_arguments = [
        (_CustomStrain(jnp.array(0.7)), jnp.array([0.2], dtype=jnp.float32)),
        (
            _CustomStrain(jnp.array(1.3, dtype=jnp.float64)),
            jnp.array([0.3], dtype=jnp.float32),
        ),
    ]

    def multiply(field, q):
        return field.coefficient * q

    actual = _sampling.map_strain_segments(multiply, weak_arguments)
    for value, entry in zip(actual, weak_arguments, strict=True):
        expected = multiply(*entry)
        assert value.dtype == expected.dtype
        assert_allclose(value, expected, rtol=0, atol=0)
    jax.clear_caches()


class _InheritedGVS(GVS):
    """A model with no changes to the equations."""


class _ExtraSpring(GVS):
    def elastic_force(self, q):
        return super().elastic_force(q) + 0.5 * q


@pytest.mark.usefixtures("analytical_derivatives")
@pytest.mark.parametrize("kind", ["fixed", "sigmoid"])
@pytest.mark.parametrize("cls", [_InheritedGVS, _ExtraSpring])
def test_subclass_passive_forces_and_derivatives(cls, kind, monkeypatch):
    """A custom spring contributes to both the primal and its tangent."""
    base = _parameterized_model(kind)
    model = cls(base.params, base.structure, backend="jax")
    q, v, _, _ = _parameterized_inputs(model, kind)
    inherited = cls is _InheritedGVS
    assert model._supports_analytical_inertia_derivatives()
    assert model._supports_analytical_dynamics_derivatives() == inherited
    material = model._intrinsic_stiffness_and_damping()
    assert (material is not None) == (inherited and kind == "fixed")

    def reference(q, v):
        return model.elastic_force(q) + model.damping_matrix(q) @ v

    with custom_jvp_mode(False):
        expected = reference(q, v)
        derivatives = jax.jacfwd(reference, argnums=(0, 1))(q, v)
    if inherited and kind == "sigmoid":

        def separate_forces(*args):
            raise AssertionError("Expected combined material integration")

        monkeypatch.setattr(SoftRobot, "_passive_force", separate_forces)
    assert_allclose(model.passive_force(q, v), expected, rtol=2e-7, atol=2e-9)
    _assert_tree(model.passive_force_jacobians(q, v), derivatives)


@pytest.mark.usefixtures("analytical_derivatives")
def test_subclass_without_constant_matrices_avoids_recursive_passive_jvp():
    class NoConstantMatrices(GVS):
        def _intrinsic_stiffness_and_damping(self):
            return None

    base = _parameterized_model("fixed")
    model = NoConstantMatrices(base.params, base.structure, backend="jax")
    q, v, _, _ = _parameterized_inputs(model, "fixed")
    _assert_tree(model.passive_force_jacobians(q, v), (model.K, model.D_active))


@pytest.mark.usefixtures("analytical_derivatives")
def test_subclass_passive_force_override_reaches_both_dynamics_rules():
    class ExtraEffort(GVS):
        def passive_force(self, q, v):
            return super().passive_force(q, v) + q**2

    base = _parameterized_model("fixed")
    model = ExtraEffort(base.params, base.structure, backend="jax")
    q, v, dq, _ = _parameterized_inputs(model, "fixed")

    def dynamics(q):
        y = model.pack_state(q, v)
        return model.forward_dynamics(0.0, y), model.inverse_dynamics(q, v, v)

    with custom_jvp_mode(False):
        expected = jax.jvp(dynamics, (q,), (dq,))
    _assert_tree(jax.jvp(dynamics, (q,), (dq,)), expected)


def test_subclass_inertia_override_preserves_derivatives_and_dense_solve():
    class ExtraMass(GVS):
        def _assemble_dynamics_terms(self, q, v):
            mass, bias, gravity = super()._assemble_dynamics_terms(q, v)
            return mass + (0.1 + 0.04 * q[0]) * jnp.eye(q.size), bias, gravity

    base = _model()
    model = ExtraMass(base.params, base.structure, backend="jax")
    assert not model._supports_analytical_inertia_derivatives()
    assert not model._supports_analytical_dynamics_derivatives()
    with pytest.raises(ValueError, match="unsupported"):
        model.with_inertia_solver("spatial")
    q, v, dq, dv = _inputs(model)
    expected = jax.jvp(model._assemble_dynamics_terms, (q, v), (dq, dv))
    _assert_tree(
        model._dynamics_terms_with_state_pushforward(q, v, dq, dv),
        (*expected[0], *expected[1]),
    )
    y = model.pack_state(q, v)
    assert_allclose(
        model.forward_dynamics(0.0, y), model._dense_forward_dynamics(0.0, y)
    )


def test_subclass_routing_respects_overridden_geometry():
    class LongerPath(GVS):
        def _threadlike_path_lengths(self, q, routing):
            return super()._threadlike_path_lengths(q, routing) + q[0] ** 2

    class ShiftedGuide(GVS):
        def relative_segment_kinematics(self, configuration):
            links, jacobians, joints = super().relative_segment_kinematics(
                configuration
            )
            return links.at[:, 0, 3].add(0.01), jacobians, joints

    base = _model()
    q, *_ = _inputs(base)
    for cls in (_InheritedGVS, LongerPath, ShiftedGuide):
        model = cls(base.params, base.structure, backend="jax")
        assert (model._affine_strain_quadrature(q) is None) == (cls is LongerPath)
        assert (model._routing_motion_increments(q) is None) == (cls is ShiftedGuide)
        if cls is LongerPath:
            route = ThreadlikeRouting.linear(
                intercept=jnp.array([[0.0, 0.01, 0.0]]),
                slope=jnp.zeros((1, 3)),
                start_segment_index=0,
                end_segment_index=(0,),
            )
            assert route.path_length_derivatives(model, q) is None

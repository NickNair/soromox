"""Analytical rod inertial force and its JVP against JAX."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import warp as wp
from numpy.testing import assert_allclose

from soromox.autodiff import custom_jvp_mode
from soromox.execution.warp import WarpEvaluator
from soromox.execution.warp.derivative_method import DerivativeMethod
from soromox.execution.warp.gvs import prepared_launches as gvs_launches
from soromox.execution.warp.gvs.operands import dynamics_operands
from soromox.execution.warp.pcs import prepared_launches as pcs_launches
from soromox.systems import (
    GVS,
    PCS,
    FixedBasisStrainParameterization,
    GVSSegment,
    JointSpec,
    PlanarPCS,
)
from soromox.systems._inertia_derivatives import inertial_force_with_directions
from soromox.systems.pcs.structures import PlanarPCSStructure

from .conftest import ModelFactory, _planar_link, _spatial_link

_PCS_STRAINS = ("kappa_x", "kappa_z", "sigma_x", "sigma_z")


def _full_inertia(model: GVS) -> GVS:
    """Give every link an anisotropic full sectional inertia and a tip inertia.

    Args:
        model: GVS model with diagonal inertias.

    Returns:
        Model whose weighted inertias use full row-major storage.
    """
    sectional = np.asarray(model.inner_mass_matrices).copy()
    rotational = np.random.default_rng(5).normal(size=sectional[..., :3, :3].shape)
    sectional[..., :3, :3] += (
        0.3
        * np.abs(sectional[..., :3, :3]).max()
        * np.einsum("...ij,...kj->...ik", rotational, rotational)
    )
    tip = np.tile(
        np.diag([1e-5, 2e-5, 3e-5, 0.01, 0.01, 0.01]), (model.num_segments, 1, 1)
    )
    return model.update_link_params(
        sectional_inertia=jnp.asarray(sectional), tip_inertia=jnp.asarray(tip)
    )


def _constant_strain_gvs() -> GVS:
    """Build the GVS counterpart of the spatial PCS test model.

    Returns:
        GVS model with fixed joints and order zero strain on the PCS
        components, with the links, quadrature, base pose and gravity of
        ``make_pcs_model``.
    """
    return GVS.from_segments(
        tuple(
            GVSSegment(
                link=_spatial_link(length),
                joint=JointSpec.fixed(),
                strain_parameterization=FixedBasisStrainParameterization(
                    family="legendre", strain_components=_PCS_STRAINS, order=0
                ),
                num_gauss_points=5,
            )
            for length in (0.12, 0.09)
        ),
        base_pose=jnp.asarray(
            [0.0, 2**-0.5, 0.0, 2**-0.5, 0.03, -0.02, 0.01], dtype=jnp.float64
        ),
        gravity=jnp.asarray([0.2, -0.1, -9.81], dtype=jnp.float64),
        scale_rotational_basis_by_length=True,
        backend="jax",
    )


def _planar_model(variant: str, make_planar_pcs_model: ModelFactory) -> PlanarPCS:
    """Build one fixed-base PlanarPCS case.

    Args:
        variant: The fixture with curvature and shear, all three strains, or
            all three strains with an offset tip body on every segment.
        make_planar_pcs_model: Planar PCS model factory.

    Returns:
        Model evaluated with JAX for the reference.
    """
    if variant == "planar":
        return make_planar_pcs_model("jax")
    model = PlanarPCS.from_links(
        (_planar_link(0.12), _planar_link(0.09)),
        base_pose=jnp.asarray([0.73, 0.03, -0.02], dtype=jnp.float64),
        gravity=jnp.asarray([0.2, -9.81], dtype=jnp.float64),
        structure=PlanarPCSStructure(
            num_gauss_points=4,
            strain_components=("kappa_z", "sigma_x", "sigma_y"),
            scale_rotational_basis_by_length=True,
        ),
        backend="jax",
    )
    if variant == "planar_tip_inertia":
        # Angular-first inertia of a 10 g body with an offset center of mass.
        mass, offset = 0.01, np.array([0.005, 0.002])
        tip = np.diag([2e-6 + mass * offset @ offset, mass, mass])
        tip[0, 1:] = tip[1:, 0] = mass * np.array([-offset[1], offset[0]])
        model = model.update_link_params(
            tip_inertia=jnp.asarray(np.stack([tip, 0.5 * tip]))
        )
    return model


def _launch(
    model: PCS | GVS | PlanarPCS,
    device: wp.context.Device,
    q: np.ndarray,
    v: np.ndarray,
    a: np.ndarray,
    dq: np.ndarray,
    dv: np.ndarray,
    da: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate the inertial force and its directions with Warp.

    Args:
        model: Fixed-base PlanarPCS, spatial PCS or GVS model.
        device: Warp device.
        q: Configurations, shape ``(E, N)``.
        v: Velocities, shape ``(E, N)``.
        a: Accelerations, shape ``(E, N)``.
        dq: Configuration directions grouped by state, shape ``(E * D, N)``.
        dv: Velocity directions grouped by state, shape ``(E * D, N)``.
        da: Acceleration directions grouped by state, shape ``(E * D, N)``.

    Returns:
        Inertial force of shape ``(E, N)`` and its variations of shape
        ``(E * D, N)``.
    """
    family = gvs_launches if isinstance(model, GVS) else pcs_launches
    states = q.shape[0]
    launch = family.inertial_force_and_jvp(
        model, states, device, directions=dq.shape[0] // states
    )
    outputs = tuple(wp.empty(x.shape, dtype=wp.float64, device=device) for x in (q, dq))
    launch(
        *(wp.array(x, dtype=wp.float64, device=device) for x in (q, v, a, dq, dv, da)),
        outputs,
    )
    return tuple(output.numpy() for output in outputs)


def _check_jet_methods(model, device, inputs, force, force_jvp):
    """Check the full recurrence against both methods from the prepared evaluator.

    Args:
        model: Fixed-base PlanarPCS, PCS or GVS.
        device: Warp device.
        inputs: State and direction arrays in state order.
        force: Force from the recurrence.
        force_jvp: Force directions from the recurrence.

    Returns:
        None. Checks the primal and every direction for each method.
    """
    q, v, a, dq, dv, da = (wp.array(x, dtype=wp.float64, device=device) for x in inputs)
    dyn = WarpEvaluator(model, device=device, batch_size=q.shape[0]).dynamics()
    for derivative_method in (DerivativeMethod.AUTODIFF, DerivativeMethod.ANALYTICAL):
        inverse = dyn.prepare_inverse_dynamics_jvp(
            directions=dq.shape[0] // q.shape[0], derivative_method=derivative_method
        )
        value, direction = inverse(q, v, a, dq=dq, dv=dv, da=da)
        assert_allclose(force, value.numpy(), rtol=1e-12, atol=1e-14)
        assert_allclose(force_jvp, direction.numpy(), rtol=1e-12, atol=1e-14)


def _directions(
    n: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Draw one state and its isolated and mixed directions.

    Args:
        n: Number of velocities.
        seed: Random seed.

    Returns:
        ``q, v, a`` of shape ``(N,)`` and ``dq, dv, da`` of shape
        ``(3 N + 3, N)``, one direction per row. The first ``3 N`` rows move
        one of q, v and a along one coordinate, the next two move all of them
        and the last row is zero.
    """
    rng = np.random.default_rng(seed)
    q = rng.uniform(-0.3, 0.3, n)
    v, a = rng.normal(size=(2, n))
    eye, zero = np.eye(n), np.zeros((n, n))
    dq, dv, da = (
        np.concatenate(
            (first, second, third, rng.normal(size=(2, n)), np.zeros((1, n)))
        )
        for first, second, third in (
            (eye, zero, zero),
            (zero, eye, zero),
            (zero, zero, eye),
        )
    )
    return q, v, a, dq, dv, da


def _per_world(*state: np.ndarray) -> tuple[np.ndarray, ...]:
    """Repeat one state for every direction row, one direction per world.

    Args:
        state: ``q, v, a`` of shape ``(N,)`` and ``dq, dv, da`` of shape
            ``(E, N)``.

    Returns:
        ``q, v, a, dq, dv, da``, each of shape ``(E, N)``.
    """
    q, v, a, dq, dv, da = state
    worlds = dq.shape[0]
    return (*(np.repeat(x[None], worlds, axis=0) for x in (q, v, a)), dq, dv, da)


@pytest.mark.parametrize(
    "variant",
    ["pcs", "linear", "alternate_orders", "constant_segment", "full_inertia"],
)
def test_spatial_inertial_force_and_jvp_match_jax_and_jets(
    variant: str,
    make_pcs_model: ModelFactory,
    make_gvs_model: ModelFactory,
    native_warp_device: wp.context.Device,
) -> None:
    """Compare the spatial recurrence with both Jet methods and JAX references.

    Args:
        variant: Spatial PCS, or the strain basis or inertia layout of a GVS rod.
        make_pcs_model: Spatial PCS model factory.
        make_gvs_model: General-joint GVS model factory.
        native_warp_device: Warp device selected by the CPU or CUDA fixture.

    Returns:
        None. Two states share the evaluation of their directions. The force
        and every direction column match both JAX references, and
        acceleration directions reproduce the mass matrix.
    """
    if variant == "pcs":
        model = make_pcs_model("jax")
    else:
        model = make_gvs_model(
            "jax",
            alternate_orders=variant == "alternate_orders",
            constant_segments=(1,) if variant == "constant_segment" else (),
        )
        if variant == "full_inertia":
            model = _full_inertia(model)
    if variant != "pcs":
        # Order one strain varies within a cell, so D(B)[dq] is nonzero there.
        operands = dynamics_operands(model, native_warp_device)
        flags = np.asarray(operands.link_constant_strain)
        assert not flags.all()

    def effort(q: Any, v: Any, a: Any) -> Any:
        m, c, g = model._assemble_dynamics_terms(q, v)
        return m @ a + c + g

    n = model.num_velocities
    samples = [_directions(n, seed) for seed in (3, 4)]
    q, v, a, dq, dv, da = (
        np.stack(x) if i < 3 else np.concatenate(x)
        for i, x in enumerate(zip(*samples, strict=True))
    )
    force, force_jvp = _launch(model, native_warp_device, q, v, a, dq, dv, da)
    rows = dq.shape[0] // len(samples)
    _check_jet_methods(
        model, native_warp_device, (q, v, a, dq, dv, da), force, force_jvp
    )
    for e, (qe, ve, ae, dqe, dve, dae) in enumerate(samples):
        x = tuple(jnp.asarray(value) for value in (qe, ve, ae))
        value, directions = inertial_force_with_directions(
            model, *x, *(jnp.asarray(d.T) for d in (dqe, dve, dae))
        )
        jvp = force_jvp[e * rows : (e + 1) * rows]
        assert_allclose(force[e], value, rtol=1e-12, atol=1e-14)
        assert_allclose(jvp, directions.T, rtol=1e-12, atol=1e-14)
        with custom_jvp_mode(False):
            mass = model._assemble_dynamics_terms(x[0], x[1])[0]
            autodiff = jax.vmap(lambda d, e, f, x=x: jax.jvp(effort, x, (d, e, f))[1])(
                *(jnp.asarray(d) for d in (dqe, dve, dae))
            )
        assert_allclose(jvp, autodiff, rtol=1e-10, atol=1e-12)
        # DI[0, 0, da] = M da along the acceleration unit directions.
        assert_allclose(jvp[2 * n : 3 * n].T, mass, rtol=1e-12, atol=1e-14)
        # A zero direction gives exactly zero.
        assert not jvp[-1].any()


@pytest.mark.parametrize(
    "variant", ["planar", "planar_all_strains", "planar_tip_inertia"]
)
def test_planar_inertial_force_and_jvp_match_jax_and_jets(
    variant: str,
    make_planar_pcs_model: ModelFactory,
    native_warp_device: wp.context.Device,
) -> None:
    """Compare the planar recurrence with both Jet methods and JAX autodiff.

    Args:
        variant: Strain selection and inertia layout of the planar rod.
        make_planar_pcs_model: Planar PCS model factory.
        native_warp_device: Warp device selected by the CPU or CUDA fixture.

    Returns:
        None. Two states share the evaluation of their isolated and mixed
        directions. The force and every direction column match JAX autodiff
        and the prepared Jet path on the same quadrature, and acceleration
        directions reproduce the mass matrix. JAX has no analytical planar
        recurrence to compare with.
    """
    model = _planar_model(variant, make_planar_pcs_model)

    def effort(q: Any, v: Any, a: Any) -> Any:
        m, c, g = model._assemble_dynamics_terms(q, v)
        return m @ a + c + g

    n = model.num_velocities
    samples = [_directions(n, seed) for seed in (6, 7)]
    q, v, a, dq, dv, da = (
        np.stack(x) if i < 3 else np.concatenate(x)
        for i, x in enumerate(zip(*samples, strict=True))
    )
    force, force_jvp = _launch(model, native_warp_device, q, v, a, dq, dv, da)

    rows = dq.shape[0] // len(samples)
    _check_jet_methods(
        model, native_warp_device, (q, v, a, dq, dv, da), force, force_jvp
    )
    for e, (qe, ve, ae, dqe, dve, dae) in enumerate(samples):
        x = tuple(jnp.asarray(value) for value in (qe, ve, ae))
        jvp = force_jvp[e * rows : (e + 1) * rows]
        with custom_jvp_mode(False):
            mass = model._assemble_dynamics_terms(x[0], x[1])[0]
            value = effort(*x)
            autodiff = jax.vmap(lambda d, e, f, x=x: jax.jvp(effort, x, (d, e, f))[1])(
                *(jnp.asarray(d) for d in (dqe, dve, dae))
            )
        assert_allclose(force[e], value, rtol=1e-10, atol=1e-12)
        assert_allclose(jvp, autodiff, rtol=1e-10, atol=1e-12)
        # DI[0, 0, da] = M da along the acceleration unit directions.
        assert_allclose(jvp[2 * n : 3 * n].T, mass, rtol=1e-12, atol=1e-14)
        # A zero direction gives exactly zero.
        assert not jvp[-1].any()

    # Sharing a state across directions equals one direction per state.
    single = _per_world(*samples[0])
    alone = _launch(model, native_warp_device, *single)
    assert_allclose(alone[1], force_jvp[:rows], rtol=1e-12, atol=1e-14)
    assert_allclose(
        alone[0], np.repeat(force[:1], rows, axis=0), rtol=1e-12, atol=1e-14
    )


def test_pcs_matches_constant_strain_gvs_on_identical_grids(
    make_pcs_model: ModelFactory, native_warp_device: wp.context.Device
) -> None:
    """Spatial PCS equals GVS with fixed joints and order zero strain.

    Args:
        make_pcs_model: Spatial PCS model factory.
        native_warp_device: Warp device selected by the CPU or CUDA fixture.

    Returns:
        None. Both families give the same force and directions, with one
        direction per state. Sharing one state across all directions gives
        the same directions as one direction per state.
    """
    pcs = make_pcs_model("jax")
    gvs = _constant_strain_gvs()
    assert gvs.num_velocities == pcs.num_velocities
    sample = _directions(pcs.num_velocities, seed=5)
    states = _per_world(*sample)
    expected = _launch(pcs, native_warp_device, *states)
    actual = _launch(gvs, native_warp_device, *states)
    for left, right in zip(actual, expected, strict=True):
        assert_allclose(left, right, rtol=1e-12, atol=1e-14)
    shared = (*(x[None] for x in sample[:3]), *sample[3:])
    for model in (pcs, gvs):
        force, force_jvp = _launch(model, native_warp_device, *shared)
        assert_allclose(force[0], expected[0][0], rtol=1e-12, atol=1e-14)
        assert_allclose(force_jvp, expected[1], rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (
            lambda pcs, planar, gvs: gvs("jax", strain="sigmoid"),
            "fixed strain basis",
        ),
        (lambda pcs, planar, gvs: gvs("jax", floating_base=True), "fixed base"),
        (
            lambda pcs, planar, gvs: PCS(pcs("jax").params, floating_base=True),
            "fixed-base PCS",
        ),
        (
            lambda pcs, planar, gvs: PlanarPCS.from_links(
                (_planar_link(0.12),), floating_base=True, backend="jax"
            ),
            "fixed-base PCS",
        ),
    ],
    ids=[
        "strain_parameterization",
        "floating_gvs",
        "floating_pcs",
        "floating_planar_pcs",
    ],
)
def test_inertial_force_and_jvp_reject_unsupported_models(
    build: Callable[..., PCS | GVS],
    message: str,
    make_pcs_model: ModelFactory,
    make_planar_pcs_model: ModelFactory,
    make_gvs_model: ModelFactory,
    native_warp_device: wp.context.Device,
) -> None:
    """Strain fields and floating bases are reported as unsupported.

    Args:
        build: Constructs the unsupported model from the factories.
        message: Expected part of the error message.
        make_pcs_model: Spatial PCS model factory.
        make_planar_pcs_model: Planar PCS model factory.
        make_gvs_model: General-joint GVS model factory.
        native_warp_device: Warp device selected by the CPU or CUDA fixture.

    Returns:
        None. Preparation raises before allocating workspace.
    """
    model = build(make_pcs_model, make_planar_pcs_model, make_gvs_model)
    family = gvs_launches if isinstance(model, GVS) else pcs_launches
    with pytest.raises(NotImplementedError, match=message):
        family.inertial_force_and_jvp(model, 1, native_warp_device)


def _supported_model(
    variant: str,
    make_planar_pcs_model: ModelFactory,
    make_pcs_model: ModelFactory,
    make_gvs_model: ModelFactory,
) -> PlanarPCS | PCS | GVS:
    """Build one fixed-base model of each supported family.

    Args:
        variant: PlanarPCS, spatial PCS or linear GVS.
        make_planar_pcs_model: Planar PCS model factory.
        make_pcs_model: Spatial PCS model factory.
        make_gvs_model: General-joint GVS model factory.

    Returns:
        Model evaluated with JAX for the reference.
    """
    if variant == "planar":
        return make_planar_pcs_model("jax")
    if variant == "pcs":
        return make_pcs_model("jax")
    return make_gvs_model("jax")


@pytest.mark.parametrize("variant", ["planar", "pcs", "linear"])
def test_prepared_inertial_force_and_jvp_tracks_new_inputs(
    variant: str,
    make_planar_pcs_model: ModelFactory,
    make_pcs_model: ModelFactory,
    make_gvs_model: ModelFactory,
    native_warp_device: wp.context.Device,
) -> None:
    """One prepared launch follows changed values, new arrays and graph replay.

    Args:
        variant: PlanarPCS, spatial PCS or linear GVS.
        make_planar_pcs_model: Planar PCS model factory.
        make_pcs_model: Spatial PCS model factory.
        make_gvs_model: General-joint GVS model factory.
        native_warp_device: Warp device selected by the CPU or CUDA fixture.

    Returns:
        None. The launch is reused with new values in the same arrays and with
        replaced arrays, and on CUDA through graph replay after the inputs
        change. Each result equals a fresh launch on the same inputs.
    """
    model = _supported_model(
        variant, make_planar_pcs_model, make_pcs_model, make_gvs_model
    )
    device = native_warp_device
    family = gvs_launches if isinstance(model, GVS) else pcs_launches
    n = model.num_velocities
    samples = [_directions(n, seed) for seed in (8, 9, 10)]

    def inputs(sample: tuple[np.ndarray, ...]) -> list[np.ndarray]:
        q, v, a, dq, dv, da = sample
        return [q[None], v[None], a[None], dq, dv, da]

    def array(x: np.ndarray) -> wp.array:
        return wp.array(x, dtype=wp.float64, device=device)

    rows = samples[0][3].shape[0]
    launch = family.inertial_force_and_jvp(model, 1, device, directions=rows)
    outputs = (
        wp.empty((1, n), dtype=wp.float64, device=device),
        wp.empty((rows, n), dtype=wp.float64, device=device),
    )

    def call(arrays: list[wp.array]) -> tuple[np.ndarray, ...]:
        launch(*arrays, outputs)
        return tuple(output.numpy() for output in outputs)

    def check(actual: tuple[np.ndarray, ...], x: list[np.ndarray]) -> None:
        for got, want in zip(actual, _launch(model, device, *x), strict=True):
            assert_allclose(got, want, rtol=1e-14, atol=1e-15)

    first = inputs(samples[0])
    buffers = [array(x) for x in first]
    check(call(buffers), first)

    changed = inputs(samples[1])
    for buffer, x in zip(buffers, changed, strict=True):
        buffer.assign(x)
    check(call(buffers), changed)

    replaced = inputs(samples[2])
    check(call([array(x) for x in replaced]), replaced)

    if device.is_cuda:
        call(buffers)
        with wp.ScopedCapture(device=device) as capture:
            launch(*buffers, outputs)
        for buffer, x in zip(buffers, first, strict=True):
            buffer.assign(x)
        for output in outputs:
            output.zero_()
        wp.capture_launch(capture.graph)
        check(tuple(output.numpy() for output in outputs), first)


@pytest.mark.parametrize("variant", ["planar", "pcs", "linear"])
def test_inertial_force_jvp_is_adjoint_to_recorded_vjp(
    variant: str,
    make_planar_pcs_model: ModelFactory,
    make_pcs_model: ModelFactory,
    make_gvs_model: ModelFactory,
    native_warp_device: wp.context.Device,
) -> None:
    """The recurrence JVP is the transpose of the production reverse path.

    Args:
        variant: PlanarPCS, spatial PCS or linear GVS.
        make_planar_pcs_model: Planar PCS model factory.
        make_pcs_model: Spatial PCS model factory.
        make_gvs_model: General-joint GVS model factory.
        native_warp_device: Warp device selected by the CPU or CUDA fixture.

    Returns:
        None. For a cotangent ``w`` per direction row, the recorded VJP of
        ``<w, M a + bias + gravity>`` with seeds ``w a.T``, ``w`` and ``w``
        satisfies ``<w, DI[dq, dv, da]> = <J.T w, (dq, dv)> + <w, M da>``.
    """
    model = _supported_model(
        variant, make_planar_pcs_model, make_pcs_model, make_gvs_model
    )
    device = native_warp_device
    n = model.num_velocities
    samples = [_directions(n, seed) for seed in (11, 12)]
    q, v, a, dq, dv, da = (
        np.stack(x) if i < 3 else np.concatenate(x)
        for i, x in enumerate(zip(*samples, strict=True))
    )
    _, force_jvp = _launch(model, device, q, v, a, dq, dv, da)
    rows = dq.shape[0] // len(samples)
    w = np.random.default_rng(13).normal(size=dq.shape)
    state = np.repeat(np.arange(len(samples)), rows)

    def array(x: np.ndarray) -> wp.array:
        return wp.array(x, dtype=wp.float64, device=device)

    dyn = WarpEvaluator(model, device=device, batch_size=len(samples)).dynamics()
    grad_q, grad_v = dyn.prepare_vjp(directions=rows)(
        array(q),
        array(v),
        inertia=array(np.einsum("ri,rj->rij", w, a[state])),
        bias=array(w),
        gravity=array(w),
    )
    with custom_jvp_mode(False):
        mass = np.stack(
            [np.asarray(model._assemble_dynamics_terms(x, y)[0]) for x, y in zip(q, v)]
        )
    paired = np.sum(w * force_jvp, axis=1)
    transposed = (
        np.sum(grad_q.numpy() * dq, axis=1)
        + np.sum(grad_v.numpy() * dv, axis=1)
        + np.einsum("ri,rij,rj->r", w, mass[state], da)
    )
    assert_allclose(paired, transposed, rtol=1e-10, atol=1e-10)
    # Only the trailing zero direction of each state pairs to zero.
    assert np.abs(np.delete(paired, np.arange(rows - 1, paired.size, rows))).min() > 0


@pytest.mark.parametrize("variant", ["planar", "pcs", "linear"])
def test_inertial_force_jvp_launch_contract(
    variant, make_planar_pcs_model, make_pcs_model, make_gvs_model, native_warp_device
):
    """Reject invalid launch dimensions and incompatible direction rows.

    Args:
        variant: PlanarPCS, PCS or GVS.
        make_planar_pcs_model: Planar PCS model factory.
        make_pcs_model: Spatial PCS model factory.
        make_gvs_model: GVS model factory.
        native_warp_device: CPU or CUDA device.

    Returns:
        None. Checks both input and output shapes and rejects tape recording.
    """
    model = _supported_model(
        variant, make_planar_pcs_model, make_pcs_model, make_gvs_model
    )
    prepare = (
        gvs_launches if isinstance(model, GVS) else pcs_launches
    ).inertial_force_and_jvp
    device = native_warp_device
    with pytest.raises(ValueError, match="batch_size"):
        prepare(model, 0, device)
    with pytest.raises(ValueError, match="directions"):
        prepare(model, 1, device, directions=0)
    launch = prepare(model, 1, device, directions=2)
    state = wp.zeros((1, model.num_velocities), dtype=wp.float64, device=device)
    direction = wp.zeros((2, model.num_velocities), dtype=wp.float64, device=device)
    outputs = (wp.empty_like(state), wp.empty_like(direction))
    with pytest.raises(ValueError, match="shape"):
        launch(state, state, state, direction, direction, state, outputs)
    with pytest.raises(ValueError, match="shape"):
        launch(state, state, state, direction, direction, direction, outputs[::-1])
    with wp.Tape(), pytest.raises(RuntimeError, match="tape"):
        launch(state, state, state, direction, direction, direction, outputs)

"""Analytical SE(2) and SE(3) local motion inside the rod Jet dynamics."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import warp as wp
from numpy.testing import assert_allclose

from soromox.autodiff import custom_jvp_mode
from soromox.execution.warp import RodDesignParameters, WarpEvaluator
from soromox.systems import GVS, PCS, PlanarPCS

from ..conftest import ModelFactory


def _model(
    variant: str,
    make_planar_pcs_model: ModelFactory,
    make_pcs_model: ModelFactory,
    make_gvs_model: ModelFactory,
) -> PlanarPCS | PCS | GVS:
    """Build one rod case.

    Args:
        variant: Planar or spatial PCS, or the strain field and base of a GVS rod.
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
    return make_gvs_model(
        "jax",
        strain="sigmoid" if variant == "sigmoid" else "linear",
        floating_base=variant == "floating",
        fixed_mount=variant == "floating",
    )


def _states(
    model: PlanarPCS | PCS | GVS, variant: str, directions: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Draw states at zero rotation, small angles and a generic pose.

    Args:
        model: Planar PCS, spatial PCS or GVS model.
        variant: Model case, used to keep a sigmoid field observable.
        directions: Directions per state.

    Returns:
        ``q, v, a`` with one row per state and ``dq, dv, da`` with
        ``directions`` rows per state: a zero direction, a configuration
        direction and a direction that moves every input.
    """
    rng = np.random.default_rng(23)
    nq, n = model.num_coordinates, model.num_velocities
    scales = np.array([0.0, 1e-7, 0.3])[:, None]
    q = rng.normal(size=(3, nq)) * scales
    v, a = rng.normal(size=(2, 3, n))
    if model.floating_base:
        q[:, :4] = [1.0, 0.0, 0.0, 0.0] + q[:, :4]
        q[:, :4] /= np.linalg.norm(q[:, :4], axis=1, keepdims=True)
    if variant == "sigmoid":
        # A flat sigmoid makes its width and center locally unobservable.
        q[:, 1:4] += [1.0, 7.0, 0.5]
    dq = rng.normal(size=(3, directions, nq))
    dv, da = rng.normal(size=(2, 3, directions, n))
    dq[:, 0], dv[:, 0], da[:, 0] = 0.0, 0.0, 0.0
    dv[:, 1], da[:, 1] = 0.0, 0.0
    return q, v, a, *(x.reshape(3 * directions, -1) for x in (dq, dv, da))


def _effort_jvp(
    model: PlanarPCS | PCS | GVS,
    device: wp.context.Device,
    analytical: bool,
    q: np.ndarray,
    v: np.ndarray,
    a: np.ndarray,
    dq: np.ndarray,
    dv: np.ndarray,
    da: np.ndarray,
    parameters: Any = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate the inertial effort and its directions with Warp Jets.

    Args:
        model: Planar PCS, spatial PCS or GVS model.
        device: Warp device.
        analytical: Use the analytical local motion rule.
        q: Configurations, one row per state.
        v: Velocities, one row per state.
        a: Accelerations, one row per state.
        dq: Configuration directions grouped by state.
        dv: Velocity directions grouped by state.
        da: Acceleration directions grouped by state.
        parameters: Optional physical directions, one bundle per row.

    Returns:
        ``M a + bias + gravity`` per state and its directions per row.
    """
    states = q.shape[0]
    dyn = WarpEvaluator(model, device=device, batch_size=states).dynamics()
    dyn._analytical_motion = analytical
    inverse = dyn.prepare_inverse_dynamics_jvp(directions=dq.shape[0] // states)
    q, v, a, dq, dv, da = (
        wp.array(x, dtype=wp.float64, device=device) for x in (q, v, a, dq, dv, da)
    )
    effort, d_effort = inverse(q, v, a, dq=dq, dv=dv, da=da, parameters=parameters)
    return effort.numpy(), d_effort.numpy()


@pytest.mark.parametrize("physical", [False, True], ids=["state", "physical"])
@pytest.mark.parametrize("variant", ["planar", "pcs", "linear", "sigmoid", "floating"])
def test_analytical_local_motion_matches_jets_and_jax(
    variant: str,
    physical: bool,
    make_planar_pcs_model: ModelFactory,
    make_pcs_model: ModelFactory,
    make_gvs_model: ModelFactory,
    native_warp_device: wp.context.Device,
) -> None:
    """The analytical rule composes with the Jet strain and force stages.

    Args:
        variant: Planar or spatial PCS, or the strain field and base of a GVS rod.
        physical: Also vary segment lengths and densities. The second direction
            then moves only these physical inputs.
        make_planar_pcs_model: Planar PCS model factory.
        make_pcs_model: Spatial PCS model factory.
        make_gvs_model: General-joint GVS model factory.
        native_warp_device: Warp device selected by the CPU or CUDA fixture.

    Returns:
        None. Values and directions match the Jet path and JAX autodiff,
        including directions that enter before the local motion and leave
        through the force projection.
    """
    model = _model(variant, make_planar_pcs_model, make_pcs_model, make_gvs_model)
    directions = 3
    q, v, a, dq, dv, da = _states(model, variant, directions)
    design = RodDesignParameters(
        model, young_modulus=2.5e5, shear_modulus=9e4, device=native_warp_device
    )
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
    states = (q, v, a, dq, dv, da)
    effort, d_effort = _effort_jvp(model, native_warp_device, True, *states, parameters)
    jet_effort, jet_d_effort = _effort_jvp(
        model, native_warp_device, False, *states, parameters
    )

    def inertial_effort(q: Any, v: Any, a: Any, length: Any, density: Any) -> Any:
        rod = model.update_link_params(length=length, density=density)
        m, c, g = rod._assemble_dynamics_terms(q, v)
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

    assert_allclose(effort, jet_effort, rtol=1e-12, atol=1e-14)
    assert_allclose(d_effort, jet_d_effort, rtol=1e-12, atol=1e-14)
    assert_allclose(effort, value[::directions], rtol=1e-10, atol=1e-12)
    assert_allclose(d_effort, direction, rtol=1e-10, atol=1e-12)
    assert not d_effort[0::directions].any()
    assert d_effort[1::directions].any()


@pytest.mark.parametrize("variant", ["planar", "pcs", "linear", "sigmoid", "floating"])
def test_analytical_jvp_is_adjoint_to_recorded_vjp(
    variant: str,
    make_planar_pcs_model: ModelFactory,
    make_pcs_model: ModelFactory,
    make_gvs_model: ModelFactory,
    native_warp_device: wp.context.Device,
) -> None:
    """The analytical JVP is the transpose of the production reverse path.

    Args:
        variant: Planar or spatial PCS, or the strain field and base of a GVS rod.
        make_planar_pcs_model: Planar PCS model factory.
        make_pcs_model: Spatial PCS model factory.
        make_gvs_model: General-joint GVS model factory.
        native_warp_device: Warp device selected by the CPU or CUDA fixture.

    Returns:
        None. For seeds ``w`` on the inertia, bias and gravity,
        ``<w, J d>`` from the analytical JVP equals ``<J^T w, d>`` from the
        recorded VJP for every state and direction.
    """
    model = _model(variant, make_planar_pcs_model, make_pcs_model, make_gvs_model)
    directions = 3
    q, v, _, dq, dv, _ = _states(model, variant, directions)
    rows, n = dq.shape[0], model.num_velocities
    rng = np.random.default_rng(31)
    seeds = (
        rng.normal(size=(rows, n, n)),
        rng.normal(size=(rows, n)),
        rng.normal(size=(rows, n)),
    )
    dyn = WarpEvaluator(
        model, device=native_warp_device, batch_size=q.shape[0]
    ).dynamics()
    dyn._analytical_motion = True

    def array(x: np.ndarray) -> wp.array:
        return wp.array(x, dtype=wp.float64, device=native_warp_device)

    _, dots = dyn.prepare_jvp(directions=directions)(
        array(q), array(v), dq=array(dq), dv=array(dv)
    )
    grad_q, grad_v = dyn.prepare_vjp(directions=directions)(
        array(q),
        array(v),
        inertia=array(seeds[0]),
        bias=array(seeds[1]),
        gravity=array(seeds[2]),
    )
    paired = sum(
        np.sum((w * t.numpy()).reshape(rows, -1), axis=1)
        for w, t in zip(seeds, (dots.inertia, dots.bias, dots.gravity), strict=True)
    )
    transposed = np.sum(grad_q.numpy() * dq, axis=1) + np.sum(
        grad_v.numpy() * dv, axis=1
    )
    assert_allclose(paired, transposed, rtol=1e-10, atol=1e-10)
    assert np.abs(paired[1::directions]).min() > 0


@pytest.mark.parametrize("variant", ["planar", "pcs", "linear", "sigmoid", "floating"])
def test_prepared_analytical_jvp_tracks_new_inputs(
    variant: str,
    make_planar_pcs_model: ModelFactory,
    make_pcs_model: ModelFactory,
    make_gvs_model: ModelFactory,
    native_warp_device: wp.context.Device,
) -> None:
    """A prepared analytical JVP with one direction follows every call.

    Args:
        variant: Planar or spatial PCS, or the strain field and base of a GVS rod.
        make_planar_pcs_model: Planar PCS model factory.
        make_pcs_model: Spatial PCS model factory.
        make_gvs_model: General-joint GVS model factory.
        native_warp_device: Warp device selected by the CPU or CUDA fixture.

    Returns:
        None. One callable is reused with changed values, replaced arrays and
        an omitted acceleration direction, and on CUDA through graph replay.
        Each result matches a fresh Jet evaluation of the same inputs.
    """
    model = _model(variant, make_planar_pcs_model, make_pcs_model, make_gvs_model)
    device = native_warp_device
    # Only the states are used; the directions are drawn per call.
    q, v, a, *_ = _states(model, variant, 2)
    rng = np.random.default_rng(37)

    def inputs(shift: int) -> list[np.ndarray]:
        # Rolling the states keeps every pose valid and changes every row.
        states = [np.roll(x, shift, axis=0) for x in (q, v, a)]
        return [*states, *(rng.normal(size=x.shape) for x in states)]

    def expected(x: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        return _effort_jvp(model, device, False, *x)

    def array(x: np.ndarray) -> wp.array:
        return wp.array(x, dtype=wp.float64, device=device)

    dyn = WarpEvaluator(model, device=device, batch_size=q.shape[0]).dynamics()
    dyn._analytical_motion = True
    inverse = dyn.prepare_inverse_dynamics_jvp(directions=1)

    def call(x: list[wp.array], **seed: Any) -> tuple[np.ndarray, np.ndarray]:
        q, v, a, dq, dv, da = x
        seed.setdefault("da", da)
        effort, d_effort = inverse(q, v, a, dq=dq, dv=dv, **seed)
        return effort.numpy(), d_effort.numpy()

    def check(actual: tuple[np.ndarray, np.ndarray], x: list[np.ndarray]) -> None:
        for got, want in zip(actual, expected(x), strict=True):
            assert_allclose(got, want, rtol=1e-12, atol=1e-14)

    first = inputs(0)
    buffers = [array(x) for x in first]
    check(call(buffers), first)

    changed = inputs(1)
    for buffer, x in zip(buffers, changed, strict=True):
        buffer.assign(x)
    check(call(buffers), changed)

    replaced = inputs(2)
    check(call([array(x) for x in replaced]), replaced)
    check(
        call([array(x) for x in replaced], da=None),
        [*replaced[:5], np.zeros_like(replaced[5])],
    )

    if device.is_cuda:
        call(buffers)
        with wp.ScopedCapture(device=device) as capture:
            q_, v_, a_, dq_, dv_, da_ = buffers
            effort, d_effort = inverse(q_, v_, a_, dq=dq_, dv=dv_, da=da_)
        replay = inputs(1)
        for buffer, x in zip(buffers, replay, strict=True):
            buffer.assign(x)
        effort.zero_()
        d_effort.zero_()
        wp.capture_launch(capture.graph)
        check((effort.numpy(), d_effort.numpy()), replay)

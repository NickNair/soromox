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
from soromox.execution.warp import WarpEvaluator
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

    Returns:
        ``M a + bias + gravity`` per state and its directions per row.
    """
    states = q.shape[0]
    dyn = WarpEvaluator(
        model, device=device, batch_size=states
    ).prepare_dynamics_terms()
    dyn._analytical_motion = analytical
    inverse = dyn.prepare_inverse_dynamics_jvp(directions=dq.shape[0] // states)
    q, v, a, dq, dv, da = (
        wp.array(x, dtype=wp.float64, device=device) for x in (q, v, a, dq, dv, da)
    )
    effort, d_effort = inverse(q, v, dq, dv, acceleration=a, d_acceleration=da)
    return effort.numpy(), d_effort.numpy()


@pytest.mark.parametrize("variant", ["planar", "pcs", "linear", "sigmoid", "floating"])
def test_analytical_local_motion_matches_jets_and_jax(
    variant: str,
    make_planar_pcs_model: ModelFactory,
    make_pcs_model: ModelFactory,
    make_gvs_model: ModelFactory,
    native_warp_device: wp.context.Device,
) -> None:
    """The analytical rule composes with the Jet strain and force stages.

    Args:
        variant: Planar or spatial PCS, or the strain field and base of a GVS rod.
        make_planar_pcs_model: Planar PCS model factory.
        make_pcs_model: Spatial PCS model factory.
        make_gvs_model: General-joint GVS model factory.
        native_warp_device: Warp device selected by the CPU or CUDA fixture.

    Returns:
        None. Values and directions match the Jet path and JAX autodiff,
        including a configuration direction that enters before the local
        motion and leaves through the force projection.
    """
    model = _model(variant, make_planar_pcs_model, make_pcs_model, make_gvs_model)
    directions = 3
    q, v, a, dq, dv, da = _states(model, variant, directions)
    effort, d_effort = _effort_jvp(model, native_warp_device, True, q, v, a, dq, dv, da)
    jet_effort, jet_d_effort = _effort_jvp(
        model, native_warp_device, False, q, v, a, dq, dv, da
    )

    def inertial_effort(q: Any, v: Any, a: Any) -> Any:
        m, c, g = model._assemble_dynamics_terms(q, v)
        return m @ a + c + g

    rows = np.repeat(np.arange(q.shape[0]), directions)
    with custom_jvp_mode(False):
        value, direction = jax.vmap(
            lambda x, y, z, dx, dy, dz: jax.jvp(
                inertial_effort, (x, y, z), (dx, dy, dz)
            )
        )(*(jnp.asarray(t[rows]) for t in (q, v, a)), *map(jnp.asarray, (dq, dv, da)))

    assert_allclose(effort, jet_effort, rtol=1e-12, atol=1e-14)
    assert_allclose(d_effort, jet_d_effort, rtol=1e-12, atol=1e-14)
    assert_allclose(effort, value[::directions], rtol=1e-10, atol=1e-12)
    assert_allclose(d_effort, direction, rtol=1e-10, atol=1e-12)
    assert not d_effort[0::directions].any()

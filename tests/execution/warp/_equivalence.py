"""Shared assertions for real JAX/Warp system-equivalence tests."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose

from soromox.autodiff import custom_jvp_mode
from soromox.execution.warp import PlanarGVS
from soromox.systems import GVS, PCS, PlanarPCS
from soromox.systems._inertia_derivatives import inertial_force_with_directions

# Operand tests also import this module when Warp is unavailable.
try:
    import warp as wp
except ImportError:
    wp = None
else:
    from soromox.execution.warp import WarpEvaluator
    from soromox.execution.warp.derivative_method import DerivativeMethod
    from soromox.execution.warp.gvs import prepared_launches as gvs_launches
    from soromox.execution.warp.pcs import prepared_launches as pcs_launches
    from soromox.execution.warp.rod.forward_dynamics import (
        AnalyticalAccelerationJVP,
        JetAccelerationJVP,
    )
    from soromox.execution.warp.rod.inverse_dynamics import (
        AnalyticalInverseDynamicsJVP,
        JetInverseDynamicsJVP,
    )


def _planar_columns(model):
    """Select twist columns in planar velocity order.

    Args:
        model: Planar GVS view of the source rod.

    Returns:
        Base yaw and XY columns for a floating rod, followed by all internal columns.
    """
    if model.floating_base:
        return np.r_[2:5, 6 : model.spatial.num_velocities]
    return np.arange(model.num_velocities)


def _lift_planar_configuration(model, q):
    """Embed the floating pose in the JAX reference configuration.

    Args:
        model: Planar GVS view of the source rod.
        q: Configuration of one rod.

    Returns:
        A scalar-last yaw quaternion and XYZ position followed by internal coordinates,
        or the input for a fixed mount.
    """
    if not model.floating_base:
        return q
    half = q[0] * 0.5
    return jnp.concatenate(
        (jnp.array([0.0, 0.0, jnp.sin(half), jnp.cos(half), q[1], q[2], 0.0]), q[3:])
    )


def jax_dynamics_terms(model, q, v, **link_params):
    """Evaluate JAX mechanics with optional design inputs, projecting XY views.

    Args:
        model: Reference rod or planar GVS view.
        q: Configuration of one rod.
        v: Generalized velocity.
        **link_params: Optional physical changes applied to the source links.

    Returns:
        Mass matrix, velocity bias and gravity in the input velocity coordinates.
    """
    planar = isinstance(model, PlanarGVS)
    source = model.spatial if planar else model
    if planar:
        cols = _planar_columns(model)
        q = _lift_planar_configuration(model, q)
        v = jnp.zeros(source.num_velocities).at[cols].set(v)
    if link_params:
        terms = source.update_link_params(**link_params)._assemble_dynamics_terms(q, v)
    else:
        terms = source.dynamics_terms(q, v, backend="jax")
    if planar:
        matrix, bias, gravity = terms
        return matrix[cols][:, cols], bias[cols], gravity[cols]
    return terms


def jax_material_samples(model, q, points):
    """Evaluate poses and inertial Jacobians in the rod's state coordinates.

    Args:
        model: Reference rod or planar GVS view.
        q: Configuration of one rod.
        points: Material distances from the base.

    Returns:
        Poses and inertial Jacobians in sample order. Planar GVS uses yaw, x and y.
    """
    if not isinstance(model, PlanarGVS):
        return model.forward_kinematics_and_jacobian_inertialframe_abscissa_batched(
            q, jnp.asarray(points), backend="jax"
        )
    h, jac = (
        model.spatial.forward_kinematics_and_jacobian_inertialframe_abscissa_batched(
            _lift_planar_configuration(model, q), jnp.asarray(points)
        )
    )
    pose = jnp.stack(
        (jnp.arctan2(h[:, 1, 0], h[:, 0, 0]), h[:, 0, 3], h[:, 1, 3]), axis=1
    )
    return pose, jac[:, 2:5, :][:, :, _planar_columns(model)]


def planar_gvs_inputs(model, device, worlds=2, directions=2):
    """Generate states and consecutive direction rows in planar coordinates.

    Args:
        model: Planar GVS view of the source rod.
        device: Warp device that owns the arrays.
        worlds: Number of independent configurations.
        directions: Number of seeds per configuration.

    Returns:
        Three arrays for q, v and a followed by their seeds. The first three have one
        row per world and the last three have one row per direction per world.
    """
    rng = np.random.default_rng(427)
    return [
        wp.array(
            rng.normal(scale=0.2, size=(rows, model.num_velocities)), device=device
        )
        for rows in [worlds] * 3 + [worlds * directions] * 3
    ]


def assert_backend_equivalence(
    jax_model: Any,
    warp_model: Any,
    q: jnp.ndarray,
    v: jnp.ndarray,
    y: jnp.ndarray,
) -> None:
    """Compare public dynamics APIs for scalar and batched execution.

    Args:
        jax_model: Model configured to use JAX/XLA dynamics assembly.
        warp_model: Parameter-identical model configured to use Warp assembly.
        q: Two-dimensional batch of generalized coordinates.
        v: Velocity batch matching ``q``.
        y: Batched first-order states formed as ``[q, v]``.
    """

    expected_batch = jax_model.dynamics_terms(q, v)
    actual_batch = warp_model.dynamics_terms(q, v)
    actual_mapped = jax.vmap(warp_model.dynamics_terms)(q, v)
    actual_scalar = warp_model.dynamics_terms(q[0], v[0])

    for result in (actual_batch, actual_mapped):
        for actual, expected in zip(result, expected_batch, strict=True):
            assert_allclose(actual, expected, rtol=2e-8, atol=2e-10)
    for actual, expected in zip(actual_scalar, expected_batch, strict=True):
        assert_allclose(actual, expected[0], rtol=2e-8, atol=2e-10)

    def terms_objective(model: Any, q_value: jnp.ndarray) -> jnp.ndarray:
        """Reduce public dynamics terms to a scalar differentiation target."""

        inertia, coriolis_v, gravity = model.dynamics_terms(q_value, v[0])
        return jnp.sum(inertia) + 0.25 * jnp.sum(coriolis_v) - 0.5 * jnp.sum(gravity)

    expected_gradient = jax.grad(lambda q_: terms_objective(jax_model, q_))(q[0])
    actual_gradient = jax.grad(lambda q_: terms_objective(warp_model, q_))(q[0])
    assert_allclose(actual_gradient, expected_gradient, rtol=3e-8, atol=3e-10)

    t = jnp.asarray(0.125, dtype=jnp.float64)
    u = jnp.zeros((jax_model.num_actuators,), dtype=jnp.float64)
    tau_ext = jnp.linspace(-0.01, 0.015, jax_model.num_internal_dofs, dtype=jnp.float64)
    actuation_args = (u, tau_ext)
    expected_forward = jax.vmap(
        jax_model.forward_dynamics,
        in_axes=(None, 0, None),
    )(t, y, actuation_args)
    actual_forward = jax.vmap(
        warp_model.forward_dynamics,
        in_axes=(None, 0, None),
    )(t, y, actuation_args)
    actual_forward_scalar = warp_model.forward_dynamics(t, y[0], actuation_args)

    assert_allclose(actual_forward, expected_forward, rtol=3e-8, atol=3e-10)
    assert_allclose(
        actual_forward_scalar,
        expected_forward[0],
        rtol=3e-8,
        atol=3e-10,
    )

    expected_forward_gradient = jax.grad(
        lambda y_: jnp.sum(jax_model.forward_dynamics(t, y_, actuation_args))
    )(y[0])
    actual_forward_gradient = jax.grad(
        lambda y_: jnp.sum(warp_model.forward_dynamics(t, y_, actuation_args))
    )(y[0])
    assert_allclose(
        actual_forward_gradient,
        expected_forward_gradient,
        rtol=3e-8,
        atol=3e-10,
    )


def inertial_force_jvp(
    model: PCS | GVS | PlanarPCS | PlanarGVS,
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
        model: Fixed or floating planar or spatial PCS or GVS model.
        device: Warp device.
        q: Configurations, shape ``(E, Nq)``.
        v: Velocities, shape ``(E, N)``.
        a: Accelerations, shape ``(E, N)``.
        dq: Configuration directions grouped by state, shape ``(E * D, Nq)``.
        dv: Velocity directions grouped by state, shape ``(E * D, N)``.
        da: Acceleration directions grouped by state, shape ``(E * D, N)``.

    Returns:
        Inertial force of shape ``(E, N)`` and its variations of shape
        ``(E * D, N)``.
    """
    family = gvs_launches if isinstance(model, (GVS, PlanarGVS)) else pcs_launches
    states = q.shape[0]
    launch = family.inertial_force_and_jvp(
        model, states, device, directions=dq.shape[0] // states
    )
    outputs = tuple(wp.empty(x.shape, dtype=wp.float64, device=device) for x in (v, dv))
    launch(
        *(wp.array(x, dtype=wp.float64, device=device) for x in (q, v, a, dq, dv, da)),
        outputs,
    )
    return tuple(output.numpy() for output in outputs)


def _check_jet_methods(model, device, inputs, force, force_jvp):
    """Check the full recurrence against both methods from the prepared evaluator.

    Args:
        model: Fixed or floating PlanarPCS, PCS or GVS.
        device: Warp device.
        inputs: State and direction arrays in state order.
        force: Force from the recurrence.
        force_jvp: Force directions from the recurrence.

    Returns:
        None. Checks the primal and every direction for each method.
    """
    q, v, a, dq, dv, da = (wp.array(x, dtype=wp.float64, device=device) for x in inputs)
    dyn = WarpEvaluator(model, device=device, batch_size=q.shape[0]).dynamics()
    directions = dq.shape[0] // q.shape[0]
    jets = dyn.prepare_inverse_dynamics_jvp(directions=directions)
    local = JetInverseDynamicsJVP(
        dyn, directions=directions, derivative_method=DerivativeMethod.ANALYTICAL
    )
    recurrence = dyn.prepare_inverse_dynamics_jvp(
        directions=directions, derivative_method=DerivativeMethod.ANALYTICAL
    )
    assert isinstance(jets, JetInverseDynamicsJVP)
    assert isinstance(recurrence, AnalyticalInverseDynamicsJVP)
    for inverse in (jets, local, recurrence):
        value, direction = inverse(q, v, a, dq=dq, dv=dv, da=da)
        assert_allclose(force, value.numpy(), rtol=1e-12, atol=1e-14)
        assert_allclose(force_jvp, direction.numpy(), rtol=1e-12, atol=1e-14)


def inertial_directions(
    n: int, seed: int, nq: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Draw one state and its isolated and mixed directions.

    Args:
        n: Number of velocities.
        seed: Random seed.
        nq: Configuration width. Defaults to the velocity width.

    Returns:
        A state, then unit seeds for q, v and a, two mixed seeds and a zero seed.
    """
    rng = np.random.default_rng(seed)
    nq = n if nq is None else nq
    q = rng.uniform(-0.3, 0.3, nq)
    if nq != n:
        # The base quaternion is normalized inside the model.
        q[:4] *= (0.6 if seed % 2 else 1.8) / np.linalg.norm(q[:4])
    v, a = rng.normal(size=(2, n))
    width = nq + 2 * n
    seeds = np.vstack((np.eye(width), rng.normal(size=(2, width)), np.zeros(width)))
    dq, dv, da = np.split(seeds, (nq, nq + n), axis=1)
    return q, v, a, dq, dv, da


def one_direction_per_world(*state: np.ndarray) -> tuple[np.ndarray, ...]:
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


def assert_inverse_dynamics_jvp(model, device, *, check_curvature=False):
    """Compare both Warp methods with JAX and check the mass matrix columns."""

    def effort(q, v, a):
        """Assemble the JAX inverse dynamics reference.

        Args:
            q: Configuration of one rod.
            v: Generalized velocity.
            a: Generalized acceleration.

        Returns:
            Generalized effort including bias and gravity.
        """
        m, c, g = model._assemble_dynamics_terms(q, v)
        return m @ a + c + g

    n = model.num_velocities
    seeds = (6, 7) if model.is_planar else (3, 4)
    samples = [inertial_directions(n, seed, model.num_coordinates) for seed in seeds]
    if check_curvature:
        # Exercise the straight limit and the trigonometric branch.
        samples[0][0][:] = 0.0
        samples[1][0][0] = 4.2
    inputs = tuple(
        np.stack(x) if i < 3 else np.concatenate(x)
        for i, x in enumerate(zip(*samples, strict=True))
    )
    force, force_jvp = inertial_force_jvp(model, device, *inputs)
    _check_jet_methods(model, device, inputs, force, force_jvp)
    rows = len(force_jvp) // len(samples)
    for e, (qe, ve, ae, dqe, dve, dae) in enumerate(samples):
        x = tuple(jnp.asarray(value) for value in (qe, ve, ae))
        jvp = force_jvp[e * rows : (e + 1) * rows]
        if not model.is_planar:
            value, directions = inertial_force_with_directions(
                model, *x, *(jnp.asarray(d.T) for d in (dqe, dve, dae))
            )
            assert_allclose(force[e], value, rtol=1e-12, atol=1e-14)
            assert_allclose(jvp, directions.T, rtol=1e-12, atol=1e-14)
        with custom_jvp_mode(False):
            mass = model._assemble_dynamics_terms(x[0], x[1])[0]
            value = effort(*x)
            autodiff = jax.vmap(lambda d, e, f, x=x: jax.jvp(effort, x, (d, e, f))[1])(
                *(jnp.asarray(d) for d in (dqe, dve, dae))
            )
        assert_allclose(force[e], value, rtol=1e-10, atol=1e-12)
        assert_allclose(jvp, autodiff, rtol=1e-10, atol=1e-12)
        start = model.num_coordinates + n
        assert_allclose(jvp[start : start + n].T, mass, rtol=1e-12, atol=1e-14)
        if model.floating_base:
            base = 3 if model.is_planar else 6
            assert np.linalg.norm(mass[:base, base:]) > 0
            if model.is_planar:
                assert not jvp[1:3].any()
            else:
                assert_allclose(qe[:4] @ jvp[:4], 0, atol=1e-13)
                assert not jvp[4:7].any()
        assert not jvp[-1].any()

    # Compare shared state terms with one independent state per direction.
    alone = inertial_force_jvp(model, device, *one_direction_per_world(*samples[0]))
    assert_allclose(alone[1], force_jvp[:rows], rtol=1e-12, atol=1e-14)
    assert_allclose(
        alone[0], np.repeat(force[:1], rows, axis=0), rtol=1e-12, atol=1e-14
    )


def assert_acceleration_jvp(model, device, *, check_curvature=False):
    """Compare both acceleration methods with JAX and check the force columns.

    The applied force plays the role of the prescribed acceleration in the
    inverse dynamics samples, so the force seeds are the acceleration seeds.

    Args:
        model: Fixed or floating PlanarPCS, PCS or GVS.
        device: Warp device.
        check_curvature: Include a straight state and a large rotation.

    Returns:
        None. Checks every state and direction, including the zero seed.
    """

    def acceleration(q, v, force):
        """Solve the JAX equation of motion.

        Args:
            q: Configuration of one rod.
            v: Generalized velocity.
            force: Applied generalized force.

        Returns:
            Acceleration after subtracting bias and gravity.
        """
        m, c, g = model._assemble_dynamics_terms(q, v)
        return jnp.linalg.solve(m, force - c - g)

    n, nq = model.num_velocities, model.num_coordinates
    seeds = (6, 7) if model.is_planar else (3, 4)
    samples = [inertial_directions(n, seed, nq) for seed in seeds]
    if check_curvature:
        samples[0][0][:] = 0.0
        samples[1][0][0] = 4.2
    inputs = tuple(
        np.stack(x) if i < 3 else np.concatenate(x)
        for i, x in enumerate(zip(*samples, strict=True))
    )
    q, v, force, dq, dv, dforce = (
        wp.array(x, dtype=wp.float64, device=device) for x in inputs
    )
    states = len(samples)
    directions = dq.shape[0] // states
    dyn = WarpEvaluator(model, device=device, batch_size=states).dynamics()
    analytical = dyn.prepare_acceleration_jvp(
        directions=directions, derivative_method=DerivativeMethod.ANALYTICAL
    )
    assert isinstance(analytical, AnalyticalAccelerationJVP)
    results = [
        tuple(
            x.numpy().copy()
            for x in solve(
                q, v, dq=dq, dv=dv, applied_force=force, dapplied_force=dforce
            )
        )
        for solve in (
            analytical,
            dyn.prepare_acceleration_jvp(directions=directions),
            JetAccelerationJVP(
                dyn,
                directions=directions,
                derivative_method=DerivativeMethod.ANALYTICAL,
            ),
        )
    ]

    def close(actual, expected, tolerance):
        """Compare relative to the largest entry.

        Light floating rods have ill-conditioned mass matrices, so entries
        formed by cancellation differ by rounding of the solve.
        """
        scale = max(np.abs(expected).max(), 1.0)
        assert_allclose(actual, expected, rtol=0.0, atol=tolerance * scale)

    a, da = results[0]
    for value, tangent in results[1:]:
        close(a, value, 1e-12)
        close(da, tangent, 1e-12)
    for e, (qe, ve, fe, dqe, dve, dfe) in enumerate(samples):
        x = tuple(jnp.asarray(value) for value in (qe, ve, fe))
        jvp = da[e * directions : (e + 1) * directions]
        with custom_jvp_mode(False):
            mass = np.asarray(model._assemble_dynamics_terms(x[0], x[1])[0])
            autodiff = jax.vmap(
                lambda d, e, f, x=x: jax.jvp(acceleration, x, (d, e, f))[1]
            )(*(jnp.asarray(d) for d in (dqe, dve, dfe)))
            value = acceleration(*x)
        close(a[e], np.asarray(value), 1e-11)
        close(jvp, np.asarray(autodiff), 1e-10)
        # Unit force seeds give the inverse mass matrix columns.
        start = nq + n
        assert_allclose(mass @ jvp[start : start + n].T, np.eye(n), atol=1e-10)
        assert not jvp[-1].any()

    # Shared state terms equal one independent state per direction.
    alone = one_direction_per_world(*samples[0])
    single = WarpEvaluator(model, device=device, batch_size=directions).dynamics()
    solve = single.prepare_acceleration_jvp(
        derivative_method=DerivativeMethod.ANALYTICAL
    )
    q1, v1, f1, dq1, dv1, df1 = (
        wp.array(x, dtype=wp.float64, device=device) for x in alone
    )
    _, tangent = solve(q1, v1, dq=dq1, dv=dv1, applied_force=f1, dapplied_force=df1)
    close(tangent.numpy(), da[:directions], 1e-12)


__all__ = [
    "assert_acceleration_jvp",
    "assert_backend_equivalence",
    "assert_inverse_dynamics_jvp",
    "inertial_directions",
    "inertial_force_jvp",
    "one_direction_per_world",
]

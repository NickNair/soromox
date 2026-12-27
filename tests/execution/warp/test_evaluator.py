"""Contracts shared by prepared native PCS and GVS operations."""

from dataclasses import replace
from types import SimpleNamespace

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
from soromox.execution.warp import PlanarGVS, RodDesignParameters, WarpEvaluator
from soromox.execution.warp.common.recorded import RecordedGraph
from soromox.execution.warp.derivative_method import (
    DerivativeMethod,
    derivative_method_code,
)
from soromox.execution.warp.gvs import prepared_launches as gvs_launches
from soromox.execution.warp.gvs import recording as gvs_recording
from soromox.execution.warp.pcs import prepared_launches as pcs_launches
from soromox.execution.warp.recording.dynamics import (
    DenseDynamicsBatch,
    RecordedDynamicsBatch,
)
from soromox.execution.warp.recording.kinematics import RecordedKinematicsBatch
from soromox.execution.warp.rod.cells.grid import RodCellGrid
from soromox.execution.warp.rod.forward_dynamics import (
    AnalyticalAccelerationJVP,
    JetAccelerationJVP,
)
from soromox.execution.warp.rod.inverse_dynamics import (
    JetInverseDynamicsJVP,
    prepare_inertial_force_and_jvp,
)
from soromox.execution.warp.rod.operands import (
    PlanarPointOperands,
    SpatialPointOperands,
)
from soromox.execution.warp.rod.points.grid import RodPointGrid
from soromox.systems import GVS, PCSStructure, PlanarPCSStructure

from ._equivalence import (
    inertial_directions,
    inertial_force_jvp,
    jax_dynamics_terms,
    jax_material_samples,
)


@pytest.mark.parametrize(
    "family, constant_segments",
    [
        ("planar_pcs", ()),
        ("pcs", ()),
        ("gvs", ()),
        ("planar_gvs", ()),
        pytest.param("gvs", (0, 1), id="gvs-constant"),
        pytest.param("gvs", (1,), id="gvs-mixed"),
    ],
)
@pytest.mark.parametrize("floating", [False, True])
def test_forward(
    make_rod_model, family, constant_segments, floating, native_warp_device
):
    """Compare dense native launches with JAX, including reduced outputs.

    Args:
        make_rod_model: Reference rod factory.
        family: Rod family.
        constant_segments: GVS links with order zero on every active row.
        floating: Include the base configuration and velocity.
        native_warp_device: CPU or CUDA device.

    Returns:
        None. Checks both rows, runtime samples and repeated launches.
    """
    model = make_rod_model(
        family, floating_base=floating, constant_segments=constant_segments
    )
    rng = np.random.default_rng(17)
    q = rng.uniform(-0.12, 0.12, (2, model.num_coordinates))
    if floating and not model.is_planar:
        q[:, :4] /= np.linalg.norm(q[:, :4], axis=1, keepdims=True)
    v = rng.normal(size=(2, model.num_velocities))
    s = np.array([[0.17, 0.06, 0.0], [0.02, 0.09, 0.16]])
    device = native_warp_device
    rod = WarpEvaluator(model, device=device, batch_size=2)
    dyn = rod.dynamics()
    terms = dyn.allocate_outputs()
    q_wp, v_wp, distances = (
        wp.array(x, dtype=wp.float64, device=device) for x in (q, v, s)
    )
    dyn.evaluate(q=q_wp, v=v_wp, outputs=terms)
    dyn.evaluate(q_wp, v_wp, outputs=terms)
    for i in range(2):
        ref = jax_dynamics_terms(model, jnp.asarray(q[i]), jnp.asarray(v[i]))
        for value, expected in zip(
            (terms.inertia, terms.bias, terms.gravity), ref, strict=True
        ):
            assert_allclose(value.numpy()[i], expected, rtol=2e-8, atol=2e-9)
    for mode in ("pose", "jacobian", "both"):
        kin = rod.kinematics(num_samples=3, outputs=mode)
        samples = kin.allocate_outputs()
        kin.evaluate(q=q_wp, outputs=samples, s=distances)
        for i in range(2):
            poses, jac = jax_material_samples(model, jnp.asarray(q[i]), s[i])
            if mode != "jacobian":
                assert_allclose(samples.poses.numpy()[i], poses, rtol=2e-8, atol=2e-9)
            if mode != "pose":
                assert_allclose(
                    samples.inertial_jacobians.numpy()[i], jac, rtol=2e-8, atol=2e-9
                )


@pytest.mark.parametrize("floating", [False, True])
@pytest.mark.parametrize(
    "family",
    [
        "planar_pcs",
        "planar_gvs",
        "planar_pcs-rotation",
        "pcs",
        "pcs-rotation",
        "gvs",
        "sigmoid",
    ],
)
def test_rod_jvp(
    make_rod_model,
    family,
    floating,
    native_warp_device,
):
    """Compare directional dynamics and material samples with centered differences.

    Args:
        make_rod_model: Reference rod factory.
        family: Rod family or special rotation or strain case.
        floating: Include the base and its rotation direction.
        native_warp_device: CPU or CUDA device.

    Returns:
        None. Checks the values and derivatives for both rows of a batch.
    """
    model = make_rod_model(family.removesuffix("-rotation"), floating_base=floating)
    rng = np.random.default_rng(31)
    q = rng.uniform(-0.2, 0.2, (2, model.num_coordinates))
    if floating and not model.is_planar:
        q[:, :4] /= np.linalg.norm(q[:, :4], axis=1, keepdims=True)
    if family == "planar_pcs-rotation":
        # Include straight segments and both signs beyond the series cutoff.
        internal = q[:, 3:] if floating else q
        internal[0] = 0.0
        internal[1, 0] = 4.5
        internal[1, internal.shape[1] // 2] = -6.0
    if family == "pcs-rotation":
        # Exercise both the straight limit and rotations beyond the series
        # cutoff within a single cell, with simultaneous axial strain.
        internal = q[:, 7:] if floating else q
        internal[0] = 0.0
        internal[1, :4] = [8.0, -6.0, 0.12, 0.05]
    v = rng.normal(size=(2, model.num_velocities))
    dq, dv = rng.normal(size=q.shape), rng.normal(size=v.shape)
    dyn = WarpEvaluator(model, device=native_warp_device, batch_size=2).dynamics()

    def array(x):
        """Copy a host array to the evaluator device.

        Args:
            x: State or direction as a NumPy array.

        Returns:
            Contiguous FP64 Warp array.
        """
        return wp.array(x, dtype=wp.float64, device=native_warp_device)

    state = tuple(map(array, (q, v, dq, dv)))
    values, dots = dyn.jvp(*state[:2], dq=state[2], dv=state[3])
    forces, dforces = dyn.jvp(
        *state[:2], dq=state[2], dv=state[3], include_inertia=False
    )
    for actual, full in ((forces, values), (dforces, dots)):
        assert actual.inertia is None
        assert_allclose(actual.bias.numpy(), full.bias.numpy())
        assert_allclose(actual.gravity.numpy(), full.gravity.numpy())

    def run(t):
        """Evaluate ordinary dynamics at a perturbed state.

        Args:
            t: Scale applied to both input directions.

        Returns:
            Dynamics terms at the perturbed state.
        """
        out = dyn.allocate_outputs()
        dyn.evaluate(array(q + t * dq), array(v + t * dv), out)
        return out

    eps = 1e-5
    ref, lo, hi = run(0), run(-eps), run(eps)
    for name in ("inertia", "bias", "gravity"):
        assert_allclose(
            getattr(values, name).numpy(),
            getattr(ref, name).numpy(),
            rtol=2e-9,
            atol=2e-11,
        )
        expected = (getattr(hi, name).numpy() - getattr(lo, name).numpy()) / (2 * eps)
        assert_allclose(getattr(dots, name).numpy(), expected, rtol=1e-6, atol=2e-8)
    kin = dyn.owner.kinematics(material_points=[0.0, 0.037, 0.091])
    poses, tangents = kin.jvp(array(q), dq=array(dq))

    def samples(t):
        """Evaluate ordinary samples at a perturbed configuration.

        Args:
            t: Scale applied to the configuration direction.

        Returns:
            World transforms and geometric Jacobians.
        """
        out = kin.allocate_outputs()
        kin.evaluate(array(q + t * dq), out)
        return out

    for value, dot, expected, left, right in zip(
        poses, tangents, samples(0), samples(-eps), samples(eps), strict=True
    ):
        assert_allclose(value.numpy(), expected.numpy(), atol=2e-10)
        assert_allclose(
            dot.numpy(),
            (right.numpy() - left.numpy()) / (2 * eps),
            rtol=1e-6,
            atol=2e-8,
        )


@pytest.mark.parametrize(
    "family", ["planar_pcs", "planar_gvs", "pcs", "gvs", "sigmoid"]
)
@pytest.mark.parametrize("floating", [False, True])
def test_acceleration_jvp(
    make_rod_model,
    family,
    floating,
    native_warp_device,
):
    """Check the implicit solve against explicit inertia derivatives and differences.

    Args:
        make_rod_model: Reference rod factory.
        family: Rod family or special rotation or strain case.
        floating: Include base coordinates and velocities.
        native_warp_device: CPU or CUDA device.

    Returns:
        None. Checks mixed state and force directions and workspace reuse.
    """
    model = make_rod_model(family, floating_base=floating, fixed_mount=floating)
    device = native_warp_device
    states, directions = 2, 4
    rows = states * directions
    nq, n = model.num_coordinates, model.num_velocities
    rng = np.random.default_rng(137)
    dyn = WarpEvaluator(model, device=device, batch_size=states).dynamics()
    solve = dyn.prepare_acceleration_jvp(directions=directions)
    analytical = (
        None
        if family == "sigmoid"
        else dyn.prepare_acceleration_jvp(
            directions=directions, derivative_method=DerivativeMethod.ANALYTICAL
        )
    )
    inverse = dyn.prepare_inverse_dynamics_jvp(directions=directions)
    action = dyn.prepare_inertia_action_jvp(directions=directions)
    energy = dyn.prepare_kinetic_energy_jvp(directions=directions)
    full = dyn.prepare_jvp(directions=directions)
    out = dyn.allocate_outputs()

    def array(x):
        """Upload one input.

        Args:
            x: Host matrix.

        Returns:
            Device matrix.
        """
        return wp.array(x, device=device, dtype=wp.float64)

    def reference(q, v, force):
        """Solve ordinary forward dynamics independently.

        Args:
            q: Configuration rows.
            v: Velocity rows.
            force: Applied forces.

        Returns:
            Generalized accelerations.
        """
        dyn.evaluate(array(q), array(v), out)
        rhs = force - out.bias.numpy() - out.gravity.numpy()
        return np.linalg.solve(out.inertia.numpy(), rhs[..., None])[..., 0]

    for _ in range(2):
        q, v, force = [rng.normal(size=(states, width)) * 0.1 for width in (nq, n, n)]
        if floating and not model.is_planar:
            q[:, :4] /= np.linalg.norm(q[:, :4], axis=1, keepdims=True)
        if family == "sigmoid":
            # A flat sigmoid makes width and center locally unobservable.
            start = 7 if floating else 1
            q[:, start : start + 3] += [1.0, 7.0, 0.5]
        dq, dv, df = [rng.normal(size=(rows, width)) * 0.2 for width in (nq, n, n)]
        dq[0], dv[0] = 0, 0
        state = tuple(map(array, (q, v, dq, dv)))
        applied_force, dapplied_force = array(force), array(df)
        a, da = solve(
            *state[:2],
            dq=state[2],
            dv=state[3],
            applied_force=applied_force,
            dapplied_force=dapplied_force,
        )
        expected = reference(q, v, force)
        assert_allclose(a.numpy(), expected, rtol=2e-7, atol=1e-7)
        if analytical is not None:
            a_full, da_full = analytical(
                *state[:2],
                dq=state[2],
                dv=state[3],
                applied_force=applied_force,
                dapplied_force=dapplied_force,
            )
            assert_allclose(a_full.numpy(), a.numpy(), rtol=1e-10, atol=1e-12)
            assert_allclose(da_full.numpy(), da.numpy(), rtol=1e-10, atol=1e-10)
            # Independently check the differentiated residual using Jet inverse dynamics.
            effort, deffort = inverse(
                *state[:2], a_full, dq=state[2], dv=state[3], da=da_full
            )
            assert_allclose(effort.numpy(), force, atol=2e-7)
            assert_allclose(deffort.numpy(), df, atol=2e-7)
        values, dots = full(*state[:2], dq=state[2], dv=state[3])
        # A prescribed acceleration must recover both the applied force
        # and its derivative, including each state's force-only direction.
        effort, deffort = inverse(*state[:2], dq=state[2], dv=state[3], a=a, da=da)
        assert_allclose(effort.numpy(), force, atol=2e-7)
        assert_allclose(deffort.numpy(), df, atol=2e-7)

        # Test an arbitrary vector independently of the acceleration solve.
        x, dx = array(force), array(df)
        repeated = np.repeat(force, directions, axis=0)
        mass, dmass = values.inertia.numpy(), dots.inertia.numpy()
        product = np.einsum("rij,rj->ri", mass, repeated)
        variation = np.einsum("rij,rj->ri", dmass, repeated)
        total = variation + np.einsum("rij,rj->ri", mass, df)
        value, dot = action(state[0], x, dq=state[2], dx=dx)
        assert_allclose(value.numpy(), product[::directions], atol=2e-10)
        assert_allclose(dot.numpy(), total, atol=2e-10)
        _, fixed = action(state[0], x, dq=state[2])
        assert_allclose(fixed.numpy(), variation, atol=2e-10)
        effort, deffort = inverse(
            *state[:2],
            dq=state[2],
            dv=state[3],
            a=x,
            passive_force=x,
            dpassive_force=dx,
        )
        expected_force = product + values.bias.numpy() + values.gravity.numpy()
        expected_dot = variation + dots.bias.numpy() + dots.gravity.numpy()
        assert_allclose(
            effort.numpy(), expected_force[::directions] + force, atol=2e-10
        )
        assert_allclose(deffort.numpy(), expected_dot + df, atol=2e-10)

        kinetic, dkinetic = energy(*state[:2], dq=state[2], dv=state[3])
        velocity = np.repeat(v, directions, axis=0)
        momentum = np.einsum("rij,rj->ri", mass, velocity)
        work = np.einsum("ri,ri->r", momentum, dv)
        work += 0.5 * np.einsum("ri,rij,rj->r", velocity, dmass, velocity)
        assert_allclose(
            kinetic.numpy(), 0.5 * (v * momentum[::directions]).sum(axis=1), atol=2e-10
        )
        assert_allclose(dkinetic.numpy(), work, atol=2e-10)

        rhs = df - dots.bias.numpy() - dots.gravity.numpy()
        rhs -= np.einsum(
            "rij,rj->ri", dots.inertia.numpy(), np.repeat(expected, directions, axis=0)
        )
        dense = np.linalg.solve(values.inertia.numpy(), rhs[..., None])[..., 0]
        assert_allclose(da.numpy(), dense, rtol=2e-6, atol=2e-6)
        eps = 1e-5
        idx = slice(1, None, directions)
        hi = reference(q + eps * dq[idx], v + eps * dv[idx], force + eps * df[idx])
        lo = reference(q - eps * dq[idx], v - eps * dv[idx], force - eps * df[idx])
        diff = (hi - lo) / (2 * eps)
        rel = np.linalg.norm(da.numpy()[idx] - diff, axis=1) / np.linalg.norm(
            diff, axis=1
        )
        assert np.max(rel) < 1e-5
    # Exchange the first and last directions in each world. PlanarPCS
    # projects the first with the mass matrix and all others after the solve.
    reordered = np.arange(rows).reshape(states, directions)[:, [-1, 0]].ravel()
    methods = [DerivativeMethod.AUTODIFF]
    if analytical is not None:
        methods.append(DerivativeMethod.ANALYTICAL)
    for method in methods:
        pair = dyn.prepare_acceleration_jvp(directions=2, derivative_method=method)
        pair_a, pair_da = pair(
            *state[:2],
            dq=array(dq[reordered]),
            dv=array(dv[reordered]),
            applied_force=applied_force,
            dapplied_force=array(df[reordered]),
        )
        assert_allclose(pair_a.numpy(), a.numpy(), rtol=2e-8, atol=2e-8)
        assert_allclose(pair_da.numpy(), da.numpy()[reordered], rtol=2e-8, atol=2e-8)

        # Default one-direction calls use one row per state throughout.
        single = dyn.prepare_acceleration_jvp(derivative_method=method)
        single_a, single_da = single(
            *state[:2],
            dq=array(dq[idx]),
            dv=array(dv[idx]),
            applied_force=applied_force,
            dapplied_force=array(df[idx]),
        )
        assert_allclose(single_a.numpy(), a.numpy(), rtol=2e-8, atol=2e-8)
        assert_allclose(single_da.numpy(), da.numpy()[idx], rtol=2e-8, atol=2e-8)
    for prepared in (solve, analytical):
        if prepared is None:
            continue
        with wp.Tape(), pytest.raises(RuntimeError, match="tape"):
            prepared(
                *state[:2],
                dq=state[2],
                dv=state[3],
                applied_force=applied_force,
                dapplied_force=dapplied_force,
            )
        with pytest.raises(ValueError, match="FP64"):
            prepared(
                *state[:2],
                dq=state[2],
                dv=state[3],
                applied_force=applied_force,
                dapplied_force=applied_force,
            )


@pytest.mark.parametrize("factory", ["make_planar_pcs_model", "make_pcs_model"])
def test_prepared_jvp_bindings(request, factory, native_warp_device, monkeypatch):
    """Reuse launch arguments while reading the latest contents of each array.

    Args:
        request: Fixture resolver.
        factory: Planar or spatial model factory.
        native_warp_device: CPU or CUDA device.
        monkeypatch: Track unexpected dispatch work on a repeated call.

    Returns:
        None. Checks binding reuse, optional inputs and replacement arrays.
    """
    model = request.getfixturevalue(factory)("jax")
    device = native_warp_device
    dyn = WarpEvaluator(model, device=device).dynamics()
    terms = dyn.prepare_jvp()
    solve = dyn.prepare_acceleration_jvp()
    inverse = dyn.prepare_inverse_dynamics_jvp()
    action = dyn.prepare_inertia_action_jvp()
    energy = dyn.prepare_kinetic_energy_jvp()
    q = wp.zeros((1, model.num_coordinates), dtype=wp.float64, device=device)
    v = wp.zeros((1, model.num_velocities), dtype=wp.float64, device=device)
    dq, dv = wp.zeros_like(q), wp.zeros_like(v)
    a, da = wp.zeros_like(v), wp.zeros_like(v)
    passive, dpassive = wp.zeros_like(v), wp.zeros_like(v)
    state = (q, v, dq, dv)

    def evaluate():
        """Run all prepared paths on the same buffers.

        Returns:
            Required effort and its direction.
        """
        terms(*state[:2], dq=state[2], dv=state[3])
        solve(
            *state[:2],
            dq=state[2],
            dv=state[3],
            applied_force=passive,
            dapplied_force=dpassive,
        )
        action(q, a, dq=dq, dx=da)
        energy(*state[:2], dq=state[2], dv=state[3])
        return inverse(
            *state[:2],
            dq=state[2],
            dv=state[3],
            a=a,
            da=da,
            passive_force=passive,
            dpassive_force=dpassive,
        )

    def unexpected(*args, **kwargs):
        """Reject launch preparation, rebinding or copying on repeated calls.

        Args:
            *args: Positional Warp arguments.
            **kwargs: Named Warp arguments.

        Returns:
            None. Fails the test if called.
        """
        pytest.fail("Repeated JVP prepared a launch, rebound inputs or copied data")

    initial, _ = evaluate()
    gravity = initial.numpy().copy()
    passive.fill_(2.0)
    dpassive.fill_(3.0)
    with monkeypatch.context() as patch:
        patch.setattr(wp.Launch, "set_param_at_index", unexpected)
        patch.setattr(wp, "copy", unexpected)
        patch.setattr(wp, "launch", unexpected)
        value, dot = evaluate()
    assert_allclose(value.numpy(), gravity + 2.0)
    assert_allclose(dot.numpy(), 3.0)

    # Replace just the vector and remove one optional input at a time.
    x = wp.ones_like(a)
    product, _ = action(q, x, dq=dq)
    expected = gravity + product.numpy()
    value, dot = inverse(
        *state[:2], dq=state[2], dv=state[3], a=x, dpassive_force=dpassive
    )
    assert_allclose(value.numpy(), expected, atol=1e-12)
    assert_allclose(dot.numpy(), 3.0)
    value, dot = inverse(
        *state[:2], dq=state[2], dv=state[3], a=x, passive_force=passive
    )
    assert_allclose(value.numpy(), expected + 2.0)
    assert_allclose(dot.numpy(), 0.0, atol=1e-12)
    with pytest.raises(ValueError, match="FP64"):
        inverse(
            *state[:2],
            dq=state[2],
            dv=state[3],
            a=x,
            da=wp.zeros(x.shape, device=device, dtype=wp.float32),
        )


@pytest.mark.parametrize("factory", ["make_planar_pcs_model", "make_pcs_model"])
@pytest.mark.parametrize("floating", [False, True])
@pytest.mark.parametrize("full", [False, True])
def test_pcs_point_operands(request, factory, floating, full, native_warp_device):
    """Share authored arrays across independent plans without sharing output buffers.

    Args:
        request: Pytest request used to resolve the model fixture.
        factory: Name of the planar or spatial PCS fixture.
        floating: Whether to include a floating base.
        full: Whether to supply full sectional inertia matrices.
        native_warp_device: Device for the prepared plans.

    Returns:
        None. Checks lazy construction, shared inputs and independent outputs.
    """
    model = request.getfixturevalue(factory)("jax")
    if full:
        model = model.update_link_params(sectional_inertia=model.M_segments)
    if floating:
        model = type(model)(model.params, floating_base=True)
    owner = WarpEvaluator(model, device=native_warp_device, batch_size=2)
    dynamics = owner.dynamics()
    grid = owner._point_grid
    assert isinstance(grid, RodPointGrid)
    assert grid.device == owner.device
    assert grid.operands.floating == floating
    assert grid.operands.num_velocities == model.num_velocities
    if grid.device.is_cuda:
        with pytest.raises(ValueError, match="different device"):
            prepare_inertial_force_and_jvp(grid, 2, "cpu")
    assert "derivative_operands" not in vars(grid)
    assert "_recorders" not in vars(owner)
    assert "_planar_recording" not in vars(owner)
    dynamics.prepare_inverse_dynamics_jvp(derivative_method="analytical")
    shared = grid.derivative_operands
    first = dynamics.prepare_jvp().kernel
    second = owner.dynamics().prepare_jvp().kernel
    assert first.recorder is second.recorder
    assert first.results[0].bias.ptr != second.results[0].bias.ptr
    assert owner._point_grid is grid
    points = grid.derivative_operands
    assert points is shared
    assert isinstance(
        points, PlanarPointOperands if model.is_planar else SpatialPointOperands
    )
    indices, scales, reference = grid.strain
    assert points.points is grid.points
    assert points.scales is scales
    assert points.reference.ptr == reference.ptr
    assert first.model.gravity.ptr == points.gravity.ptr == grid.gravity.ptr
    if model.is_planar:
        assert first.recorder.weighted is grid.masses
        assert first.model.masses.ptr == points.masses.ptr
        assert first.model.reference.ptr == reference.ptr
        assert first.model.points.ptr == grid.points.ptr
        assert first.model.scales.ptr == scales.ptr
        assert (points.masses.ptr == grid.masses.ptr) == full
        assert (points.indices is indices) == (not floating)
        internal = indices.numpy()
        expected = np.where(internal >= 0, internal + (3 if floating else 0), internal)
        np.testing.assert_array_equal(first.model.indices.numpy(), expected)
    else:
        assert points.indices is indices
        assert first.recorder.arrays["weighted_masses"] is points.masses is grid.masses
        assert first.recorder.gravity is points.gravity


@pytest.mark.parametrize("planar", [True, False], ids=["se2", "se3"])
def test_inertial_force_and_jvp_from_operands(native_warp_device, planar):
    """Run both PCS recurrences directly from arrays without a model or recorder.

    Args:
        native_warp_device: Device for the point arrays and kernel launches.
        planar: Whether to exercise the planar recurrence.

    Returns:
        None. Checks the effort and its JVP against the effective mass of a point
        load.
    """
    device = native_warp_device

    def array(values, dtype=wp.float64):
        """Copy the test data to the launch device.

        Args:
            values: Host values for the array.
            dtype: Warp element type.

        Returns:
            A Warp array on the selected device.
        """
        return wp.array(np.asarray(values), dtype=dtype, device=device)

    # A 2 kg mass halfway along a unit rod with a single extension coordinate.
    # The effective inertia is 2 * 0.5**2, independent of the extension.
    dim = 3 if planar else 6
    extension = 1 if planar else 3
    direction = np.eye(dim)[extension]
    source = SimpleNamespace(
        is_planar=planar,
        floating=False,
        num_segments=1,
        num_velocities=1,
        active_strain_indices=np.where(direction[None], 0, -1),
        active_strain_scales=direction[None],
        reference_strain=direction[None],
        local_points=np.array([[0.5, 1.0]]),
        weighted_inertias=np.where(np.arange(dim) >= extension, 2.0, 0.0)[None, None],
        gravity=np.zeros(dim),
        global_eps=1e-6,
        tangent_eps=1e-6,
    )
    grid = RodPointGrid(source, device)
    operands = grid.derivative_operands
    if not planar:
        # Missing masses or a second tip would break the point to row mapping.
        invalid = replace(operands, masses=array(np.zeros((3, 6))))
        with pytest.raises(ValueError, match="inertia per point"):
            prepare_inertial_force_and_jvp(invalid, 1, device)
    q, v, a = array([[0.1]]), array([[0.0]]), array([[3.0]])
    dq, dv, da = array([[1.0], [0.0]]), array([[0.0], [0.0]]), array([[0.0], [2.0]])
    for inputs in (grid, operands):
        launch = prepare_inertial_force_and_jvp(inputs, 1, device, directions=2)
        force, dforce = wp.empty_like(a), wp.empty_like(da)
        launch(q, v, a, dq, dv, da, (force, dforce))
        assert_allclose(force.numpy(), [[1.5]])
        assert_allclose(dforce.numpy(), [[0.0], [1.0]])


@pytest.mark.parametrize("factory", ["make_planar_pcs_model", "make_pcs_model"])
@pytest.mark.parametrize("floating", [False, True])
def test_inertial_force_jvp_coordinate_map(
    request, factory, floating, native_warp_device
):
    """Reject missing, repeated and invalid columns before launching point kernels.

    Args:
        request: Pytest request used to resolve the model fixture.
        factory: Name of the planar or spatial PCS fixture.
        floating: Whether to include a floating base.
        native_warp_device: Device for the point arrays.

    Returns:
        None. Checks that permutations are accepted and invalid maps raise ValueError.
    """
    model = request.getfixturevalue(factory)("jax")
    if floating:
        model = type(model)(model.params, floating_base=True)
    device = native_warp_device
    operands = pcs_launches.point_grid(model, device).derivative_operands
    indices = operands.indices.numpy().copy()
    flat = indices.ravel()
    first, second = np.flatnonzero(flat >= 0)[:2]
    start = 3 if floating and model.is_planar else 0

    def prepare(mapping, dtype=wp.int32):
        """Prepare an analytical launch with a replacement strain map.

        Args:
            mapping: Strain indices for each segment.
            dtype: Warp element type for the indices.

        Returns:
            A prepared force and JVP launch for a valid map.
        """
        arrays = replace(
            operands, indices=wp.array(mapping, dtype=dtype, device=device)
        )
        return prepare_inertial_force_and_jvp(arrays, 1, device)

    # A permutation still covers every column, including for a floating base.
    flat[first], flat[second] = flat[second], flat[first]
    prepare(indices)
    with pytest.raises(ValueError, match="strain indices per segment"):
        prepare(indices[:, :-1])
    with pytest.raises(ValueError, match="INT32"):
        prepare(indices, wp.int64)

    invalid = [-1, flat[second], -2, start + model.num_internal_dofs]
    if start:
        invalid.append(0)  # Planar base columns belong to the root wrench.
    for index in invalid:
        flat[first] = index
        with pytest.raises(
            ValueError, match="each internal velocity index exactly once"
        ):
            prepare(indices)


def test_inertial_force_jvp_launch_contract(fixed_basis_rod, native_warp_device):
    """Reject invalid dimensions, overlapping buffers and tape recording.

    Args:
        fixed_basis_rod: Fixed basis rod selected by family and base type.
        native_warp_device: CPU or CUDA device under test.

    Returns:
        None. Checks the errors raised by invalid launches.
    """
    model = fixed_basis_rod
    prepare = (
        gvs_launches if isinstance(model, (GVS, PlanarGVS)) else pcs_launches
    ).inertial_force_and_jvp
    device = native_warp_device
    with pytest.raises(ValueError, match="batch_size"):
        prepare(model, 0, device)
    with pytest.raises(ValueError, match="directions"):
        prepare(model, 1, device, directions=0)
    launch = prepare(model, 1, str(device), directions=2)
    n = model.num_velocities
    q = wp.ones((1, model.num_coordinates), dtype=wp.float64, device=device)
    dq = wp.zeros((2, model.num_coordinates), dtype=wp.float64, device=device)
    state = wp.zeros((1, n), dtype=wp.float64, device=device)
    storage = wp.zeros((3, n), dtype=wp.float64, device=device)
    direction = storage[:2]
    outputs = (wp.empty_like(state), wp.empty_like(direction))
    with pytest.raises(ValueError, match="shape"):
        launch(q, state, state, dq, direction, state, outputs)
    with pytest.raises(ValueError, match="shape"):
        launch(q, state, state, dq, direction, direction, outputs[::-1])
    args = (q, state, state, dq, direction, direction)
    for invalid in (
        (state, outputs[1]),
        (outputs[0], storage[1:]),
        (storage[2:], storage[1:]),
    ):
        with pytest.raises(ValueError, match="overlap"):
            launch(*args, invalid)
    if n == model.num_coordinates:
        with pytest.raises(ValueError, match="overlap"):
            launch(*args, (dq[:1], outputs[1]))
    # Input buffers can alias. An already bound launch must still reject tapes.
    launch(*args, outputs)
    with wp.Tape(), pytest.raises(RuntimeError, match="tape"):
        launch(*args, outputs)


@pytest.mark.parametrize("derivative_method", ["autodiff", "analytical"])
def test_inverse_dynamics_jvp_optional_inputs(
    fixed_basis_rod, native_warp_device, derivative_method
):
    """Check omitted seeds, passive terms, output aliasing and unsupported inputs.

    Args:
        fixed_basis_rod: Fixed basis rod selected by family and base type.
        native_warp_device: CPU or CUDA device under test.
        derivative_method: Requested rule for motion derivatives.

    Returns:
        None. Compares optional inputs with explicit seeds and checks validation.
    """
    model = fixed_basis_rod
    device = native_warp_device
    dyn = WarpEvaluator(model, device=device, batch_size=2).dynamics()
    inverse = dyn.prepare_inverse_dynamics_jvp(
        directions=3, derivative_method=derivative_method
    )
    rng = np.random.default_rng(25)
    q, v, a, passive, dpassive = (
        wp.array(rng.normal(size=(rows, n)), dtype=wp.float64, device=device)
        for rows, n in [
            (2, model.num_coordinates),
            *[(2, model.num_velocities)] * 3,
            (6, model.num_velocities),
        ]
    )
    value, tangent = inverse(q, v, a)
    original = value.numpy().copy()
    assert not tangent.numpy().any()
    for p, dp in ((passive, None), (None, dpassive), (passive, dpassive), (None, None)):
        value, tangent = inverse(q, v, a, passive_force=p, dpassive_force=dp)
        assert_allclose(value.numpy(), original + (0 if p is None else p.numpy()))
        assert_allclose(tangent.numpy(), 0 if dp is None else dp.numpy())
    for buffer in (value, tangent[1:3]):
        with pytest.raises(ValueError, match="overlap"):
            inverse(q, v, a, passive_force=buffer)
    if derivative_method == "analytical":
        for name in ("parameters", "dparameters"):
            with pytest.raises(NotImplementedError, match="physical parameters"):
                inverse(q, v, a, **{name: object()})


@pytest.mark.parametrize("single_direction", [False, True])
def test_prepared_inertial_force_and_jvp_tracks_new_inputs(
    fixed_basis_rod, native_warp_device, single_direction
):
    """Replay single and shared state sweeps with updated and replaced arrays.

    Args:
        fixed_basis_rod: Fixed basis rod selected by family and base type.
        native_warp_device: CPU or CUDA device under test.
        single_direction: Whether to keep just one mixed direction.

    Returns:
        None. Checks every invocation against the reference.
    """
    model = fixed_basis_rod
    device = native_warp_device
    family = gvs_launches if isinstance(model, (GVS, PlanarGVS)) else pcs_launches
    n = model.num_velocities
    samples = [
        inertial_directions(n, seed, model.num_coordinates) for seed in (8, 9, 10)
    ]

    def inputs(sample: tuple[np.ndarray, ...]) -> list[np.ndarray]:
        """Batch one state with the requested seed rows.

        Args:
            sample: State and direction arrays.

        Returns:
            Batched q, v, a, dq, dv and da in launch order.
        """
        q, v, a, dq, dv, da = sample
        if single_direction:
            # Use a mixed direction with nonzero configuration, velocity and acceleration seeds.
            return [q[None], v[None], a[None], dq[-2:-1], dv[-2:-1], da[-2:-1]]
        return [q[None], v[None], a[None], dq, dv, da]

    def array(x: np.ndarray) -> wp.array:
        """Copy test inputs to the launch device.

        Args:
            x: Host values.

        Returns:
            A double precision Warp array.
        """
        return wp.array(x, dtype=wp.float64, device=device)

    rows = inputs(samples[0])[3].shape[0]
    launch = family.inertial_force_and_jvp(model, 1, device, directions=rows)
    outputs = (
        wp.empty((1, n), dtype=wp.float64, device=device),
        wp.empty((rows, n), dtype=wp.float64, device=device),
    )

    def call(arrays: list[wp.array]) -> tuple[np.ndarray, ...]:
        """Run the prepared force evaluation.

        Args:
            arrays: State and direction arrays on the device.

        Returns:
            Host copies of the force and its directions.
        """
        launch(*arrays, outputs)
        return tuple(output.numpy() for output in outputs)

    def check(actual: tuple[np.ndarray, ...], x: list[np.ndarray]) -> None:
        """Check that the launch reads the current inputs.

        Args:
            actual: Force and derivative arrays.
            x: Host inputs for the JAX reference.

        Returns:
            None. Compares both outputs with JAX.
        """
        for got, want in zip(
            actual, inertial_force_jvp(model, device, *x), strict=True
        ):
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


def test_prepared_analytical_jvp_tracks_new_inputs(rod_jvp_case, native_warp_device):
    """Check changed values, replaced arrays, an omitted seed and CUDA replay.

    Args:
        rod_jvp_case: Rod and states for the inverse dynamics JVPs.
        native_warp_device: CPU or CUDA device.

    Returns:
        None. Each result matches a fresh Jet evaluation.
    """
    model, states, _ = rod_jvp_case
    device = native_warp_device
    dyn = WarpEvaluator(model, device=device, batch_size=len(states[0])).dynamics()
    if getattr(model, "_uses_fixed_strain_basis", True):
        inverse = dyn.prepare_inverse_dynamics_jvp(
            derivative_method=DerivativeMethod.ANALYTICAL
        )
    else:
        # Nonlinear fields can use the local rule inside Jets.
        inverse = JetInverseDynamicsJVP(
            dyn, derivative_method=DerivativeMethod.ANALYTICAL
        )
    rng = np.random.default_rng(37)

    def inputs(shift):
        """Rotate the batch to keep poses valid and draw fresh directions."""
        batch = [np.roll(x, shift, axis=0) for x in states]
        return [
            wp.array(x, device=device)
            for x in (*batch, *(rng.normal(size=x.shape) for x in batch))
        ]

    def check(outputs, buffers):
        """Compare both outputs against autodiff with explicit seeds."""
        q, v, a, dq, dv, da = buffers
        jets = dyn.prepare_inverse_dynamics_jvp()
        reference = jets(q, v, a, dq=dq, dv=dv, da=da)
        for got, want in zip(outputs, reference, strict=True):
            assert_allclose(got.numpy(), want.numpy(), rtol=1e-12, atol=1e-14)

    def evaluate(q, v, a, dq, dv, da=None):
        """Reuse the same analytical operation across calls."""
        return inverse(q, v, a, dq=dq, dv=dv, da=da)

    buffers = inputs(0)
    check(evaluate(*buffers), buffers)
    for buffer, x in zip(buffers, inputs(1), strict=True):
        wp.copy(buffer, x)
    check(evaluate(*buffers), buffers)
    replaced = inputs(2)
    check(evaluate(*replaced), replaced)
    check(evaluate(*replaced[:-1]), [*replaced[:-1], wp.zeros_like(replaced[-1])])

    if device.is_cuda:
        evaluate(*buffers)
        with wp.ScopedCapture(device=device) as capture:
            outputs = evaluate(*buffers)
        for buffer, x in zip(buffers, inputs(1), strict=True):
            wp.copy(buffer, x)
        for output in outputs:
            output.zero_()
        wp.capture_launch(capture.graph)
        check(outputs, buffers)


@pytest.mark.parametrize("derivative_method", list(DerivativeMethod))
def test_acceleration_jvp_rejects_overlapping_inputs(
    make_planar_pcs_model, native_warp_device, derivative_method
):
    """Reject reused output storage before the primal solve can overwrite a seed."""
    model = make_planar_pcs_model("jax")
    dynamics = WarpEvaluator(model, batch_size=2, device=native_warp_device).dynamics()
    state = wp.zeros(
        (2, model.num_velocities), dtype=wp.float64, device=native_warp_device
    )
    force = wp.ones_like(state)
    solve = dynamics.prepare_acceleration_jvp(derivative_method=derivative_method)
    a, da = solve(state, state, applied_force=force, dapplied_force=force)
    previous = (a.numpy().copy(), da.numpy().copy())
    for name in ("q", "v", "applied_force", "dq", "dv", "dapplied_force"):
        inputs = {"q": state, "v": state, "applied_force": state}
        for output in (a, da):
            inputs[name] = output
            with pytest.raises(ValueError, match="overlap"):
                solve(**inputs)
    assert_allclose(a.numpy(), previous[0])
    assert_allclose(da.numpy(), previous[1])
    multi = dynamics.prepare_acceleration_jvp(
        directions=2, derivative_method=derivative_method
    )
    _, tangent = multi(state, state, applied_force=force)
    with pytest.raises(ValueError, match="overlap"):
        multi(state, tangent[1:3], applied_force=force)


@pytest.mark.parametrize("factory", ["make_pcs_model", "make_gvs_model"])
def test_analytical_acceleration_jvp_concurrent_replay(request, factory):
    """Two prepared calls on the same evaluator must own independent workspaces."""
    if not wp.is_cuda_available():
        pytest.skip("Concurrent CUDA graphs require CUDA")
    device = wp.get_device("cuda:0")
    model = request.getfixturevalue(factory)("jax")
    batch_size = 2048
    dyn = WarpEvaluator(model, batch_size=batch_size, device=device).dynamics()
    solves = [
        dyn.prepare_acceleration_jvp(derivative_method=DerivativeMethod.ANALYTICAL)
        for _ in range(2)
    ]
    rng = np.random.default_rng(346)
    inputs = [
        [
            wp.array(rng.normal(size=(batch_size, width)), device=device)
            for width in (model.num_coordinates, *[model.num_velocities] * 3)
        ]
        for _ in solves
    ]

    def evaluate(index):
        """Run one of the independent acceleration plans.

        Args:
            index: Plan and input pair to use.

        Returns:
            Acceleration and its velocity derivative.
        """
        q, v, force, dv = inputs[index]
        return solves[index](q, v, applied_force=force, dv=dv)

    expected = [[x.numpy().copy() for x in evaluate(i)] for i in range(2)]
    streams = [wp.Stream(device) for _ in solves]
    graphs, results = [], []
    wp.synchronize_device(device)
    for i, stream in enumerate(streams):
        with wp.ScopedStream(stream), wp.ScopedCapture(stream=stream) as capture:
            results.append(evaluate(i))
        graphs.append(capture.graph)
    for pair in results:
        for x in pair:
            x.zero_()
    wp.synchronize_device(device)
    for graph, stream in zip(graphs, streams, strict=True):
        wp.capture_launch(graph, stream=stream)
    wp.synchronize_device(device)
    for actual, reference in zip(results, expected, strict=True):
        for value, target in zip(actual, reference, strict=True):
            assert_allclose(value.numpy(), target, rtol=1e-12, atol=1e-12)


def test_prepared_analytical_acceleration_jvp_tracks_new_inputs(
    rod_jvp_case, native_warp_device
):
    """Check changed values, replaced arrays, omitted seeds and CUDA replay.

    Args:
        rod_jvp_case: Rod and states for the forward dynamics JVPs.
        native_warp_device: CPU or CUDA device.

    Returns:
        None. Each result matches a fresh Jet solve.
    """
    model, states, _ = rod_jvp_case
    device = native_warp_device
    dyn = WarpEvaluator(model, device=device, batch_size=len(states[0])).dynamics()
    if getattr(model, "_uses_fixed_strain_basis", True):
        solve = dyn.prepare_acceleration_jvp(
            derivative_method=DerivativeMethod.ANALYTICAL
        )
        assert isinstance(solve, AnalyticalAccelerationJVP)
    else:
        # Nonlinear fields can use the local rule inside Jets.
        solve = JetAccelerationJVP(dyn, derivative_method=DerivativeMethod.ANALYTICAL)
    rng = np.random.default_rng(41)

    def inputs(shift):
        """Rotate the batch to keep poses valid and draw fresh directions."""
        q, v, _ = (np.roll(x, shift, axis=0) for x in states)
        force = rng.normal(size=v.shape)
        return [
            wp.array(x, device=device)
            for x in (q, v, force, *(rng.normal(size=x.shape) for x in (q, v, v)))
        ]

    def check(outputs, buffers):
        """Compare both outputs against autodiff with explicit seeds."""
        q, v, force, dq, dv, dforce = buffers
        jets = dyn.prepare_acceleration_jvp()
        reference = jets(q, v, dq=dq, dv=dv, applied_force=force, dapplied_force=dforce)
        for got, want in zip(outputs, reference, strict=True):
            assert_allclose(got.numpy(), want.numpy(), rtol=1e-10, atol=1e-10)

    def evaluate(q, v, force, dq=None, dv=None, dforce=None):
        """Reuse the same analytical operation across calls."""
        return solve(q, v, dq=dq, dv=dv, applied_force=force, dapplied_force=dforce)

    buffers = inputs(0)
    check(evaluate(*buffers), buffers)
    for buffer, x in zip(buffers, inputs(1), strict=True):
        wp.copy(buffer, x)
    check(evaluate(*buffers), buffers)
    replaced = inputs(2)
    check(evaluate(*replaced), replaced)
    zeros = [wp.zeros_like(x) for x in replaced[3:]]
    check(evaluate(*replaced[:3]), [*replaced[:3], *zeros])

    if device.is_cuda:
        evaluate(*buffers)
        with wp.ScopedCapture(device=device) as capture:
            outputs = evaluate(*buffers)
        for buffer, x in zip(buffers, inputs(1), strict=True):
            wp.copy(buffer, x)
        for output in outputs:
            output.zero_()
        wp.capture_launch(capture.graph)
        check(outputs, buffers)


def test_analytical_acceleration_jvp_rejects_physical_inputs(
    make_pcs_model, native_warp_device
):
    """Reject per-call physical inputs that the recurrence holds fixed.

    Args:
        make_pcs_model: Spatial PCS model factory.
        native_warp_device: CPU or CUDA device.

    Returns:
        None. The analytical solve fails before launching.
    """
    model = make_pcs_model("jax")
    device = native_warp_device
    dyn = WarpEvaluator(model, device=device, batch_size=1).dynamics()
    solve = dyn.prepare_acceleration_jvp(derivative_method=DerivativeMethod.ANALYTICAL)
    q = wp.zeros((1, model.num_coordinates), dtype=wp.float64, device=device)
    v = wp.zeros((1, model.num_velocities), dtype=wp.float64, device=device)
    for name in ("parameters", "dparameters"):
        with pytest.raises(NotImplementedError, match="physical parameters"):
            solve(q, v, applied_force=v, **{name: object()})


@pytest.mark.parametrize(
    "operation",
    ["prepare_inertia_action_jvp", "prepare_kinetic_energy_jvp", "prepare_vjp"],
)
def test_unsupported_analytical_requests(operation, make_pcs_model, native_warp_device):
    """Reject analytical requests that cannot contribute to the result.

    Args:
        operation: Prepared operation that requires autodiff.
        make_pcs_model: Spatial PCS model factory.
        native_warp_device: Warp device selected by the CPU or CUDA fixture.

    Returns:
        None. Unsupported methods fail during preparation.
    """
    dyn = WarpEvaluator(
        make_pcs_model("jax"), device=native_warp_device, batch_size=1
    ).dynamics()
    prepare = getattr(dyn, operation)
    with pytest.raises(NotImplementedError, match=operation):
        prepare(derivative_method=DerivativeMethod.ANALYTICAL)
    prepare(derivative_method=DerivativeMethod.AUTODIFF)


@pytest.mark.parametrize("planar", [False, True], ids=["spatial", "planar"])
def test_shared_gvs_grid(planar_gvs_model, planar, native_warp_device, monkeypatch):
    """Each evaluator uploads the model only once across operations.

    Args:
        planar_gvs_model: Planar GVS rod with a fixed or floating base.
        planar: Select the XY view or its spatial source.
        native_warp_device: CPU or CUDA device under test.
        monkeypatch: Pytest helper for tracking preparation calls.

    Returns:
        None. Checks that the operations use one cell grid.
    """
    grids = []
    prepare = RodCellGrid.__post_init__

    def track(grid):
        """Record grid construction for the reuse check.

        Args:
            grid: Newly constructed rod grid.

        Returns:
            None. Appends the initialized grid.
        """
        prepare(grid)
        grids.append(grid)

    monkeypatch.setattr(RodCellGrid, "__post_init__", track)
    model = planar_gvs_model if planar else planar_gvs_model.spatial
    rod = WarpEvaluator(model, device=native_warp_device)
    first, second = rod.dynamics(), rod.dynamics()
    first.prepare_inverse_dynamics_jvp(derivative_method="analytical")
    second.prepare_acceleration_jvp(directions=2, derivative_method="analytical")
    grid = rod._cell_grid
    assert "_recorders" not in vars(rod)
    if planar:
        assert "spatial_data" not in vars(grid)
    sample = rod.kinematics(material_points=[0.04, 0.34])
    sample.prepare_jvp(directions=2)
    first.prepare_jvp(directions=2)
    if planar:
        recorder = rod._planar_recording
        assert recorder.grid is grid
        assert grid.data.sources.ptr == grid.sampling_data.sources.ptr
        assert grid.data.basis.ptr == grid.sampling_data.basis.ptr
        assert grid.sampling_data.sources.numpy()[-1, 0] == (
            grid.operands.num_segments * (grid.operands.num_cells + 1) - 1
        )
        assert "_recorders" not in vars(rod)
        assert "spatial_data" not in vars(grid)
    else:
        recorder = rod._recorders[0]
        assert grid.spatial_data is grid.data
        assert recorder.arrays["joint_basis"] is grid.data.joint_basis
        assert recorder.masses is grid.data.weighted_inertias
        assert recorder.gravity is grid.data.gravity
    assert first.supports_recording
    first.prepare_vjp()
    assert (rod._planar_recording if planar else rod._recorders[0]) is recorder
    assert grids == [grid]
    assert rod._cell_grid.is_planar == planar
    assert first._launch is not second._launch
    if rod.device.is_cuda:
        with pytest.raises(ValueError, match="different device"):
            prepare_inertial_force_and_jvp(rod._cell_grid, 1, "cpu")


def test_sample_jvp_replay(fixed_basis_rod, native_warp_device):
    """A captured sample plan must keep reading the current state and seeds.

    Args:
        fixed_basis_rod: Fixed basis rod selected by family and base type.
        native_warp_device: CPU or CUDA device under test.

    Returns:
        None. Checks replay with updated inputs on CUDA.
    """
    device = wp.get_device(native_warp_device)
    if not device.is_cuda:
        pytest.skip("CUDA graph replay")
    model = fixed_basis_rod
    rod = WarpEvaluator(model, device=device)
    rng = np.random.default_rng(427)
    states = rng.normal(scale=0.2, size=(2, model.num_coordinates))
    if model.floating_base and not model.is_planar:
        states[:, :4] /= np.linalg.norm(states[:, :4], axis=1, keepdims=True)
    q, new_q = (wp.array(x[None], device=device) for x in states)
    dq, new_dq = (
        wp.array(x, device=device)
        for x in rng.normal(size=(2, 2, model.num_coordinates))
    )
    push = rod.kinematics(
        material_points=[0.04, float(model.length) * 0.8]
    ).prepare_jvp(directions=2)
    expected = [a.numpy().copy() for pair in push(new_q, dq=new_dq) for a in pair]
    push(q, dq=dq)
    with wp.ScopedCapture(device=device) as cap:
        result = push(q, dq=dq)
    wp.copy(q, new_q)
    wp.copy(dq, new_dq)
    for _ in range(5):
        wp.capture_launch(cap.graph)
    for got, ref in zip([a for pair in result for a in pair], expected, strict=True):
        assert_allclose(got.numpy(), ref, atol=1e-12)


def test_spatial_cell_columns(make_gvs_model, native_warp_device):
    """Check packed column calls against the complete cell map.

    Args:
        make_gvs_model: Factory for a rod with joints and unequal link bases.
        native_warp_device: Warp device under test.

    Returns:
        None. Checks active columns, their variations and untouched padding.
    """
    from soromox.execution.warp.rod.jets import J, SpatialVectorJet, seeded
    from soromox.execution.warp.rod.jets.cells import spatial

    @wp.kernel(enable_backward=False)
    def columns(
        model: spatial.SpatialRodJetData,
        q: wp.array2d[J.scalar],
        v: wp.array2d[J.scalar],
        out: wp.array3d[SpatialVectorJet],
    ):
        """Write the map one slot per thread.

        Args:
            model: Spatial rod descriptor.
            q: Configuration Jets.
            v: Velocity Jets.
            out: Cell maps by environment, item and slot.

        Returns:
            None. Fills active slots of the map.
        """
        row, item, slot = wp.tid()
        spatial.transform_cell(model, q, v, out, row, item, slot)

    model = make_gvs_model("jax", floating_base=True)
    device = native_warp_device
    op = WarpEvaluator(model, device=device).dynamics().prepare_jvp()
    rng = np.random.default_rng(46)
    q, v, dq, dv = (
        wp.array(rng.normal(size=(1, n)), dtype=wp.float64, device=device)
        for n in (model.num_coordinates, model.num_velocities) * 2
    )
    data = op.kernel.model
    items = data.segment_lengths.shape[0] * (data.cells + 1)
    width = data.link_local_to_global.shape[1]
    full = wp.zeros((1, items, 8 + width), dtype=SpatialVectorJet, device=device)
    packed = wp.zeros_like(full)
    args = [data, seeded(q, dq), seeded(v, dv)]
    wp.launch(spatial.cell_transforms, (1, items), [*args, full], device=device)
    wp.launch(columns, (1, items, 4 + width), [*args, packed], device=device)
    assert_allclose(
        packed.numpy().view(np.float64),
        full.numpy().view(np.float64),
        rtol=2e-12,
        atol=2e-13,
    )


def test_launch_contract(make_planar_pcs_model):
    """Reject unsupported gradient requests and incompatible arrays.

    Args:
        make_planar_pcs_model: Planar rod factory.

    Returns:
        None. Checks failures before forward launch.
    """
    model = make_planar_pcs_model("jax")
    rod = WarpEvaluator(model, device="cpu")
    dyn = rod.dynamics()
    q = wp.zeros((1, model.num_coordinates), dtype=wp.float64, device="cpu")
    assert rod.supports_recording
    assert not rod.kinematics(num_samples=1).supports_recording
    with pytest.raises(ValueError, match="FP64"):
        dyn.evaluate(
            q,
            wp.zeros(q.shape, dtype=wp.float32, device="cpu"),
            outputs=dyn.allocate_outputs(),
        )
    with pytest.raises(ValueError, match="inside"):
        rod.kinematics(material_points=[-0.01])
    with wp.Tape(), pytest.raises(RuntimeError, match="tape"):
        dyn.evaluate(q, q, dyn.allocate_outputs())
    with pytest.raises(RuntimeError, match="active"):
        dyn.record(q, q)
    with wp.Tape(), pytest.raises(ValueError, match="PreparedRodParameters"):
        dyn.record(q, q, parameters=object())


@pytest.mark.parametrize("strain", ["linear", "mixed"])
def test_dense_gvs_recording(make_gvs_model, native_warp_device, strain):
    """Match dense seeds and shared design gradients to the packed recording.

    Args:
        make_gvs_model: General-joint model factory.
        native_warp_device: CPU or CUDA device.
        strain: Constant basis or configuration-dependent strain.

    Returns:
        None. Compares forward results and every input adjoint.
    """
    device = native_warp_device
    model = make_gvs_model("jax", strain=strain)
    rod = WarpEvaluator(model, device=device, batch_size=2)
    dyn = rod.dynamics()
    points = [0.08, 0.17]
    kin = rod.kinematics(material_points=points)
    rng = np.random.default_rng(43)
    q, v = (
        wp.array(
            rng.uniform(-0.05, 0.05, (2, model.num_coordinates)),
            dtype=wp.float64,
            device=device,
            requires_grad=True,
        )
        for _ in range(2)
    )
    design = RodDesignParameters(
        model,
        device=device,
        young_modulus=2.5e5,
        shear_modulus=9e4,
        material_damping=0.02,
    )
    forward = dyn.allocate_outputs()
    samples = kin.allocate_outputs()
    dyn.evaluate(q, v, outputs=forward)
    kin.evaluate(q, outputs=samples)
    with wp.Tape() as tape:
        result = dyn.record(
            q=q, v=v, parameters=design.record(), retain_kinematics=True
        )
        captured = kin.record_from(result)
    values = (result.inertia, result.bias, result.gravity, *captured)
    for a, b in zip(
        values, (forward.inertia, forward.bias, forward.gravity, *samples), strict=True
    ):
        assert_allclose(a.numpy(), b.numpy(), rtol=2e-8, atol=2e-9)
    seeds = [
        wp.array(rng.normal(size=x.shape), dtype=wp.float64, device=device)
        for x in values
    ]
    tape.backward(grads=dict(zip(values, seeds, strict=True)))
    variables = (q, v, design.length, design.density)
    actual = [x.grad.numpy().copy() for x in variables]
    tape.zero()
    single = gvs_recording.dynamics(model, device)
    batch = RecordedDynamicsBatch([single] * 2, retain_kinematics=True)
    sampler = RecordedKinematicsBatch(
        [gvs_recording.kinematics(model, points, single)] * 2
    )
    rows = [q[:1], q[1:]]
    with wp.Tape() as reference:
        params = [design.record()] * 2
        terms = batch.evaluate(rows, [v[:1], v[1:]], parameters=params)
        sampled = sampler.evaluate(rows, [t[3:] for t in terms], parameters=params)
    reference.backward(
        grads={
            x: seed[i : i + 1]
            for i in range(2)
            for x, seed in zip((*terms[i][:3], *sampled[i]), seeds, strict=True)
        }
    )
    for x, got in zip(variables, actual, strict=True):
        assert_allclose(got, x.grad.numpy(), rtol=2e-8, atol=2e-9)


@pytest.mark.parametrize(
    "derivative_method", list(DerivativeMethod), ids=lambda m: m.value
)
def test_group_jvp_derivative_method(
    derivative_method,
    make_planar_pcs_model,
    make_pcs_model,
    make_gvs_model,
    native_warp_device,
):
    """A mixed group passes the selection to every rod before launching.

    Args:
        derivative_method: Requested derivative method.
        make_planar_pcs_model: Planar PCS model factory.
        make_pcs_model: Spatial PCS model factory.
        make_gvs_model: General-joint GVS model factory.
        native_warp_device: Warp device selected by the CPU or CUDA fixture.

    Returns:
        None. Each rod binds the selection and matches its own evaluation.
    """
    device = native_warp_device
    models = (
        make_planar_pcs_model("jax"),
        make_pcs_model("jax"),
        make_gvs_model("jax"),
    )
    directions = 4
    prepared = (
        WarpEvaluator.from_models(models, device=device)
        .dynamics()
        .prepare_jvp(directions=directions, derivative_method=derivative_method)
    )
    expected = derivative_method_code(derivative_method)
    assert len(prepared.children) == len(models)
    for child in prepared.children:
        assert child.kernel.bound.derivative_method == expected

    rng = np.random.default_rng(31)
    inputs = []
    for model in models:
        q = rng.normal(0.0, 0.1, (1, model.num_coordinates))
        v = rng.normal(size=(1, model.num_velocities))
        dq = rng.normal(size=(directions, model.num_coordinates))
        dv = rng.normal(size=(directions, model.num_velocities))
        inputs.append(
            [wp.array(x, dtype=wp.float64, device=device) for x in (q, v, dq, dv)]
        )
    q, v, dq, dv = (list(x) for x in zip(*inputs, strict=True))
    values, dots = prepared(q, v, dq=dq, dv=dv)
    for model, (x, y, dx, dy), value, dot in zip(
        models, inputs, values, dots, strict=True
    ):
        single = (
            WarpEvaluator(model, device=device, batch_size=1)
            .dynamics()
            .prepare_jvp(directions=directions, derivative_method=derivative_method)
        )
        own_value, own_dot = single(x, y, dq=dx, dv=dy)
        for got, want in ((value, own_value), (dot, own_dot)):
            for name in ("inertia", "bias", "gravity"):
                assert_allclose(
                    getattr(got, name).numpy(),
                    getattr(want, name).numpy(),
                    rtol=1e-12,
                    atol=1e-14,
                )


@pytest.mark.parametrize("mode", ["pose", "jacobian", "both"])
@pytest.mark.parametrize("strain", ["linear", "nonlinear", "mixed"])
def test_group_forward(make_gvs_model, native_warp_device, mode, strain):
    """Compare mixed rods with dense launches before and after rebinding.

    Args:
        make_gvs_model: Rod factory with active joints.
        native_warp_device: CPU or CUDA device.
        mode: Requested kinematics outputs.
        strain: Fixed, configuration-dependent or mixed strain parameterizations.

    Returns:
        None. Checks dynamics, samples, validation and captured buffer lifetimes.
    """
    device = native_warp_device
    if strain == "linear":
        fixed = make_gvs_model("jax")
        models = (fixed, make_gvs_model("jax", floating_base=True), fixed)
    else:
        models = (
            make_gvs_model("jax", strain="mixed"),
            make_gvs_model("jax", strain="sigmoid", floating_base=True),
            make_gvs_model("jax", strain="gaussian", num_segments=1),
        )
        if strain == "mixed":
            models += (make_gvs_model("jax"),)
    group = WarpEvaluator.from_models(models, device=device)
    dynamics = group.dynamics()
    kin = group.kinematics(num_samples=2, outputs=mode)
    rng = np.random.default_rng(42)
    q, v, s = [], [], []
    for model in models:
        x = rng.normal(0, 0.02, (1, model.num_coordinates))
        if model.floating_base:
            x[0, :4] /= np.linalg.norm(x[0, :4])
        q.append(wp.array(x, dtype=wp.float64, device=device))
        v.append(
            wp.array(
                rng.normal(size=(1, model.num_velocities)),
                dtype=wp.float64,
                device=device,
            )
        )
        s.append(
            wp.array(
                [[0.03, 0.8 * float(model.length)]], dtype=wp.float64, device=device
            )
        )
    terms = dynamics.allocate_outputs()
    samples = kin.allocate_outputs()
    with pytest.raises(ValueError):
        dynamics.evaluate(q[:-1], v, terms)
    with pytest.raises(ValueError, match="FP64"):
        kin.evaluate(q, samples, s=[*s[:-1], v[-1]])

    if mode == "both":
        values, dots = dynamics.jvp(q, v, dq=q, dv=v, include_inertia=False)
        assert len(values) == len(dots) == len(models)
        assert all(term.inertia is None for term in (*values, *dots))
    dynamics.evaluate(q=q, v=v, outputs=terms)
    kin.evaluate(q=q, outputs=samples, s=s)
    assert dynamics._group is not None and kin._group is not None
    if device.is_cuda:
        with wp.ScopedCapture(device=device) as cap:
            dynamics.evaluate(q, v, terms)
            kin.evaluate(q, samples, s=s)

    other = [wp.clone(row) for row in q]
    other[0].fill_(0.08)
    new_terms = dynamics.allocate_outputs()
    new_samples = kin.allocate_outputs()
    dynamics.evaluate(other, v, new_terms)
    kin.evaluate(other, new_samples, s=s)
    if device.is_cuda:
        terms[0].inertia.zero_()
        for value in samples[0]:
            if value is not None:
                value.zero_()
        q[0].fill_(-0.04)
        wp.capture_launch(cap.graph)
    else:
        q[0].fill_(-0.04)
        dynamics.evaluate(q, v, terms)
        kin.evaluate(q, samples, s=s)

    for i, model in enumerate(models):
        single = WarpEvaluator(model, device=device)
        dyn = single.dynamics()
        sampler = single.kinematics(num_samples=2, outputs=mode)
        expected = dyn.allocate_outputs()
        points = sampler.allocate_outputs()
        for x, actual, observed in (
            (q[i], terms[i], samples[i]),
            (other[i], new_terms[i], new_samples[i]),
        ):
            dyn.evaluate(x, v[i], expected)
            sampler.evaluate(x, points, s=s[i])
            for name in ("inertia", "bias", "gravity"):
                assert_allclose(
                    getattr(actual, name).numpy(),
                    getattr(expected, name).numpy(),
                    atol=1e-10,
                    rtol=1e-10,
                )
            for got, want in zip(observed, points, strict=True):
                if want is None:
                    assert got is None
                else:
                    assert_allclose(got.numpy(), want.numpy(), atol=1e-10, rtol=1e-10)


def test_mixed_rod_families(
    planar_gvs_model, make_planar_pcs_model, make_pcs_model, native_warp_device
):
    """Preserve the order and geometry of all four families in the same batch.

    Args:
        planar_gvs_model: Planar GVS rod with a fixed or floating base.
        make_planar_pcs_model: Planar PCS factory.
        make_pcs_model: Spatial PCS factory.
        native_warp_device: CPU or CUDA device under test.

    Returns:
        None. Checks values, per-rod gradients and the shared design gradient.
    """
    device = native_warp_device
    models = (
        planar_gvs_model,
        make_pcs_model("jax"),
        planar_gvs_model.spatial,
        make_planar_pcs_model("jax"),
        planar_gvs_model,
    )

    def design():
        """Create independent leaves for the two standalone reference runs."""
        return RodDesignParameters(
            planar_gvs_model, young_modulus=2.5e5, shear_modulus=9e4, device=device
        )

    shared = design()
    group = WarpEvaluator.from_models(
        models, device=device, design_parameters=[shared, None, None, None, shared]
    )
    d = group.dynamics()
    points = [0.03, 0.09]
    kin = group.kinematics(material_points=[points] * len(models))
    rng = np.random.default_rng(120)
    rows = []
    for model in models:
        x = rng.normal(size=(1, model.num_coordinates)) * 0.1
        if model.floating_base and not model.is_planar:
            x[0, :4] = [0.0, 0.0, 0.0, 1.0]
        y = rng.normal(size=(1, model.num_velocities)) * 0.2
        rows.append(
            (
                wp.array(x, device=device, requires_grad=True),
                wp.array(y, device=device, requires_grad=True),
            )
        )
    q, v = map(list, zip(*rows, strict=True))
    forward = d.evaluate(q, v)
    _, directions = d.prepare_jvp()(q, v, dv=v)
    with wp.Tape() as tape:
        recorded = d.evaluate(q, v, retain_kinematics=True)
        samples = kin.record_from(recorded)
    # Distinct seeds reveal swapped rows, even for two instances of the same rod.
    seeds = {
        out: wp.array(rng.normal(size=out.shape), device=device)
        for terms, sample in zip(recorded, samples, strict=True)
        for out in (terms.bias, sample.poses)
    }
    tape.backward(grads=seeds)
    length_grad = np.zeros(shared.length.shape)
    for i, model in enumerate(models):
        physical = design() if model is planar_gvs_model else None
        rod = WarpEvaluator(model, device=device, design_parameters=physical)
        x, y = (
            wp.array(z.numpy(), device=device, requires_grad=True) for z in (q[i], v[i])
        )
        dyn = rod.dynamics()
        sampler = rod.kinematics(material_points=points)
        with wp.Tape() as row_tape:
            standalone = dyn.evaluate(x, y)
            reference = sampler.evaluate(x)
        row_tape.backward(
            grads={
                standalone.bias: seeds[recorded[i].bias],
                reference.poses: seeds[samples[i].poses],
            }
        )
        for actual, expected in ((q[i], x), (v[i], y)):
            assert_allclose(
                actual.grad.numpy(), expected.grad.numpy(), atol=1e-10, rtol=1e-10
            )
        if physical is not None:
            length_grad += physical.length.grad.numpy()
        for actual in (forward[i], recorded[i]):
            for name in ("inertia", "bias", "gravity"):
                assert_allclose(
                    getattr(actual, name).numpy(),
                    getattr(standalone, name).numpy(),
                    atol=1e-10,
                )
        assert_allclose(
            directions[i].bias.numpy(), 2 * standalone.bias.numpy(), atol=1e-10
        )
        for got, ref in zip(samples[i], reference, strict=True):
            assert_allclose(got.numpy(), ref.numpy(), atol=1e-10)
    assert_allclose(shared.length.grad.numpy(), length_grad, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("family", ["gvs", "pcs"])
def test_recording_history(
    make_gvs_model, make_planar_pcs_model, make_pcs_model, native_warp_device, family
):
    """Use two independent histories and reject stale or incompatible results.

    Args:
        make_gvs_model: General-joint model factory.
        make_planar_pcs_model: Planar PCS model factory.
        make_pcs_model: Spatial PCS model factory.
        native_warp_device: CPU or CUDA device.
        family: GVS or mixed planar and spatial PCS.

    Returns:
        None. Checks history ownership and heterogeneous ordering.
    """
    device = native_warp_device
    if family == "pcs":
        planar = make_planar_pcs_model("jax")
        models = [
            make_pcs_model("jax"),
            type(planar)(planar.params, floating_base=True),
        ]
    else:
        models = [make_gvs_model("jax", floating_base=f) for f in (False, True)]
    rod = WarpEvaluator.from_models(models, device=device)
    dyn = rod.dynamics()
    kin = rod.kinematics(material_points=[[0.05], [0.03, 0.15]])
    q = [
        wp.array(
            np.full((1, m.num_coordinates), 0.03),
            dtype=wp.float64,
            device=device,
            requires_grad=True,
        )
        for m in models
    ]
    v = [
        wp.zeros((1, m.num_velocities), dtype=wp.float64, device=device) for m in models
    ]
    other = [
        wp.array(a.numpy() * 2, dtype=wp.float64, device=device, requires_grad=True)
        for a in q
    ]
    expected = kin.allocate_outputs()
    kin.evaluate(q, outputs=expected)
    with wp.Tape() as tape:
        first = dyn.record(q, v, retain_kinematics=True)
        second = dyn.record(other, v, retain_kinematics=True)
        with pytest.raises(ValueError, match="one dynamics result"):
            kin.record_from(first[0])
        with pytest.raises(ValueError, match="model order"):
            kin.record_from([first[0], second[1]])
        with pytest.raises(ValueError, match="model order"):
            kin.record_from(first[::-1])
        samples = kin.record_from(first)
        later = kin.record_from(second)
    for a, b in zip(samples, expected, strict=True):
        assert_allclose(a.poses.numpy(), b.poses.numpy(), rtol=2e-8, atol=2e-9)
    tape.backward(grads={a.poses: wp.ones_like(a.poses) for a in samples + later})
    for a in q + other:
        assert np.linalg.norm(a.grad.numpy()) > 0
    tape.zero()
    for a in q + other:
        assert_allclose(a.grad.numpy(), 0.0)
    with wp.Tape(), pytest.raises(ValueError, match="tape"):
        kin.record_from(first)


@pytest.mark.parametrize("family", ["planar_pcs", "pcs", "gvs", "planar_gvs"])
def test_single_rod_graph(make_rod_model, family, native_warp_device):
    """Reuse a single rod and verify fresh inputs after graph capture.

    Args:
        make_rod_model: Reference rod factory.
        family: Rod family.
        native_warp_device: CPU or CUDA device.

    Returns:
        None. Checks recording lifetime, sample gradients and graph replay.
    """
    device = native_warp_device
    model = make_rod_model(family, floating_base=family in ("planar_pcs", "planar_gvs"))
    rod = WarpEvaluator(model, device=device)
    dyn = rod.dynamics()
    kin = rod.kinematics(material_points=[float(model.length)], outputs="pose")
    q = wp.full(
        (1, model.num_coordinates),
        0.02,
        dtype=wp.float64,
        requires_grad=True,
        device=device,
    )
    v = wp.zeros_like(q)
    with wp.Tape() as tape:
        missing = dyn.record(q, v)
        with pytest.raises(ValueError, match="retain_kinematics"):
            kin.record_from(missing)
        old = dyn.record(q, v, retain_kinematics=True)
        other = WarpEvaluator(model, device=device).kinematics(
            material_points=[0.0], outputs="pose"
        )
        with pytest.raises(ValueError, match="this evaluator"):
            other.record_from(old)
    tape.reset()
    with tape:
        with pytest.raises(ValueError, match="tape"):
            kin.record_from(old)
        terms = dyn.record(q, v, retain_kinematics=True)
        poses = kin.record_from(terms).poses
    seeds = {poses: wp.ones_like(poses), terms.gravity: wp.ones_like(terms.gravity)}
    tape.backward(grads=seeds)
    assert np.linalg.norm(q.grad.numpy()) > 0
    if device.is_cuda:
        with wp.ScopedDevice(device):
            graph = RecordedGraph(tape, grads=seeds)
            out = dyn.allocate_outputs()
            dyn.evaluate(q, v, out)
            with wp.ScopedCapture() as capture:
                dyn.evaluate(q, v, out)
            q.fill_(0.04)
            wp.capture_launch(capture.graph)
            graph.launch()
            actual = q.grad.numpy().copy()
            assert_allclose(out.gravity.numpy(), terms.gravity.numpy(), atol=1e-10)
            tape.zero()
            with wp.Tape() as fresh:
                ref = dyn.record(q, v, retain_kinematics=True)
                samples = kin.record_from(ref)
            fresh.backward(
                grads={samples.poses: seeds[poses], ref.gravity: seeds[terms.gravity]}
            )
            assert_allclose(actual, q.grad.numpy(), atol=1e-10)


@pytest.mark.parametrize("floating", [False, True])
@pytest.mark.parametrize("factory", ["make_planar_pcs_model", "make_pcs_model"])
def test_pcs_full_inertia(request, factory, floating, native_warp_device):
    """Check full tip inertia with coupled coordinates and reusable outputs.

    Args:
        request: Fixture resolver.
        factory: Planar or spatial model factory name.
        floating: Include the base pose and twist.
        native_warp_device: CPU or CUDA target.

    Returns:
        None. Checks both bent and straight rods against JAX.
    """
    model = request.getfixturevalue(factory)("jax")
    if floating:
        model = type(model)(model.params, floating_base=True)
    d = 3 if model.is_planar else 6
    tip = jnp.eye(d).at[0, -1].set(0.1).at[-1, 0].set(0.1)
    if not model.is_planar:
        # The spatial center-of-mass coupling block is skew-symmetric.
        tip = tip.at[2, 3].set(-0.1).at[3, 2].set(-0.1)
    model = model.update_link_params(tip_inertia=0.001 * jnp.tile(tip, (2, 1, 1)))
    dyn = WarpEvaluator(model, device=native_warp_device).dynamics()
    terms = dyn.allocate_outputs()
    q = np.linspace(-0.1, 0.2, model.num_coordinates)
    if floating and not model.is_planar:
        q[:4] /= np.linalg.norm(q[:4])
    v = np.linspace(-0.1, 0.45, model.num_velocities)
    straight = q.copy()
    straight[-model.num_internal_dofs :] = 0.0

    @jax.jit
    def reference_inertia_gradient(state):
        """Differentiate the sum of the JAX inertia entries.

        Args:
            state: Generalized configuration of a single rod.

        Returns:
            Gradient of the inertia sum with respect to the configuration.
        """
        return jax.grad(
            lambda x: model.dynamics_terms(x, jnp.asarray(v), backend="jax")[0].sum()
        )(state)

    for state in (q, straight):
        inputs = [
            wp.array(
                a[None], dtype=wp.float64, device=native_warp_device, requires_grad=True
            )
            for a in (state, v)
        ]
        dyn.evaluate(*inputs, outputs=terms)
        with wp.Tape() as tape:
            recorded = dyn.record(*inputs)
        tape.backward(grads={recorded.inertia: wp.ones_like(recorded.inertia)})
        assert_allclose(
            inputs[0].grad.numpy()[0],
            reference_inertia_gradient(state),
            rtol=2e-8,
            atol=2e-9,
        )
        reference = model.dynamics_terms(
            jnp.asarray(state), jnp.asarray(v), backend="jax"
        )
        for result in (terms, recorded):
            for actual, expected in zip(
                (result.inertia, result.bias, result.gravity), reference, strict=True
            ):
                assert_allclose(actual.numpy()[0], expected, rtol=2e-8, atol=2e-9)


@pytest.mark.parametrize("factory", ["make_planar_pcs_model", "make_pcs_model"])
def test_pcs_passive_segment(request, factory):
    """Verify that the fused sweep transports columns through an inactive segment.

    Args:
        request: Fixture resolver.
        factory: Planar or spatial model factory name.

    Returns:
        None. Checks the generalized dynamics of a passive final segment.
    """
    original = request.getfixturevalue(factory)("jax")
    structure = PlanarPCSStructure if original.is_planar else PCSStructure
    names = (
        ("kappa_z", "sigma_x", "sigma_y")
        if original.is_planar
        else ("kappa_x", "kappa_y", "kappa_z", "sigma_x", "sigma_y", "sigma_z")
    )
    d = len(names)
    model = type(original)(
        original.params,
        structure=structure(strain_components=(names, ())),
    )
    dyn = WarpEvaluator(model, device="cpu").dynamics()
    terms = dyn.allocate_outputs()
    q = np.linspace(0.01, 0.24, d)
    v = np.linspace(-0.12, 0.17, d)
    inputs = [
        wp.array(a[None], dtype=wp.float64, device="cpu", requires_grad=True)
        for a in (q, v)
    ]
    dyn.evaluate(*inputs, outputs=terms)
    with wp.Tape() as tape:
        recorded = dyn.record(*inputs)
    tape.backward(grads={recorded.gravity: wp.ones_like(recorded.gravity)})
    expected_grad = jax.jit(
        jax.grad(
            lambda x: model.dynamics_terms(x, jnp.asarray(v), backend="jax")[2].sum()
        )
    )(q)
    assert_allclose(inputs[0].grad.numpy()[0], expected_grad, rtol=2e-8, atol=2e-9)
    reference = model.dynamics_terms(jnp.asarray(q), jnp.asarray(v), backend="jax")
    for actual, expected in zip(
        (terms.inertia, terms.bias, terms.gravity), reference, strict=True
    ):
        assert_allclose(actual.numpy()[0], expected, rtol=2e-8, atol=2e-9)


@pytest.mark.parametrize("family", ["planar_pcs", "pcs", "gvs", "planar_gvs"])
@pytest.mark.parametrize("floating", [False, True])
def test_recording_adapters(make_rod_model, family, floating):
    """Check that each family prepares the same recorders only when requested.

    Args:
        make_rod_model: Reference rod factory.
        family: Rod family.
        floating: Whether to include a floating base.

    Returns:
        None. Checks lazy preparation, shared bindings and the cell integration mode.
    """
    from soromox.execution.warp.recording.dynamics import RecordedDynamics
    from soromox.execution.warp.recording.kinematics import RecordedKinematics

    model = make_rod_model(family, floating_base=floating)
    evaluator = WarpEvaluator(model, device="cpu", batch_size=2)
    evaluator.dynamics()
    samples = evaluator.kinematics(material_points=[0.0, float(model.length)])
    assert "_recorders" not in vars(evaluator)
    assert "_sampler" not in vars(samples)

    if model.is_planar:
        from soromox.execution.warp.recording.planar_cells import PlanarCellRecording
        from soromox.execution.warp.recording.planar_points import PlanarPointRecording

        plan = evaluator._planar_recording
        assert isinstance(
            plan,
            PlanarCellRecording if family == "planar_gvs" else PlanarPointRecording,
        )
        grid = evaluator._cell_grid if family == "planar_gvs" else evaluator._point_grid
        assert plan is grid.planar_recording
        samples.prepare_jvp()
        assert "_sampler" not in vars(samples)
        assert "_recorders" not in vars(evaluator)
        if family == "planar_gvs":
            assert "spatial_data" not in vars(evaluator._cell_grid)
        return
    first, second = samples._sampler.evaluators
    assert type(first) is RecordedKinematics
    assert first is second
    assert type(first.dynamics) is RecordedDynamics
    assert first.dynamics is evaluator._recorders[0] is evaluator._recorders[1]
    cells = first.dynamics.operands
    assert cells.floating is floating
    assert cells.num_internal_dofs == model.num_internal_dofs
    assert first.dynamics.direct_points == (family == "pcs")
    if family == "pcs":
        # Distances start at each segment entrance, including the terminal tip.
        expected_points = (
            np.asarray(model.dynamics_local_points) / np.asarray(model.L)[:, None]
        )
        assert_allclose(
            first.dynamics.arrays["point_fractions"].numpy(), expected_points
        )
        assert "cell_widths" not in first.dynamics.arrays
        np.testing.assert_array_equal(first.sample_cells.numpy(), 0)
    assert cells.num_velocities == model.num_internal_dofs + (6 if floating else 0)
    mask = first.dynamics.arrays["link_constant_strain"]
    assert first.constants["link_constant_strain"] is mask
    expected = np.full(first.dynamics.segments, family == "pcs")
    np.testing.assert_array_equal(mask.numpy(), expected)


@pytest.mark.parametrize("family", ["planar_pcs", "pcs", "gvs", "planar_gvs"])
@pytest.mark.parametrize("floating", [False, True])
def test_retained_samples(make_rod_model, family, floating, native_warp_device):
    """Compare shared pose and Jacobian histories with two independent recordings.

    Args:
        make_rod_model: Reference rod factory.
        family: Rod family.
        floating: Whether to include base coordinates.
        native_warp_device: Device for the recording.

    Returns:
        None. Checks coincident nodes, workspace reuse and gradient accumulation.
    """
    model = make_rod_model(family, floating_base=floating)
    device = native_warp_device
    evaluator = WarpEvaluator(model, device=device)
    dyn = evaluator.dynamics()
    points = [0.0, 0.071, float(model.length)]
    pose = evaluator.kinematics(material_points=points, outputs="pose")
    both = evaluator.kinematics(material_points=points)
    values = np.full((1, model.num_coordinates), 0.05)
    if floating and not model.is_planar:
        values[0, :4] = [1.0, 0.0, 0.0, 0.0]
    q = wp.array(values, dtype=wp.float64, device=device, requires_grad=True)
    v = wp.zeros((1, model.num_velocities), dtype=wp.float64, device=device)
    with wp.Tape() as tape:
        state = dyn.record(q, v, retain_kinematics=True)
        result = both.record_from(state)
        only = pose.record_from(state)
    assert only.inertial_jacobians is None
    if model.is_planar:
        assert "_recorders" not in vars(evaluator)
        assert "_sampler" not in vars(pose)
    else:
        assert "relative_jacobians" not in pose._sampler.shapes[0]
        assert "node_jacobian" not in both._sampler.shapes[0]
    assert_allclose(only.poses.numpy(), result.poses.numpy(), atol=1e-12)
    tape.backward(grads={a: wp.ones_like(a) for a in (*result, only.poses)})
    actual = q.grad.numpy().copy()
    tape.zero()
    with wp.Tape() as reference:
        expected = both.record_from(dyn.record(q, v, retain_kinematics=True))
    reference.backward(
        grads={
            expected.poses: wp.full_like(expected.poses, 2.0),
            expected.inertial_jacobians: wp.ones_like(expected.inertial_jacobians),
        }
    )
    assert_allclose(actual, q.grad.numpy(), atol=2e-9, rtol=2e-8)


@pytest.mark.parametrize("floating", [False, True])
def test_planar_recursion(make_planar_pcs_model, native_warp_device, floating):
    """Compare native planar recursion with the spatial path for grouped rods.

    Args:
        make_planar_pcs_model: Factory for a planar rod.
        floating: Include a floating planar base.
        native_warp_device: Warp CPU or CUDA device.

    Returns:
        None. Checks values and both state gradients for asymmetric seeds.
    """
    model = make_planar_pcs_model("jax")
    if floating:
        model = type(model)(model.params, floating_base=True)
    device = native_warp_device
    points = [float(model.length), 0.0, float(model.L[0]), 0.073]
    rng = np.random.default_rng(218)
    states = [
        rng.normal(size=(1, n)) for n in (model.num_coordinates, model.num_velocities)
    ]
    if floating:
        states[0] *= 0.2  # Keep both angle representations on the same branch.
    seeds = None
    expected = None
    for grouped in (False, True):
        evaluator = (
            WarpEvaluator.from_models([model], device=device)
            if grouped
            else WarpEvaluator(model, device=device)
        )
        dyn = evaluator.dynamics()
        kin = evaluator.kinematics(material_points=[points] if grouped else points)
        q, v = (
            wp.array(x, dtype=wp.float64, device=device, requires_grad=True)
            for x in states
        )
        with wp.Tape() as tape:
            args = ([q], [v]) if grouped else (q, v)
            terms = dyn.record(*args, retain_kinematics=True)
            samples = kin.record_from(terms)
        if grouped:
            terms, samples = terms[0], samples[0]
        outputs = (terms.inertia, terms.bias, terms.gravity, *samples)
        if seeds is None:
            seeds = [
                wp.array(rng.normal(size=x.shape), dtype=wp.float64, device=device)
                for x in outputs
            ]
        tape.backward(grads=dict(zip(outputs, seeds, strict=True)))
        values = tuple(x.numpy().copy() for x in (*outputs, q.grad, v.grad))
        if grouped:
            for native, spatial in zip(expected, values, strict=True):
                assert_allclose(native, spatial, atol=2e-9, rtol=2e-8)
        else:
            expected = values


def _adjoint_products(dots, seeds, dq, dv, gq, gv):
    """Pair the dynamics JVP with output seeds and the VJP with input directions.

    Args:
        dots: Directional derivatives of the dynamics terms.
        seeds: Output seeds keyed by term.
        dq: Configuration directions.
        dv: Velocity directions.
        gq: Configuration gradients.
        gv: Velocity gradients.

    Returns:
        One pair of inner products per state and direction.
    """
    rows = dq.shape[0]
    product = sum(
        (getattr(dots, name).numpy() * seed.numpy()).reshape(rows, -1).sum(axis=1)
        for name, seed in seeds.items()
    )
    transpose = (gq.numpy() * dq.numpy()).sum(axis=1) + (gv.numpy() * dv.numpy()).sum(
        axis=1
    )
    return product, transpose


def test_inertial_force_jvp_is_adjoint_to_recorded_vjp(
    fixed_basis_rod, native_warp_device
):
    """Pair DI with w and compare with the recorded VJP seeded by w a.T, w and w."""
    model = fixed_basis_rod
    device = native_warp_device
    n = model.num_velocities
    samples = [inertial_directions(n, seed, model.num_coordinates) for seed in (11, 12)]
    q, v, a, dq, dv, da = (
        np.stack(x) if i < 3 else np.concatenate(x)
        for i, x in enumerate(zip(*samples, strict=True))
    )
    _, force_jvp = inertial_force_jvp(model, device, q, v, a, dq, dv, da)
    rows = dq.shape[0] // len(samples)
    w = np.random.default_rng(13).normal(size=dv.shape)
    state = np.repeat(np.arange(len(samples)), rows)

    def array(x: np.ndarray) -> wp.array:
        """Copy test inputs to the launch device.

        Args:
            x: Host values.

        Returns:
            A double precision Warp array.
        """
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
            [np.asarray(jax_dynamics_terms(model, x, y)[0]) for x, y in zip(q, v)]
        )
    paired = np.sum(w * force_jvp, axis=1)
    transposed = (
        np.sum(grad_q.numpy() * dq, axis=1)
        + np.sum(grad_v.numpy() * dv, axis=1)
        + np.einsum("ri,rij,rj->r", w, mass[state], da)
    )
    assert_allclose(paired, transposed, rtol=1e-10, atol=1e-10)
    assert not paired[rows - 1 :: rows].any()
    assert (np.abs(paired.reshape(-1, rows)[:, -3:-1]) > 0).all()
    if not model.floating_base:
        assert (np.abs(paired.reshape(-1, rows)[:, :-1]) > 0).all()


def test_analytical_jvp_is_adjoint_to_recorded_vjp(rod_jvp_case, native_warp_device):
    """Compare the analytical JVP with the recorded reverse path.

    Args:
        rod_jvp_case: Rod, states and directions.
        native_warp_device: CPU or CUDA device.

    Returns:
        None. Checks the adjoint identity for every state and direction.
    """
    model, (q, v, _), (dq, dv, _) = rod_jvp_case
    rows, n = dq.shape[0], model.num_velocities
    directions = rows // q.shape[0]
    dyn = WarpEvaluator(
        model, device=native_warp_device, batch_size=q.shape[0]
    ).dynamics()
    q, v, dq, dv = (wp.array(x, device=native_warp_device) for x in (q, v, dq, dv))
    rng = np.random.default_rng(31)
    seeds = {
        name: wp.array(rng.normal(size=shape), device=native_warp_device)
        for name, shape in (
            ("inertia", (rows, n, n)),
            ("bias", (rows, n)),
            ("gravity", (rows, n)),
        )
    }
    jvp = dyn.prepare_jvp(
        directions=directions, derivative_method=DerivativeMethod.ANALYTICAL
    )
    vjp = dyn.prepare_vjp(directions=directions)
    _, dots = jvp(q, v, dq=dq, dv=dv)
    gq, gv = vjp(q, v, **seeds)
    product, transpose = _adjoint_products(dots, seeds, dq, dv, gq, gv)
    assert_allclose(product, transpose, rtol=1e-10, atol=1e-10)
    assert np.abs(product[1::directions]).min() > 0


@pytest.mark.parametrize(
    "family", ["planar_pcs", "pcs", "gvs", "planar_gvs", "sigmoid"]
)
@pytest.mark.parametrize("floating", [False, True])
def test_prepared_jvp_and_vjp(
    monkeypatch, make_rod_model, family, floating, native_warp_device
):
    """Check direction ordering, refreshed inputs, optional inertia and tape isolation.

    Args:
        monkeypatch: Pytest helper for tracking preparation calls.
        make_rod_model: Reference rod factory for all four families.
        family: Rod family under test.
        floating: Whether the state includes a moving base.
        native_warp_device: CPU or CUDA device under test.

    Returns:
        None. Checks forward and reverse derivatives for each direction.
    """
    model = make_rod_model(family, floating_base=floating)
    dyn = WarpEvaluator(model, device=native_warp_device, batch_size=2).dynamics()
    rng = np.random.default_rng(15)
    nq, n = model.num_coordinates, model.num_velocities

    def random(*shape):
        """Draw a reproducible batch of states or directions.

        Args:
            *shape: Dimensions of the input or seed array.

        Returns:
            FP64 Warp array on the test device.
        """
        return wp.array(
            rng.normal(size=shape) * 0.2, dtype=wp.float64, device=native_warp_device
        )

    # Exercise shared rotation coefficients on planar rods and compare
    # them with uncached individual calls below.
    directions = 4 if model.is_planar else 3
    rows = 2 * directions
    jvp = dyn.prepare_jvp(directions=directions)
    forces = dyn.prepare_jvp(directions=directions, include_inertia=False)
    vjp = dyn.prepare_vjp(directions=directions)
    recordings = []
    build = type(vjp)._record_graph

    def track(self, include_inertia):
        """Count recordings separately for force and full dynamics calls.

        Args:
            include_inertia: Whether this recording includes the mass matrix.

        Returns:
            Graph and output seed buffers from the original method.
        """
        recordings.append(include_inertia)
        return build(self, include_inertia)

    monkeypatch.setattr(type(vjp), "_record_graph", track)
    dq, dv = random(rows, nq), random(rows, n)
    address = None
    for _ in range(2):
        q, v = random(2, nq), random(2, n)
        _, dots = jvp(q, v, dq=dq, dv=dv)
        if address is not None:
            assert address == dots.bias.ptr
        address = dots.bias.ptr
        values, subset = forces(q, v, dq=dq, dv=dv)
        assert values.inertia is None and subset.inertia is None
        for name in ("bias", "gravity"):
            assert_allclose(
                getattr(subset, name).numpy(), getattr(dots, name).numpy(), atol=1e-12
            )
        seeds = {
            "inertia": random(rows, n, n),
            "bias": random(rows, n),
            "gravity": random(rows, n),
        }
        gq, gv = vjp(q, v, **seeds)
        product, transpose = _adjoint_products(dots, seeds, dq, dv, gq, gv)
        assert_allclose(product, transpose, rtol=2e-8, atol=2e-10)
        # Switch seeds without leaking a previous seed into the next replay.
        both = vjp(q, v, bias=seeds["bias"], gravity=seeds["gravity"])
        saved = [x.numpy().copy() for x in both]
        parts = []
        for name in ("bias", "gravity"):
            fq, fv = vjp(q, v, **{name: seeds[name]})
            parts.append((fq, fv))
            lhs = (getattr(dots, name).numpy() * seeds[name].numpy()).sum(axis=1)
            rhs = (fq.numpy() * dq.numpy()).sum(axis=1) + (fv.numpy() * dv.numpy()).sum(
                axis=1
            )
            assert_allclose(lhs, rhs, rtol=2e-8, atol=2e-10)
        for value, expected, bias, gravity in zip(both, saved, *parts, strict=True):
            np.testing.assert_array_equal(value.numpy(), expected)
            assert_allclose(
                bias.numpy() + gravity.numpy(), expected, rtol=2e-8, atol=2e-10
            )
        mass = vjp(q, v, inertia=seeds["inertia"])
        for total, inertial, force in zip((gq, gv), mass, both, strict=True):
            assert_allclose(
                total.numpy(), inertial.numpy() + force.numpy(), rtol=2e-8, atol=2e-10
            )
        assert_allclose(
            (gq.numpy() * dq.numpy()).sum(axis=1)
            + (gv.numpy() * dv.numpy()).sum(axis=1),
            transpose,
            atol=0,
            rtol=0,
        )
        for i in range(directions):
            _, ref = dyn.jvp(
                q,
                v,
                dq=dq[i::directions].contiguous(),
                dv=dv[i::directions].contiguous(),
            )
            for name in seeds:
                assert_allclose(
                    getattr(dots, name).numpy()[i::directions],
                    getattr(ref, name).numpy(),
                    atol=2e-11,
                )
    assert recordings == [True, False]
    with pytest.raises(ValueError, match="FP64"):
        vjp(q, v, bias=v)
    with wp.Tape(), pytest.raises(RuntimeError, match="tape"):
        vjp(q, v, gravity=seeds["gravity"])
    with pytest.raises(ValueError, match="positive"):
        dyn.prepare_jvp(directions=0)
    with pytest.raises(ValueError, match="FP64"):
        jvp(q, v, dq=q, dv=v)
    with pytest.raises(ValueError, match="output seed"):
        vjp(q, v)
    with wp.Tape(), pytest.raises(RuntimeError, match="tape"):
        jvp(q, v, dq=dq, dv=dv)


@pytest.mark.parametrize(
    "family", ["planar_pcs", "pcs", "gvs", "planar_gvs", "sigmoid"]
)
def test_record_force_derivatives(family, make_rod_model, native_warp_device):
    """Force recordings agree with full dynamics through repeated backward passes.

    Args:
        family: Rod family under test.
        make_rod_model: Reference rod factory for all four families.
        native_warp_device: CPU or CUDA device under test.

    Returns:
        None. Checks the gradients from both recordings.
    """
    model = make_rod_model(family, floating_base=family == "sigmoid")
    op = WarpEvaluator(model, device=native_warp_device).dynamics()
    rng = np.random.default_rng(908)
    q, v = (
        wp.array(
            rng.normal(size=(1, n)) * 0.2,
            dtype=wp.float64,
            device=native_warp_device,
            requires_grad=True,
        )
        for n in (model.num_coordinates, model.num_velocities)
    )

    seed = wp.ones_like(v, requires_grad=False)

    def gradients(full):
        """Collect both force terms and the pullback of each on one tape.

        Args:
            full: Whether to include the mass matrix in the recording.

        Returns:
            Force values and state gradients keyed by output name.
        """
        with wp.Tape() as tape:
            terms = op.record(q, v, include_inertia=full)
        assert (terms.inertia is not None) == full
        values = {}
        for name in ("bias", "gravity"):
            force = getattr(terms, name)
            tape.backward(grads={force: seed})
            values[name] = (
                force.numpy().copy(),
                q.grad.numpy().copy(),
                v.grad.numpy().copy(),
            )
            tape.zero()
        return values

    reduced = gradients(False)
    reference = gradients(True)
    pull = op.prepare_vjp()
    for name, results in reduced.items():
        for actual, expected in zip(results, reference[name], strict=True):
            assert_allclose(actual, expected, rtol=2e-8, atol=2e-10)
        for x, expected in zip(pull(q, v, **{name: seed}), results[1:], strict=True):
            assert_allclose(x.numpy(), expected, rtol=2e-8, atol=2e-10)
    with wp.Tape(), pytest.raises(ValueError, match="without samples"):
        op.record(q, v, include_inertia=False, retain_kinematics=True)


def test_force_recording_workspace(make_pcs_model, native_warp_device):
    """Spatial force recordings need two wrench columns and no chain Jacobians.

    Args:
        make_pcs_model: Factory for a spatial PCS rod.
        native_warp_device: Warp device under test.

    Returns:
        None. Checks the reduced workspace and launch count.
    """
    model = make_pcs_model("jax")
    owner = WarpEvaluator(model, device=native_warp_device, batch_size=2)
    full = DenseDynamicsBatch(owner._recorders)
    forces = DenseDynamicsBatch(owner._recorders, include_inertia=False)
    assert forces.schedule.size < full.schedule.size
    # The chain traversal has no work when only body motion is needed.
    assert (
        sum(bool(work.items.size) for work in forces.schedule.work)
        == sum(bool(work.items.size) for work in full.schedule.work) - 1
    )
    with pytest.raises(ValueError, match="without samples"):
        DenseDynamicsBatch(
            owner._recorders, include_inertia=False, retain_kinematics=True
        )


def test_pcs_physical_jvp(make_pcs_model, native_warp_device):
    """Changing a PCS operand updates a prepared plan and preserves its authored defaults.

    Args:
        make_pcs_model: Factory for a spatial PCS rod.
        native_warp_device: Warp device under test.

    Returns:
        None. Checks changes to the inertia and its derivative.
    """
    model = make_pcs_model("jax")
    dyn = WarpEvaluator(model, device=native_warp_device).dynamics()
    design = RodDesignParameters(
        model, young_modulus=2.5e5, shear_modulus=9e4, device=native_warp_device
    )
    q = wp.zeros(
        (1, model.num_coordinates), dtype=wp.float64, device=native_warp_device
    )
    v = wp.zeros((1, model.num_velocities), dtype=wp.float64, device=native_warp_device)
    jvp = dyn.prepare_jvp()
    values, dots = jvp(q, v, dq=q, dv=v, parameters=design.jvp(density=design.density))
    ref = values.inertia.numpy().copy()
    assert np.linalg.norm(ref) > 0
    assert_allclose(dots.inertia.numpy(), ref)
    assert_allclose(dots.gravity.numpy(), values.gravity.numpy(), atol=1e-12)
    parameters = design.record()
    mutable = parameters.weighted_masses
    masses = mutable.numpy().copy()
    for scale in (1.0, 2.0):
        mutable.assign(masses * scale)
        values, dots = jvp(q, v, dq=q, dv=v, parameters=parameters)
        assert_allclose(values.inertia.numpy(), scale * ref)
        assert_allclose(dots.inertia.numpy(), 0)
    values, _ = jvp(q, v, dq=q, dv=v)
    assert_allclose(values.inertia.numpy(), ref)


@pytest.mark.parametrize("floating", [False, True])
def test_planar_jvp_full_inertia_and_samples(
    make_planar_pcs_model, native_warp_device, floating
):
    """Check a straight rod and a full turn with a passive tip and coupled inertia.

    Args:
        make_planar_pcs_model: Factory for a planar PCS rod.
        native_warp_device: Warp device under test.
        floating: Whether the rod has a floating base.

    Returns:
        None. Checks planar dynamics and material sample derivatives.
    """
    original = make_planar_pcs_model("jax")
    structure = PlanarPCSStructure(
        strain_components=(("kappa_z", "sigma_x", "sigma_y"), ()),
        scale_rotational_basis_by_length=True,
    )
    model = type(original)(original.params, structure=structure, floating_base=floating)
    tip = jnp.eye(3).at[0, 2].set(0.1).at[2, 0].set(0.1)
    model = model.update_link_params(tip_inertia=0.001 * jnp.tile(tip, (2, 1, 1)))
    ev = WarpEvaluator(model, device=native_warp_device, batch_size=2)
    dyn = ev.dynamics()
    kin = ev.kinematics(
        material_points=[0.0, float(model.L[0]), float(model.length), 0.037]
    )
    shape = (2, model.num_coordinates)
    rng = np.random.default_rng(218)
    values = rng.uniform(-0.1, 0.1, shape)
    values[:, -3] = [0.0, 2 * np.pi + 0.2]
    q, v, dq, dv = [
        wp.array(x, dtype=wp.float64, device=native_warp_device, requires_grad=True)
        for x in (values, *rng.normal(size=(3, *shape)))
    ]
    terms, dterms = dyn.jvp(q, v, dq=dq, dv=dv)
    samples, dsamples = kin.jvp(q, dq=dq)
    reference = kin.allocate_outputs()
    kin.evaluate(q, reference)
    with wp.Tape() as tape:
        rec = dyn.record(q, v, retain_kinematics=True)
        points = kin.record_from(rec)
    outputs = (rec.inertia, rec.bias, rec.gravity, *points)
    for actual, expected in zip(
        (terms.inertia, terms.bias, terms.gravity, *samples), outputs, strict=True
    ):
        assert_allclose(actual.numpy(), expected.numpy(), rtol=1e-9, atol=2e-11)
    for actual, expected in zip(samples, reference, strict=True):
        assert_allclose(actual.numpy(), expected.numpy(), rtol=1e-9, atol=2e-11)
    weights = {
        x: wp.array(
            rng.normal(size=x.shape), dtype=wp.float64, device=native_warp_device
        )
        for x in outputs
    }
    tape.backward(grads=weights)
    forward = sum(
        np.vdot(a.numpy(), b.numpy())
        for a, b in zip(
            (dterms.inertia, dterms.bias, dterms.gravity, *dsamples),
            weights.values(),
            strict=True,
        )
    )
    reverse = np.vdot(q.grad.numpy(), dq.numpy()) + np.vdot(v.grad.numpy(), dv.numpy())
    assert_allclose(forward, reverse, rtol=2e-8, atol=2e-10)
    assert "_recorders" not in vars(ev)

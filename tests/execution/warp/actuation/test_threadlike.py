"""Warp-native threadlike actuation contracts and production-gate tests."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from soromox.actuation import (
    ThreadlikeActuator,
    ThreadlikeFriction,
    ThreadlikeRouting,
)
from soromox.execution.warp import loader
from soromox.execution.warp.actuation.threadlike import (
    supports_linear_threadlike_force,
    supports_linear_threadlike_matrix,
)
from soromox.execution.warp.gvs.actuation.operands import (
    GVSThreadlikeOperands,
    GVSThreadlikeShapes,
)
from soromox.execution.warp.pcs.actuation.operands import (
    PCSThreadlikeOperands,
    PCSThreadlikeShapes,
)
from soromox.systems import (
    GVS,
    PCS,
    FixedBasisStrainParameterization,
    GVSSegment,
    JointSpec,
    LinkSpec,
    PCSStructure,
    PlanarPCS,
    PlanarPCSStructure,
)


def _link(*, planar: bool, length: float) -> LinkSpec:
    """Create one deterministic circular continuum link.

    Args:
        planar: Whether to use the planar reference strain.
        length: Link length in meters.

    Returns:
        Circular link with the reference strain for the selected dimension.
    """

    reference_strain = [0.0, 1.0, 0.0] if planar else [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    return LinkSpec.circular(
        length=length,
        radius=0.015,
        density=1050.0,
        young_modulus=5e5,
        shear_modulus=2e5,
        material_damping_coefficient=5e-4,
        reference_strain=reference_strain,
    )


def _routing(num_segments: int, num_paths: int, *, planar: bool) -> ThreadlikeRouting:
    """Create deterministic, non-identical linear routes over all segments.

    Args:
        num_segments: Number of links in the chain.
        num_paths: Number of independent actuator routes.
        planar: Whether offsets and slopes must stay in the plane.

    Returns:
        Linear routes with distinct offsets and slopes.
    """

    angles = 2.0 * jnp.pi * (jnp.arange(num_paths) + 0.25) / max(num_paths, 1)
    zeros = jnp.zeros_like(angles)
    intercepts = jnp.stack(
        (
            zeros,
            0.012 * jnp.cos(angles),
            zeros if planar else 0.012 * jnp.sin(angles),
        ),
        axis=-1,
    )
    slopes = jnp.stack(
        (
            zeros,
            0.004 * jnp.sin(angles + 0.3),
            zeros if planar else 0.004 * jnp.cos(angles + 0.3),
        ),
        axis=-1,
    )
    return ThreadlikeRouting.linear(
        intercept=intercepts,
        slope=slopes,
        start_segment_index=(0,) * num_paths,
        end_segment_index=(num_segments - 1,) * num_paths,
    )


def _build_system(
    family: str,
    num_segments: int,
    num_paths: int,
    *,
    num_gauss_points: int = 5,
):
    """Construct a small fully actuated continuum model for executor tests.

    Args:
        family: Model family to construct for the comparison.
        num_segments: Number of links in the chain.
        num_paths: Number of independent actuator routes.
        num_gauss_points: Quadrature points per segment.

    Returns:
        A rod with the specified segments and threadlike actuator paths.
    """

    planar = family == "planar_pcs"
    actuator = ThreadlikeActuator.tendons(
        _routing(num_segments, num_paths, planar=planar)
    )
    if family == "planar_pcs":
        return PlanarPCS.from_links(
            [_link(planar=True, length=0.12) for _ in range(num_segments)],
            structure=PlanarPCSStructure(num_gauss_points=num_gauss_points),
            gravity=jnp.asarray([0.0, 9.81]),
            actuators=actuator,
            backend="jax",
        )
    if family == "pcs":
        return PCS.from_links(
            [_link(planar=False, length=0.1) for _ in range(num_segments)],
            structure=PCSStructure(num_gauss_points=num_gauss_points),
            gravity=jnp.asarray([0.0, 0.0, -9.81]),
            actuators=actuator,
            backend="jax",
        )
    if family == "gvs":
        segments = [
            GVSSegment(
                link=_link(planar=False, length=0.1),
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
                num_gauss_points=num_gauss_points,
            )
            for _ in range(num_segments)
        ]
        return GVS.from_segments(
            segments,
            gravity=jnp.asarray([0.0, 0.0, -9.81]),
            actuators=actuator,
            backend="jax",
        )
    raise ValueError(f"Unknown system family: {family}")


def test_floating_gvs_fused_dynamics_and_threadlike_force_matches_jax(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Fuse augmented GVS dynamics with an exact-zero actuator base prefix.

    Args:
        monkeypatch: Fixture that temporarily overrides backend settings or dispatch.
        tmp_path: Temporary directory for the isolated Warp kernel cache.

    Returns:
        None.
    """
    pytest.importorskip("warp")
    monkeypatch.setenv("WARP_CACHE_PATH", str(tmp_path / "floating-gvs-fused"))
    fixed = _build_system("gvs", 2, 4)
    model = GVS(
        params=fixed.params,
        structure=fixed.structure,
        actuators=fixed.actuators,
        floating_base=True,
        backend="jax",
    )
    q = model.pack_configuration(
        jnp.linspace(-0.02, 0.03, model.num_internal_dofs),
        base_pose=jnp.array([0.1, -0.05, 0.16, 0.97, 0.2, -0.1, 0.3]),
    )
    velocity = model.pack_velocity(
        jnp.linspace(0.03, -0.02, model.num_internal_dofs),
        base_velocity=jnp.linspace(-0.1, 0.2, model.num_base_velocities),
    )
    controls = jnp.linspace(0.4, 1.0, model.num_actuators)

    actual = loader._execute_gvs_dynamics_actuation_batch(
        model, q[None], velocity[None], controls[None]
    )
    expected = (
        *model.dynamics_terms(q, velocity, backend="jax"),
        model.actuation_force(q, controls, v=velocity, backend="jax"),
    )
    for actual_term, expected_term in zip(actual, expected, strict=True):
        assert_allclose(actual_term[0], expected_term, rtol=2.0e-10, atol=2.0e-11)
    assert_allclose(actual[-1][0, : model.num_base_velocities], 0.0, atol=0.0)

    y = model.pack_state(q, velocity)
    warp_yd = model.forward_dynamics(jnp.array(0.0), y, (controls,), backend="warp")
    jax_yd = model.forward_dynamics(jnp.array(0.0), y, (controls,), backend="jax")
    # The augmented inertia is deliberately unregularized; the dense solve can
    # amplify the term-level Warp/JAX rounding difference for slender links.
    assert_allclose(warp_yd, jax_yd, rtol=5.0e-9, atol=2.0e-10)


def _rebuild_with_actuators(model, actuators):
    """Reconstruct one benchmark model with an alternate static layout.

    Args:
        model: Model supplying geometry, dimensions and physical parameters.
        actuators: Actuator groups to attach to the model.

    Returns:
        A model with the same parameters and the new actuator groups.
    """

    if isinstance(model, PlanarPCS):
        structure = PlanarPCSStructure(
            num_gauss_points=model.num_gauss_points,
            scale_rotational_basis_by_length=(model.scale_rotational_basis_by_length),
        )
    elif isinstance(model, PCS):
        structure = PCSStructure(
            num_gauss_points=model.num_gauss_points,
            scale_rotational_basis_by_length=(model.scale_rotational_basis_by_length),
        )
    else:
        structure = model.structure
    return type(model)(
        params=model.params,
        structure=structure,
        actuators=actuators,
        backend="jax",
        base_pose=model.fixed_base_pose,
    )


def _one_path_routing(
    *, planar: bool, start: int, end: int, offset: float, slope: float
) -> ThreadlikeRouting:
    """Construct a linear route over a contiguous range of segments.

    Args:
        planar: Whether to restrict strain and routing to the plane.
        start: First segment crossed by the route.
        end: Last segment crossed by the route, inclusive.
        offset: Transverse displacement at the start of the path in meters.
        slope: Change in transverse displacement per unit length.

    Returns:
        One linear path spanning the requested segments.
    """
    return ThreadlikeRouting.linear(
        intercept=jnp.array([0.0, offset, 0.0 if planar else -0.5 * offset]),
        slope=jnp.array([0.0, slope, 0.0 if planar else 0.25 * slope]),
        start_segment_index=start,
        end_segment_index=end,
    )


def _build_with_quadrature(family: str, count: int):
    """Build a model for checking runtime quadrature sizes.

    Args:
        family: Model family to construct for the comparison.
        count: Number of quadrature points requested per segment.

    Returns:
        A rod with one tendon and the requested quadrature resolution.
    """
    route = _one_path_routing(
        planar=family == "planar_pcs", start=0, end=1, offset=0.01, slope=0.012
    )
    actuator = ThreadlikeActuator.tendons(route)
    if family == "gvs":
        segments = [
            GVSSegment(
                link=_link(planar=False, length=0.1),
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
                num_gauss_points=count,
            )
            for _ in range(2)
        ]
        return GVS.from_segments(segments, actuators=actuator, backend="jax")
    base = _build_system(family, 2, 1)
    structure_type = PlanarPCSStructure if family == "planar_pcs" else PCSStructure
    return type(base)(
        params=base.params,
        structure=structure_type(num_gauss_points=count),
        actuators=actuator,
        backend="jax",
        base_pose=base.fixed_base_pose,
    )


def _build_joint_gvs(num_paths: int = 4) -> GVS:
    """Construct a GVS model containing joint-only active coordinates.

    Args:
        num_paths: Number of independent actuator routes.

    Returns:
        GVS chain with joint and distributed strain coordinates.
    """

    segments = [
        GVSSegment(
            link=_link(planar=False, length=0.1),
            joint=JointSpec(type="revolute", axis="z")
            if index == 0
            else JointSpec.fixed(),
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
        for index in range(2)
    ]
    return GVS.from_segments(
        segments,
        actuators=ThreadlikeActuator.tendons(_routing(2, num_paths, planar=False)),
        backend="jax",
    )


@pytest.mark.parametrize("family", ["planar_pcs", "pcs", "gvs"])
def test_low_level_threadlike_executors_match_jax_on_cpu_and_cuda(
    family: str, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Match matrices, fused forces, column order, and ``A @ u``.

    Args:
        family: Model family to construct for the comparison.
        monkeypatch: Fixture that temporarily overrides backend settings or dispatch.
        tmp_path: Temporary directory for the isolated Warp kernel cache.

    Returns:
        None.
    """

    pytest.importorskip("warp")
    monkeypatch.setenv("WARP_CACHE_PATH", str(tmp_path / f"{family}-threadlike"))
    model = _build_system(family, 2, 4)
    key = "gvs" if family == "gvs" else "pcs"
    q = jnp.stack(
        [
            jnp.linspace(-0.03, 0.02, model.num_internal_dofs),
            jnp.linspace(0.01, -0.025, model.num_internal_dofs),
            jnp.linspace(0.005, 0.031, model.num_internal_dofs),
        ]
    )
    controls = jnp.reshape(
        jnp.linspace(-0.7, 1.1, q.shape[0] * model.num_actuators),
        (q.shape[0], model.num_actuators),
    )
    if family == "gvs":
        operands = GVSThreadlikeOperands.from_model(model)
    else:
        operands = PCSThreadlikeOperands.from_model(model)
    matrix = loader.execute_actuation(key, "matrix", operands, q)
    force = loader.execute_actuation(key, "force", operands, q, controls)
    expected_matrix = jax.vmap(model._actuation_matrix)(q)
    expected_force = jax.vmap(model._actuation_force)(q, controls, jnp.zeros_like(q))
    assert_allclose(matrix, expected_matrix, rtol=2e-10, atol=2e-11)
    assert_allclose(force, expected_force, rtol=2e-10, atol=2e-11)
    assert_allclose(force, jnp.einsum("eda,ea->ed", matrix, controls))

    v = jnp.linspace(-0.4, 0.3, model.num_internal_dofs)
    assert_allclose(
        v @ matrix[0] @ controls[0],
        v @ force[0],
        rtol=2e-10,
        atol=2e-11,
    )


@pytest.mark.parametrize("family", ["planar_pcs", "pcs", "gvs"])
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_caller_owned_launchers_match_jax(
    family: str,
    device: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    """Fill caller-owned buffers through the raw Warp launcher contracts.

    Args:
        family: Model family to construct for the comparison.
        device: Warp device selected for the comparison.
        monkeypatch: Fixture that temporarily overrides backend settings or dispatch.
        tmp_path: Temporary directory for the isolated Warp kernel cache.

    Returns:
        None.
    """

    cache_path = tmp_path / f"{family}-{device.replace(':', '-')}-raw-launch"
    monkeypatch.setenv("WARP_CACHE_PATH", str(cache_path))
    wp = pytest.importorskip("warp")
    monkeypatch.setattr(wp.config, "kernel_cache_dir", str(cache_path))
    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("Warp CUDA device is unavailable.")

    model = _build_system(family, 2, 4)
    q = jnp.stack(
        (
            jnp.linspace(-0.03, 0.02, model.num_internal_dofs),
            jnp.linspace(0.01, -0.025, model.num_internal_dofs),
        )
    )
    controls = jnp.reshape(
        jnp.linspace(-0.7, 1.1, q.shape[0] * model.num_actuators),
        (q.shape[0], model.num_actuators),
    )

    def warp_array(value, dtype):
        """Transfer test data to the launch device.

        Args:
            value: Values to copy to the selected device.
            dtype: Warp scalar type for the resulting array.

        Returns:
            A Warp array with the requested dtype on the test device.
        """
        return wp.array(np.asarray(value), dtype=dtype, device=device)

    with wp.ScopedDevice(device):
        if family == "gvs":
            from soromox.execution.warp.gvs import (
                launch_homogeneous_gvs_threadlike_actuation_force,
                launch_homogeneous_gvs_threadlike_actuation_matrix,
            )

            operands = GVSThreadlikeOperands.from_model(model)
            shapes = GVSThreadlikeShapes.from_operands(operands, batch_size=q.shape[0])
            routing = operands.routing
            common = (
                warp_array(q, wp.float64),
                warp_array(operands.link_local_to_global, wp.int32),
                warp_array(operands.link_global_to_local, wp.int32),
                warp_array(operands.link_basis, wp.float64),
                warp_array(operands.reference_strain, wp.float64),
                warp_array(operands.physical_points, wp.float64),
                warp_array(operands.integration_weights, wp.float64),
                warp_array(routing.intercepts, wp.float64),
                warp_array(routing.slopes, wp.float64),
                warp_array(routing.start_segments, wp.int32),
                warp_array(routing.end_segments, wp.int32),
                warp_array(routing.coordinate_scales, wp.float64),
                warp_array([operands.global_eps], wp.float64),
            )
            strain_workspace = wp.full(
                shapes.strain_workspace(),
                value=np.nan,
                dtype=wp.float64,
                device=device,
            )
            matrix_output = wp.full(
                shapes.matrix_output(),
                value=np.nan,
                dtype=wp.float64,
                device=device,
            )
            force_output = wp.full(
                shapes.force_output(),
                value=np.nan,
                dtype=wp.float64,
                device=device,
            )
            launch_homogeneous_gvs_threadlike_actuation_matrix(
                *common, strain_workspace, matrix_output
            )
            launch_homogeneous_gvs_threadlike_actuation_force(
                common[0],
                warp_array(controls, wp.float64),
                *common[1:],
                strain_workspace,
                force_output,
            )
        else:
            from soromox.execution.warp.pcs import (
                launch_planar_threadlike_actuation_force,
                launch_planar_threadlike_actuation_matrix,
                launch_spatial_threadlike_actuation_force,
                launch_spatial_threadlike_actuation_matrix,
            )

            operands = PCSThreadlikeOperands.from_model(model)
            shapes = PCSThreadlikeShapes.from_operands(operands, batch_size=q.shape[0])
            routing = operands.routing
            spatial_dim = 3 if operands.is_planar else 6
            common = (
                warp_array(q, wp.float64),
                warp_array(operands.active_strain_indices, wp.int32),
                warp_array(operands.active_strain_scales, wp.float64),
                warp_array(
                    operands.reference_strain.reshape(
                        operands.num_segments, spatial_dim
                    ),
                    wp.float64,
                ),
                warp_array(operands.physical_points, wp.float64),
                warp_array(operands.physical_weights, wp.float64),
                warp_array(routing.intercepts, wp.float64),
                warp_array(routing.slopes, wp.float64),
                warp_array(routing.start_segments, wp.int32),
                warp_array(routing.end_segments, wp.int32),
                warp_array(routing.coordinate_scales, wp.float64),
                warp_array([operands.global_eps], wp.float64),
            )
            matrix_output = wp.full(
                shapes.matrix_output(),
                value=np.nan,
                dtype=wp.float64,
                device=device,
            )
            force_output = wp.full(
                shapes.force_output(),
                value=np.nan,
                dtype=wp.float64,
                device=device,
            )
            matrix_launcher = (
                launch_planar_threadlike_actuation_matrix
                if operands.is_planar
                else launch_spatial_threadlike_actuation_matrix
            )
            force_launcher = (
                launch_planar_threadlike_actuation_force
                if operands.is_planar
                else launch_spatial_threadlike_actuation_force
            )
            matrix_launcher(*common, matrix_output)
            force_launcher(
                common[0],
                warp_array(controls, wp.float64),
                *common[1:],
                force_output,
            )
        wp.synchronize_device(device)

    expected_matrix = jax.vmap(model._actuation_matrix)(q)
    expected_force = jax.vmap(model._actuation_force)(q, controls, jnp.zeros_like(q))
    assert_allclose(matrix_output.numpy(), expected_matrix, rtol=2e-10, atol=2e-11)
    assert_allclose(force_output.numpy(), expected_force, rtol=2e-10, atol=2e-11)


def test_gvs_joint_only_coordinates_are_written_as_zeros(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Leave no stale values in coordinates owned by rigid joints.

    Args:
        monkeypatch: Fixture that temporarily overrides backend settings or dispatch.
        tmp_path: Temporary directory for the isolated Warp kernel cache.

    Returns:
        None.
    """

    pytest.importorskip("warp")
    monkeypatch.setenv("WARP_CACHE_PATH", str(tmp_path / "gvs-joint-coordinates"))
    model = _build_joint_gvs()
    q = jnp.stack(
        (
            jnp.linspace(-0.03, 0.02, model.num_internal_dofs),
            jnp.linspace(0.015, -0.01, model.num_internal_dofs),
        )
    )
    controls = jnp.reshape(
        jnp.linspace(-0.7, 1.1, q.shape[0] * model.num_actuators),
        (q.shape[0], model.num_actuators),
    )
    operands = GVSThreadlikeOperands.from_model(model)
    matrix = loader.execute_actuation("gvs", "matrix", operands, q)
    force = loader.execute_actuation("gvs", "force", operands, q, controls)
    joint_mask = jnp.any(model.joint_global_to_local >= 0, axis=0)

    assert bool(jnp.any(joint_mask))
    assert_allclose(matrix[:, joint_mask], 0.0, rtol=0.0, atol=0.0)
    assert_allclose(force[:, joint_mask], 0.0, rtol=0.0, atol=0.0)
    assert_allclose(
        matrix,
        jax.vmap(model._actuation_matrix)(q),
        rtol=2e-10,
        atol=2e-11,
    )
    assert_allclose(
        force,
        jax.vmap(model._actuation_force)(q, controls, jnp.zeros_like(q)),
        rtol=2e-10,
        atol=2e-11,
    )


@pytest.mark.parametrize("family", ["planar_pcs", "pcs", "gvs"])
def test_ordered_groups_modalities_and_segment_spans(
    family: str, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Preserve ordered columns, modality scales, and inactive link spans.

    Args:
        family: Model family to construct for the comparison.
        monkeypatch: Fixture that temporarily overrides backend settings or dispatch.
        tmp_path: Temporary directory for the isolated Warp kernel cache.

    Returns:
        None.
    """

    pytest.importorskip("warp")
    monkeypatch.setenv("WARP_CACHE_PATH", str(tmp_path / f"{family}-groups"))
    base = _build_system(family, 2, 1)
    planar = family == "planar_pcs"
    routes = (
        _one_path_routing(planar=planar, start=0, end=0, offset=0.008, slope=0.01),
        _one_path_routing(planar=planar, start=1, end=1, offset=-0.01, slope=-0.02),
        _one_path_routing(planar=planar, start=0, end=1, offset=0.012, slope=0.015),
        _one_path_routing(planar=planar, start=1, end=1, offset=-0.006, slope=0.005),
    )
    model = _rebuild_with_actuators(
        base,
        (
            ThreadlikeActuator.tendons(routes[0]),
            ThreadlikeActuator.push_rods(routes[1]),
            ThreadlikeActuator.muscles(routes[2]),
            ThreadlikeActuator.pressure_chambers(
                routes[3], effective_areas=jnp.array([2.5e-4])
            ),
        ),
    )
    q = jnp.stack(
        [
            jnp.linspace(-0.025, 0.015, model.num_internal_dofs),
            jnp.linspace(0.02, -0.01, model.num_internal_dofs),
        ]
    )
    controls = jnp.array([[1.0, -0.3, 0.7, 2.0], [-0.2, 0.9, 1.1, -0.4]])
    key = "gvs" if family == "gvs" else "pcs"
    operands = (
        GVSThreadlikeOperands.from_model(model)
        if family == "gvs"
        else PCSThreadlikeOperands.from_model(model)
    )
    actual_matrix = loader.execute_actuation(key, "matrix", operands, q)
    actual_force = loader.execute_actuation(key, "force", operands, q, controls)
    expected_matrix = jax.vmap(model._actuation_matrix)(q)
    assert_allclose(actual_matrix, expected_matrix, rtol=2e-10, atol=2e-11)
    assert_allclose(
        actual_force,
        jnp.einsum("eda,ea->ed", expected_matrix, controls),
        rtol=2e-10,
        atol=2e-11,
    )
    assert_allclose(operands.routing.coordinate_scales, [-1.0, 1.0, -1.0, 2.5e-4])


@pytest.mark.parametrize("family", ["planar_pcs", "pcs", "gvs"])
def test_collapsed_tangents_emit_exact_zeros(
    family: str, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Match JAX safe normalization when routed tangents collapse.

    Args:
        family: Model family to construct for the comparison.
        monkeypatch: Fixture that temporarily overrides backend settings or dispatch.
        tmp_path: Temporary directory for the isolated Warp kernel cache.

    Returns:
        None.
    """

    pytest.importorskip("warp")
    monkeypatch.setenv("WARP_CACHE_PATH", str(tmp_path / f"{family}-collapsed"))
    base = _build_system(family, 2, 1)
    route = _one_path_routing(
        planar=family == "planar_pcs", start=0, end=1, offset=0.01, slope=0.0
    )
    model = _rebuild_with_actuators(base, ThreadlikeActuator.tendons(route))
    reference_strain = (
        tuple(
            jnp.zeros_like(segment.link.reference_strain)
            for segment in model.params.segments
        )
        if family == "gvs"
        else jnp.zeros_like(model.params.link.reference_strain)
    )
    model = model.update_link_params(reference_strain=reference_strain)
    q = jnp.zeros((2, model.num_internal_dofs), dtype=jnp.float64)
    key = "gvs" if family == "gvs" else "pcs"
    operands = (
        GVSThreadlikeOperands.from_model(model)
        if family == "gvs"
        else PCSThreadlikeOperands.from_model(model)
    )
    actual = loader.execute_actuation(key, "matrix", operands, q)
    assert_allclose(actual, 0.0, rtol=0.0, atol=0.0)
    assert_allclose(actual, jax.vmap(model._actuation_matrix)(q), rtol=0.0, atol=0.0)


@pytest.mark.parametrize("family", ["planar_pcs", "pcs", "gvs"])
@pytest.mark.parametrize("quadrature", [3, 7])
def test_runtime_quadrature_counts_match_jax(
    family: str,
    quadrature: int,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    """Keep kernel source shape-generic across supported quadrature counts.

    Args:
        family: Model family to construct for the comparison.
        quadrature: Quadrature count to exercise at runtime.
        monkeypatch: Fixture that temporarily overrides backend settings or dispatch.
        tmp_path: Temporary directory for the isolated Warp kernel cache.

    Returns:
        None.
    """

    if family == "gvs" and quadrature < 5:
        pytest.skip("GVS requires at least five Gauss points.")
    pytest.importorskip("warp")
    monkeypatch.setenv(
        "WARP_CACHE_PATH", str(tmp_path / f"{family}-quadrature-{quadrature}")
    )
    model = _build_with_quadrature(family, quadrature)
    q = jnp.stack(
        [
            jnp.linspace(-0.02, 0.03, model.num_internal_dofs),
            jnp.linspace(0.015, -0.01, model.num_internal_dofs),
        ]
    )
    key = "gvs" if family == "gvs" else "pcs"
    operands = (
        GVSThreadlikeOperands.from_model(model)
        if family == "gvs"
        else PCSThreadlikeOperands.from_model(model)
    )
    actual = loader.execute_actuation(key, "matrix", operands, q)
    assert operands.num_quadrature == quadrature
    assert_allclose(
        actual,
        jax.vmap(model._actuation_matrix)(q),
        rtol=2e-10,
        atol=2e-11,
    )


@pytest.mark.parametrize("family", ["planar_pcs", "pcs", "gvs"])
def test_threadlike_operand_and_shape_contracts(family: str) -> None:
    """Expose body quadrature, routing, maps, scales, and output shapes.

    Args:
        family: Model family to construct for the comparison.

    Returns:
        None.
    """

    model = _build_system(family, 2, 4)
    if family == "gvs":
        operands = GVSThreadlikeOperands.from_model(model)
        shapes = GVSThreadlikeShapes.from_operands(operands, batch_size=7)
        assert operands.link_basis.shape[:3] == (2, 5, 6)
        assert operands.link_local_to_global.shape[0] == 2
        assert operands.link_global_to_local.shape == (2, model.num_internal_dofs)
        assert operands.physical_points.shape == (2, 5)
        assert shapes.strain_workspace() == (7, 2, 5, 6)
        assert shapes.matrix_outputs() == {
            "strain_workspace": (7, 2, 5, 6),
            "output": (7, model.num_internal_dofs, 4),
        }
        assert shapes.force_outputs() == {
            "strain_workspace": (7, 2, 5, 6),
            "output": (7, model.num_internal_dofs),
        }
    else:
        operands = PCSThreadlikeOperands.from_model(model)
        shapes = PCSThreadlikeShapes.from_operands(operands, batch_size=7)
        assert operands.local_points.shape == (2, 5)
        assert operands.physical_points.shape == (2, 5)
        assert operands.physical_weights.shape == (2, 5)
        assert operands.active_strain_indices.shape[0] == 2
    assert operands.routing.intercepts.shape == (4, 3)
    assert operands.routing.slopes.shape == (4, 3)
    assert operands.routing.coordinate_scales.shape == (4,)
    assert shapes.matrix_output() == (7, model.num_internal_dofs, 4)
    assert shapes.force_output() == (7, model.num_internal_dofs)


@pytest.mark.parametrize("factory", [PCSThreadlikeShapes, GVSThreadlikeShapes])
@pytest.mark.parametrize(
    ("batch_size", "error"),
    [(True, TypeError), (1.5, TypeError), (0, ValueError), (-1, ValueError)],
)
def test_threadlike_shapes_reject_invalid_batches(factory, batch_size, error) -> None:
    """Reject invalid batch sizes before allocating actuator workspace.

    Args:
        factory: Shape builder for the selected actuator family.
        batch_size: Number of configurations requested from the layout.
        error: Expected exception type for the invalid batch size.

    Returns:
        None.
    """
    model = _build_system("gvs" if factory is GVSThreadlikeShapes else "pcs", 2, 4)
    operands = (
        GVSThreadlikeOperands.from_model(model)
        if factory is GVSThreadlikeShapes
        else PCSThreadlikeOperands.from_model(model)
    )
    with pytest.raises(error, match="batch_size"):
        factory.from_operands(operands, batch_size=batch_size)


@pytest.mark.parametrize("family", ["planar_pcs", "pcs", "gvs"])
def test_public_gate_uses_only_benchmark_qualified_warp_paths(family: str) -> None:
    """Enable PCS matrices while retaining JAX for the five failed gates.

    Args:
        family: Model family to construct for the comparison.

    Returns:
        None.
    """

    model = _build_system(family, 2, 4)
    q = jnp.linspace(-0.02, 0.03, model.num_internal_dofs)
    controls = jnp.linspace(0.4, 1.0, model.num_actuators)
    assert_allclose(
        model.actuation_matrix(q, backend="auto"), model._actuation_matrix(q)
    )
    assert_allclose(
        model.actuation_force(q, controls, backend="auto"),
        model._actuation_force(q, controls, jnp.zeros_like(q)),
    )
    if family == "pcs":
        assert_allclose(
            model.actuation_matrix(q, backend="warp"),
            model._actuation_matrix(q),
            rtol=2e-10,
            atol=2e-11,
        )
    else:
        with pytest.raises(NotImplementedError, match="low-level Warp-native"):
            model.actuation_matrix(q, backend="warp")
    with pytest.raises(NotImplementedError, match="low-level Warp-native"):
        model.actuation_force(q, controls, backend="warp")


def test_warp_gate_rejects_unimplemented_active_friction() -> None:
    """Keep frictional matrices and forces on the differentiable JAX path.

    Returns:
        None.
    """

    base = _build_system("pcs", 2, 4)
    actuator = ThreadlikeActuator.tendons(
        _routing(2, 4, planar=False),
        friction=ThreadlikeFriction.capstan(coefficient=0.2),
    )
    model = _rebuild_with_actuators(base, actuator)
    q = jnp.zeros((model.num_coordinates,))
    controls = jnp.ones((model.num_actuators,))

    assert not supports_linear_threadlike_matrix(model)
    assert not supports_linear_threadlike_force(model)
    with pytest.raises(NotImplementedError, match="frictionless"):
        model.actuation_matrix(q, backend="warp")
    with pytest.raises(NotImplementedError, match="frictionless"):
        model.actuation_force(q, controls, backend="warp")


def test_pcs_explicit_warp_matrix_uses_warp_on_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Execute the CPU-capable PCS matrix instead of silently using JAX.

    Args:
        monkeypatch: Fixture that temporarily overrides backend settings or dispatch.

    Returns:
        None.
    """

    model = _build_system("pcs", 2, 4)
    q = jnp.linspace(-0.02, 0.03, model.num_internal_dofs)

    def fake_evaluator(model_, q_):
        """Mark dispatch to the requested evaluator with a constant result.

        Args:
            model_: Model defining the output dimensions.
            q_: Generalized coordinates supplied by the caller.

        Returns:
            A constant actuation matrix with the model's dimensions.
        """
        return jnp.full(
            (model_.num_internal_dofs, model_.num_actuators), 7.0, dtype=q_.dtype
        )

    monkeypatch.setattr(
        "soromox.execution.dispatch.get_actuation_evaluator",
        lambda _family, _operation: fake_evaluator,
    )
    monkeypatch.setattr(
        "soromox.execution.dispatch.jax.default_backend",
        lambda: "cpu",
    )

    assert_allclose(model.actuation_matrix(q, backend="warp"), 7.0)


def test_warp_actuation_vmap_consolidates_one_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Map environments into one canonical PCS executor invocation.

    Args:
        monkeypatch: Fixture that temporarily overrides backend settings or dispatch.

    Returns:
        None.
    """

    model = _build_system("pcs", 2, 4)
    q = jnp.zeros((5, model.num_internal_dofs), dtype=jnp.float64)
    calls: list[tuple[int, ...]] = []

    def fake_batch(model_, q_):
        """Record batch dimensions at the native dispatch boundary.

        Args:
            model_: Model defining the output dimensions.
            q_: Generalized coordinates supplied by the caller.

        Returns:
            A zero array with one output per configuration.
        """
        calls.append(q_.shape)
        return jnp.zeros(
            (q_.shape[0], model_.num_internal_dofs, model_.num_actuators),
            dtype=q_.dtype,
        )

    monkeypatch.setattr(loader, "_execute_pcs_actuation_matrix_batch", fake_batch)
    evaluator = loader.get_actuation_evaluator("pcs", "matrix")
    result = jax.vmap(evaluator, in_axes=(None, 0))(model, q)
    assert result.shape == (5, model.num_internal_dofs, model.num_actuators)
    assert calls[-1] == (5, model.num_internal_dofs)


def test_warp_force_vmap_consolidates_shared_and_mapped_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Broadcast shared configurations or controls into one fused launch.

    Args:
        monkeypatch: Fixture that temporarily overrides backend settings or dispatch.

    Returns:
        None.
    """

    model = _build_system("pcs", 2, 4)
    q = jnp.zeros((5, model.num_internal_dofs), dtype=jnp.float64)
    controls = jnp.ones((5, model.num_actuators), dtype=jnp.float64)
    v = jnp.zeros_like(q)
    calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def fake_batch(model_, q_, controls_):
        """Record batch dimensions at the native dispatch boundary.

        Args:
            model_: Model defining the output dimensions.
            q_: Generalized coordinates supplied by the caller.
            controls_: Batched inputs to the actuators.

        Returns:
            A zero array with one output per configuration.
        """
        calls.append((q_.shape, controls_.shape))
        return jnp.zeros((q_.shape[0], model_.num_internal_dofs), dtype=q_.dtype)

    monkeypatch.setattr(loader, "_execute_pcs_actuation_force_batch", fake_batch)
    evaluator = loader.get_actuation_evaluator("pcs", "force")

    mapped_q = jax.vmap(evaluator, in_axes=(None, 0, None, 0))(model, q, controls[0], v)
    assert mapped_q.shape == (5, model.num_internal_dofs)
    assert calls[-1] == (
        (5, model.num_internal_dofs),
        (5, model.num_actuators),
    )

    mapped_controls = jax.vmap(evaluator, in_axes=(None, None, 0, None))(
        model, q[0], controls, v[0]
    )
    assert mapped_controls.shape == (5, model.num_internal_dofs)
    assert calls[-1] == (
        (5, model.num_internal_dofs),
        (5, model.num_actuators),
    )


@pytest.mark.parametrize("family", ["planar_pcs", "pcs", "gvs"])
def test_public_actuation_autodiff_uses_jax(family: str) -> None:
    """Preserve JVP, forward/reverse Jacobians, and control gradients.

    Args:
        family: Model family to construct for the comparison.

    Returns:
        None.
    """

    model = _build_system(family, 2, 4)
    q = jnp.linspace(-0.02, 0.03, model.num_internal_dofs)
    u = jnp.linspace(0.4, 1.0, model.num_actuators)
    direction = jnp.linspace(0.1, -0.2, model.num_internal_dofs)

    def matrix(q_):
        """Evaluate the public actuation matrix with JAX.

        Args:
            q_: Generalized coordinates supplied by the caller.

        Returns:
            The JAX actuation matrix at the given configuration.
        """
        return model.actuation_matrix(q_, backend="jax")

    public_jvp = jax.jvp(matrix, (q,), (direction,))[1]
    protected_jvp = jax.jvp(model._actuation_matrix, (q,), (direction,))[1]
    assert_allclose(public_jvp, protected_jvp)
    assert_allclose(
        jax.jacfwd(matrix)(q),
        jax.jacrev(matrix)(q),
        rtol=2e-9,
        atol=2e-10,
    )
    gradient = jax.grad(
        lambda controls: jnp.sum(model.actuation_force(q, controls, backend="jax"))
    )(u)
    expected = jnp.sum(model._actuation_matrix(q), axis=0)
    assert_allclose(gradient, expected, rtol=2e-9, atol=2e-10)


def test_actuation_batch_validation_rejects_empty_and_non_fp64() -> None:
    """Reject empty batches and inputs that lack double precision.

    Returns:
        None.
    """
    with pytest.raises(ValueError, match="non-empty batch"):
        loader._validate_actuation_batch(
            jnp.zeros((0, 2), dtype=jnp.float64), None, "test"
        )
    with pytest.raises(TypeError, match="requires float64"):
        loader._validate_actuation_batch(
            jnp.zeros((1, 2), dtype=jnp.float32), None, "test"
        )
    with pytest.raises(TypeError, match="controls"):
        loader._validate_actuation_batch(
            jnp.zeros((1, 2), dtype=jnp.float64),
            jnp.zeros((1, 1), dtype=jnp.float32),
            "test",
        )


@pytest.mark.parametrize("floating", [False, True])
@pytest.mark.parametrize("heterogeneous", [False, True])
def test_gvs_threadlike_gradients(
    make_gvs_model, floating, heterogeneous, native_gvs_device
):
    """Check native threadlike force gradients for mixed coordinate layouts.

    Args:
        make_gvs_model (Callable): Fixture used to construct the underlying GVS topology.
        floating (bool): Whether configuration includes a spatial floating base.
        heterogeneous (bool): Whether to use different joint and padded link coordinate
            layouts.
        native_gvs_device: Warp device active for this GVS evaluation.

    Returns:
        result (None): Asserts native configuration and command gradients against finite
            differences.
    """
    wp = pytest.importorskip("warp")
    from soromox.execution.warp.gvs import DifferentiableGVSThreadlike

    # Mixed joints and unequal local coordinate counts exercise padding and
    # the mapping from segment-local force contributions to global coordinates.
    fixed = make_gvs_model("jax") if heterogeneous else _build_system("gvs", 2, 4)
    actuators = (
        ThreadlikeActuator.tendons(_routing(fixed.num_segments, 4, planar=False))
        if heterogeneous
        else fixed.actuators
    )
    model = GVS(
        params=fixed.params,
        structure=fixed.structure,
        actuators=actuators,
        floating_base=floating,
        backend="jax",
    )
    device = native_gvs_device
    evaluator = DifferentiableGVSThreadlike(
        GVSThreadlikeOperands.from_model(model), device=device, floating=floating
    )
    q = np.linspace(-0.03, 0.03, model.num_coordinates)
    if floating:
        q[:7] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    u = np.linspace(0.1, 0.4, model.num_actuators)
    inputs = [
        wp.array(x[None], dtype=wp.float64, device=device, requires_grad=True)
        for x in (q, u)
    ]
    with wp.Tape() as tape:
        force = evaluator.evaluate(*inputs)
    expected = model.actuation_force(jnp.asarray(q), jnp.asarray(u), backend="jax")
    assert_allclose(
        force.numpy()[0], expected[model.num_base_velocities :], rtol=1e-10, atol=1e-12
    )
    seed = np.random.default_rng(123).normal(size=force.shape)
    tape.backward(grads={force: wp.array(seed, dtype=wp.float64, device=device)})
    directions = [wp.full_like(x, 0.125, requires_grad=False) for x in inputs]
    value, tangent = evaluator.jvp(*inputs, *directions)
    assert_allclose(value.numpy(), force.numpy(), rtol=1e-10, atol=1e-12)
    assert_allclose(
        np.sum(tangent.numpy() * seed),
        sum(np.sum(x.grad.numpy()) * 0.125 for x in inputs),
        rtol=1e-9,
        atol=1e-11,
    )
    for variable in inputs:
        original = variable.numpy().copy()
        gradient = variable.grad.numpy().copy()
        for i in range(original.shape[1]):
            values = []
            for sign in (-1, 1):
                x = original.copy()
                x[0, i] += sign * 1e-6
                variable.assign(x)
                values.append(np.sum(evaluator.evaluate(*inputs).numpy() * seed))
            variable.assign(original)
            assert_allclose(
                gradient[0, i], (values[1] - values[0]) / 2e-6, rtol=2e-5, atol=1e-9
            )


@pytest.mark.parametrize("strain", ["linear", "sigmoid", "gaussian", "mixed"])
def test_gvs_field_actuation_and_native_gradients(
    make_gvs_model, strain, native_gvs_device
):
    """Routed force projection uses true strain Jacobians for every GVS field.

    Args:
        make_gvs_model: Factory for the GVS model and its backend configuration.
        strain: Strain parameterization used to build the model.
        native_gvs_device: Warp device active for this GVS evaluation.

    Returns:
        None.
    """
    wp = pytest.importorskip("warp")
    from soromox.execution.warp.gvs import DifferentiableGVSThreadlike
    from soromox.execution.warp.gvs.actuation.executor import (
        execute_actuation_force,
        execute_actuation_matrix,
    )

    routing = _routing(2, 2, planar=False)
    model = make_gvs_model(
        "jax",
        strain=strain,
        actuators=ThreadlikeActuator.tendons(routing),
    )
    operands = GVSThreadlikeOperands.from_model(model)
    q = jnp.linspace(-0.12, 0.31, model.num_coordinates)
    u = jnp.array([0.7, 1.2])
    expected = model.actuation_matrix(q, backend="jax")
    assert_allclose(
        expected,
        -jax.jacfwd(lambda x: routing.path_lengths(model, x))(q).T,
        rtol=3e-8,
        atol=2e-10,
    )
    matrix = execute_actuation_matrix(operands, q[None])[0]
    force = execute_actuation_force(operands, q[None], u[None])[0]
    assert_allclose(matrix, expected, rtol=3e-9, atol=2e-10)
    assert_allclose(force, expected @ u, rtol=3e-9, atol=2e-10)
    if strain != "linear":
        assert_allclose(
            model.actuation_force(q, u, backend="warp"), force, rtol=3e-9, atol=2e-10
        )
    runner = DifferentiableGVSThreadlike(operands, device=native_gvs_device)
    qw, uw = [
        wp.array(np.asarray(x)[None], dtype=wp.float64, requires_grad=True)
        for x in (q, u)
    ]
    with wp.Tape() as tape:
        result = runner.evaluate(qw, uw)
    assert_allclose(result.numpy()[0], force, rtol=3e-9, atol=2e-10)
    seed = np.random.default_rng(813).normal(size=result.shape)
    assert result.device == native_gvs_device
    tape.backward(
        grads={result: wp.array(seed, dtype=wp.float64, device=native_gvs_device)}
    )
    dq, du = jax.grad(
        lambda x, v: jnp.vdot(seed[0], model.actuation_force(x, v, backend="jax")),
        argnums=(0, 1),
    )(q, u)
    assert_allclose(qw.grad.numpy()[0], dq, rtol=3e-8, atol=2e-9)
    assert_allclose(uw.grad.numpy()[0], du, rtol=3e-8, atol=2e-9)


def test_gvs_field_actuation_physical_gradient(make_gvs_model, native_gvs_device):
    """Native routing differentiates length scaling and moving quadrature points.

    Args:
        make_gvs_model: Factory for the GVS model and its backend configuration.
        native_gvs_device: Warp device active for this GVS evaluation.

    Returns:
        None.
    """
    wp = pytest.importorskip("warp")
    from soromox.execution.warp import RodDesignParameters
    from soromox.execution.warp.gvs import (
        DifferentiableGVSThreadlike,
    )

    model = make_gvs_model(
        "jax",
        strain="mixed",
        actuators=ThreadlikeActuator.tendons(_routing(2, 2, planar=False)),
    )
    runner = DifferentiableGVSThreadlike(
        GVSThreadlikeOperands.from_model(model), device=native_gvs_device
    )
    design = RodDesignParameters(
        model, young_modulus=2.5e5, shear_modulus=9.0e4, device=native_gvs_device
    )
    q = wp.array(
        np.linspace(-0.12, 0.31, model.num_coordinates)[None], dtype=wp.float64
    )
    u = wp.array([[0.7, 1.2]], dtype=wp.float64)
    with wp.Tape() as tape:
        result = runner.evaluate(q, u, parameters=design.prepare())
    tape.backward(grads={result: wp.ones_like(result)})
    gradient = design.length.grad.numpy().copy()
    initial = design.length.numpy().copy()
    direction = np.array([0.3, -0.2])

    def evaluate(delta):
        """Perturb the segment lengths and sum the actuator forces.

        Args:
            delta: Signed step along the test direction.

        Returns:
            Sum of the generalized actuator forces at the perturbed lengths.
        """
        design.length.assign(initial + delta * direction)
        return runner.evaluate(q, u, parameters=design.prepare()).numpy().sum()

    h = 1.0e-6
    assert_allclose(
        gradient @ direction,
        (evaluate(h) - evaluate(-h)) / (2 * h),
        rtol=3e-6,
        atol=3e-8,
    )

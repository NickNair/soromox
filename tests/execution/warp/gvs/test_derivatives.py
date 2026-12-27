"""GVS kinematics and inverse dynamics derivatives."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

try:
    import warp as wp
except ImportError:
    pytest.skip("Warp is required for native derivative tests", allow_module_level=True)

from soromox.execution.warp import WarpEvaluator
from soromox.execution.warp.derivative_method import DerivativeMethod
from soromox.execution.warp.gvs import prepared_launches as gvs_launches
from soromox.execution.warp.gvs.executor import _local_dynamics_terms
from soromox.execution.warp.gvs.operands import (
    GVSKinematicsOperands,
    GVSKinematicsShapes,
    GVSOperands,
    dynamics_operands,
)
from soromox.execution.warp.pcs.prepared_launches import PCSPointGrid
from soromox.execution.warp.rod.inverse_dynamics import prepare_inertial_force_and_jvp
from soromox.execution.warp.rod.operands import PlanarCellOperands
from soromox.systems import GVS, FixedBasisStrainParameterization, GVSSegment, JointSpec

from .._equivalence import (
    assert_acceleration_jvp,
    assert_inverse_dynamics_jvp,
    inertial_directions,
    inertial_force_jvp,
    one_direction_per_world,
)
from ..conftest import ModelFactory, _spatial_link


def _warp_array(wp: Any, value: Any, *, device: Any) -> Any:
    array = np.asarray(value)
    dtype = wp.int32 if np.issubdtype(array.dtype, np.integer) else wp.float64
    return wp.array(array, dtype=dtype, device=device)


@pytest.mark.parametrize("strain", ["linear", "sigmoid", "gaussian", "mixed"])
@pytest.mark.parametrize("alternate_orders", [False, True])
@pytest.mark.parametrize("device_alias", ["cpu", "cuda:0"])
def test_directional_gvs_products_match_dense_jacobians(
    alternate_orders: bool,
    strain: str,
    device_alias: str,
    make_gvs_model: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """Match batched JVP/VJP products and their virtual-work duality."""

    if device_alias.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("CUDA directional kinematics requires a CUDA device.")
    monkeypatch.setenv("WARP_CACHE_PATH", str(tmp_path / "gvs-directional-cache"))
    from soromox.execution.warp.gvs import (
        launch_homogeneous_gvs_forward_kinematics_and_jvp,
        launch_homogeneous_gvs_inertial_jacobian_vjp,
        launch_homogeneous_gvs_kinematics,
    )

    model = make_gvs_model("jax", alternate_orders=alternate_orders, strain=strain)
    device = wp.get_device(device_alias)
    wp.set_device(device)
    batch_size = 2
    q = jnp.stack(
        (
            jnp.linspace(-0.025, 0.031, model.num_internal_dofs),
            jnp.linspace(0.019, -0.017, model.num_internal_dofs),
        )
    )
    v = jnp.stack((0.37 * q[0], -0.43 * q[1]))
    total_length = float(np.sum(model.segment_lengths))
    boundary = float(model.segment_lengths[0])
    samples = np.asarray(
        [
            total_length,
            0.37 * total_length,
            boundary,
            0.0,
            0.81 * total_length,
            0.37 * total_length,
        ]
    )
    s = np.stack((samples, samples[::-1]))

    dynamics_operands = GVSOperands.from_model(model, block_dim=1)
    kinematics_operands = GVSKinematicsOperands.from_model(model, block_dim=1)
    terms = _local_dynamics_terms(dynamics_operands, q, v)
    dof_count = model.num_internal_dofs
    max_dof = model.max_dof
    segment_count = model.num_segments
    cell_count_value = kinematics_operands.num_cells

    q_wp = _warp_array(wp, q, device=device)
    v_wp = _warp_array(wp, v, device=device)
    s_wp = _warp_array(wp, s, device=device)
    joint_adjoint = _warp_array(
        wp,
        np.asarray(terms[0]).reshape(batch_size * segment_count * 6, 6),
        device=device,
    )
    joint_tangent = _warp_array(
        wp,
        np.asarray(terms[2]).reshape(batch_size * segment_count * 6, dof_count),
        device=device,
    )
    joint_velocity = _warp_array(
        wp,
        np.asarray(terms[4]).reshape(batch_size * segment_count * 6, 1),
        device=device,
    )
    cell_rows = batch_size * segment_count * cell_count_value * 6
    cell_adjoint = _warp_array(
        wp, np.asarray(terms[5]).reshape(cell_rows, 6), device=device
    )
    cell_tangent = _warp_array(
        wp, np.asarray(terms[6]).reshape(cell_rows, max_dof), device=device
    )
    cell_velocity = _warp_array(
        wp, np.asarray(terms[7]).reshape(cell_rows, 1), device=device
    )
    base_transform = _warp_array(wp, kinematics_operands.base_transform, device=device)
    link_local_to_global = _warp_array(
        wp, kinematics_operands.link_local_to_global, device=device
    )
    link_global_to_local = _warp_array(
        wp, kinematics_operands.link_global_to_local, device=device
    )
    link_basis_rows = _warp_array(
        wp, kinematics_operands.link_basis_rows, device=device
    )
    link_reference_z1 = _warp_array(
        wp,
        np.asarray(kinematics_operands.link_reference_z1).reshape(
            segment_count * cell_count_value, 6
        ),
        device=device,
    )
    link_reference_z2 = _warp_array(
        wp,
        np.asarray(kinematics_operands.link_reference_z2).reshape(
            segment_count * cell_count_value, 6
        ),
        device=device,
    )
    segment_lengths = _warp_array(
        wp, kinematics_operands.segment_lengths, device=device
    )
    segment_starts = _warp_array(wp, kinematics_operands.segment_starts, device=device)
    integration_points = _warp_array(
        wp, kinematics_operands.integration_points, device=device
    )
    basis_type_index = _warp_array(
        wp, kinematics_operands.basis_type_index, device=device
    )
    basis_active_params = _warp_array(
        wp, kinematics_operands.basis_active_params, device=device
    )
    basis_order_params = _warp_array(
        wp, kinematics_operands.basis_order_params, device=device
    )
    magnus_points = _warp_array(wp, kinematics_operands.magnus_points, device=device)
    scale_rotations = wp.array(
        [int(kinematics_operands.scale_rotational_basis_by_length)],
        dtype=wp.int32,
        device=device,
    )
    epsilons = wp.array(
        [kinematics_operands.global_eps, kinematics_operands.tangent_eps],
        dtype=wp.float64,
        device=device,
    )
    cell_count = wp.array([cell_count_value], dtype=wp.int32, device=device)

    shapes = GVSKinematicsShapes.from_operands(
        kinematics_operands, batch_size=batch_size, num_samples=s.shape[1]
    )
    dense_workspace = shapes.workspace()
    dense_node_pose = wp.empty(
        dense_workspace["node_pose"], dtype=wp.float64, device=device
    )
    node_jacobian = wp.empty(
        dense_workspace["node_jacobian"], dtype=wp.float64, device=device
    )
    dense_poses = wp.empty(shapes.pose_output(), dtype=wp.float64, device=device)
    jacobians = wp.empty(shapes.jacobian_output(), dtype=wp.float64, device=device)
    common = (
        q_wp,
        s_wp,
        joint_adjoint,
        joint_tangent,
        cell_adjoint,
        cell_tangent,
        base_transform,
        link_local_to_global,
        link_global_to_local,
        link_basis_rows,
        link_reference_z1,
        link_reference_z2,
        segment_lengths,
        segment_starts,
        integration_points,
        basis_type_index,
        basis_active_params,
        basis_order_params,
        magnus_points,
        scale_rotations,
        epsilons,
        cell_count,
    )
    from soromox.execution.warp.gvs.strain_parameterization import native_strain_data

    field = native_strain_data(
        kinematics_operands.strain_parameterization, device=device
    )
    field.mapping, field.global_coordinates = link_local_to_global, 1
    mask = _warp_array(wp, kinematics_operands.link_constant_strain, device=device)
    if strain == "linear":
        launch_homogeneous_gvs_kinematics(
            *common, mask, 1, dense_node_pose, node_jacobian, dense_poses, jacobians
        )
    else:
        from soromox.execution.warp.gvs.kinematics import (
            launch_parameterized_gvs_kinematics,
        )

        launch_parameterized_gvs_kinematics(
            *common,
            mask,
            1,
            field.angular_scaling,
            field.kinds,
            field.coordinates,
            field.basis,
            field.weights,
            dense_node_pose,
            node_jacobian,
            dense_poses,
            jacobians,
        )
    reference = np.asarray(
        [
            model.jacobian_inertialframe_abscissa_batched(qi, si, backend="jax")
            for qi, si in zip(q, s, strict=True)
        ]
    )
    assert_allclose(jacobians.numpy(), reference, rtol=2e-8, atol=3e-10)

    jvp_workspace = shapes.jvp_workspace()
    jvp_node_pose = wp.empty(
        jvp_workspace["node_pose"], dtype=wp.float64, device=device
    )
    node_twist = wp.empty(jvp_workspace["node_twist"], dtype=wp.float64, device=device)
    directional_poses = wp.empty(shapes.pose_output(), dtype=wp.float64, device=device)
    twists = wp.empty(shapes.twist_output(), dtype=wp.float64, device=device)
    launch_homogeneous_gvs_forward_kinematics_and_jvp(
        q_wp,
        v_wp,
        s_wp,
        joint_adjoint,
        joint_velocity,
        cell_adjoint,
        cell_velocity,
        base_transform,
        link_local_to_global,
        link_basis_rows,
        link_reference_z1,
        link_reference_z2,
        segment_lengths,
        segment_starts,
        integration_points,
        basis_type_index,
        basis_active_params,
        basis_order_params,
        magnus_points,
        scale_rotations,
        epsilons,
        cell_count,
        jvp_node_pose,
        node_twist,
        directional_poses,
        twists,
        strain_parameterization=field,
    )
    jacobian_host = jacobians.numpy()
    expected_twists = np.einsum("bsij,bj->bsi", jacobian_host, np.asarray(v))
    assert_allclose(
        directional_poses.numpy(), dense_poses.numpy(), rtol=0.0, atol=3e-12
    )
    assert_allclose(twists.numpy(), expected_twists, rtol=3e-11, atol=3e-12)

    rng = np.random.default_rng(41)
    wrench_host = rng.normal(size=shapes.twist_output())
    wrenches = _warp_array(wp, wrench_host, device=device)
    vjp_workspace = shapes.vjp_workspace()
    vjp_node_pose = wp.empty(
        vjp_workspace["node_pose"], dtype=wp.float64, device=device
    )
    node_wrench = wp.empty(
        vjp_workspace["node_wrench"], dtype=wp.float64, device=device
    )
    edge_wrench = wp.empty(
        vjp_workspace["edge_wrench"], dtype=wp.float64, device=device
    )
    generalized_force = wp.empty(
        shapes.generalized_force_output(), dtype=wp.float64, device=device
    )
    launch_homogeneous_gvs_inertial_jacobian_vjp(
        *common[:2],
        wrenches,
        *common[2:],
        1,
        vjp_node_pose,
        node_wrench,
        edge_wrench,
        generalized_force,
        strain_parameterization=field,
    )
    expected_force = np.einsum("bsij,bsi->bj", jacobian_host, wrench_host)
    assert_allclose(generalized_force.numpy(), expected_force, rtol=3e-11, atol=3e-12)
    assert_allclose(
        np.einsum("bsi,bsi->b", expected_twists, wrench_host),
        np.einsum("bi,bi->b", np.asarray(v), generalized_force.numpy()),
        rtol=3e-11,
        atol=3e-12,
    )

    wrenches.zero_()
    launch_homogeneous_gvs_inertial_jacobian_vjp(
        *common[:2],
        wrenches,
        *common[2:],
        1,
        vjp_node_pose,
        node_wrench,
        edge_wrench,
        generalized_force,
        strain_parameterization=field,
    )
    assert_allclose(generalized_force.numpy(), 0.0, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("device_alias", ("cpu", "cuda:0"))
def test_spatial_floating_directional_composition_matches_dense(
    device_alias: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """Match common floating JVP/VJP composition to augmented Jacobians."""

    if device_alias == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("Floating directional CUDA composition requires CUDA.")
    cache_name = f"floating-directional-cache-{device_alias.replace(':', '-')}"
    monkeypatch.setenv("WARP_CACHE_PATH", str(tmp_path / cache_name))
    from soromox.execution.warp.common.floating_kinematics import (
        launch_homogeneous_spatial_floating_jacobian_composition,
        launch_homogeneous_spatial_floating_kinematics_jvp_composition,
        launch_homogeneous_spatial_floating_vjp_assembly,
        launch_homogeneous_spatial_floating_vjp_composition,
    )

    device = wp.get_device(device_alias)
    wp.set_device(device)
    batch_size, sample_count, internal_dofs = 2, 5, 7
    base_pose_host = np.asarray(
        [
            [0.1, -0.2, 0.05, 0.97, 0.3, -0.1, 0.2],
            [-0.15, 0.04, 0.12, 0.98, -0.2, 0.4, -0.3],
        ]
    )
    relative_pose_host = np.zeros((batch_size, sample_count, 4, 4))
    for environment in range(batch_size):
        for sample in range(sample_count):
            angle = 0.09 * (1 + environment + sample)
            cosine, sine = np.cos(angle), np.sin(angle)
            relative_pose_host[environment, sample] = np.asarray(
                [
                    [cosine, -sine, 0.0, 0.03 * sample],
                    [sine, cosine, 0.0, -0.02 * environment],
                    [0.0, 0.0, 1.0, 0.01 * (sample + environment)],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            )
    rng = np.random.default_rng(73)
    internal_jacobian_host = rng.normal(
        size=(batch_size, sample_count, 6, internal_dofs)
    )
    base_velocity_host = rng.normal(size=(batch_size, 6))
    internal_velocity_host = rng.normal(size=(batch_size, internal_dofs))
    full_velocity_host = np.concatenate(
        (base_velocity_host, internal_velocity_host), axis=1
    )
    internal_twist_host = np.einsum(
        "bsij,bj->bsi", internal_jacobian_host, internal_velocity_host
    )

    base_pose = _warp_array(wp, base_pose_host, device=device)
    relative_pose = _warp_array(wp, relative_pose_host, device=device)
    internal_jacobian = _warp_array(wp, internal_jacobian_host, device=device)
    full_jacobian = wp.empty(
        (batch_size, sample_count, 6, 6 + internal_dofs),
        dtype=wp.float64,
        device=device,
    )
    launch_homogeneous_spatial_floating_jacobian_composition(
        base_pose, relative_pose, internal_jacobian, 32, full_jacobian
    )

    full_velocity = _warp_array(wp, full_velocity_host, device=device)
    internal_twist = _warp_array(wp, internal_twist_host, device=device)
    poses = wp.empty_like(relative_pose)
    twists = wp.empty((batch_size, sample_count, 6), dtype=wp.float64, device=device)
    launch_homogeneous_spatial_floating_kinematics_jvp_composition(
        base_pose, full_velocity, relative_pose, internal_twist, poses, twists
    )
    full_jacobian_host = full_jacobian.numpy()
    assert_allclose(
        twists.numpy(),
        np.einsum("bsij,bj->bsi", full_jacobian_host, full_velocity_host),
        rtol=3e-12,
        atol=3e-12,
    )

    wrench_host = rng.normal(size=(batch_size, sample_count, 6))
    wrenches = _warp_array(wp, wrench_host, device=device)
    relative_wrenches = wp.empty_like(wrenches)
    base_force = wp.empty((batch_size, 6), dtype=wp.float64, device=device)
    launch_homogeneous_spatial_floating_vjp_composition(
        base_pose,
        relative_pose,
        wrenches,
        relative_wrenches,
        base_force,
    )
    internal_force_host = np.einsum(
        "bsij,bsi->bj", internal_jacobian_host, relative_wrenches.numpy()
    )
    internal_force = _warp_array(wp, internal_force_host, device=device)
    full_force = wp.empty(
        (batch_size, 6 + internal_dofs), dtype=wp.float64, device=device
    )
    launch_homogeneous_spatial_floating_vjp_assembly(
        base_force, internal_force, full_force
    )
    assert_allclose(
        full_force.numpy(),
        np.einsum("bsij,bsi->bj", full_jacobian_host, wrench_host),
        rtol=3e-12,
        atol=3e-12,
    )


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


@pytest.mark.parametrize(
    "variant",
    ["floating_gvs", "linear", "alternate_orders", "constant_segment", "full_inertia"],
)
def test_inertial_force_and_jvp_match_jax_and_jets(
    variant, make_gvs_model, native_warp_device
):
    """Check the spatial recurrence with varying strain bases and inertia layouts."""
    model = make_gvs_model(
        "jax",
        floating_base=variant == "floating_gvs",
        fixed_mount=variant == "floating_gvs",
        alternate_orders=variant == "alternate_orders",
        constant_segments=(1,) if variant == "constant_segment" else (),
    )
    if variant == "full_inertia":
        model = _full_inertia(model)
    # At least one segment must exercise the varying strain projection.
    operands = dynamics_operands(model, native_warp_device)
    assert not np.asarray(operands.link_constant_strain).all()
    assert_inverse_dynamics_jvp(model, native_warp_device)
    assert_acceleration_jvp(model, native_warp_device)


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
    sample = inertial_directions(pcs.num_velocities, seed=5)
    states = one_direction_per_world(*sample)
    expected = inertial_force_jvp(pcs, native_warp_device, *states)
    actual = inertial_force_jvp(gvs, native_warp_device, *states)
    for left, right in zip(actual, expected, strict=True):
        assert_allclose(left, right, rtol=1e-12, atol=1e-14)
    shared = (*(x[None] for x in sample[:3]), *sample[3:])
    for model in (pcs, gvs):
        force, force_jvp = inertial_force_jvp(model, native_warp_device, *shared)
        assert_allclose(force[0], expected[0][0], rtol=1e-12, atol=1e-14)
        assert_allclose(force_jvp, expected[1], rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("strain", ["sigmoid", "gaussian", "mixed"])
@pytest.mark.parametrize("floating", [False, True])
def test_inertial_force_and_jvp_reject_unsupported_models(
    strain, floating, make_gvs_model, native_warp_device
):
    """Reject nonlinear strain fields at every analytical entry point.

    Args:
        strain: Nonlinear strain parameterization.
        floating: Whether the rod has a free base.
        make_gvs_model: General-joint GVS model factory.
        native_warp_device: CPU or CUDA device.

    Returns:
        None. Only the default autodiff method accepts these fields.
    """
    model = make_gvs_model(
        "jax", strain=strain, floating_base=floating, fixed_mount=floating
    )
    device = native_warp_device
    dyn = WarpEvaluator(model, device=device, batch_size=1).dynamics()
    dyn.prepare_inverse_dynamics_jvp()
    with pytest.raises(NotImplementedError, match="fixed strain basis"):
        dyn.prepare_inverse_dynamics_jvp(derivative_method=DerivativeMethod.ANALYTICAL)
    with pytest.raises(NotImplementedError, match="fixed strain basis"):
        dyn.prepare_acceleration_jvp(derivative_method=DerivativeMethod.ANALYTICAL)
    with pytest.raises(NotImplementedError, match="fixed strain basis"):
        gvs_launches.inertial_force_and_jvp(model, 1, device)
    operands = dynamics_operands(model, device)
    with pytest.raises(NotImplementedError, match="fixed strain basis"):
        prepare_inertial_force_and_jvp(operands, 1, device)


def _planar_cell_force(q, v, a, lengths, reference, basis, offsets, weights, gravity):
    """Compute generalized effort from world accelerations of the mass centers.

    Args:
        q: Configuration with an optional leading planar pose.
        v: Configuration velocity.
        a: Configuration acceleration.
        lengths: Physical lengths of the integration cells.
        reference: Two planar reference strains per cell.
        basis: Two sampled basis matrices per cell.
        offsets: Mass center offsets in cell exit frames.
        weights: Central moment of inertia and two mass entries per cell.
        gravity: Angular and linear gravity in world axes.

    Returns:
        Generalized inertial force obtained by virtual work in world coordinates.
    """

    def centers(x):
        """Compose cell rotations and translations to locate each mass center.

        Args:
            x: Configuration in the same order as q.

        Returns:
            World angle and mass center coordinates for each cell.
        """
        internal = basis.shape[2]
        pose = x[:3] if x.size > internal else jnp.zeros(3)
        samples = reference + jnp.einsum("cski,k->csi", basis, x[x.size - internal :])
        left, right = samples[:, 0], samples[:, 1]
        # The linear part of the matrix commutator is J (w1 u2 - w2 u1).
        diff = left[:, :1] * right[:, 1:] - right[:, :1] * left[:, 1:]
        cross = jnp.stack((jnp.zeros_like(diff[:, 0]), -diff[:, 1], diff[:, 0]), axis=1)
        omega = (
            lengths[:, None] * (left + right) / 2
            + jnp.sqrt(3.0) * lengths[:, None] ** 2 * cross / 12
        )
        angle = omega[:, 0]
        sinc = jnp.sinc(angle / jnp.pi)
        cosc = 0.5 * angle * jnp.sinc(angle / (2 * jnp.pi)) ** 2
        translation = jnp.stack(
            (
                sinc * omega[:, 1] - cosc * omega[:, 2],
                cosc * omega[:, 1] + sinc * omega[:, 2],
            ),
            axis=1,
        )
        angles = pose[0] + jnp.cumsum(angle)
        start = angles - angle
        pieces = jnp.stack(
            (
                jnp.cos(start) * translation[:, 0] - jnp.sin(start) * translation[:, 1],
                jnp.sin(start) * translation[:, 0] + jnp.cos(start) * translation[:, 1],
            ),
            axis=1,
        )
        tip = pose[1:] + jnp.cumsum(pieces, axis=0)
        return jnp.stack(
            (
                angles,
                tip[:, 0]
                + jnp.cos(angles) * offsets[:, 0]
                - jnp.sin(angles) * offsets[:, 1],
                tip[:, 1]
                + jnp.sin(angles) * offsets[:, 0]
                + jnp.cos(angles) * offsets[:, 1],
            ),
            axis=1,
        )

    jacobian, rate = jax.jvp(jax.jacfwd(centers), (q,), (v,))
    acceleration = jacobian @ a + rate @ v
    return jnp.einsum("cij,ci->j", jacobian, weights * (acceleration - gravity))


@pytest.mark.parametrize(
    "floating,directions,internal",
    [(False, 1, 4), (True, 1, 4), (False, 3, 4), (True, 3, 4), (True, 3, 0)],
)
def test_planar_cell_force_and_jvp(native_warp_device, floating, directions, internal):
    """Check ordered GVS cells against a JAX mass center reference.

    Args:
        native_warp_device: CPU or CUDA device for the Warp launches.
        floating: Include a moving base with world velocities.
        directions: Seeds per state, including the fused CUDA case.
        internal: Number of shape coordinates, zero for a rigid floating rod.

    Returns:
        None. Checks both the force and its JVP for two independent states.
    """
    rng = np.random.default_rng(127)
    lengths = np.array([0.07, 0.13, 0.12])
    reference = rng.normal(0.0, 0.2, (3, 2, 3))
    reference[:, :, 1] += 1.0
    basis = rng.normal(size=(3, 2, internal, 3))
    # A massless interior interval still moves the last mass.
    weights = np.array([[0.03, 0.7, 0.7], [0.0, 0.0, 0.0], [0.04, 1.1, 1.1]])
    offsets = rng.normal(0.0, 0.04, (3, 2)) if floating else np.zeros((3, 2))
    maps = np.tile(np.eye(3), (3, 1, 1))
    maps[:, 1, 0] = -offsets[:, 1]
    maps[:, 2, 0] = offsets[:, 0]
    masses = maps.transpose(0, 2, 1) @ (weights[:, :, None] * maps)
    gravity = np.array([0.0, 0.2, -9.81])
    nv = internal + 3 * int(floating)
    device = native_warp_device

    def array(values, dtype=wp.float64):
        """Copy reference inputs to the launch device.

        Args:
            values: Host array.
            dtype: Warp element type.

        Returns:
            Device array with the requested dtype.
        """
        return wp.array(values, dtype=dtype, device=device)

    operands = PlanarCellOperands(
        num_velocities=nv,
        floating=floating,
        lengths=array(lengths),
        reference=array(reference, wp.vec3d),
        basis=array(basis, wp.vec3d),
        weighted_inertias=array(masses.reshape(3, 9) if floating else weights),
        gravity=array(gravity[None], wp.vec3d),
    )
    launch = prepare_inertial_force_and_jvp(operands, 2, device, directions=directions)
    qva = rng.normal(size=(3, 2, nv))
    seeds = rng.normal(size=(3, 2 * directions, nv))
    outputs = (
        wp.empty((2, nv), dtype=wp.float64, device=device),
        wp.empty((2 * directions, nv), dtype=wp.float64, device=device),
    )
    launch(*map(array, qva), *map(array, seeds), outputs)

    def reference_jvp(state, seed):
        """Differentiate the world force with JAX.

        Args:
            state: One configuration, velocity and acceleration.
            seed: Their variations.

        Returns:
            Force and its variation.
        """
        return jax.jvp(
            lambda x: _planar_cell_force(
                *x, lengths, reference, basis, offsets, weights, gravity
            ),
            (state,),
            (seed,),
        )

    expected, dexpected = jax.vmap(reference_jvp)(
        np.repeat(qva.transpose(1, 0, 2), directions, axis=0), seeds.transpose(1, 0, 2)
    )
    assert_allclose(outputs[0].numpy(), expected[::directions], rtol=2e-10, atol=2e-11)
    assert_allclose(outputs[1].numpy(), dexpected, rtol=2e-10, atol=2e-11)


@pytest.mark.parametrize("floating", [False, True])
def test_planar_cells_match_pcs(make_planar_pcs_model, native_warp_device, floating):
    """Compare constant strain cells with the direct PlanarPCS point recurrence.

    Args:
        make_planar_pcs_model: Planar model fixture with two segments.
        native_warp_device: CPU or CUDA device.
        floating: Include a moving base.

    Returns:
        None. Checks all force derivatives at zero curvature and a bent state.
    """
    model = make_planar_pcs_model("jax")
    if floating:
        model = type(model)(model.params, floating_base=True)
    device = native_warp_device
    points = PCSPointGrid(model, device).derivative_operands
    locations = points.points.numpy()
    segments, count = locations.shape
    lengths = np.diff(locations, axis=1, prepend=0.0).ravel()
    # Integrate between successive quadrature points. A terminal cell with
    # no inertia carries the entrance frame into the following segment.
    masses = np.zeros((segments, count, 3, 3))
    masses[:, : points.masses.shape[1]] = points.masses.numpy()
    nv = model.num_velocities
    base = 3 if floating else 0
    basis = np.zeros((segments, count, 2, nv - base, 3))
    indices = points.indices.numpy()
    scales = points.scales.numpy()
    for segment, i in zip(*np.nonzero(indices >= 0), strict=True):
        basis[segment, :, :, indices[segment, i] - base, i] = scales[segment, i]
    reference = np.repeat(points.reference.numpy(), 2 * count, axis=0)
    cells = PlanarCellOperands(
        num_velocities=nv,
        floating=floating,
        lengths=wp.array(lengths, dtype=wp.float64, device=device),
        reference=wp.array(reference.reshape(-1, 2, 3), dtype=wp.vec3d, device=device),
        basis=wp.array(
            basis.reshape(-1, 2, nv - base, 3), dtype=wp.vec3d, device=device
        ),
        weighted_inertias=wp.array(
            masses.reshape(-1, 9), dtype=wp.float64, device=device
        ),
        gravity=points.gravity,
    )
    directions = 3 * nv
    plans = [
        prepare_inertial_force_and_jvp(op, 1, device, directions=directions)
        for op in (points, cells)
    ]
    rng = np.random.default_rng(261)
    for straight in (True, False):
        state = rng.normal(size=(3, 1, nv))
        if straight:
            state[0, :, base:] = 0.0
        seeds = np.split(np.eye(directions), 3, axis=1)
        inputs = [
            wp.array(x, dtype=wp.float64, device=device) for x in (*state, *seeds)
        ]
        results = []
        for launch in plans:
            outputs = wp.empty_like(inputs[0]), wp.empty_like(inputs[3])
            launch(*inputs, outputs)
            results.append(tuple(x.numpy().copy() for x in outputs))
        for expected, actual in zip(*results, strict=True):
            assert_allclose(actual, expected, rtol=2e-10, atol=2e-11)

    invalid = replace(cells, lengths=wp.zeros_like(cells.lengths))
    with pytest.raises(ValueError, match="finite and positive"):
        prepare_inertial_force_and_jvp(invalid, 1, device)
    with pytest.raises(ValueError, match="basis"):
        prepare_inertial_force_and_jvp(replace(cells, num_velocities=nv + 1), 1, device)
    with pytest.raises(ValueError, match="weighted_inertias"):
        prepare_inertial_force_and_jvp(
            replace(cells, weighted_inertias=cells.lengths), 1, device
        )

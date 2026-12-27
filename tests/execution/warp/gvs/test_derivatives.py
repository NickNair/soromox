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

from soromox.execution.warp import PlanarGVS, WarpEvaluator
from soromox.execution.warp.derivative_method import DerivativeMethod
from soromox.execution.warp.gvs import prepared_launches as gvs_launches
from soromox.execution.warp.gvs.executor import _local_dynamics_terms
from soromox.execution.warp.gvs.operands import (
    GVSKinematicsOperands,
    GVSKinematicsShapes,
    GVSOperands,
    dynamics_operands,
)
from soromox.execution.warp.pcs import prepared_launches as pcs_launches
from soromox.execution.warp.rod.inverse_dynamics import prepare_inertial_force_and_jvp
from soromox.execution.warp.rod.operands import PlanarCellOperands, SpatialCellOperands
from soromox.systems import GVS, FixedBasisStrainParameterization, GVSSegment, JointSpec

from .._equivalence import (
    assert_acceleration_jvp,
    assert_inverse_dynamics_jvp,
    inertial_directions,
    inertial_force_jvp,
    jax_dynamics_terms,
    jax_material_samples,
    one_direction_per_world,
    planar_gvs_inputs,
)
from ..conftest import ModelFactory, _spatial_link


def _warp_array(wp: Any, value: Any, *, device: Any) -> Any:
    """Copy a reference array to Warp.

    Args:
        wp: Warp module.
        value: Array or array-like input.
        device: Warp device that owns the arrays.

    Returns:
        An int32 array for integer input and a float64 array otherwise.
    """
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

    operands = PlanarCellOperands.from_samples(
        lengths,
        reference,
        basis,
        masses.reshape(3, 9) if floating else weights,
        gravity,
        floating=floating,
    )
    assert operands.num_velocities == nv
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
    points = pcs_launches.point_grid(model, device).derivative_operands
    locations = points.points.numpy()
    segments, count = locations.shape
    lengths = locations[:, -1]
    widths = np.diff(locations, axis=1, prepend=0.0) / lengths[:, None]
    # The last cell only transports motion if the segment has no tip mass.
    nv = model.num_velocities
    base = 3 if floating else 0
    internal = nv - base
    indices = points.indices.numpy()
    links = np.where(indices >= 0, indices - base, -1)
    inverse = np.full((segments, internal), -1, dtype=np.int32)
    segment, local = np.nonzero(links >= 0)
    inverse[segment, links[segment, local]] = local
    values = np.repeat(points.scales.numpy()[:, None], count, axis=1)
    reference = np.repeat(points.reference.numpy()[:, None], count, axis=1)
    cells = PlanarCellOperands(
        floating=floating,
        num_segments=segments,
        num_cells=count,
        num_internal_dofs=internal,
        num_velocities=nv,
        max_dof=3,
        block_dim=1,
        segment_lengths=lengths,
        cell_widths=widths,
        joint_local_to_global=np.full_like(links, -1),
        joint_global_to_local=np.full_like(inverse, -1),
        link_local_to_global=links,
        link_global_to_local=inverse,
        active_dofs_per_segment=np.cumsum((links >= 0).sum(axis=1)),
        joint_basis=np.zeros((segments, 3, 3)),
        joint_reference=np.zeros((segments, 3)),
        link_basis_rows=np.where(links >= 0, np.arange(3), -1),
        link_basis_z1_values=values,
        link_basis_z2_values=values,
        link_constant_strain=np.ones(segments, dtype=np.int32),
        link_reference_z1=reference,
        link_reference_z2=reference,
        weighted_inertias=points.masses.numpy().reshape(segments, -1, 9),
        gravity=points.gravity.numpy()[0],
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

    with pytest.raises(ValueError, match="cell_widths"):
        prepare_inertial_force_and_jvp(
            replace(cells, cell_widths=widths * 2), 1, device
        )
    with pytest.raises(ValueError, match="link_basis_rows"):
        prepare_inertial_force_and_jvp(
            replace(cells, link_basis_rows=np.full_like(links, 3)), 1, device
        )
    invalid = replace(cells, segment_lengths=np.zeros_like(lengths))
    with pytest.raises(ValueError, match="finite and positive"):
        prepare_inertial_force_and_jvp(invalid, 1, device)
    with pytest.raises(ValueError, match="Velocity count"):
        prepare_inertial_force_and_jvp(replace(cells, num_velocities=nv + 1), 1, device)
    with pytest.raises(ValueError, match="weighted_inertias"):
        prepare_inertial_force_and_jvp(
            replace(cells, weighted_inertias=lengths), 1, device
        )


@pytest.mark.parametrize("floating", [False, True])
def test_planar_joint_and_cells_match_spatial_embedding(native_warp_device, floating):
    """Compare the same moving joint and variable strain link in SE(2) and SE(3)."""
    device = native_warp_device
    rng = np.random.default_rng(363)
    reference = np.array([[[0.1, 1.0, 0.0], [-0.2, 1.0, 0.1]]])
    common = {
        "floating": floating,
        "num_segments": 1,
        "num_cells": 2,
        "num_internal_dofs": 2,
        "max_dof": 1,
        "block_dim": 1,
        "segment_lengths": np.array([0.7]),
        "cell_widths": np.array([[0.3, 0.7]]),
        "joint_local_to_global": np.array([[0]]),
        "joint_global_to_local": np.array([[0, -1]]),
        "link_local_to_global": np.array([[1]]),
        "link_global_to_local": np.array([[-1, 0]]),
        "active_dofs_per_segment": np.array([2]),
        "link_basis_z1_values": np.array([[[0.4], [0.8]]]),
        "link_basis_z2_values": np.array([[[0.7], [1.2]]]),
        "link_constant_strain": np.array([0]),
    }
    nv = 5 if floating else 2
    planar = PlanarCellOperands(
        **common,
        num_velocities=nv,
        joint_basis=np.array([[[1.0], [-0.15], [0.2]]]),
        joint_reference=np.array([[0.2, 0.04, 0.03]]),
        link_basis_rows=np.array([[0]]),
        link_reference_z1=reference,
        link_reference_z2=reference + 0.03,
        weighted_inertias=np.array([[[0.03, 0.4, 0.4], [0.1, 0.8, 0.8]]]),
        gravity=np.array([0.0, 0.0, -9.81]),
    )

    def embed(x):
        """Embed angular, x, y components into spatial rows 2 through 4."""
        return np.pad(x, [(0, 0)] * (x.ndim - 1) + [(2, 1)])

    spatial = SpatialCellOperands(
        **common,
        num_velocities=8 if floating else 2,
        joint_basis=embed(planar.joint_basis.transpose(0, 2, 1)).transpose(0, 2, 1),
        joint_reference=embed(planar.joint_reference),
        link_basis_rows=planar.link_basis_rows + 2,
        link_reference_z1=embed(planar.link_reference_z1),
        link_reference_z2=embed(planar.link_reference_z2),
        weighted_inertias=embed(planar.weighted_inertias),
        gravity=embed(planar.gravity),
    )

    for op in (planar, spatial):
        duplicate = replace(op, link_local_to_global=op.joint_local_to_global)
        with pytest.raises(ValueError, match="exactly once"):
            prepare_inertial_force_and_jvp(duplicate, 1, device)

    def evaluate(op, inputs):
        """Run one state and two simultaneous directions."""
        launch = prepare_inertial_force_and_jvp(op, 1, device, directions=2)
        outputs = tuple(
            wp.empty((n, op.num_velocities), dtype=wp.float64, device=device)
            for n in (1, 2)
        )
        launch(*(_warp_array(wp, x, device=device) for x in inputs), outputs)
        return tuple(x.numpy() for x in outputs)

    inputs = [rng.normal(size=(n, nv)) for n in (1, 1, 1, 2, 2, 2)]
    actual = evaluate(planar, inputs)
    columns = [0, 1]
    if floating:
        columns = [2, 3, 4, 6, 7]
        q, v, a, dq, dv, da = inputs
        half = 0.5 * q[0, 0]
        pose = np.zeros((1, 9))
        pose[0, 2:4] = [np.sin(half), np.cos(half)]
        pose[:, [4, 5, 7, 8]] = q[:, 1:]
        dpose = np.zeros((2, 9))
        dpose[:, 2:4] = 0.5 * dq[:, :1] * [np.cos(half), -np.sin(half)]
        dpose[:, [4, 5, 7, 8]] = dq[:, 1:]

        def velocity(x):
            """Embed base motion and preserve internal velocities."""
            result = np.zeros((len(x), 8))
            result[:, columns] = x
            return result

        inputs = [pose, velocity(v), velocity(a), dpose, velocity(dv), velocity(da)]
    expected = evaluate(spatial, inputs)
    for left, right in zip(actual, expected, strict=True):
        assert_allclose(left, right[:, columns], rtol=2e-10, atol=2e-11)


@pytest.mark.parametrize(
    "floating,directions,internal",
    [(False, 1, 4), (True, 1, 4), (False, 3, 4), (True, 3, 4), (True, 3, 0)],
)
def test_dense_spatial_cell_force_and_jvp(
    native_warp_device, floating, directions, internal
):
    """Compare coupled spatial strain columns with JAX virtual work on point masses."""
    from soromox.utils.geometry.rotations import quaternion_to_rotation_matrix
    from soromox.utils.lie_algebra import se3, so3

    rng = np.random.default_rng(364)
    lengths = np.array([0.07, 0.13, 0.12])
    reference = rng.normal(scale=0.2, size=(3, 2, 6))
    reference[:, :, 3] += 1.0
    basis = rng.normal(size=(3, 2, internal, 6))
    gravity = np.array([0.0, 0.0, 0.0, -0.3, 0.2, -9.81])
    # Six point masses per cell give diagonal inertia about the center.
    # Offsetting the centers also tests the full spatial inertia layout.
    masses = np.array([0.13, 0.0, 0.21])
    offsets = 0.05 * np.concatenate((np.eye(3), -np.eye(3)))
    if floating:
        offsets += np.array([0.03, -0.02, 0.04])
    maps = np.stack([np.hstack((-so3.skew(x), np.eye(3))) for x in offsets])
    inertia = masses[:, None, None] * np.einsum("pij,pik->jk", maps, maps)
    values = inertia.reshape(3, 36) if floating else inertia.diagonal(axis1=1, axis2=2)
    op = SpatialCellOperands.from_samples(
        lengths, reference, basis, values, gravity, floating=floating
    )
    nv = internal + 6 * int(floating)
    nq = nv + int(floating)
    assert op.num_velocities == nv
    assert op.link_basis_rows is None

    def force(q, v, a):
        """Project world accelerations of the masses onto generalized velocities."""

        def positions(delta):
            """Move the base in world axes and integrate the perturbed strain."""
            if floating:
                spin = so3.skew(delta[:3])
                # Exact through second order at zero, where both derivatives are taken.
                rotation = (
                    jnp.eye(3) + spin + 0.5 * spin @ spin
                ) @ quaternion_to_rotation_matrix(q[:4])
                origin = q[4:7] + delta[3:6]
            else:
                rotation, origin = jnp.eye(3), jnp.zeros(3)
            shape = q[7:] + delta[6:] if floating else q + delta
            samples = reference + jnp.einsum("cski,k->csi", basis, shape)
            points = []
            for h, (left, right) in zip(lengths, samples, strict=True):
                twist = (
                    h * (left + right) / 2
                    + jnp.sqrt(3.0) * h**2 * (se3.small_adjoint(left) @ right) / 12
                )
                step = se3.exp(twist, 1e-10)
                origin = origin + rotation @ step[:3, 3]
                rotation = rotation @ step[:3, :3]
                points.append(origin + offsets @ rotation.T)
            return jnp.stack(points)

        jac, rate = jax.jvp(jax.jacfwd(positions), (jnp.zeros_like(v),), (v,))
        acceleration = jac @ a + rate @ v
        return jnp.einsum("cpik,cpi,c->k", jac, acceleration - gravity[3:], masses)

    states = tuple(rng.normal(size=(2, n)) for n in (nq, nv, nv))
    seeds = tuple(rng.normal(size=(2 * directions, n)) for n in (nq, nv, nv))
    repeated = tuple(np.repeat(x, directions, axis=0) for x in states)
    expected, tangent = jax.vmap(lambda *x: jax.jvp(force, x[:3], x[3:]))(
        *repeated, *seeds
    )
    device = native_warp_device
    launch = prepare_inertial_force_and_jvp(op, 2, device, directions=directions)
    inputs = [_warp_array(wp, x, device=device) for x in (*states, *seeds)]
    outputs = wp.empty_like(inputs[1]), wp.empty_like(inputs[4])
    launch(*inputs, outputs)
    assert_allclose(outputs[0].numpy(), expected[::directions], rtol=2e-10, atol=2e-11)
    assert_allclose(outputs[1].numpy(), tangent, rtol=2e-10, atol=2e-11)


@pytest.mark.parametrize("floating", [False, True])
def test_dense_and_sparse_spatial_cells_agree(
    make_gvs_model, native_warp_device, floating
):
    """Expand a jointed GVS rod with constant and varying strain into dense columns."""
    device = native_warp_device
    model = make_gvs_model(
        "jax", floating_base=floating, fixed_mount=floating, constant_segments=(1,)
    )
    sparse = dynamics_operands(model, device)
    rows = np.asarray(sparse.link_basis_rows)
    components = rows[:, None, :, None] == np.arange(6)
    dense = replace(
        sparse,
        link_basis_rows=None,
        link_basis_z1_values=np.asarray(sparse.link_basis_z1_values)[..., None]
        * components,
        link_basis_z2_values=np.asarray(sparse.link_basis_z2_values)[..., None]
        * components,
    )
    n = model.num_velocities
    sample = inertial_directions(n, seed=364, nq=model.num_coordinates)
    inputs = [
        _warp_array(wp, x, device=device)
        for x in (*(x[None] for x in sample[:3]), *sample[3:])
    ]
    outputs = wp.empty_like(inputs[1]), wp.empty_like(inputs[4])
    plans = [
        prepare_inertial_force_and_jvp(op, 1, device, directions=inputs[3].shape[0])
        for op in (sparse, dense)
    ]
    plans[0](*inputs, outputs)
    expected = tuple(x.numpy().copy() for x in outputs)
    for plan in reversed(plans):
        for x in outputs:
            x.zero_()
        plan(*inputs, outputs)
        for actual, reference in zip(outputs, expected, strict=True):
            assert_allclose(actual.numpy(), reference, rtol=2e-10, atol=2e-11)
    with pytest.raises(ValueError, match="dense spatial basis"):
        prepare_inertial_force_and_jvp(replace(sparse, link_basis_rows=None), 1, device)


@pytest.mark.parametrize(
    ("cls", "k"), [(PlanarCellOperands, 3), (SpatialCellOperands, 6)]
)
def test_cell_samples_validate_dimensions(cls, k):
    """Reject mixed planar and spatial arrays before a launch is prepared."""
    args = {
        "lengths": np.array([0.5, 0.2]),
        "reference": np.zeros((2, 2, k)),
        "basis": np.zeros((2, 2, 1, k)),
        "weighted_inertias": np.ones((2, k)),
        "gravity": np.zeros(k),
    }
    for field in ("reference", "basis", "weighted_inertias", "gravity"):
        with pytest.raises(ValueError, match=field):
            cls.from_samples(**{**args, field: args[field][..., :-1]})


def test_planar_gvs_dynamics_jvp(planar_gvs_dynamics_case, native_warp_device):
    """Compare force directions with JAX and recover the prescribed acceleration.

    Args:
        planar_gvs_dynamics_case: Rod and number of seeds per state.
        native_warp_device: CPU or CUDA device under test.

    Returns:
        None. Checks the inverse and forward dynamics directions.
    """
    model, directions = planar_gvs_dynamics_case
    device = native_warp_device
    dyn = WarpEvaluator(model, device=device, batch_size=2).dynamics()
    q, v, a, dq, dv, da = planar_gvs_inputs(model, device, directions=directions)
    inverse = dyn.prepare_inverse_dynamics_jvp(
        directions=directions, derivative_method="analytical"
    )
    solve = dyn.prepare_acceleration_jvp(
        directions=directions, derivative_method="analytical"
    )
    f, df = inverse(q, v, a, dq=dq, dv=dv, da=da)
    x, dx = solve(q, v, dq=dq, dv=dv, applied_force=f, dapplied_force=df)
    assert_allclose(x.numpy(), a.numpy(), atol=1e-8)
    assert_allclose(dx.numpy(), da.numpy(), atol=1e-8)

    def effort(q, v, a):
        """Assemble the JAX inverse dynamics reference.

        Args:
            q: Configuration of one rod.
            v: Generalized velocity.
            a: Generalized acceleration.

        Returns:
            Generalized effort including bias and gravity.
        """
        matrix, bias, gravity = jax_dynamics_terms(model, q, v)
        return matrix @ a + bias + gravity

    state = [jnp.asarray(z.numpy()) for z in (q, v, a)]
    values, tangents = jax.vmap(lambda *z: jax.jvp(effort, z[:3], z[3:]))(
        *(jnp.repeat(z, directions, axis=0) for z in state),
        *(z.numpy() for z in (dq, dv, da)),
    )
    assert_allclose(f.numpy(), values[::directions], rtol=2e-9, atol=2e-11)
    assert_allclose(df.numpy(), tangents, rtol=2e-9, atol=2e-11)


def test_planar_gvs_cell_jets(planar_gvs_model, native_warp_device):
    """Check state and action seeds and composition with analytical motion.

    Args:
        planar_gvs_model: Planar GVS rod with a fixed or floating base.
        native_warp_device: CPU or CUDA device under test.

    Returns:
        None. Compares dynamics, inertia action and kinetic energy with JAX.
    """
    device = native_warp_device
    d = WarpEvaluator(planar_gvs_model, device=device).dynamics()
    q, v, a, dq, dv, da = planar_gvs_inputs(planar_gvs_model, device, worlds=1)

    def values(q, v, a):
        """Collect the JAX quantities differentiated by the cell sweep.

        Args:
            q: Configuration of one rod.
            v: Generalized velocity.
            a: Generalized acceleration.

        Returns:
            Mass matrix, bias, gravity, inertia action, kinetic energy and effort.
        """
        M, b, g = jax_dynamics_terms(planar_gvs_model, q, v)
        return M, b, g, M @ a, 0.5 * v @ M @ v, M @ a + b + g

    inputs = tuple(jnp.asarray(z.numpy()[0]) for z in (q, v, a))
    primal, dot = jax.vmap(lambda *dx: jax.jvp(values, inputs, dx))(
        *(x.numpy() for x in (dq, dv, da))
    )
    for method in ("autodiff", "analytical"):
        result = d.prepare_jvp(directions=2, derivative_method=method)(
            q, v, dq=dq, dv=dv
        )
        for r, expected in zip(result, (primal, dot), strict=True):
            for got, ref in zip(
                (r.inertia, r.bias, r.gravity), expected[:3], strict=True
            ):
                assert_allclose(got.numpy(), ref, rtol=2e-9, atol=2e-11)
    mx = d.prepare_inertia_action_jvp(directions=2)(q, a, dq=dq, dx=da)
    energy = d.prepare_kinetic_energy_jvp(directions=2)(q, v, dq=dq, dv=dv)
    force = d.prepare_inverse_dynamics_jvp(directions=2)(q, v, a, dq=dq, dv=dv, da=da)
    for i, (value, delta) in enumerate((mx, energy, force), 3):
        assert_allclose(value.numpy(), primal[i][:1], rtol=2e-9, atol=2e-11)
        assert_allclose(delta.numpy(), dot[i], rtol=2e-9, atol=2e-11)
    acc, dacc = d.prepare_acceleration_jvp(directions=2)(
        q, v, dq=dq, dv=dv, applied_force=force[0], dapplied_force=force[1]
    )
    assert_allclose(acc.numpy(), a.numpy(), atol=1e-8)
    assert_allclose(dacc.numpy(), da.numpy(), atol=1e-8)


def test_planar_gvs_material_samples(planar_gvs_model, native_warp_device):
    """Cover both endpoints, a partial cell and the joint boundary.

    Args:
        planar_gvs_model: Planar GVS rod with a fixed or floating base.
        native_warp_device: CPU or CUDA device under test.

    Returns:
        None. Checks sampled values and their directional derivatives.
    """
    device = native_warp_device
    rod = WarpEvaluator(planar_gvs_model, device=device)
    q, _, _, dq, _, _ = planar_gvs_inputs(planar_gvs_model, device, worlds=1)
    points = np.array([0.0, 0.05, 0.25, 0.39, float(planar_gvs_model.length)])
    sample = rod.kinematics(material_points=points)
    values = sample.evaluate(q)
    x = jnp.asarray(q.numpy()[0])
    ref, dref = jax.vmap(
        lambda seed: jax.jvp(
            lambda z: jax_material_samples(planar_gvs_model, z, points), (x,), (seed,)
        )
    )(dq.numpy())
    result = sample.prepare_jvp(directions=2)(q, dq=dq)
    for pair, expected in zip(result, (ref, dref), strict=True):
        for got, r in zip(pair, expected, strict=True):
            assert_allclose(got.numpy(), r, rtol=2e-8, atol=1e-9)
    distances = wp.array(points[None, :], device=device)
    for i, operation in enumerate(("pose", "jacobian")):
        actual = rod.kinematics(num_samples=len(points), outputs=operation).evaluate(
            q, s=distances
        )
        for got in (values[i], actual[i]):
            assert_allclose(got.numpy(), ref[i][:1], rtol=2e-8, atol=1e-9)


def test_planar_gvs_tip_inertia_at_zero_strain(planar_gvs_model, native_warp_device):
    """Retain terminal cells and the off-diagonal inertia at zero rotation.

    Args:
        planar_gvs_model: Planar GVS rod with a fixed or floating base.
        native_warp_device: CPU or CUDA device under test.

    Returns:
        None. Checks the effort and its derivative against JAX.
    """
    device = native_warp_device
    block = jnp.eye(6).at[2, 4].set(0.2).at[4, 2].set(0.2)
    block = block.at[1, 5].set(-0.2).at[5, 1].set(-0.2)
    source = planar_gvs_model.spatial.update_link_params(
        tip_inertia=jnp.stack((0.003 * block, 0.002 * block))
    )
    model = PlanarGVS(source)
    dyn = WarpEvaluator(model, device=device).dynamics()
    q, v, a, dq, dv, da = planar_gvs_inputs(model, device, worlds=1, directions=1)
    q.zero_()

    def effort(x, y, z):
        """Assemble the JAX inverse dynamics reference.

        Args:
            x: Configuration of one rod.
            y: Generalized velocity.
            z: Generalized acceleration.

        Returns:
            Generalized effort including bias and gravity.
        """
        m, b, g = jax_dynamics_terms(model, x, y)
        return m @ z + b + g

    expected = jax.jvp(
        effort,
        tuple(t.numpy()[0] for t in (q, v, a)),
        tuple(t.numpy()[0] for t in (dq, dv, da)),
    )
    for method in ("autodiff", "analytical"):
        result = dyn.prepare_inverse_dynamics_jvp(derivative_method=method)(
            q, v, a, dq=dq, dv=dv, da=da
        )
        for actual, ref in zip(result, expected, strict=True):
            assert_allclose(actual.numpy()[0], ref, atol=1e-9, rtol=2e-8)
    terms = dyn.evaluate(q, v)
    assert_allclose(
        terms.inertia.numpy()[0] @ a.numpy()[0]
        + terms.bias.numpy()[0]
        + terms.gravity.numpy()[0],
        expected[0],
        atol=1e-9,
        rtol=2e-8,
    )

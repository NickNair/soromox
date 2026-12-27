"""JAX/Warp equivalence tests for shape-generic GVS dynamics."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from numpy.testing import assert_allclose

from soromox.execution import GVSBackendParams
from soromox.execution.warp import PlanarGVS
from soromox.execution.warp.gvs.operands import (
    GVSKinematicsOperands,
    GVSKinematicsShapes,
    GVSOperands,
    GVSPipelineShapes,
)
from soromox.systems import (
    GVS,
    FixedBasisStrainParameterization,
    GVSSegment,
    JointSpec,
    LinkSpec,
)

from .._equivalence import (
    assert_backend_equivalence,
    jax_dynamics_terms,
    planar_gvs_inputs,
)
from .._kinematics_equivalence import (
    assert_inertial_jacobian_finite_difference,
    assert_kinematics_backend_equivalence,
    assert_warp_derivatives_use_jax,
)


@pytest.mark.parametrize("floating_base", [False, True])
def test_diagonal_and_full_gvs_inertia_layouts_agree(
    make_gvs_model: Callable[..., Any], floating_base: bool
) -> None:
    """Keep both compiled layouts and updated masses correct for either base.

    Args:
        make_gvs_model: Factory for the GVS model and its backend configuration.
        floating_base: Whether the rod has a free spatial base.

    Returns:
        None.
    """

    pytest.importorskip("warp")
    if jax.default_backend() != "gpu":
        pytest.skip("GVS Warp dynamics require CUDA.")
    diagonal = make_gvs_model("warp", floating_base=floating_base)
    # Normalize derived parameter dtypes through the update path before tracing.
    diagonal = diagonal.update_link_params(
        density=diagonal.params._pack(diagonal.structure).link.density
    )
    full = diagonal.update_link_params(
        sectional_inertia=diagonal.inner_mass_matrices[:, 0]
    )
    assert diagonal.weighted_inertias.shape[-1] == 6
    assert full.weighted_inertias.shape[-1] == 36
    internal = jnp.linspace(-0.03, 0.04, diagonal.num_internal_dofs)
    q = internal
    if floating_base:
        base = jnp.array([0.1, -0.15, 0.05, 1.0, 0.02, -0.03, 0.04])
        q = diagonal.normalize_configuration(jnp.concatenate((base, internal)))
    q = jnp.stack((q, q))
    v = jnp.stack(
        (
            jnp.linspace(0.07, -0.11, diagonal.num_velocities),
            jnp.linspace(-0.03, 0.06, diagonal.num_velocities),
        )
    )
    expected = diagonal.dynamics_terms(q, v, backend="jax")
    for model in (diagonal, full, diagonal):
        actual = jax.jit(jax.vmap(model.dynamics_terms))(q, v)
        for term, reference in zip(actual, expected, strict=True):
            assert_allclose(term, reference, rtol=3e-8, atol=3e-10)

    traces = []

    @eqx.filter_jit
    def evaluate(model):
        """Evaluate the current model while counting compilation traces.

        Args:
            model: Model supplying geometry, dimensions and physical parameters.

        Returns:
            Inertia, bias and gravity for the fixed input batch.
        """
        traces.append(True)
        return model.dynamics_terms(q, v)

    first = evaluate(diagonal)
    doubled = evaluate(
        diagonal.update_link_params(
            density=2 * diagonal.params._pack(diagonal.structure).link.density
        )
    )
    assert len(traces) == 1
    for term, reference in zip(doubled, first, strict=True):
        assert_allclose(term, 2 * reference, rtol=3e-8, atol=3e-10)


def _all_basis_family_model() -> GVS:
    """Build a high-order padded GVS chain containing every basis family.

    Returns:
        GVS chain with six distinct basis families and padded coordinates.
    """

    basis_types = (
        "monomial",
        "legendre",
        "chebyshev",
        "fourier",
        "gaussian",
        "imq",
    )
    segments = tuple(
        GVSSegment(
            link=LinkSpec.circular(
                length=0.07 + 0.01 * index,
                radius=0.012,
                density=1020.0,
                reference_strain=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                young_modulus=2.0e5,
                shear_modulus=7.5e4,
                material_damping_coefficient=0.01,
            ),
            joint=JointSpec(type="fixed"),
            strain_parameterization=FixedBasisStrainParameterization(
                family=basis_type, strain_components=("kappa_y",), order=6
            ),
            num_gauss_points=5 + index % 3,
        )
        for index, basis_type in enumerate(basis_types)
    )
    return GVS.from_segments(
        segments,
        max_dof=13,
        scale_rotational_basis_by_length=True,
        backend="jax",
    )


@pytest.mark.parametrize("floating", [False, True])
def test_gvs_operands_are_views_over_precomputed_model_data(
    make_gvs_model: Callable[..., Any],
    floating: bool,
) -> None:
    """Keep preprocessing in the model and the executor contract minimal.

    Args:
        make_gvs_model: Factory for the GVS model and its backend configuration.
        floating: Whether to include the six base velocities.

    Returns:
        None.
    """

    model = make_gvs_model("jax", floating_base=floating, fixed_mount=floating)
    operands = GVSOperands.from_model(model, block_dim=128)

    assert operands.num_segments == model.num_segments
    assert operands.floating is floating
    assert operands.num_internal_dofs == model.num_internal_dofs
    assert operands.num_velocities == model.num_velocities
    assert operands.num_cells == model.max_num_integration_points - 1
    assert operands.block_dim == 128
    assert operands.joint_basis is model.B_joint
    assert operands.link_basis_z1_values is model.scaled_B_Z1_values
    assert operands.weighted_inertias is model.weighted_inertias
    assert_allclose(
        operands.gravity,
        model.g if floating else model.gravity_base,
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.parametrize("floating", [False, True])
def test_gvs_pipeline_shapes_cover_public_workspace_and_outputs(
    make_gvs_model: Callable[..., Any],
    floating: bool,
) -> None:
    """Provide external Warp solvers one allocation contract for fixed topology.

    Args:
        make_gvs_model: Factory for the GVS model and its backend configuration.
        floating: Whether to include the six base velocities.

    Returns:
        None.
    """

    model = make_gvs_model("jax", floating_base=floating, fixed_mount=floating)
    operands = GVSOperands.from_model(model, block_dim=128)
    shapes = GVSPipelineShapes.from_operands(operands, batch_size=3)

    assert shapes.local_state == (3 * model.num_segments, model.max_dof)
    assert shapes.joint_outputs()["adjoint"] == (3 * model.num_segments * 6, 6)
    assert shapes.cell_outputs()["tangent_local"] == (
        3 * model.num_segments * operands.num_cells * 6,
        model.max_dof,
    )
    assert shapes.chain_outputs()["inertia"] == (
        3,
        model.num_velocities,
        model.num_velocities,
    )
    assert shapes.chain_outputs()["gravity_force"] == (3, model.num_velocities)


@pytest.mark.parametrize(
    ("batch_size", "error_type"),
    [(True, TypeError), (1.5, TypeError), (0, ValueError), (-1, ValueError)],
)
def test_gvs_pipeline_shapes_require_positive_integer_batch(
    make_gvs_model: Callable[[str], Any],
    batch_size: Any,
    error_type: type[Exception],
) -> None:
    """Reject allocation contracts that cannot represent an environment batch.

    Args:
        make_gvs_model: Factory for the GVS model and its backend configuration.
        batch_size: Number of configurations requested from the layout.
        error_type: Expected exception type for the invalid batch size.

    Returns:
        None.
    """

    model = make_gvs_model("jax")
    operands = GVSOperands.from_model(model, block_dim=128)
    with pytest.raises(error_type, match="batch_size"):
        GVSPipelineShapes.from_operands(operands, batch_size=batch_size)


def test_gvs_kinematics_shapes_cover_reduced_and_fused_paths(
    make_gvs_model: Callable[[str], Any],
) -> None:
    """Describe caller-owned GVS kinematics workspaces and outputs.

    Args:
        make_gvs_model: Factory for the GVS model and its backend configuration.

    Returns:
        None.
    """

    model = make_gvs_model("jax")
    operands = GVSKinematicsOperands.from_model(model, block_dim=1)
    shapes = GVSKinematicsShapes.from_operands(operands, batch_size=3, num_samples=7)
    node_count = 3 * model.num_segments * model.max_num_integration_points

    assert shapes.pose_workspace() == {"node_pose": (node_count * 4, 4)}
    assert shapes.workspace() == {
        "node_pose": (node_count * 4, 4),
        "node_jacobian": (node_count * 6, model.num_internal_dofs),
    }
    assert shapes.jvp_workspace() == {
        "node_pose": (node_count * 4, 4),
        "node_twist": (node_count, 6),
    }
    assert shapes.vjp_workspace() == {
        "node_pose": (node_count * 4, 4),
        "node_wrench": (node_count, 6),
        "edge_wrench": (3, 6),
    }
    assert shapes.pose_output() == (3, 7, 4, 4)
    assert shapes.jacobian_output() == (3, 7, 6, model.num_internal_dofs)
    assert shapes.twist_output() == (3, 7, 6)
    assert shapes.generalized_force_output() == (3, model.num_internal_dofs)


def test_gvs_public_kinematics_match_jax_on_cpu_and_gpu(
    make_gvs_model: Callable[[str], Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """Match GVS kinematics for every public vectorization form.

    Args:
        make_gvs_model: Factory for the GVS model and its backend configuration.
        monkeypatch: Fixture that temporarily overrides backend settings or dispatch.
        tmp_path: Temporary directory for the isolated Warp kernel cache.

    Returns:
        None.
    """

    pytest.importorskip("warp")
    monkeypatch.setenv("WARP_CACHE_PATH", str(tmp_path / "gvs-kinematics-cache"))
    model = make_gvs_model("jax")

    assert_kinematics_backend_equivalence(model)
    assert_inertial_jacobian_finite_difference(model)
    assert_warp_derivatives_use_jax(model)


def test_gvs_backend_params_override_reaches_warp_launches(
    make_gvs_model: Callable[[str], Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """Use an explicit block size in dynamics and Jacobian recurrences.

    Args:
        make_gvs_model: Factory for the GVS model and its backend configuration.
        monkeypatch: Fixture that temporarily overrides backend settings or dispatch.
        tmp_path: Temporary directory for the isolated Warp kernel cache.

    Returns:
        None.
    """

    pytest.importorskip("warp")
    monkeypatch.setenv("WARP_CACHE_PATH", str(tmp_path / "gvs-block-override"))
    base = make_gvs_model("jax")
    model = GVS(
        params=base.params,
        structure=base.structure,
        backend="warp",
        backend_params=GVSBackendParams(warp_block_dim=192),
        base_pose=base.fixed_base_pose,
    )
    q = jnp.linspace(-0.018, 0.023, model.num_internal_dofs, dtype=jnp.float64)
    v = jnp.linspace(0.11, -0.09, model.num_internal_dofs, dtype=jnp.float64)
    for actual, expected in zip(
        model.dynamics_terms(q, v, backend="warp"),
        model.dynamics_terms(q, v, backend="jax"),
        strict=True,
    ):
        assert_allclose(actual, expected, rtol=2e-8, atol=2e-10)

    s = 0.41 * jnp.sum(model.segment_lengths)
    assert_allclose(
        model.jacobian_inertialframe(q, s, backend="warp"),
        model.jacobian_inertialframe(q, s, backend="jax"),
        rtol=2e-9,
        atol=2e-10,
    )


def test_gvs_warp_kinematics_supports_every_basis_family_and_high_order(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """Match high-order basis evaluators with heterogeneous quadrature counts.

    Args:
        monkeypatch: Fixture that temporarily overrides backend settings or dispatch.
        tmp_path: Temporary directory for the isolated Warp kernel cache.

    Returns:
        None.
    """

    pytest.importorskip("warp")
    monkeypatch.setenv(
        "WARP_CACHE_PATH", str(tmp_path / "gvs-all-bases-kinematics-cache")
    )
    model = _all_basis_family_model()
    q = jnp.linspace(-0.025, 0.031, model.num_internal_dofs, dtype=jnp.float64)
    boundaries = model.segment_end_positions
    interiors = boundaries[:-1] + 0.43 * model.segment_lengths
    samples = jnp.concatenate((boundaries[::-1], interiors, interiors[2:3]), axis=0)

    assert_allclose(
        model.basis_type_index,
        jnp.arange(6, dtype=model.basis_type_index.dtype),
        rtol=0.0,
        atol=0.0,
    )
    for method_name in (
        "forward_kinematics_abscissa_batched",
        "jacobian_inertialframe_abscissa_batched",
        "forward_kinematics_and_jacobian_inertialframe_abscissa_batched",
    ):
        method = getattr(model, method_name)
        expected = method(q, samples, backend="jax")
        actual = method(q, samples, backend="warp")
        for actual_leaf, expected_leaf in zip(
            jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
        ):
            assert_allclose(actual_leaf, expected_leaf, rtol=2e-9, atol=2e-10)


def test_gvs_public_dynamics_apis_match_jax_on_gpu(
    make_gvs_model: Callable[[str], Any],
    state_batch: Callable[[Any], tuple[Any, Any, Any]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """Match GVS terms and forward dynamics for every public input form.

    Args:
        make_gvs_model: Factory for the GVS model and its backend configuration.
        state_batch: Fixture that generates configurations, velocities and packed states.
        monkeypatch: Fixture that temporarily overrides backend settings or dispatch.
        tmp_path: Temporary directory for the isolated Warp kernel cache.

    Returns:
        None.
    """

    if jax.default_backend() != "gpu":
        pytest.skip("GVS Warp equivalence requires a JAX GPU backend.")
    pytest.importorskip("warp")
    monkeypatch.setenv("WARP_CACHE_PATH", str(tmp_path / "gvs-warp-cache"))
    jax_model = make_gvs_model("jax")
    warp_model = make_gvs_model("warp")
    q, v, y = state_batch(jax_model)

    assert_backend_equivalence(jax_model, warp_model, q, v, y)


def test_recursive_native_history_allocation_contract():
    """Reject legacy ping-pong allocations before a native launch can overrun.

    Returns:
        None.
    """
    pytest.importorskip("warp")
    from types import SimpleNamespace

    from soromox.execution.warp.gvs._dynamics import validate_history_shapes

    def array(*shape):
        """Represent a buffer by its shape for validation.

        Args:
            shape: Dimensions reported by the synthetic array.

        Returns:
            A stand-in exposing only the shape attribute.
        """
        return SimpleNamespace(shape=shape)

    # Two environments, three segments, eight cells per segment, 24 DOFs.
    operators = (array(36, 6), array(288, 6), array(2, 24))
    validate_history_shapes(
        *operators, array(336, 24), *(array(336, 1) for _ in range(2))
    )
    with pytest.raises(ValueError, match="node-history"):
        validate_history_shapes(
            *operators, array(12, 24), *(array(12, 1) for _ in range(2))
        )


@pytest.mark.parametrize(
    "floating_base,full,block_dim,batch,basis_order",
    [
        (False, False, 32, 2, 2),
        (True, True, 32, 2, 2),
        (False, False, 128, 64, 2),
        (True, True, 128, 3, 2),
        (False, False, 128, 65, 2),
        (False, False, 320, 2, 7),
        (True, True, 320, 2, 7),
        (False, False, 128, 1024, 6),
        (True, True, 32, 1024, 6),
        (False, True, 32, 2, 0),
        (True, True, 32, 2, 0),
    ],
)
def test_recursive_columns_stride_and_symmetric_projection(
    floating_base, full, block_dim, batch, basis_order
):
    """Cover striding, force layout, and parallel mass/force projection.

    Args:
        floating_base: Whether the rod has a free spatial base.
        full: Whether to supply full sectional inertia matrices.
        block_dim: Number of threads per CUDA block.
        batch: Number of rods evaluated together.
        basis_order: Polynomial order of the strain basis.

    Returns:
        None.
    """
    if jax.default_backend() != "gpu":
        pytest.skip("Column striding requires a cooperative GPU launch.")
    pytest.importorskip("warp")
    from soromox.systems.components.inertia import spatial_inertia

    model = GVS.from_segments(
        [
            GVSSegment(
                joint=JointSpec(type=kind),
                link=LinkSpec.circular(
                    length=0.12,
                    radius=0.01,
                    density=1000.0,
                    young_modulus=1.0e6,
                    shear_modulus=3.5e5,
                    reference_strain=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                ),
                strain_parameterization=FixedBasisStrainParameterization(
                    family="monomial",
                    strain_components=tuple(
                        component
                        for component, active in zip(
                            (
                                "kappa_x",
                                "kappa_y",
                                "kappa_z",
                                "sigma_x",
                                "sigma_y",
                                "sigma_z",
                            ),
                            [int(basis_order > 0)] * 6,
                            strict=True,
                        )
                        if active
                    ),
                    order=basis_order,
                ),
                num_gauss_points=5 + i,
            )
            for i, kind in enumerate(("fixed", "free", "planar"))
        ],
        floating_base=floating_base,
        backend_params=GVSBackendParams(warp_block_dim=block_dim),
    )
    if full:
        section = spatial_inertia(
            jnp.ones(3) * 0.3,
            jnp.tile(jnp.array([0.001, -0.002, 0.003]), (3, 1)),
            jnp.tile(jnp.eye(3) * 1.0e-5, (3, 1, 1)),
        )
        model = model.update_link_params(
            sectional_inertia=section,
            tip_inertia=section * 0.1,
        )
    q = model.pack_configuration(
        0.02 * jnp.sin(jnp.arange(model.num_internal_dofs)),
        **(
            {"base_pose": jnp.array([0.1, -0.2, 0.3, 1.0, 0.1, -0.2, 0.05])}
            if floating_base
            else {}
        ),
    )
    q = model.normalize_configuration(q)
    v = 0.03 * jnp.cos(jnp.arange(model.num_velocities))
    phase = jnp.arange(batch, dtype=q.dtype)[:, None]
    q_batch = q[None, :] * (0.95 + 0.05 * jnp.cos(phase))
    v_batch = v[None, :] * jnp.cos(phase * 0.7)
    for _ in range(2):
        actual = model.dynamics_terms(q_batch, v_batch, backend="warp")
        expected = model.dynamics_terms(q_batch, v_batch, backend="jax")
        for a, b in zip(actual, expected, strict=True):
            assert_allclose(a, b, rtol=2e-8, atol=2e-10)
        assert jnp.array_equal(actual[0], jnp.swapaxes(actual[0], -1, -2))


@pytest.mark.parametrize("strain", ["sigmoid", "gaussian", "mixed"])
def test_warp_field_public_routing_and_jax_transformations(make_gvs_model, strain):
    """The public backend uses native primals and retains JAX derivative routing.

    Args:
        make_gvs_model: Factory for the GVS model and its backend configuration.
        strain: Strain parameterization used to build the model.

    Returns:
        None.
    """
    pytest.importorskip("warp")
    from soromox import custom_jvp_mode

    model = make_gvs_model("warp", strain=strain)
    reference = make_gvs_model("jax", strain=strain)
    q = jnp.linspace(-0.12, 0.31, model.num_coordinates)
    v = jnp.linspace(0.08, -0.06, model.num_velocities)
    configurations = jnp.stack((q, 0.8 * q, 1.1 * q))
    velocities = jnp.stack((v, -0.4 * v, jnp.zeros_like(v)))
    for batch_size in (3, 512):
        repeats = (batch_size + 2) // 3
        q_batch = jnp.tile(configurations, (repeats, 1))[:batch_size]
        v_batch = jnp.tile(velocities, (repeats, 1))[:batch_size]
        # Retaining both evaluations catches scratch/output aliasing across calls.
        first = model.dynamics_terms(q_batch, v_batch)
        second = model.dynamics_terms(0.9 * q_batch, -0.7 * v_batch)
        for actual, configuration, velocity in (
            (first, q_batch, v_batch),
            (second, 0.9 * q_batch, -0.7 * v_batch),
        ):
            for a, e in zip(
                actual, reference.dynamics_terms(configuration, velocity), strict=True
            ):
                assert_allclose(a, e, rtol=3e-8, atol=3e-9)
    samples = jnp.array([0.0, 0.041, 0.12, 0.17, 0.21])
    actual = model.forward_kinematics_and_jacobian_inertialframe_abscissa_batched(
        q, samples
    )
    expected = reference.forward_kinematics_and_jacobian_inertialframe_abscissa_batched(
        q, samples
    )
    for a, e in zip(actual, expected, strict=True):
        assert_allclose(a, e, rtol=3e-8, atol=3e-9)
    for fn in ("elastic_force", "damping_matrix", "elastic_energy"):
        assert_allclose(
            getattr(model, fn)(q), getattr(reference, fn)(q), rtol=3e-9, atol=3e-10
        )
    with custom_jvp_mode(True):
        actual = jax.jvp(lambda q: model.dynamics_terms(q, v), (q,), (v,))
        expected = jax.jvp(lambda q: reference.dynamics_terms(q, v), (q,), (v,))
    for a, e in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        assert_allclose(a, e, rtol=3e-8, atol=3e-9)
    assert_allclose(
        jax.grad(model.elastic_energy)(q),
        reference.elastic_force(q),
        rtol=3e-8,
        atol=3e-9,
    )


def test_dense_native_strain_columns_match_pose_differences(make_gvs_model):
    """One coordinate may change several strain components in a native adapter.

    Args:
        make_gvs_model: Factory for the GVS model and its backend configuration.

    Returns:
        None.
    """
    pytest.importorskip("warp")
    from soromox.execution.warp.gvs.kinematics_executor import execute_kinematics

    model = make_gvs_model("jax", strain="sigmoid")
    operands = GVSKinematicsOperands.from_model(model, block_dim=1)
    field = operands.strain_parameterization
    weights = field.weights.at[0, 0, 1].set(0.37).at[0, 0, 4].set(0.12)
    operands = eqx.tree_at(
        lambda x: x.strain_parameterization.weights, operands, weights
    )
    q = jnp.linspace(-0.12, 0.31, model.num_coordinates)
    s = jnp.array([[0.04, 0.12, 0.18, 0.21]])
    pose, jacobian = execute_kinematics(operands, q[None], s, "both")
    h = 1.0e-6
    directions = jnp.eye(q.size)
    all_q = jnp.concatenate((q + h * directions, q - h * directions))
    samples = jnp.broadcast_to(s, (all_q.shape[0], s.shape[1]))
    perturbed = execute_kinematics(operands, all_q, samples, "pose")
    rate = (perturbed[: q.size] - perturbed[q.size :]) / (2 * h)
    angular_matrix = rate[..., :3, :3] @ jnp.swapaxes(pose[0, ..., :3, :3], -1, -2)
    angular = jnp.stack(
        (
            angular_matrix[..., 2, 1],
            angular_matrix[..., 0, 2],
            angular_matrix[..., 1, 0],
        ),
        axis=-1,
    )
    finite = jnp.concatenate((angular, rate[..., :3, 3]), axis=-1)
    assert_allclose(jacobian[0], jnp.moveaxis(finite, 0, -1), rtol=2e-6, atol=2e-8)


@pytest.mark.parametrize("strain", ["sigmoid", "gaussian", "mixed"])
@pytest.mark.parametrize("batch_size", [1, 3, 17, 128])
@pytest.mark.parametrize(
    "device_alias,schedule",
    [
        ("cpu", "cached"),
        ("cpu", "uncached"),
        ("cuda:0", "shared"),
        ("cuda:0", "cached"),
    ],
)
def test_cell_preparation_replays_current_state(
    make_gvs_model, strain, batch_size, device_alias, schedule
):
    """Share prepared cells across columns, including padding and partial blocks.

    Args:
        make_gvs_model: Factory for the GVS model and its backend configuration.
        strain: Strain parameterization used to build the model.
        batch_size: Number of configurations requested from the layout.
        device_alias: Name of the Warp device used to launch the kernels.
        schedule: Cell evaluation schedule under test.

    Returns:
        None.
    """
    wp = pytest.importorskip("warp")
    if device_alias.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("Cooperative cell preparation requires CUDA.")
    import numpy as np

    from soromox.execution.warp.gvs.cell import (
        CellProjection,
        cached_serial_parameterized_cell_terms_kernel,
        cooperative_parameterized_cell_terms_kernel,
        homogeneous_parameterized_cell_terms_kernel,
        prepare_parameterized_cells_kernel,
        project_parameterized_cell_columns_kernel,
        serial_parameterized_cell_terms_kernel,
    )
    from soromox.execution.warp.rod.cells.spatial import SpatialCellTermsData

    operands = GVSOperands.from_model(
        make_gvs_model("jax", strain=strain), block_dim=32
    )
    field = operands.strain_parameterization
    # Keep one segment so the final four-cell block is only partly occupied.
    # Move active coordinates past padding to exercise columns beyond lane seven.
    width = operands.max_dof + 5
    coordinates = np.asarray(field.coordinates[:1]).copy()
    coordinates[coordinates >= 0] += 5
    # An inactive descriptor must overwrite every cached derivative with zero.
    coordinates = np.pad(coordinates, ((0, 0), (0, 1), (0, 0)), constant_values=-1)
    kinds = np.pad(np.asarray(field.kinds[:1]), ((0, 0), (0, 1)))
    basis = np.pad(np.asarray(field.basis[:1]), ((0, 0), (0, 1), (0, 0)))
    weights = np.pad(np.asarray(field.weights[:1]), ((0, 0), (0, 1), (0, 0)))
    rng = np.random.default_rng(421)
    q = rng.uniform(-0.3, 0.4, size=(batch_size, width))
    v = rng.uniform(-0.2, 0.2, size=q.shape)
    rows = batch_size * operands.num_cells * 6
    cells = rows // 6
    if batch_size != 128:
        assert cells % 4 != 0

    def array(value, dtype=wp.float64):
        """Upload the test values to the selected device.

        Args:
            value: Values to copy to the selected device.
            dtype: Warp scalar type for the resulting array.

        Returns:
            Warp array with the requested scalar type.
        """
        return wp.array(np.asarray(value), dtype=dtype, device=device_alias)

    data = SpatialCellTermsData()
    data.q_link, data.v_link = array(q), array(v)
    data.strain.kinds = array(kinds, wp.int32)
    data.strain.coordinates = array(coordinates, wp.int32)
    data.strain.basis = array(basis, wp.int32)
    data.strain.weights = array(weights)
    data.strain.starts = array(field.starts[:1])
    data.strain.angular_scaling = int(field.angular_scaling)
    data.reference_z1 = array(operands.link_reference_z1[0].reshape(-1, 6))
    data.reference_z2 = array(operands.link_reference_z2[0].reshape(-1, 6))
    data.segment_lengths = array(operands.segment_lengths[:1])
    data.cell_widths = array(operands.cell_widths[0])
    shapes = {
        "adjoint": (rows, 6),
        "tangent_local": (rows, width),
        "link_velocity": (rows, 1),
        "step_velocity": (rows, 1),
        "tangent_velocity_dot": (rows, 1),
    }
    for name, shape in shapes.items():
        setattr(data, name, array(np.full(shape, np.nan)))

    projection_cache = wp.empty(cells, dtype=CellProjection, device=device_alias)
    derivative_cache = wp.empty(
        (cells, data.strain.kinds.shape[1], 6), dtype=wp.float64, device=device_alias
    )

    def launch():
        """Launch the selected cell preparation and projection kernels.

        Returns:
            None. Fills cell operator and velocity buffers with the selected schedule.
        """
        if device_alias == "cpu":
            if schedule == "cached":
                wp.launch(
                    cached_serial_parameterized_cell_terms_kernel,
                    dim=cells,
                    inputs=[data, derivative_cache],
                    device=device_alias,
                )
            else:
                wp.launch(
                    serial_parameterized_cell_terms_kernel,
                    dim=cells,
                    inputs=[data],
                    device=device_alias,
                )
            return
        if schedule == "cached":
            wp.launch(
                prepare_parameterized_cells_kernel,
                dim=cells,
                inputs=[data, projection_cache, derivative_cache],
                block_dim=32,
                device=device_alias,
            )
            wp.launch(
                project_parameterized_cell_columns_kernel,
                dim=(cells, max(6, width)),
                inputs=[data, projection_cache, derivative_cache],
                block_dim=32,
                device=device_alias,
            )
            return
        wp.launch_tiled(
            cooperative_parameterized_cell_terms_kernel,
            dim=((cells + 3) // 4,),
            inputs=[data],
            block_dim=32,
            device=device_alias,
        )

    launch()
    if device_alias.startswith("cuda"):
        with wp.ScopedCapture(device=device_alias) as capture:
            launch()
    for replay, (scale, velocity_scale) in enumerate(
        ((1.0, 1.0), (0.8, -0.4), (1.1, 0.0))
    ):
        data.q_link.assign(scale * q)
        data.v_link.assign(velocity_scale * v)
        current_weights = scale * weights
        current_coordinates = coordinates.copy()
        if replay == 1:
            # Dense spatial weights and aliased coordinates must accumulate all
            # matching partial derivatives, including within a single term.
            current_weights += rng.uniform(-0.1, 0.1, size=weights.shape)
            term = np.flatnonzero(kinds[0] > 1)[0]
            current_coordinates[0, term, 1] = current_coordinates[0, term, 0]
        data.strain.weights.assign(current_weights)
        data.strain.coordinates.assign(current_coordinates)
        derivative_cache.assign(np.full(derivative_cache.shape, np.nan))
        for name, shape in shapes.items():
            getattr(data, name).assign(np.full(shape, np.nan))
        if device_alias == "cpu":
            launch()
        else:
            wp.capture_launch(capture.graph)
        actual = {name: getattr(data, name).numpy().copy() for name in shapes}
        if schedule == "cached":
            cached_derivatives = derivative_cache.numpy()
            assert np.isfinite(cached_derivatives).all()
            assert_allclose(cached_derivatives[:, -1], 0.0, atol=0.0)
        # The recorded path's independent scheduling still prepares every column.
        wp.launch(
            homogeneous_parameterized_cell_terms_kernel,
            dim=(cells, max(6, width)),
            inputs=[data],
            device=device_alias,
        )
        for name in shapes:
            assert np.isfinite(actual[name]).all()
            assert_allclose(
                actual[name], getattr(data, name).numpy(), rtol=3e-11, atol=3e-12
            )
        if velocity_scale == 0.0:
            for name in ("link_velocity", "step_velocity", "tangent_velocity_dot"):
                assert_allclose(actual[name], 0.0, atol=0.0)


def test_planar_gvs_requires_planar_basis(make_gvs_model, make_planar_gvs_model):
    """A spatial rod cannot silently lose an active coordinate."""
    with pytest.raises(ValueError, match="XY plane"):
        PlanarGVS(make_gvs_model("jax"))
    with pytest.raises(ValueError, match="link basis leaves the XY plane"):
        make_planar_gvs_model("jax", components=("kappa_y", "sigma_x"))
    with pytest.raises(NotImplementedError, match="fixed strain basis"):
        PlanarGVS(make_gvs_model("jax", strain="sigmoid"))


def test_planar_gvs_dynamics(planar_gvs_dynamics_case, native_warp_device):
    """Compare all three assembled terms with spatial JAX mechanics restricted to XY."""
    from soromox.execution.warp import WarpEvaluator

    model, _ = planar_gvs_dynamics_case
    q, v, *_ = planar_gvs_inputs(model, native_warp_device)
    dyn = WarpEvaluator(model, device=native_warp_device, batch_size=2).dynamics()
    terms = dyn.evaluate(q, v)
    expected = jax.vmap(lambda x, y: jax_dynamics_terms(model, x, y))(
        q.numpy(), v.numpy()
    )
    for actual, ref in zip(
        (terms.inertia, terms.bias, terms.gravity), expected, strict=True
    ):
        assert_allclose(actual.numpy(), ref, rtol=2e-9, atol=2e-11)

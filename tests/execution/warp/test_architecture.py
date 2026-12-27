"""Architecture and public-surface tests for reusable Warp-native mechanics."""

from __future__ import annotations

import inspect
import os
import subprocess
import sys

import pytest


def test_result_types_are_available_without_warp() -> None:
    """Import public result types in a process without the optional dependency.

    Returns:
        None. Checks that importing result types does not load any Warp kernels.
    """
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; "
            "sys.modules['warp'] = None; "
            "import soromox.execution.warp as backend; "
            "from soromox.execution.warp import DynamicsTerms, Kinematics, MaterialOperators; "
            "assert {DynamicsTerms, Kinematics, MaterialOperators} <= "
            "{v for v in vars(backend).values() if isinstance(v, type)}; "
            "assert 'soromox.execution.warp.design.jacobian' not in sys.modules",
        ],
        check=True,
        env={**os.environ, "JAX_PLATFORMS": "cpu"},
    )


def test_gvs_public_names_are_discoverable_without_loading_warp() -> None:
    """Advertise stable symbols while preserving the optional dependency.

    Returns:
        None.
    """

    from soromox.execution.warp import gvs

    expected = {
        "GVSChainData",
        "GVSCooperativeNodeVJPData",
        "GVSFloatingChainData",
        "GVSJacobianSamplesData",
        "GVSNodePoseTwistData",
        "GVSNodePosesData",
        "GVSNodeStatesData",
        "GVSNodeVJPData",
        "GVSPoseSamplesData",
        "GVSPoseTwistSamplesData",
        "GVSSampleVJPData",
        "GVSThreadlikeForceBlockData",
        "GVSThreadlikeForceData",
        "GVSThreadlikeMatrixData",
        "GVSThreadlikeStrainData",
        "JointTermsData",
        "GVSMixedChainData",
        "packed_mixed_chain_kernel",
        "launch_packed_mixed_chain",
        "make_packed_chain_projection_work",
        "make_packed_chain_sweep_work",
        "packed_mixed_chain_sweep_kernel",
        "packed_mixed_chain_projection_kernel",
        "packed_cell_terms_kernel",
        "packed_cooperative_cell_terms_kernel",
        "homogeneous_cooperative_cell_terms_kernel",
        "GVSOperandSource",
        "GVSKinematicsOperands",
        "GVSKinematicsShapes",
        "GVSOperands",
        "GVSPipelineShapes",
        "GVSThreadlikeOperands",
        "GVSThreadlikeShapes",
        "homogeneous_cell_terms_kernel",
        "homogeneous_cooperative_joint_terms_kernel",
        "homogeneous_gvs_cooperative_node_states_kernel",
        "homogeneous_gvs_cooperative_node_vjp_kernel",
        "gvs_dynamics_and_threadlike_actuation_force",
        "homogeneous_joint_terms_kernel",
        "homogeneous_gvs_jacobian_samples_kernel",
        "homogeneous_gvs_node_pose_twist_kernel",
        "homogeneous_gvs_node_poses_kernel",
        "homogeneous_gvs_node_states_kernel",
        "homogeneous_gvs_node_vjp_kernel",
        "homogeneous_gvs_pose_samples_kernel",
        "homogeneous_gvs_pose_twist_samples_kernel",
        "homogeneous_gvs_sample_vjp_kernel",
        "homogeneous_gvs_samples_kernel",
        "homogeneous_gvs_threadlike_force_kernel",
        "homogeneous_gvs_threadlike_force_block_kernel",
        "homogeneous_gvs_threadlike_matrix_kernel",
        "homogeneous_floating_persistent_chain_kernel",
        "launch_homogeneous_cell_terms",
        "launch_homogeneous_cooperative_joint_terms",
        "launch_homogeneous_joint_terms",
        "launch_homogeneous_floating_persistent_chain",
        "launch_homogeneous_gvs_forward_kinematics",
        "launch_homogeneous_gvs_forward_kinematics_and_jvp",
        "launch_homogeneous_gvs_dynamics_and_threadlike_actuation_force",
        "launch_homogeneous_gvs_inertial_jacobians",
        "launch_homogeneous_gvs_inertial_jacobian_vjp",
        "launch_homogeneous_gvs_kinematics",
        "launch_homogeneous_gvs_threadlike_actuation_force",
        "launch_homogeneous_gvs_threadlike_actuation_matrix",
        "launch_homogeneous_persistent_chain",
        "homogeneous_persistent_chain_kernel",
        "homogeneous_gvs_threadlike_strain_kernel",
    }
    expected.update(
        {
            "DifferentiableGVSThreadlike",
            "DifferentiableGVSThreadlikeBatch",
            "GVSMaterialOperands",
            "DifferentiableGVSMaterial",
            "execute_material_response",
            "GVSStrainOperands",
            "native_strain_data",
            "homogeneous_parameterized_cell_terms_kernel",
            "launch_parameterized_cell_terms",
            "launch_parameterized_gvs_kinematics",
        }
    )
    assert expected == set(gvs.__all__)
    assert expected <= set(dir(gvs))


def test_public_gvs_launch_functions_have_documented_warp_contracts() -> None:
    """Expose direct preallocated-buffer launchers for external integrators.

    Returns:
        None.
    """

    pytest.importorskip("warp")
    from soromox.execution.warp.gvs import (
        homogeneous_cell_terms_kernel,
        homogeneous_cooperative_joint_terms_kernel,
        homogeneous_gvs_cooperative_node_states_kernel,
        homogeneous_gvs_cooperative_node_vjp_kernel,
        homogeneous_gvs_jacobian_samples_kernel,
        homogeneous_gvs_node_pose_twist_kernel,
        homogeneous_gvs_node_poses_kernel,
        homogeneous_gvs_node_states_kernel,
        homogeneous_gvs_node_vjp_kernel,
        homogeneous_gvs_pose_samples_kernel,
        homogeneous_gvs_pose_twist_samples_kernel,
        homogeneous_gvs_sample_vjp_kernel,
        homogeneous_gvs_samples_kernel,
        homogeneous_gvs_threadlike_force_block_kernel,
        homogeneous_gvs_threadlike_force_kernel,
        homogeneous_gvs_threadlike_matrix_kernel,
        homogeneous_gvs_threadlike_strain_kernel,
        homogeneous_joint_terms_kernel,
        homogeneous_persistent_chain_kernel,
        launch_homogeneous_cell_terms,
        launch_homogeneous_cooperative_joint_terms,
        launch_homogeneous_gvs_forward_kinematics,
        launch_homogeneous_gvs_forward_kinematics_and_jvp,
        launch_homogeneous_gvs_inertial_jacobian_vjp,
        launch_homogeneous_gvs_inertial_jacobians,
        launch_homogeneous_gvs_kinematics,
        launch_homogeneous_gvs_threadlike_actuation_force,
        launch_homogeneous_gvs_threadlike_actuation_matrix,
        launch_homogeneous_joint_terms,
        launch_homogeneous_persistent_chain,
        launch_parameterized_gvs_kinematics,
    )

    launchers = (
        launch_homogeneous_gvs_forward_kinematics,
        launch_homogeneous_gvs_forward_kinematics_and_jvp,
        launch_homogeneous_gvs_inertial_jacobian_vjp,
        launch_homogeneous_gvs_inertial_jacobians,
        launch_homogeneous_gvs_kinematics,
        launch_homogeneous_joint_terms,
        launch_homogeneous_cooperative_joint_terms,
        launch_homogeneous_cell_terms,
        launch_homogeneous_persistent_chain,
        launch_homogeneous_gvs_threadlike_actuation_matrix,
        launch_homogeneous_gvs_threadlike_actuation_force,
    )
    kernels = (
        homogeneous_gvs_cooperative_node_states_kernel,
        homogeneous_gvs_cooperative_node_vjp_kernel,
        homogeneous_gvs_jacobian_samples_kernel,
        homogeneous_gvs_node_pose_twist_kernel,
        homogeneous_gvs_node_poses_kernel,
        homogeneous_gvs_node_states_kernel,
        homogeneous_gvs_node_vjp_kernel,
        homogeneous_gvs_pose_samples_kernel,
        homogeneous_gvs_pose_twist_samples_kernel,
        homogeneous_gvs_sample_vjp_kernel,
        homogeneous_gvs_samples_kernel,
        homogeneous_joint_terms_kernel,
        homogeneous_cooperative_joint_terms_kernel,
        homogeneous_cell_terms_kernel,
        homogeneous_persistent_chain_kernel,
        homogeneous_gvs_threadlike_strain_kernel,
        homogeneous_gvs_threadlike_matrix_kernel,
        homogeneous_gvs_threadlike_force_kernel,
        homogeneous_gvs_threadlike_force_block_kernel,
    )

    for launcher in launchers:
        documentation = inspect.getdoc(launcher)
        assert documentation is not None
        assert "Args:" in documentation
        assert "Returns:" in documentation
    specialized = (
        launch_homogeneous_gvs_forward_kinematics,
        launch_homogeneous_gvs_forward_kinematics_and_jvp,
        launch_homogeneous_gvs_inertial_jacobian_vjp,
        launch_homogeneous_gvs_inertial_jacobians,
        launch_homogeneous_gvs_kinematics,
        launch_homogeneous_joint_terms,
        launch_homogeneous_cooperative_joint_terms,
        launch_homogeneous_cell_terms,
        launch_homogeneous_persistent_chain,
    )
    for launcher in specialized:
        assert len(inspect.signature(launcher).parameters) >= 10
    for launcher in (
        launch_homogeneous_joint_terms,
        launch_homogeneous_cooperative_joint_terms,
    ):
        assert tuple(inspect.signature(launcher).parameters)[:2] == (
            "q_internal",
            "v_internal",
        )
    for launcher in (
        launch_homogeneous_cell_terms,
        launch_homogeneous_gvs_forward_kinematics,
        launch_homogeneous_gvs_inertial_jacobians,
        launch_homogeneous_gvs_kinematics,
        launch_parameterized_gvs_kinematics,
    ):
        parameters = tuple(inspect.signature(launcher).parameters)
        assert parameters[parameters.index("num_cells") + 1] == "link_constant_strain"
    assert tuple(inspect.signature(launch_homogeneous_cell_terms).parameters)[:2] == (
        "q_link",
        "v_link",
    )
    assert tuple(
        inspect.signature(launch_homogeneous_gvs_forward_kinematics_and_jvp).parameters
    )[:3] == ("q_internal", "v_internal", "s")
    assert tuple(
        inspect.signature(launch_homogeneous_gvs_inertial_jacobian_vjp).parameters
    )[:3] == ("q_internal", "s", "inertial_wrenches")
    assert tuple(
        inspect.signature(launch_homogeneous_gvs_forward_kinematics).parameters
    )[:5] == (
        "q_internal",
        "s",
        "joint_adjoint",
        "cell_adjoint",
        "base_transform",
    )
    state_prefix = (
        "q_internal",
        "s",
        "joint_adjoint",
        "joint_tangent",
        "cell_adjoint",
        "cell_tangent_local",
        "base_transform",
        "link_local_to_global",
        "link_global_to_local",
    )
    assert (
        tuple(inspect.signature(launch_homogeneous_gvs_inertial_jacobians).parameters)[
            :9
        ]
        == state_prefix
    )
    assert (
        tuple(inspect.signature(launch_homogeneous_gvs_kinematics).parameters)[:9]
        == state_prefix
    )
    for kernel in kernels:
        assert kernel is not None
    for kernel in (
        homogeneous_gvs_cooperative_node_vjp_kernel,
        homogeneous_gvs_node_pose_twist_kernel,
        homogeneous_gvs_node_vjp_kernel,
        homogeneous_gvs_pose_twist_samples_kernel,
        homogeneous_gvs_sample_vjp_kernel,
    ):
        documentation = inspect.getdoc(kernel)
        assert documentation is not None
        assert "Args:" in documentation
        assert "Returns:" in documentation


def test_gvs_operand_contract_does_not_eagerly_load_kernel_modules() -> None:
    """Let orchestration inspect model operands without importing Warp kernels.

    Returns:
        None.
    """

    environment = os.environ.copy()
    environment["JAX_PLATFORMS"] = "cpu"
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from soromox.execution.warp.gvs import GVSOperands; "
                "assert GVSOperands is not None; "
                "assert 'soromox.execution.warp.gvs.chain' "
                "not in sys.modules; "
                "assert 'soromox.execution.warp.gvs.cell' "
                "not in sys.modules; "
                "assert 'soromox.execution.warp.gvs.joint' "
                "not in sys.modules"
            ),
        ],
        check=False,
        capture_output=True,
        env=environment,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_pcs_public_names_are_discoverable_without_loading_kernels() -> None:
    """Advertise stable planar and spatial PCS integration symbols lazily.

    Returns:
        None.
    """

    from soromox.execution.warp import pcs

    expected = {
        "PCSOperandSource",
        "PCSKinematicsOperands",
        "PCSKinematicsShapes",
        "PCSFloatingOperands",
        "PCSFloatingPipelineShapes",
        "PCSOperands",
        "PCSPipelineShapes",
        "PCSThreadlikeOperands",
        "PCSThreadlikeShapes",
        "launch_forward_kinematics",
        "launch_forward_kinematics_and_jacobians",
        "launch_forward_kinematics_and_jvp",
        "launch_inertial_jacobian_vjp",
        "launch_inertial_jacobians",
        "launch_planar_forward_kinematics",
        "launch_planar_forward_kinematics_and_jvp",
        "launch_planar_dynamics_and_threadlike_actuation_force",
        "launch_planar_inertial_jacobians",
        "launch_planar_inertial_jacobian_vjp",
        "launch_planar_kinematics",
        "launch_planar_floating_persistent_chain",
        "launch_planar_local_operators",
        "launch_planar_persistent_chain",
        "launch_planar_threadlike_actuation_force",
        "launch_planar_threadlike_actuation_matrix",
        "launch_spatial_forward_kinematics",
        "launch_spatial_forward_kinematics_and_jvp",
        "launch_spatial_dynamics_and_threadlike_actuation_force",
        "launch_spatial_cooperative_inertial_jacobians",
        "launch_spatial_cooperative_kinematics",
        "launch_spatial_inertial_jacobians",
        "launch_spatial_inertial_jacobian_vjp",
        "launch_spatial_kinematics",
        "launch_spatial_floating_persistent_chain",
        "launch_spatial_local_operators",
        "launch_spatial_persistent_chain",
        "launch_spatial_threadlike_actuation_force",
        "launch_spatial_threadlike_actuation_matrix",
        "planar_jacobian_samples_kernel",
        "planar_floating_persistent_chain_kernel",
        "planar_local_operators_kernel",
        "planar_persistent_chain_kernel",
        "planar_pose_samples_kernel",
        "planar_pose_twist_samples_kernel",
        "planar_pose_segment_states_kernel",
        "planar_sample_vjp_kernel",
        "planar_pose_step",
        "planar_samples_kernel",
        "planar_segment_states_kernel",
        "planar_segment_pose_twist_kernel",
        "planar_segment_vjp_kernel",
        "planar_threadlike_force_kernel",
        "planar_threadlike_matrix_kernel",
        "planar_dynamics_and_threadlike_actuation_force",
        "spatial_jacobian_samples_kernel",
        "spatial_floating_persistent_chain_kernel",
        "spatial_cooperative_segment_vjp_kernel",
        "spatial_cooperative_segment_states_kernel",
        "spatial_local_operators_kernel",
        "spatial_operator_entry",
        "spatial_persistent_chain_kernel",
        "spatial_pose_samples_kernel",
        "spatial_pose_twist_samples_kernel",
        "spatial_pose_segment_states_kernel",
        "spatial_sample_vjp_kernel",
        "spatial_pose_step_entry",
        "spatial_samples_kernel",
        "spatial_segment_states_kernel",
        "spatial_segment_pose_twist_kernel",
        "spatial_segment_vjp_kernel",
        "spatial_threadlike_force_kernel",
        "spatial_threadlike_matrix_kernel",
        "spatial_dynamics_and_threadlike_actuation_force",
        "propagate_spatial_jacobian_column",
        "write_spatial_sample_jacobian",
    }
    assert expected == set(pcs.__all__)
    assert expected <= set(dir(pcs))


def test_public_pcs_launch_functions_have_documented_warp_contracts() -> None:
    """Expose preallocated-buffer launchers for both PCS dimensions.

    Returns:
        None.
    """

    pytest.importorskip("warp")
    from soromox.execution.warp.pcs import (
        launch_forward_kinematics,
        launch_forward_kinematics_and_jacobians,
        launch_forward_kinematics_and_jvp,
        launch_inertial_jacobian_vjp,
        launch_inertial_jacobians,
        launch_planar_forward_kinematics,
        launch_planar_forward_kinematics_and_jvp,
        launch_planar_inertial_jacobian_vjp,
        launch_planar_inertial_jacobians,
        launch_planar_kinematics,
        launch_planar_local_operators,
        launch_planar_persistent_chain,
        launch_spatial_cooperative_inertial_jacobians,
        launch_spatial_cooperative_kinematics,
        launch_spatial_forward_kinematics,
        launch_spatial_forward_kinematics_and_jvp,
        launch_spatial_inertial_jacobian_vjp,
        launch_spatial_inertial_jacobians,
        launch_spatial_kinematics,
        launch_spatial_local_operators,
        launch_spatial_persistent_chain,
        planar_jacobian_samples_kernel,
        planar_local_operators_kernel,
        planar_persistent_chain_kernel,
        planar_pose_samples_kernel,
        planar_pose_segment_states_kernel,
        planar_pose_twist_samples_kernel,
        planar_sample_vjp_kernel,
        planar_samples_kernel,
        planar_segment_pose_twist_kernel,
        planar_segment_states_kernel,
        planar_segment_vjp_kernel,
        spatial_cooperative_segment_states_kernel,
        spatial_cooperative_segment_vjp_kernel,
        spatial_jacobian_samples_kernel,
        spatial_local_operators_kernel,
        spatial_persistent_chain_kernel,
        spatial_pose_samples_kernel,
        spatial_pose_segment_states_kernel,
        spatial_pose_twist_samples_kernel,
        spatial_sample_vjp_kernel,
        spatial_samples_kernel,
        spatial_segment_pose_twist_kernel,
        spatial_segment_states_kernel,
        spatial_segment_vjp_kernel,
    )

    launchers = (
        launch_forward_kinematics,
        launch_forward_kinematics_and_jacobians,
        launch_forward_kinematics_and_jvp,
        launch_inertial_jacobian_vjp,
        launch_inertial_jacobians,
        launch_planar_forward_kinematics,
        launch_planar_forward_kinematics_and_jvp,
        launch_planar_inertial_jacobians,
        launch_planar_inertial_jacobian_vjp,
        launch_planar_kinematics,
        launch_planar_local_operators,
        launch_planar_persistent_chain,
        launch_spatial_forward_kinematics,
        launch_spatial_forward_kinematics_and_jvp,
        launch_spatial_cooperative_inertial_jacobians,
        launch_spatial_cooperative_kinematics,
        launch_spatial_inertial_jacobians,
        launch_spatial_inertial_jacobian_vjp,
        launch_spatial_kinematics,
        launch_spatial_local_operators,
        launch_spatial_persistent_chain,
    )
    kernels = (
        planar_jacobian_samples_kernel,
        planar_local_operators_kernel,
        planar_persistent_chain_kernel,
        planar_pose_samples_kernel,
        planar_pose_twist_samples_kernel,
        planar_pose_segment_states_kernel,
        planar_sample_vjp_kernel,
        planar_samples_kernel,
        planar_segment_pose_twist_kernel,
        planar_segment_states_kernel,
        planar_segment_vjp_kernel,
        spatial_jacobian_samples_kernel,
        spatial_cooperative_segment_states_kernel,
        spatial_local_operators_kernel,
        spatial_persistent_chain_kernel,
        spatial_pose_samples_kernel,
        spatial_pose_twist_samples_kernel,
        spatial_pose_segment_states_kernel,
        spatial_sample_vjp_kernel,
        spatial_samples_kernel,
        spatial_cooperative_segment_vjp_kernel,
        spatial_segment_pose_twist_kernel,
        spatial_segment_states_kernel,
        spatial_segment_vjp_kernel,
    )
    for launcher in launchers:
        documentation = inspect.getdoc(launcher)
        assert documentation is not None
        assert "Args:" in documentation
        assert "Returns:" in documentation
    for launcher in (
        launch_forward_kinematics,
        launch_forward_kinematics_and_jacobians,
        launch_inertial_jacobians,
    ):
        parameters = tuple(inspect.signature(launcher).parameters)
        assert parameters[:2] == ("q_internal", "s")
    assert tuple(inspect.signature(launch_forward_kinematics_and_jvp).parameters)[
        :3
    ] == ("q_internal", "v_internal", "s")
    assert tuple(inspect.signature(launch_inertial_jacobian_vjp).parameters)[:3] == (
        "q_internal",
        "s",
        "inertial_wrenches",
    )
    specialized = (
        launch_planar_forward_kinematics,
        launch_planar_forward_kinematics_and_jvp,
        launch_planar_inertial_jacobians,
        launch_planar_inertial_jacobian_vjp,
        launch_planar_kinematics,
        launch_planar_local_operators,
        launch_planar_persistent_chain,
        launch_spatial_forward_kinematics,
        launch_spatial_forward_kinematics_and_jvp,
        launch_spatial_cooperative_inertial_jacobians,
        launch_spatial_cooperative_kinematics,
        launch_spatial_inertial_jacobians,
        launch_spatial_inertial_jacobian_vjp,
        launch_spatial_kinematics,
        launch_spatial_local_operators,
        launch_spatial_persistent_chain,
    )
    for launcher in specialized:
        assert len(inspect.signature(launcher).parameters) >= 10
    kinematics_launchers = (
        launch_planar_forward_kinematics,
        launch_planar_inertial_jacobians,
        launch_planar_kinematics,
        launch_spatial_forward_kinematics,
        launch_spatial_cooperative_inertial_jacobians,
        launch_spatial_cooperative_kinematics,
        launch_spatial_inertial_jacobians,
        launch_spatial_kinematics,
    )
    kinematics_prefix = (
        "q_internal",
        "s",
        "active_indices",
        "active_scales",
        "reference_strain",
        "segment_lengths",
        "segment_starts",
    )
    for launcher in kinematics_launchers:
        parameters = tuple(inspect.signature(launcher).parameters)
        assert parameters[:7] == kinematics_prefix
    for launcher in (
        launch_planar_forward_kinematics_and_jvp,
        launch_spatial_forward_kinematics_and_jvp,
    ):
        parameters = tuple(inspect.signature(launcher).parameters)
        assert parameters[:8] == (
            "q_internal",
            "v_internal",
            "s",
            "active_indices",
            "active_scales",
            "reference_strain",
            "segment_lengths",
            "segment_starts",
        )
    for launcher in (
        launch_planar_inertial_jacobian_vjp,
        launch_spatial_inertial_jacobian_vjp,
    ):
        parameters = tuple(inspect.signature(launcher).parameters)
        assert parameters[:8] == (
            "q_internal",
            "s",
            "inertial_wrenches",
            "active_indices",
            "active_scales",
            "reference_strain",
            "segment_lengths",
            "segment_starts",
        )
    for kernel in kernels:
        assert kernel is not None
    for kernel in (
        planar_pose_twist_samples_kernel,
        planar_sample_vjp_kernel,
        planar_segment_pose_twist_kernel,
        planar_segment_vjp_kernel,
        spatial_pose_twist_samples_kernel,
        spatial_sample_vjp_kernel,
        spatial_cooperative_segment_vjp_kernel,
        spatial_segment_pose_twist_kernel,
        spatial_segment_vjp_kernel,
    ):
        documentation = inspect.getdoc(kernel)
        assert documentation is not None
        assert "Args:" in documentation
        assert "Returns:" in documentation


def test_pcs_operand_contract_does_not_eagerly_load_kernel_modules() -> None:
    """Inspect PCS operands without importing optional dimension kernels.

    Returns:
        None.
    """

    environment = os.environ.copy()
    environment["JAX_PLATFORMS"] = "cpu"
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from soromox.execution.warp.pcs import PCSOperands; "
                "assert PCSOperands is not None; "
                "assert 'soromox.execution.warp.pcs.planar_kernels' "
                "not in sys.modules; "
                "assert 'soromox.execution.warp.pcs.spatial_kernels' "
                "not in sys.modules"
            ),
        ],
        check=False,
        capture_output=True,
        env=environment,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_rod_strain_bindings() -> None:
    """Check the native strain field shared by rod cells and material samples.

    Returns:
        None. Verifies the Warp field type and the fixed basis default.
    """
    pytest.importorskip("warp")
    from soromox.execution.warp.gvs import native_strain_data
    from soromox.execution.warp.rod.cells.spatial import SpatialCellTermsData
    from soromox.execution.warp.rod.samples.spatial_cells import SpatialCellSamplesData
    from soromox.execution.warp.rod.strain import RodStrainData

    for descriptor in (SpatialCellTermsData, SpatialCellSamplesData):
        assert descriptor.vars["strain"].type is RodStrainData
        data = descriptor()
        data.strain = native_strain_data(None, device="cpu")
        assert data.strain.kinds is None


def test_warp_model_import_boundaries() -> None:
    """Keep spatial primitives, recording and model adapters independent.

    Returns:
        None. Reports each forbidden direct import with its file and line.
    """
    import ast
    from importlib.util import resolve_name
    from pathlib import Path

    import soromox.execution.warp as warp

    root = Path(warp.__file__).parent
    forbidden = {
        "common": {"gvs", "pcs", "rod", "recording"},
        "rod": {"gvs", "pcs", "recording"},
        "recording": {"gvs", "pcs"},
        "pcs": {"gvs"},
        "gvs": {"pcs"},
    }
    violations = []
    for layer, excluded in forbidden.items():
        for path in (root / layer).rglob("*.py"):
            relative = path.relative_to(root)
            package = ".".join((warp.__name__, *relative.parent.parts))
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.ImportFrom):
                    source = "." * node.level + (node.module or "")
                    module = resolve_name(source, package)
                    imports = [f"{module}.{alias.name}" for alias in node.names]
                elif isinstance(node, ast.Import):
                    imports = [alias.name for alias in node.names]
                else:
                    continue
                for name in imports:
                    if name.startswith(warp.__name__ + "."):
                        target = name.removeprefix(warp.__name__ + ".").split(".")[0]
                        if target in excluded:
                            violations.append(
                                f"{relative}:{node.lineno} imports {name}"
                            )
    assert not violations, "\n".join(violations)


def test_rod_launch_signatures() -> None:
    """Keep direct PCS and GVS operations interchangeable after grid preparation."""
    pytest.importorskip("warp")
    from soromox.execution.warp.gvs import prepared_launches as gvs
    from soromox.execution.warp.pcs import prepared_launches as pcs

    for adapter in (pcs, gvs):
        assert tuple(inspect.signature(adapter.dynamics).parameters) == (
            "grid",
            "batch_size",
        )
        assert tuple(inspect.signature(adapter.kinematics).parameters) == (
            "grid",
            "batch_size",
            "num_samples",
            "operation",
        )


def test_cell_operands() -> None:
    """Keep the cell constructor fields and their order consistent across geometries."""
    from soromox.execution.warp.gvs.operands import GVSOperands
    from soromox.execution.warp.rod import operands

    planar = inspect.signature(operands.PlanarCellOperands)
    spatial = inspect.signature(operands.SpatialCellOperands)
    assert tuple(planar.parameters) == tuple(spatial.parameters)
    assert issubclass(GVSOperands, operands.SpatialCellOperands)
    assert not hasattr(operands, "FloatingSpatialCellOperands")
    assert not hasattr(operands, "RodOperands")
    assert not hasattr(operands, "FloatingRodOperands")


def test_rod_jet_descriptor_names() -> None:
    """Expose the canonical spatial descriptor without compatibility aliases."""
    pytest.importorskip("warp")
    from soromox.execution.warp.rod import jets, samples
    from soromox.execution.warp.rod.jets import spatial

    assert jets.SpatialRodJetData is spatial.SpatialRodJetData
    assert "SpatialRodJetData" in jets.__all__
    assert "RodJetData" not in jets.__all__
    assert not hasattr(jets, "RodJetData")
    assert not hasattr(spatial, "RodJetData")
    assert not hasattr(samples, "_DirectionalSamples")


def test_rod_jet_derivative_method() -> None:
    """Check the shared derivative method representation.

    Returns:
        None. All rod descriptors default to autodiff and store a method code.
    """
    wp = pytest.importorskip("warp")
    from soromox.execution.warp.derivative_method import (
        DERIVATIVE_METHOD_ANALYTICAL,
        DERIVATIVE_METHOD_AUTODIFF,
        derivative_method_code,
    )
    from soromox.execution.warp.rod.jets import spatial
    from soromox.execution.warp.rod.jets.cells import planar as planar_cells
    from soromox.execution.warp.rod.jets.points import planar

    assert derivative_method_code("autodiff") == DERIVATIVE_METHOD_AUTODIFF
    assert derivative_method_code("analytical") == DERIVATIVE_METHOD_ANALYTICAL
    assert DERIVATIVE_METHOD_AUTODIFF != DERIVATIVE_METHOD_ANALYTICAL
    for descriptor in (
        planar._PlanarConstants,
        planar.PlanarPointJetData,
        planar_cells.PlanarCellJetData,
        spatial.SpatialRodJetData,
    ):
        assert descriptor.vars["derivative_method"].type == wp.int32
        assert descriptor().derivative_method == DERIVATIVE_METHOD_AUTODIFF


def test_rod_derivative_docstrings() -> None:
    """Check argument and result descriptions for rod motion and derivatives.

    Returns:
        None. Reports the function and any undocumented arguments.
    """
    pytest.importorskip("warp")
    from soromox.execution.warp.gvs.planar import dynamics as planar_dynamics
    from soromox.execution.warp.gvs.planar import kinematics as planar_kinematics
    from soromox.execution.warp.recording import planar_cells as recorded_planar_cells
    from soromox.execution.warp.recording import vjp
    from soromox.execution.warp.rod.cells import planar as planar_cells
    from soromox.execution.warp.rod.cells.grid import planar_cell_data
    from soromox.execution.warp.rod.forward_dynamics import jvp as forward_jvp
    from soromox.execution.warp.rod.forward_dynamics import solve
    from soromox.execution.warp.rod.inverse_dynamics import jvp
    from soromox.execution.warp.rod.jets import (
        bindings,
        common,
        inertia,
        prepare_dynamics_jvp,
    )
    from soromox.execution.warp.rod.jets import spatial as spatial_data
    from soromox.execution.warp.rod.jets.cells import planar as planar_cell_jets
    from soromox.execution.warp.rod.jets.cells import spatial as spatial_cell_jets
    from soromox.execution.warp.rod.jets.motion import planar, spatial
    from soromox.execution.warp.rod.jets.points import planar as planar_point_jets
    from soromox.execution.warp.rod.jets.points import spatial as spatial_point_jets
    from soromox.execution.warp.rod.jets.projection import planar as planar_projection
    from soromox.execution.warp.rod.jets.projection import spatial as spatial_projection
    from soromox.execution.warp.rod.jets.samples import (
        planar_cells as planar_sample_jets,
    )
    from soromox.execution.warp.rod.jets.samples import planar_points as planar_samples
    from soromox.execution.warp.rod.jets.samples import spatial as spatial_samples
    from soromox.execution.warp.rod.jets.samples import (
        spatial_cells as spatial_cell_samples,
    )
    from soromox.execution.warp.rod.jets.samples import (
        spatial_points as spatial_point_samples,
    )
    from soromox.execution.warp.rod.points.grid import RodPointGrid, point_strain_data
    from soromox.execution.warp.rod.samples import (
        locations,
    )
    from soromox.execution.warp.rod.samples import (
        planar_cells as planar_cell_samples,
    )

    functions = [
        planar_cell_data,
        planar_sample_jets.PlanarCellSampleJVP.__call__,
        planar_samples.PlanarPointSampleJVP.__call__,
        spatial_samples.SpatialSampleJVPBase.__call__,
        RodPointGrid.__init__,
        point_strain_data,
        prepare_dynamics_jvp,
        forward_jvp.JetAccelerationJVP.__call__,
        forward_jvp.AnalyticalAccelerationJVP.__call__,
        inertia.InertiaActionJVP.__call__,
        jvp.AnalyticalInverseDynamicsJVP.__call__,
        jvp.JetInverseDynamicsJVP.__call__,
        inertia.KineticEnergyJVP.__call__,
        common.DynamicsJVP.__call__,
        vjp.DynamicsVJP.__call__,
    ]
    for module in (
        planar_cells,
        planar_dynamics,
        planar_kinematics,
        recorded_planar_cells,
        locations,
        planar_cell_samples,
        planar_sample_jets,
        spatial_point_samples,
        spatial_point_jets,
        forward_jvp,
        solve,
        common,
        inertia,
        jvp,
        planar,
        planar_cell_jets,
        planar_point_jets,
        planar_samples,
        spatial,
        spatial_cell_jets,
        spatial_samples,
        spatial_cell_samples,
        spatial_data,
        planar_projection,
        spatial_projection,
        bindings,
        vjp,
    ):
        for member in vars(module).values():
            # Warp kernels and device functions wrap the original Python function.
            function = getattr(member, "func", member)
            if inspect.isfunction(function) and function.__module__ == module.__name__:
                functions.append(function)

    for function in functions:
        doc = inspect.getdoc(function) or ""
        assert "Args:" in doc and "Returns:" in doc, function.__qualname__
        for name in inspect.signature(function).parameters:
            if name != "self":
                assert f"\n    {name}:" in doc, (function.__qualname__, name)

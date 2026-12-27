"""Shared model factories for Warp execution-backend tests."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from soromox.execution import ExecutionBackend
from soromox.execution.warp import PlanarGVS
from soromox.systems import (
    GVS,
    PCS,
    FixedBasisStrainParameterization,
    GaussianPulseStrainParameterization,
    GVSSegment,
    IsotropicMaterial,
    JointSpec,
    LinkSpec,
    PCSStructure,
    PlanarPCS,
    PlanarPCSStructure,
    SigmoidStrainParameterization,
    SumStrainParameterization,
)

jax.config.update("jax_enable_x64", True)

ModelFactory = Callable[..., Any]


def _spatial_link(length: float) -> LinkSpec:
    """Create a damped circular link for spatial equivalence tests.

    Args:
        length: Link length in meters.

    Returns:
        Damped spatial link with a circular cross section.
    """

    return LinkSpec.circular(
        length=length,
        radius=0.018,
        density=1040.0,
        reference_strain=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        young_modulus=2.5e5,
        shear_modulus=9.0e4,
        material_damping_coefficient=0.02,
    )


def _planar_link(length: float) -> LinkSpec:
    """Create a damped circular link for planar equivalence tests.

    Args:
        length: Link length in meters.

    Returns:
        Damped planar link with a circular cross section.
    """

    return LinkSpec.circular(
        length=length,
        radius=0.018,
        density=1040.0,
        reference_strain=[0.0, 1.0, 0.0],
        young_modulus=2.5e5,
        shear_modulus=9.0e4,
        material_damping_coefficient=0.02,
    )


@pytest.fixture
def make_gvs_model() -> ModelFactory:
    """Return a factory for shape-generic, general-joint GVS models.

    Returns:
        Callable that constructs fixed or floating GVS models.
    """

    segments = (
        GVSSegment(
            link=_spatial_link(0.12),
            joint=JointSpec.revolute(axis="z", stiffness=[[0.2]], damping=[[0.01]]),
            strain_parameterization=FixedBasisStrainParameterization(
                family="legendre", strain_components=("kappa_y", "sigma_x"), order=1
            ),
            num_gauss_points=5,
        ),
        GVSSegment(
            link=_spatial_link(0.09),
            joint=JointSpec.prismatic(axis="x", stiffness=[[0.3]], damping=[[0.015]]),
            strain_parameterization=FixedBasisStrainParameterization(
                family="monomial",
                strain_components=("kappa_x", "sigma_x", "sigma_z"),
                order=(
                    1,
                    0,
                    0,
                ),
            ),
            num_gauss_points=5,
        ),
    )

    def make(
        backend: ExecutionBackend,
        *,
        floating_base: bool = False,
        fixed_mount: bool = False,
        alternate_orders: bool = False,
        constant_segments: tuple[int, ...] = (),
        strain: str = "linear",
        num_segments: int = 2,
        actuators=None,
    ) -> GVS:
        """Build a GVS model with identical parameters for one backend.

        Args:
            backend: Execution backend for the returned model.
            floating_base: Whether the rod has a free spatial base.
            fixed_mount: Fix the first joint to avoid duplicating a free base motion.
            alternate_orders: Whether to reverse the polynomial orders within each basis.
            constant_segments: Indices of links with order zero on every active row.
            strain: Strain parameterization used to build the model.
            num_segments: Use the first segment alone or both segments.
            actuators: Actuator groups to attach to the model.

        Returns:
            GVS rod with the requested basis, base and actuators.
        """

        model_segments = segments[:num_segments]
        if alternate_orders or constant_segments:
            model_segments = tuple(
                GVSSegment(
                    joint=segment.joint,
                    link=segment.link,
                    strain_parameterization=FixedBasisStrainParameterization(
                        family=segment.strain_parameterization.family,
                        strain_components=segment.strain_parameterization.strain_components,
                        order=0
                        if i in constant_segments
                        else (
                            segment.strain_parameterization.order[::-1]
                            if alternate_orders
                            else segment.strain_parameterization.order
                        ),
                    ),
                    num_gauss_points=segment.num_gauss_points,
                )
                for i, segment in enumerate(model_segments)
            )
        if strain != "linear":
            fields = {
                "sigmoid": SigmoidStrainParameterization(
                    strain_components=("kappa_z",)
                ),
                "gaussian": GaussianPulseStrainParameterization(
                    strain_components=("kappa_y",)
                ),
                "mixed": SumStrainParameterization(
                    FixedBasisStrainParameterization(strain_components=("sigma_x",)),
                    SigmoidStrainParameterization(strain_components=("kappa_z",)),
                    GaussianPulseStrainParameterization(strain_components=("kappa_z",)),
                ),
            }
            model_segments = tuple(
                GVSSegment(
                    joint=segment.joint,
                    link=LinkSpec.circular(
                        length=0.12 if i == 0 else 0.09,
                        radius=0.018,
                        density=1040.0,
                        reference_strain=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                        material=IsotropicMaterial(
                            young_modulus=2.5e5,
                            shear_modulus=9.0e4,
                            material_damping_coefficient=0.02,
                        ),
                    ),
                    strain_parameterization=fields[strain]
                    if i == 0
                    else segment.strain_parameterization,
                    num_gauss_points=segment.num_gauss_points,
                )
                for i, segment in enumerate(model_segments)
            )
        if fixed_mount:
            first = model_segments[0]
            model_segments = (
                GVSSegment(
                    joint=JointSpec.fixed(),
                    link=first.link,
                    strain_parameterization=first.strain_parameterization,
                    num_gauss_points=first.num_gauss_points,
                ),
                *model_segments[1:],
            )
        return GVS.from_segments(
            model_segments,
            **({"actuators": actuators} if actuators is not None else {}),
            floating_base=floating_base,
            base_pose=jnp.asarray(
                [0.0, 2**-0.5, 0.0, 2**-0.5, 0.03, -0.02, 0.01],
                dtype=jnp.float64,
            ),
            gravity=jnp.asarray([0.2, -0.1, -9.81], dtype=jnp.float64),
            scale_rotational_basis_by_length=True,
            backend=backend,
        )

    return make


@pytest.fixture(scope="module")
def make_planar_gvs_model() -> ModelFactory:
    """Build an XY view with an optional coupled tip inertia and unequal quadrature.

    Returns:
        Factory for the two-link planar GVS model.
    """

    def make(
        backend: ExecutionBackend,
        *,
        floating_base=False,
        coupled=False,
        components=("kappa_z", "sigma_x"),
    ) -> PlanarGVS:
        """Combine a variable link, a moving joint and a constant link.

        Args:
            backend: Execution backend of the spatial source.
            floating_base: Whether the state includes a moving base.
            coupled: Include coupled tip inertias and unequal quadrature counts.
            components: Active planar strains in basis order.

        Returns:
            A planar GVS view with a rotated mount.
        """
        segments = [
            GVSSegment(
                link=_spatial_link(length),
                joint=JointSpec.fixed()
                if i == 0
                else JointSpec.revolute(axis="z", stiffness=[[0.2]], damping=[[0.01]]),
                strain_parameterization=FixedBasisStrainParameterization(
                    family="legendre", strain_components=components, order=1 - i
                ),
                num_gauss_points=(7, 5)[i] if coupled else 5,
            )
            for i, length in enumerate((0.25, 0.19))
        ]
        model = GVS.from_segments(
            segments,
            base_pose=jnp.array(
                [0.0, 0.0, jnp.sin(0.63), jnp.cos(0.63), 0.2, 0.4, 0.0]
            ),
            gravity=jnp.array([-0.4, -9.81, 1.5]),
            floating_base=floating_base,
            scale_rotational_basis_by_length=coupled,
            backend=backend,
        )
        if coupled:
            tip = jnp.eye(6).at[2, 4].set(0.2).at[4, 2].set(0.2)
            tip = tip.at[1, 5].set(-0.2).at[5, 1].set(-0.2)
            model = model.update_link_params(
                tip_inertia=jnp.stack((0.01 * tip, 0.02 * tip))
            )
        return PlanarGVS(model)

    return make


@pytest.fixture(scope="module", params=[False, True], ids=["fixed", "floating"])
def planar_gvs_model(request, make_planar_gvs_model):
    """Use the same rotated mount for fixed and floating planar GVS tests.

    Args:
        request: Pytest request selecting the base type.
        make_planar_gvs_model: Factory for the two-link planar GVS model.

    Returns:
        Planar GVS reference with the selected base.
    """
    return make_planar_gvs_model("jax", floating_base=request.param)


@pytest.fixture(
    scope="module", params=[1, 2], ids=["coupled-single", "standard-multiple"]
)
def planar_gvs_dynamics_case(request, planar_gvs_model, make_planar_gvs_model):
    """Pair the coupled inertia case with a single direction and the standard case with
    two.

    Args:
        request: Pytest request selecting the direction count.
        planar_gvs_model: Planar GVS view of the source rod.
        make_planar_gvs_model: Factory for the two-link planar GVS model.

    Returns:
        The rod and the number of directions per state.
    """
    model = planar_gvs_model
    if request.param == 1:
        model = make_planar_gvs_model(
            "jax",
            floating_base=planar_gvs_model.floating_base,
            coupled=True,
            components=("kappa_z", "sigma_x", "sigma_y"),
        )
    return model, request.param


@pytest.fixture
def make_pcs_model() -> ModelFactory:
    """Return a factory for spatial PCS models.

    Returns:
        Callable that constructs spatial PCS models.
    """

    links = (_spatial_link(0.12), _spatial_link(0.09))
    selector = ("kappa_x", "kappa_z", "sigma_x", "sigma_z")

    def make(backend: ExecutionBackend, *, num_gauss_points: int = 5) -> PCS:
        """Build a spatial PCS model with identical parameters for one backend.

        Args:
            backend: Execution backend for the returned model.
            num_gauss_points: Quadrature points per segment.

        Returns:
            Spatial PCS model with the requested quadrature.
        """

        return PCS.from_links(
            links,
            base_pose=jnp.asarray(
                [0.0, 2**-0.5, 0.0, 2**-0.5, 0.03, -0.02, 0.01],
                dtype=jnp.float64,
            ),
            gravity=jnp.asarray([0.2, -0.1, -9.81], dtype=jnp.float64),
            structure=PCSStructure(
                num_gauss_points=num_gauss_points,
                strain_components=selector,
                scale_rotational_basis_by_length=True,
            ),
            backend=backend,
        )

    return make


@pytest.fixture
def make_planar_pcs_model() -> ModelFactory:
    """Return a factory for planar PCS models.

    Returns:
        Callable that constructs planar PCS models.
    """

    links = (_planar_link(0.12), _planar_link(0.09))
    selector = ("kappa_z", "sigma_y")

    def make(backend: ExecutionBackend, *, num_gauss_points: int = 5) -> PlanarPCS:
        """Build a planar PCS model with identical parameters for one backend.

        Args:
            backend: Execution backend for the returned model.
            num_gauss_points: Quadrature points per segment.

        Returns:
            Planar PCS model with the requested quadrature.
        """

        return PlanarPCS.from_links(
            links,
            base_pose=jnp.asarray([0.73, 0.03, -0.02], dtype=jnp.float64),
            gravity=jnp.asarray([0.2, -9.81], dtype=jnp.float64),
            structure=PlanarPCSStructure(
                num_gauss_points=num_gauss_points,
                strain_components=selector,
                scale_rotational_basis_by_length=True,
            ),
            backend=backend,
        )

    return make


@pytest.fixture
def state_batch() -> Callable[[Any], tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]]:
    """Return deterministic nonzero configurations, velocities, and states.

    Returns:
        Callable that builds a pair of nonzero states for a model.
    """

    def make(model: Any) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Construct two independent environments for ``model``.

        Args:
            model: Model supplying geometry, dimensions and physical parameters.

        Returns:
            Arrays of configurations, velocities and concatenated states.
        """

        q = jnp.stack(
            (
                jnp.linspace(-0.018, 0.025, model.num_internal_dofs, dtype=jnp.float64),
                jnp.linspace(0.012, -0.016, model.num_internal_dofs, dtype=jnp.float64),
            )
        )
        v = jnp.stack((0.35 * q[0], -0.45 * q[1]))
        return q, v, jnp.concatenate((q, v), axis=1)

    return make


@pytest.fixture
def make_rod_model(
    make_planar_pcs_model, make_pcs_model, make_planar_gvs_model, make_gvs_model
):
    """Construct a JAX reference rod with the requested geometry and base.

    Args:
        make_planar_pcs_model: Planar PCS factory.
        make_pcs_model: Spatial PCS factory.
        make_planar_gvs_model: Factory for the two-link planar GVS model.
        make_gvs_model: Spatial GVS factory.

    Returns:
        Reference rod factory for all four families.
    """

    def make(family, *, floating_base=False, fixed_mount=False, constant_segments=()):
        """Build the reference for one rod family.

        Args:
            family: Rod family or the spatial sigmoid strain case.
            floating_base: Whether the state includes a moving base.
            fixed_mount: Fix the first joint of the spatial GVS model.
            constant_segments: Spatial GVS links with constant strain.

        Returns:
            A rod configured for JAX evaluation.
        """
        if family == "planar_gvs":
            return make_planar_gvs_model("jax", floating_base=floating_base)
        if family in ("gvs", "sigmoid"):
            return make_gvs_model(
                "jax",
                floating_base=floating_base,
                fixed_mount=fixed_mount,
                strain="sigmoid" if family == "sigmoid" else "linear",
                constant_segments=constant_segments,
            )
        factory = {"planar_pcs": make_planar_pcs_model, "pcs": make_pcs_model}[family]
        model = factory("jax")
        return type(model)(model.params, floating_base=True) if floating_base else model

    return make


_FIXED_BASIS_RODS = (
    "planar_pcs",
    "planar_pcs_floating",
    "pcs",
    "pcs_floating",
    "gvs",
    "gvs_floating",
)


def _jvp_model(case, make_rod_model):
    """Fix the first GVS joint when a floating base already supplies its motion.

    Args:
        case: Family name with an optional floating suffix.
        make_rod_model: Reference rod factory for all four families.

    Returns:
        A reference rod with the requested base.
    """
    floating = case.endswith("_floating")
    return make_rod_model(
        case.removesuffix("_floating"), floating_base=floating, fixed_mount=floating
    )


@pytest.fixture(params=[*_FIXED_BASIS_RODS, "planar_gvs", "planar_gvs_floating"])
def analytical_rod(request, make_rod_model):
    """Select a rod with analytical inverse dynamics derivatives.

    Args:
        request: Pytest request with the rod family and base type.
        make_rod_model: Reference rod factory for all four families.

    Returns:
        A rod with the requested geometry and base.
    """
    return _jvp_model(request.param, make_rod_model)


@pytest.fixture(params=_FIXED_BASIS_RODS)
def fixed_basis_rod(request, make_rod_model):
    """Select a rod that supports recording.

    Args:
        request: Pytest request with the rod family and base type.
        make_rod_model: Reference rod factory for all four families.

    Returns:
        A fixed basis rod with a fixed or floating base.
    """
    return _jvp_model(request.param, make_rod_model)


@pytest.fixture(params=[*_FIXED_BASIS_RODS, "sigmoid"])
def rod_jvp_case(request, make_rod_model):
    """Pair zero, small and ordinary rotations with three directions per state.

    Args:
        request: Pytest request with the rod family and base type.
        make_rod_model: Reference rod factory for all four families.

    Returns:
        The rod, a batch of configurations, velocities and accelerations, and their
        direction arrays.
    """
    family = request.param
    model = _jvp_model(family, make_rod_model)
    rng = np.random.default_rng(23)
    nq, n = model.num_coordinates, model.num_velocities
    scales = np.array([0.0, 1e-7, 0.3])[:, None]
    q = rng.normal(size=(3, nq)) * scales
    v, a = rng.normal(size=(2, 3, n))
    if model.floating_base and not model.is_planar:
        q[:, :4] = [1.0, 0.0, 0.0, 0.0] + q[:, :4]
        q[:, :4] /= np.linalg.norm(q[:, :4], axis=1, keepdims=True)
    if family == "sigmoid":
        # A flat sigmoid makes its width and center locally unobservable.
        q[:, 1:4] += [1.0, 7.0, 0.5]
    dq = rng.normal(size=(9, nq))
    dv, da = rng.normal(size=(2, 9, n))
    dq[::3], dv[::3], da[::3] = 0.0, 0.0, 0.0
    dv[1::3], da[1::3] = 0.0, 0.0
    return model, (q, v, a), (dq, dv, da)


@pytest.fixture(scope="module", params=["cpu", "cuda:0"])
def native_warp_device(request):
    """Exercise native Warp arrays on each available device.

    Args:
        request: Pytest fixture request containing the device alias.

    Returns:
        The requested Warp device when available.
    """
    wp = pytest.importorskip("warp")
    if request.param.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("Native Warp CUDA validation requires a CUDA device.")
    return wp.get_device(request.param)


@pytest.fixture
def native_gvs_device(native_warp_device):
    """Restore the default device and clear compiled GVS references after each case.

    Args:
        native_warp_device: Warp device selected by the CPU or CUDA fixture.

    Yields:
        The active device for the duration of the test.
    """
    wp = pytest.importorskip("warp")
    try:
        with wp.ScopedDevice(native_warp_device):
            yield native_warp_device
    finally:
        # Each topology compiles a large reference; bound retained XLA memory.
        jax.clear_caches()

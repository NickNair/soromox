"""Material Jacobians of the native Warp rod operators."""

import jax.numpy as jnp
import numpy as np
import pytest
import warp as wp

from soromox.execution.warp import (
    MaterialOperators,
    RodDesignParameters,
    RodDesignParametersBatch,
    WarpEvaluator,
)

from .gvs.test_parameters import make_design_model


def _design(model, device):
    """Create an independent physical design.

    Args:
        model: Rod topology.
        device: Warp test device.

    Returns:
        Parameters including a zero viscosity to test that derivative at zero.
    """
    return RodDesignParameters(
        model,
        device=device,
        young_modulus=2.5e5,
        shear_modulus=9e4,
        material_damping=0.0,
    )


@pytest.mark.parametrize(
    "family",
    [
        "planar_pcs",
        "planar_gvs",
        "floating_planar_gvs",
        "pcs",
        "gvs",
        "floating_planar",
        "floating_gvs",
        "circular_hollow",
        "elliptical_hollow",
        "full",
    ],
)
def test_material_columns(request, family, native_warp_device):
    """Check every field and segment against general Warp Jets.

    Args:
        request: Access to model fixtures.
        family: Rod and base topology.
        native_warp_device: CPU or CUDA.

    Returns:
        None. Compares shared, independent and edited designs.
    """
    device = native_warp_device
    if family == "full":
        model = make_design_model("circular", True)
        model = model.update_link_params(
            sectional_inertia=jnp.asarray(model.inner_mass_matrices),
            tip_inertia=jnp.tile(jnp.eye(6) * 0.01, (model.num_segments, 1, 1)),
        )
    elif family.endswith("_hollow"):
        model = make_design_model(family, False)
    elif family == "floating_planar":
        planar = request.getfixturevalue("make_planar_pcs_model")("jax")
        model = type(planar)(planar.params, floating_base=True)
        model = model.update_link_params(
            tip_inertia=jnp.tile(jnp.eye(3) * 0.001, (2, 1, 1))
        )
    elif family == "floating_planar_gvs":
        model = request.getfixturevalue("make_planar_gvs_model")(
            "jax", floating_base=True
        )
    elif family == "floating_gvs":
        model = request.getfixturevalue("make_gvs_model")(
            "jax", floating_base=True, fixed_mount=True
        )
    else:
        model = request.getfixturevalue(f"make_{family}_model")("jax")
    a, b = _design(model, device), _design(model, device)
    batch = RodDesignParametersBatch([a, b, a])
    dyn = WarpEvaluator(
        model, batch_size=3, device=device, design_parameters=batch
    ).dynamics()
    plan = dyn.prepare_material_jacobian()
    push = dyn.prepare_jvp()
    rng = np.random.default_rng(74)
    positions = rng.normal(size=(3, model.num_coordinates)) * 0.08
    if family == "floating_gvs":
        positions[:, :4] = [0.0, 0.0, 0.0, 1.0]
    q = wp.array(positions, dtype=wp.float64, device=device)
    v = wp.array(
        rng.normal(size=(3, model.num_velocities)), dtype=wp.float64, device=device
    )
    dq, dv = wp.zeros_like(q), wp.zeros_like(v)
    for step in range(2):
        if step:
            b.length = wp.full_like(b.length, 0.18)
            a.material_damping.fill_(0.02)
            a.density.fill_(850.0)
            v.fill_(0.03)
        values, jac = plan(q, v)
        assert isinstance(values, MaterialOperators)
        assert isinstance(jac, MaterialOperators)
        for i, key in enumerate(
            ("density", "young_modulus", "shear_modulus", "material_damping")
        ):
            for s, seed in enumerate(np.eye(a.segments)):
                column = i * a.segments + s
                x = wp.array(seed, dtype=wp.float64, device=device)
                directions = {
                    p: {
                        key: x,
                        "cross_section_coefficients": wp.zeros_like(
                            p.cross_section_coefficients, requires_grad=False
                        ),
                    }
                    for p in batch.unique
                }
                rows = batch.jvp(directions)
                primal, tangent = push(q, v, dq=dq, dv=dv, parameters=rows)
                for name in ("inertia", "bias", "gravity"):
                    np.testing.assert_allclose(
                        getattr(values, name).numpy(),
                        getattr(primal, name).numpy(),
                        rtol=1e-10,
                        atol=1e-11,
                    )
                    np.testing.assert_allclose(
                        getattr(jac, name).numpy()[:, column],
                        getattr(tangent, name).numpy(),
                        rtol=1e-10,
                        atol=1e-11,
                    )
                for name in ("stiffness", "damping"):
                    expected = np.stack([getattr(row, name).numpy() for row in rows])
                    np.testing.assert_allclose(
                        getattr(values, name).numpy(),
                        expected["value"],
                        rtol=1e-10,
                        atol=1e-11,
                    )
                    np.testing.assert_allclose(
                        getattr(jac, name).numpy()[:, column],
                        expected["grad"][..., 0],
                        rtol=1e-10,
                        atol=1e-11,
                    )
    with wp.Tape(), pytest.raises(RuntimeError, match="tape"):
        plan(q, v)
    with pytest.raises(ValueError, match="design_parameters"):
        WarpEvaluator(model, device=device).dynamics().prepare_material_jacobian()
    a.density.fill_(-1.0)
    with pytest.raises(ValueError, match="density"):
        plan(q, v)


def test_heterogeneous_material_columns(
    make_planar_pcs_model, make_gvs_model, native_warp_device
):
    """Verify the order and dimensions of outputs from different topologies.

    Args:
        make_planar_pcs_model: Planar model factory.
        make_gvs_model: Spatial model factory.
        native_warp_device: CPU or CUDA.

    Returns:
        None. Checks independent segment and coordinate counts.
    """
    device = native_warp_device
    models = [make_planar_pcs_model("jax"), make_gvs_model("jax", num_segments=1)]
    designs = [_design(m, device) for m in models]
    dyn = WarpEvaluator.from_models(
        models, device=device, design_parameters=designs
    ).dynamics()
    plan = dyn.prepare_material_jacobian()
    q = [
        wp.full((1, m.num_coordinates), 0.04, dtype=wp.float64, device=device)
        for m in models
    ]
    v = [
        wp.full((1, m.num_velocities), 0.01, dtype=wp.float64, device=device)
        for m in models
    ]
    values, columns = plan(q, v)
    for m, d, y, j in zip(models, designs, values, columns, strict=True):
        assert y.bias.shape == (1, m.num_velocities)
        assert j.gravity.shape == (1, 4 * d.segments, m.num_velocities)
        assert np.linalg.norm(j.inertia.numpy()) > 0

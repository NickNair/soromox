# GVS (Geometric Variable Strain)

3D continuum soft robots with fixed and configuration-dependent strain parameterizations.

## Overview

`GVS` extends the PCS approach by letting each segment declare its own link,
joint, strain parameterization, and quadrature resolution. For ordinary use, construct from
segment specs with `GVS.from_segments(...)`. The factory splits those specs into
`GVSStructure`, which stores only static choices, and `GVSParams`, which stores
dynamic parameters under `segments[i].joint`, `segments[i].link`, and
`segments[i].strain_parameterization`. The explicit `GVS(params=..., structure=...)`
constructor remains available for advanced optimization and
system-identification workflows.

## Quick Start

The shared link, cross-section, material, and joint model is described in
[Continuum Robot Components](../continuum-components.md). For full immutable
replacement and optimization workflows, see
[Parameters, Updates, and Optimization](../../../user-guide/parameters-and-optimization.md).

```python
import jax.numpy as jnp
from soromox.systems import (
    GVS,
    GVSSegment,
    JointSpec,
    LinearProfile,
    LinkSpec,
    FixedBasisStrainParameterization,
)

segment = GVSSegment(
    link=LinkSpec.rectangular(
        length=0.3,
        height=LinearProfile(base=0.03, tip=0.02),
        width=0.025,
        density=1000.0,
        young_modulus=1e6,
        shear_modulus=3.45e5,
        material_damping_coefficient=1e4,
        reference_strain=[0, 0, 0, 1, 0, 0],
    ),
    joint=JointSpec.revolute(
        axis="z",
        stiffness=jnp.array([[0.3]]),
        damping=jnp.array([[0.02]]),
    ),
    strain_parameterization=FixedBasisStrainParameterization(
        family="legendre",
        strain_components=("kappa_y", "sigma_x"),
        order=1,
    ),
    num_gauss_points=5,
)

robot = GVS.from_segments(
    [segment],
    max_dof=4,
)
q = jnp.zeros(robot.num_coordinates)
tip_transform = robot.forward_kinematics(q, s=robot.segment_end_positions[-1])
```

`GVS.from_segments(...)` creates typed `GVSParams` and `GVSStructure`
internally, so `robot.params` can be optimized or partially replaced later.
Static structure contains no copied material constants, lengths, joint
matrices, or reference strains. For workflows that need the split without
constructing a robot, use `GVS.params_from_segments(...)`.

## Segment Specs

- `LinkSpec`: shared construction input for link geometry, reference strain, material properties or explicit generalized matrices, and length.
- `JointSpec`: shared construction input for joint type, kinematic choices, stiffness, and damping. Matrices belong to `params.segments[i].joint`.
- `FixedBasisStrainParameterization`: fixed basis family, ordered components, and orders.
- `SigmoidStrainParameterization`: configuration-dependent amplitude, slope, and center.
- `GaussianPulseStrainParameterization`: configuration-dependent amplitude, width, and center.
- `SumStrainParameterization`: composition of parameterizations; its strain Jacobian depends on configuration when any child has configuration-dependent shape coordinates.
- `GVSSegment`: combines one link, one preceding joint, one strain parameterization, and `num_gauss_points`; arguments are keyword-only.

The sigmoid follows Equation (45) in
[Mathew et al. (2025, Section 4)](https://doi.org/10.1177/02783649241262333).
Their Gaussian pulse in Equation (44) has a center prescribed by time.
In SoRoMoX, the center of both profiles is a coordinate in `q`, as are the
sigmoid slope and Gaussian width. With
`FixedBasisStrainParameterization(family="gaussian")`, the centers and
widths are fixed and only the expansion coefficients belong to `q`.

## Basis And Joint Names

Basis names are lower-case strings: `monomial`, `legendre`, `chebyshev`, `fourier`, `gaussian`, and `imq`.

Joint names are lower-case strings: `fixed`, `revolute`, `prismatic`, `helical`, `cylindrical`, `planar`, `spherical`, and `free`.

For each link, pass [`strain_components`](../continuum-components.md#selecting-strain-components)
to the fixed basis, sigmoid, or Gaussian pulse. Choose a subset in canonical order: `kappa_x`, `kappa_y`, `kappa_z`, `sigma_x`, `sigma_y`, and `sigma_z`.

## Runtime Arrays

GVS prepares runtime arrays from the canonical segment parameters:

- `segment_lengths`, `segment_end_positions`
- `num_gauss_points`, `num_integration_points`
- `integration_points`, `integration_weights`
- `dofs_per_segment`, `num_internal_dofs`, `num_padded_dofs`, `active_dof_map`
- `B_joint`; cached `B_Xs`, `B_Z1`, `B_Z2` apply to fixed-basis models
- `xi_ref_joint`, `xi_ref_Xs`, `xi_ref_Z1`, `xi_ref_Z2`
- `mass_matrices` at the integration points
- `sectional_elastic` and `sectional_viscous` at the interior Gauss points
- physical materials under `params.segments[i].link.material`, or constant generalized matrices for fixed-basis links
- canonical `params.segments[i].joint.stiffness` and `.damping`

## Immutable updates

Use `update_link_params` or `update_joint_params` to supply one value per
segment, with matrices in active coordinates. To change a single segment,
replace its entry in `robot.params.segments`.

```python
segment_params = robot.params.segments[0]
replacement = segment_params.replace(
    link=segment_params.link.replace(density=1.05 * segment_params.link.density),
    joint=segment_params.joint.replace(damping=1.2 * segment_params.joint.damping),
)
new_params = robot.params.replace(segments=(replacement, *robot.params.segments[1:]))
updated = robot.with_params(new_params)
```

`with_params` returns a new model and refreshes the quantities that depend
on the design. When differentiating a rollout, call it inside the loss
function before the time loop so gradients include the new geometry and
material.

For repeated updates with the same layout, create
`update = robot.make_parameter_updater()` once and call `update(new_params)`
for each design. The compiled updater skips numerical input checks.
Use `robot.with_params(new_params)` to validate a design.

## Configuration-dependent strain and materials

A parameterization evaluates a six-component strain increment
`increment(s_normalized, q_link)`; the link reference strain is added by GVS.
Here `s_normalized` is the local backbone coordinate divided by link length.
`coordinate_names` gives the order of link coordinates. Each segment contributes
joint coordinates followed by link coordinates. Within a sum, the coordinate
blocks follow the order of the constituent parameterizations.

For a configuration-dependent link, supply a physical material:

```python
from soromox.systems import IsotropicMaterial, SigmoidStrainParameterization

segment = GVSSegment(
    joint=JointSpec.fixed(),
    link=LinkSpec.circular(
        length=0.3, radius=0.02, density=1000.0,
        reference_strain=[0, 0, 0, 1, 0, 0],
        material=IsotropicMaterial(young_modulus=2000.0, shear_modulus=1000.0),
    ),
    strain_parameterization=SigmoidStrainParameterization(
        strain_components=("kappa_y", "kappa_z"),
    ),
    num_gauss_points=9,
)
```

GVS evaluates the material at the Gauss points when you build or update
the robot. JAX and Warp reuse these values throughout a rollout. With a
fixed basis, GVS can also precompute generalized stiffness and damping.
For the sigmoid field above, the strain Jacobian changes with `q`, so GVS
projects the stresses at each step.

To change one link's material, replace `params.segments[i].link.material`
and [update the model](#immutable-updates). Use `SectionalLinearMaterial`
for coupled sectional stiffness and damping. Links with a fixed basis can
also take explicit generalized `stiffness` and `damping` matrices.

`CoordinateImpedance` is optional for an additional coordinate spring or damper,
including a nonzero rest configuration or coupling across segments. Its forces
add to the material response; passing the existing stiffness again would
count it twice. See [coordinate forces](../../actuation/generalized-coordinate.md).

## Backends and derivatives

Built-in parameterizations and their sums support JAX and native Warp. JAX also
supports custom `StrainParameterization` subclasses; Warp requires a native
implementation. Configuration-dependent straight-span relative kinematics uses
JAX.

Ordinary built-in dynamics uses analytical strain-motion formulas. JAX
transformations use autodiff by default; enable `custom_jvp_mode(True)` before
tracing to select the analytical derivative rules. See
[Differentiation](../../../user-guide/differentiation.md) and the
[native Warp API](../../execution/warp/gvs.md) for directional and recorded derivatives.

For `GVS`, `inertia_solver="auto"` uses spatial elimination for JAX CPU forward
dynamics and a dense solve on GPU or with explicit Warp. Subclasses such as
`Helicoidal` default to dense solves on every device. Subclasses that inherit
the GVS inertia and forward dynamics equations can request `"spatial"` with
JAX on CPU or GPU. Both solvers support analytical derivatives.
[JAX inertia assembly](../../execution/configuration.md) controls dense
inertial-term queries independently of this solve.

## When To Use GVS vs PCS

| Use GVS when... | Use PCS when... |
|-----------------|-----------------|
| Complex deformation patterns need higher-order basis functions | Piecewise constant strain is sufficient |
| Segment joints differ or include hybrid soft-rigid structure | The robot is a standard serial continuum chain |
| You are comparing strain parametrizations | Runtime simplicity is the priority |

## API Reference

::: soromox.systems.gvs.core.GVS
    options:
      show_root_heading: true
      show_source: false
      heading_level: 3
      group_by_category: true
      docstring_section_style: table
      members_order: source

::: soromox.systems.gvs.specs.GVSSegment
    options:
      show_root_heading: true
      show_source: false
      heading_level: 3

::: soromox.systems.components.links.LinkSpec
    options:
      show_root_heading: true
      show_source: false
      heading_level: 3

::: soromox.systems.components.joints.JointSpec
    options:
      show_root_heading: true
      show_source: false
      heading_level: 3

## References

Key literature on the geometric variable-strain formulation and its applications:

- Renda, F., Armanini, C., Lebastard, V., Candelier, F., & Boyer, F. (2020). A geometric variable-strain approach for static modeling of soft manipulators with tendon and fluidic actuation. *IEEE Robotics and Automation Letters*, 5(3), 4006-4013.
- Mathew, A. T., Hmida, I. B., Armanini, C., Boyer, F., & Renda, F. (2022). Sorosim: A MATLAB toolbox for hybrid rigid-soft robots based on the geometric variable-strain approach. *IEEE Robotics & Automation Magazine*, 30(3), 106-122.
- Boyer, F., Lebastard, V., Candelier, F., & Renda, F. (2020). Dynamics of continuum and soft robots: A strain parameterization based approach. *IEEE Transactions on Robotics*, 37(3), 847-863.

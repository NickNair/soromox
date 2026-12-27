# Warp Integration

Use `WarpEvaluator` to evaluate planar and spatial PCS and GVS on Warp
arrays. For simulations with the usual SoRoMoX interface, see
[execution devices and backends](../../../user-guide/execution-devices-and-backends.md).

## Evaluate a rod

Choose the model geometry when creating the evaluator. For GVS, pass the
spatial model directly or wrap it in `soromox.execution.warp.PlanarGVS`
for an XY mount, planar joints and a fixed basis using `kappa_z`, `sigma_x`
or `sigma_y`. Both use the same internal coordinate order.

| Geometry | PCS input | GVS input | Base entries in `q` | Base entries in `v` |
| --- | --- | --- | --- | --- |
| Planar (SE(2)) | `PlanarPCS` | `PlanarGVS(model)` | 3 (angle, x, y) | 3 |
| Spatial (SE(3)) | `PCS` | `GVS` | 7 (quaternion, position) | 6 |

Create each operation once. Pass configuration `q` and velocity `v` as
contiguous FP64 Warp arrays on the same device, with one row per world.
For a floating base, prepend the base entries above to the internal
coordinates and velocities.

```python
from soromox.execution.warp import WarpEvaluator

rod = WarpEvaluator(model, device=q.device)
dynamics = rod.dynamics()
kinematics = rod.kinematics(material_points=[0.0, float(model.length)])
terms = dynamics.evaluate(q, v)
samples = kinematics.evaluate(q)
```

`terms` contains inertia, velocity bias and gravity. Pass `outputs=terms` to
reuse storage outside a tape. All four model types support Jets and analytical
JVPs of inverse dynamics and acceleration. `samples` contains base and tip
poses and their inertial Jacobians. Planar GVS poses contain principal yaw
in radians followed by x and y in metres.
Design parameters and recording are available for both PCS models and spatial GVS.

Use `model.num_internal_dofs` for joint and strain coordinates. Size the
inertia matrix and generalized forces using `model.num_velocities`, which
includes any base motion. For direct kernel launches, express gravity in
mount axes for a fixed base and world axes for a floating base.

## Vary geometry and material

Bind a design to the evaluator to use the same physical inputs across
operations. Each evaluation reads the current arrays. Material points are
reference distances in meters and follow their segment as lengths change.

```python
from soromox.execution.warp import RodDesignParameters

design = RodDesignParameters(
    model, young_modulus=2.5e5, shear_modulus=9e4,
    material_damping=0.02, device=q.device,
)
rod = WarpEvaluator(model, device=q.device, design_parameters=design)
dynamics = rod.dynamics()
kinematics = rod.kinematics(material_points=[0.0, float(model.length)])
material = rod.material_response()
design.density.fill_(1050.0)
terms = dynamics.evaluate(q, v)
energy, force, damping = material.evaluate(q_internal)
```

Pass only internal coordinates to the material response. Link properties
can be scalars or per segment. Joint properties stay fixed.

## Differentiate an evaluation

### Follow a change in state or design

Use a Jacobian-vector product (JVP) to find the effect of a specific change.
Call `jvp` outside a tape and prefix each input name with `d` for its
direction. Omitted directions are zero.

For example, to increase every segment’s density by 1% at fixed state,
pass the density change through `dparameters`.

```python
import warp as wp

drho = wp.full_like(design.density, 10.5)
terms, dterms = dynamics.jvp(q, v, dparameters={"density": drho})
```

`dterms.inertia` gives the combined effect on the mass matrix. Add `dq` and
`dv` to vary the state in the same call. Use `include_inertia=False` for
bias and gravity alone.

```python
terms, dterms = dynamics.jvp(q, v, dq=dq, dv=dv, dparameters={"density": drho})
samples, dsamples = kinematics.jvp(q, dq=dq)
response, dresponse = material.jvp(q_internal, dq=dq_internal)
```

For kinematics, use fixed material points and the default pose and Jacobian
outputs. The material response JVP includes forces that depend on strain.

### Differentiate each segment’s material properties

To see how each segment contributes separately, compute the full material
Jacobian at fixed state and geometry. The first block gives one mass matrix
derivative per segment with respect to its density.

```python
material_jacobian = dynamics.prepare_material_jacobian()
values, derivatives = material_jacobian(q, v)
dM_drho = derivatives.inertia[:, :design.segments]
```

Both results contain inertia, bias, gravity and the constant internal
stiffness and damping matrices. For `S` segments, the derivatives have
`4 * S` columns after the world axis. Each block follows segment order,
first for density, then Young’s modulus, shear modulus and material damping.

### Differentiate a loss

For state gradients, call `dynamics.vjp(q, v, gravity=gravity_seed)` or
reuse `dynamics.prepare_vjp()`. Use a Warp tape for design gradients or
a loss involving several operations. Enable gradients on the state inputs
you want to differentiate. Evaluation records automatically on the tape.

```python
with wp.Tape() as tape:
    terms = dynamics.evaluate(q, v)

tape.backward(grads={terms.gravity: gravity_seed})
q_grad, length_grad = q.grad, design.length.grad
```

## Differentiate products and solves

When you need the product `M x`, you can skip forming the matrix derivative.
Supply `x` per state and optionally `dx` per direction.

```python
apply = dynamics.prepare_inertia_action_jvp()
Mx, dMx = apply(q, x, dq=dq, dx=dx)
```

The derivative is `(dM) x + M dx`. Omit `dx` to hold `x` fixed.
For kinetic energy, use the velocity as the vector.

```python
energy = dynamics.prepare_kinetic_energy_jvp()
T, dT = energy(q, v, dq=dq, dv=dv)
```

To solve for acceleration, supply actuation plus external force minus passive
force as `force`, and its total derivative as `dforce`. The mass matrix must
be positive definite.

```python
solve = dynamics.prepare_acceleration_jvp()
a, da = solve(q, v, dq=dq, dv=dv, applied_force=force, dapplied_force=dforce)

inverse = dynamics.prepare_inverse_dynamics_jvp()
force, dforce = inverse(q, v, a, dq=dq, dv=dv, da=da)
```

Both calls include bias and gravity. The inverse dynamics JVP returns the
inertial effort `M a + bias + gravity` and its directional derivative. To
match `model.inverse_dynamics`, supply the passive effort as `passive_force`
and its derivative as `dpassive_force`. Each omitted term contributes zero.
Products, energies, accelerations and forces have one value per state and
one derivative per direction.

The inverse dynamics and acceleration JVPs default to Warp Jets. For a
fixed strain basis and fixed physical parameters, pass
`derivative_method="analytical"` to `prepare_inverse_dynamics_jvp` or
`prepare_acceleration_jvp` on an evaluator without a bound design.
This works with fixed and floating bases. For a floating spatial base,
include all four quaternion components in `dq`.

For PlanarPCS and spatial PCS, strain is constant along each segment. The
analytical JVP evaluates each quadrature point directly from the motion at
the segment entrance. Only the segment tips propagate motion to the next
segment. GVS integrates strain in order through the cells of each segment.
Both approaches share the state calculations across all requested directions.

For GVS cell grids, pass `PlanarCellOperands` or `SpatialCellOperands` to
`prepare_inertial_force_and_jvp`. Both support fixed and floating bases
and sparse or dense strain bases. For a single link with a dense basis,
use `from_samples()` with the reference strain and basis at both Gauss
nodes of each cell and the weighted inertia at its exit.

Reuse a single `WarpEvaluator` for operations on the same model. Forward
dynamics and analytical JVPs share the PCS quadrature points or GVS cell
grid. Jets use the same traversal. Planar rods use
SE(2) throughout. Spatial rods use SE(3). Sampling includes the complete
interval to the tip, even when the dynamics sweep ends at the last mass.
Each operation owns its output buffers and workspace. Prepare separate
operations for concurrent calls.

## Batch worlds and directions

Pass a single design to share it across worlds, or one design per world.
A tape sums gradients for shared designs. For different models, use
`WarpEvaluator.from_models(models, design_parameters=designs)` with one
state array per model.

For `E` worlds and `D` directions, group the `E * D` seed rows by world.
For independent designs, each direction maps design objects to fields.
Here two worlds each have a length and a density direction.

```python
rods = WarpEvaluator(model, batch_size=2, device=q.device, design_parameters=[first, second])
push = rods.dynamics().prepare_jvp(directions=2)
dparameters = [
    {d: {"length": d.length} for d in (first, second)},
    {d: {"density": d.density} for d in (first, second)},
]
terms, dterms = push(q_batch, v_batch, dparameters=dparameters)
```

Use `directions=` for the number of directions and `dparameters=` for
their seeds. A material Jacobian always gives one set of columns per
world, even when several worlds share a design.

## Reuse prepared calls

Prepared JVPs and material Jacobians overwrite their outputs on each call.
Copy values you need to keep. An acceleration JVP rejects inputs that overlap
its output buffers. For example, use `wp.clone(a)` to pass the previous
acceleration as `dv`. Prepare one callable per concurrent evaluation.

To share the same physical inputs across operations, prepare the design once.
Pass the resulting operands through `parameters=` on each operation.

```python
push_design = design.prepare_jvp()
parameters = push_design(dparameters={"density": drho})
terms, dterms = dynamics.jvp(q, v, parameters=parameters)
```

Use `design.prepare_evaluation()` for ordinary values. For CUDA graph
capture, prepare the physical operands and warm up the operation with
those buffers before capture. Keep the prepared call and its bindings alive.
Refresh the same buffers before replay. Use a separate call for a different
set of buffers. A `None` entry in a design batch uses that rod’s defaults.
Evaluate full material Jacobians outside capture.

## API reference

::: soromox.execution.warp.gvs.planar.PlanarGVS
    options:
      heading_level: 3
      show_root_full_path: false
      members: false

::: soromox.execution.warp.evaluator
    options:
      show_root_heading: false
      heading_level: 3
      members: [WarpEvaluator, DynamicsEvaluator, KinematicsEvaluator]

::: soromox.execution.warp.outputs
    options:
      show_root_heading: false
      heading_level: 3
      members: [DynamicsTerms, Kinematics, MaterialOperators]

::: soromox.execution.warp.design.parameters
    options:
      show_root_heading: false
      heading_level: 3
      members: [RodDesignParameters, RodDesignParametersBatch, PreparedRodParameters]

::: soromox.execution.warp.design.material.MaterialResponseEvaluator
    options:
      heading_level: 3
      show_root_full_path: false

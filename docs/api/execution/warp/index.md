# Warp Integration

Use `WarpEvaluator` to evaluate PlanarPCS, PCS and GVS directly on Warp
arrays. For simulations with the usual SoRoMoX interface, see
[execution devices and backends](../../../user-guide/execution-devices-and-backends.md).

## Evaluate a rod

Create each operation once. Pass configuration `q` and velocity `v` as
contiguous FP64 Warp arrays on the same device, with one row per world.
Include any floating base in the state.

```python
from soromox.execution.warp import WarpEvaluator

rod = WarpEvaluator(model, device=q.device)
dynamics = rod.dynamics()
kinematics = rod.kinematics(material_points=[0.0, float(model.length)])

terms = dynamics.evaluate(q, v)
samples = kinematics.evaluate(q)
```

`terms` contains inertia, velocity bias and gravity. `samples` contains the
base and tip poses and their inertial Jacobians. For repeated evaluations
outside a tape, pass `outputs=terms` or `outputs=samples` to reuse storage.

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
material = rod.material_response()
design.density.fill_(1050.0)
terms = dynamics.evaluate(q, v)
energy, force, damping = material.evaluate(q_internal)
```

Pass only internal coordinates to the material response. Link properties
can be scalars or per segment. Joint properties stay fixed.

## Differentiate an evaluation

### Forward mode

Call `jvp` outside a tape. Prefix each input name with `d` for its direction,
such as `dq` for `q` and `dapplied_force` for `applied_force`. Omitted
directions are zero. Here `dparameters` specifies a 1% increase in density
at fixed state.

```python
import warp as wp

drho = wp.full_like(design.density, 10.5)
terms, dterms = dynamics.jvp(q, v, dparameters={"density": drho})
```

State and physical directions can be combined in one call. For kinematics,
use fixed material points and the default pose and Jacobian outputs.

```python
terms, dterms = dynamics.jvp(q, v, dq=dq, dv=dv, dparameters={"density": drho})
samples, dsamples = kinematics.jvp(q, dq=dq)
response, dresponse = material.jvp(q_internal, dq=dq_internal)
```

Use `include_inertia=False` for bias and gravity alone.

### Reverse mode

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
dynamics = rods.dynamics()
push = dynamics.prepare_jvp(directions=2)
dparameters = [
    {d: {"length": d.length} for d in (first, second)},
    {d: {"density": d.density} for d in (first, second)},
]
terms, dterms = push(q, v, dparameters=dparameters)
```

Use `directions=` to set the number of directions when preparing a call.
Pass the seeds as `dparameters=` on each evaluation, including direct
design calls such as `design.jvp(dparameters={"density": drho})`.

For repeated calls, `prepare_jvp()` reuses buffers for dynamics, kinematics
and material response. To share physical inputs across operations, call
`rod.design_parameters.prepare_jvp()` once, then pass the result of each
directional evaluation as `parameters=` to the operations. Use
`prepare_evaluation()` on the design for ordinary evaluations.

### Differentiate products and solves

When you need the product `M x`, you can skip forming the matrix derivative.
Supply `x` per state and optionally `dx` per direction.

```python
apply = dynamics.prepare_inertia_action_jvp(directions=2)
Mx, dMx = apply(q, x, dq=dq_batch, dx=dx_batch)
```

The derivative is `(dM) x + M dx`. Omit `dx_batch` to hold `x` fixed.
For kinetic energy, use the velocity as the vector.

```python
energy = dynamics.prepare_kinetic_energy_jvp(directions=2)
T, dT = energy(q, v, dq=dq_batch, dv=dv_batch)
```

To solve for acceleration, supply actuation plus external force minus passive
force as `force`, and its total derivative as `dforce`. The mass matrix must
be positive definite.

```python
solve = dynamics.prepare_acceleration_jvp(directions=2)
a, da = solve(q, v, dq=dq_batch, dv=dv_batch, applied_force=force, dapplied_force=dforce)

inverse = dynamics.prepare_inverse_dynamics_jvp(directions=2)
force, dforce = inverse(q, v, a, dq=dq_batch, dv=dv_batch, da=da)
```

Both calls include bias and gravity. The inverse call returns `M a + bias + gravity`.
Supply `passive_force` and `dpassive_force` to include passive effort as in
`model.inverse_dynamics`. Products, energies, accelerations and forces have
one value per state and one derivative per direction.

### Reuse prepared calls

Prepared JVPs overwrite their outputs. Copy any values you need to keep.
Use separate callables for concurrent evaluations. Before CUDA
graph capture, run each operation once with the arrays and seeds you will
use during replay. Prepare physical operands outside capture and supply them
through `parameters=` during capture.

## API reference

::: soromox.execution.warp.evaluator
    options:
      show_root_heading: false
      heading_level: 3
      members: [WarpEvaluator, DynamicsEvaluator, KinematicsEvaluator, DynamicsTerms, Kinematics]

::: soromox.execution.warp.design.parameters
    options:
      show_root_heading: false
      heading_level: 3
      members: [RodDesignParameters, RodDesignParametersBatch, PreparedRodParameters]

::: soromox.execution.warp.design.material.MaterialResponseEvaluator
    options:
      heading_level: 3
      show_root_full_path: false

# Warp Integration

Use `WarpEvaluator` to evaluate PlanarPCS, PCS and GVS directly on Warp
arrays. For simulations with the usual SoRoMoX interface, see
[execution devices and backends](../../../user-guide/execution-devices-and-backends.md).

## Evaluate a rod

Prepare the operations and allocate their outputs once. Pass configuration
`q` and velocity `v` as contiguous FP64 Warp arrays on the same device.
For one rod, use shapes `(1, model.num_coordinates)` and
`(1, model.num_velocities)`, including any floating base.

```python
from soromox.execution.warp import WarpEvaluator

rod = WarpEvaluator(model, device=q.device)
dynamics = rod.prepare_dynamics_terms()
kinematics = rod.prepare_kinematics(material_points=[0.0, float(model.length)])
terms = dynamics.allocate_outputs()
samples = kinematics.allocate_outputs()

# Repeat after each state update.
dynamics.launch(q, v, outputs=terms)
kinematics.launch(q, outputs=samples)
```

`terms` contains inertia, velocity bias and gravity. `samples` contains the
base and tip poses and their inertial Jacobians. Specify material points in
meters along the reference rod. For distances that change at each step,
prepare with `num_samples` and pass `s=` to `kinematics.launch`.

### Vary geometry and material

A design starts with the model’s geometry, density and inertias. Supply
the link material constants in SI units as scalars or per segment. These
replace the original link material response. Joint properties stay fixed.

```python
from soromox.execution.warp import RodDesignParameters

design = RodDesignParameters(
    model, young_modulus=2.5e5, shear_modulus=9e4,
    material_damping=0.02, device=q.device,
)
design.density.fill_(1050.0)
physical = design.refresh()
dynamics.launch(q, v, outputs=terms, parameters=physical)
kinematics.launch(q, outputs=samples, parameters=physical)
```

Call `refresh()` after edits. With a design, use fixed `material_points`.
When lengths change, each point stays at the same fraction of its segment.

For elastic energy, force and damping, pass only the internal coordinates
in `q_internal`, excluding any floating base.

```python
material = rod.prepare_material_response()
energy, force, damping = material.evaluate(q_internal, parameters=physical)
```

## Differentiate an evaluation

### Forward mode

Use a Jacobian-vector product (JVP) to follow a change in the state or
design. For one direction, `dq` and `dv` match the shapes of `q` and `v`.
Call `jvp` outside a tape. For kinematics, use fixed material points and
the default `outputs="both"`.

```python
terms, dterms = dynamics.jvp(q, v, dq, dv)
samples, dsamples = kinematics.jvp(q, dq)
```

Pass `include_inertia=False` to `dynamics.jvp` or `dynamics.prepare_jvp` to
compute only bias and gravity and their derivatives.

To include a design change, pass a direction to `dynamics.jvp`,
`kinematics.jvp` or `material.jvp`. Here `dterms` gives the first-order
effect of increasing density by 1% at fixed state. Omitted directions are zero.

```python
import warp as wp

drho = wp.full_like(design.density, 10.5)
direction = design.prepare_jvp(density=drho)
terms, dterms = dynamics.jvp(
    q, v, wp.zeros_like(q), wp.zeros_like(v), parameters=direction
)
```

### Reverse mode

Use a Warp tape to differentiate a scalar loss. For a loss on the sampled
poses, set `requires_grad=True` on `q` and supply the loss gradient with
respect to `samples.poses` as `pose_seed`. To include design gradients,
validate edits before recording and call `design.prepare()` inside the tape.

```python
design.validate()
with wp.Tape() as tape:
    terms = dynamics.record(q, v, parameters=design.prepare(), retain_kinematics=True)
    samples = kinematics.record_from(terms)

tape.backward(grads={samples.poses: pose_seed})
q_grad, length_grad = q.grad, design.length.grad
```

For a loss on dynamics alone, call `dynamics.record` and seed the relevant
terms directly. Omit `parameters` to use the original model.

## Batch worlds and directions

Use `batch_size=E` for `E` worlds with the same model. For `D` directions
per world, supply `E` state rows and `E * D` seed rows. Keep the directions
for each world together. Results follow the same order as the seeds.

One design can serve every world. For independent designs, pass one per
world to `RodDesignParametersBatch`. Here `first` and `second` are designs
for the same model. Each has a length direction and a density direction,
so `q` and `v` have two rows and `dq_batch` and `dv_batch` have four.

```python
from soromox.execution.warp import RodDesignParametersBatch

rods = WarpEvaluator(model, batch_size=2, device=q.device)
dynamics = rods.prepare_dynamics_terms()
batch = RodDesignParametersBatch([first, second])
directions = batch.prepare_jvp([
    [{"length": d.length}, {"density": d.density}]
    for d in (first, second)
])
push = dynamics.prepare_jvp(directions=2)
terms, dterms = push(q, v, dq_batch, dv_batch, parameters=directions)
```

For repeated state gradients, use `dynamics.prepare_vjp(directions=2)`.
For design gradients, call `batch.prepare()` inside the tape. Reusing a
design in multiple worlds sums their gradients into its physical arrays.

For different models, use `WarpEvaluator.from_models(models)`. Pass one
state array and one seed array per model in the same order. Rod families,
coordinate counts and base types can differ.

### Differentiate products and solves

When you need the product `M x`, you can skip forming the matrix derivative.
Supply `x` per state and optionally `dx` per direction.

```python
apply = dynamics.prepare_inertia_action_jvp(directions=2)
Mx, dMx = apply(q, x, dq_batch, dx_batch)
```

The derivative is `(dM) x + M dx`. Omit `dx_batch` to hold `x` fixed.
For kinetic energy, use the velocity as the vector.

```python
energy = dynamics.prepare_kinetic_energy_jvp(directions=2)
T, dT = energy(q, v, dq_batch, dv_batch)
```

To solve for acceleration, supply actuation plus external force minus passive
force as `force`, and its total derivative as `dforce`. The mass matrix must
be positive definite.

```python
solve = dynamics.prepare_acceleration_jvp(directions=2)
a, da = solve(q, v, dq_batch, dv_batch, applied_force=force, d_applied_force=dforce)

inverse = dynamics.prepare_inverse_dynamics_jvp(directions=2)
force, dforce = inverse(q, v, dq_batch, dv_batch, acceleration=a, d_acceleration=da)
```

Both calls include bias and gravity. The inverse call returns `M a + bias + gravity`.
Supply `passive_force` and `d_passive_force` to include passive effort as in
`model.inverse_dynamics`. Products, energies, accelerations and forces have
one value per state and one derivative per direction.

### Reuse prepared calls

Prepared JVPs overwrite their outputs. Copy any values you need to keep.
Use separate callables for concurrent evaluations. Before CUDA
graph capture, run each operation once with the arrays and seeds you will
use during replay.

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

::: soromox.execution.warp.design.material.MaterialEvaluator
    options:
      heading_level: 3
      show_root_full_path: false

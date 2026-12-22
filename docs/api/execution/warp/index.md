# Warp Integration

Use [system methods](../../../user-guide/execution-devices-and-backends.md)
for ordinary SoRoMoX simulations. If your simulation already uses Warp arrays,
`WarpEvaluator` prepares dynamics and kinematics for `PlanarPCS`, `PCS` and `GVS`.

## Evaluate a rod

Pass the full configuration `q` and generalized velocity `v` as contiguous FP64
Warp arrays on the same device. For a single rod their shapes are
`(1, model.num_coordinates)` and `(1, model.num_velocities)`. Each row includes
any floating base, followed by the internal coordinates or velocities. A spatial
base contributes seven entries to `q` and six to `v`. A planar base contributes
three to each in angle, x and y order.

```python
from soromox.execution.warp import WarpEvaluator

rod = WarpEvaluator(model, device=q.device)
dynamics = rod.prepare_dynamics_terms()
kinematics = rod.prepare_kinematics(material_points=[0.0, float(model.length)])
terms = dynamics.allocate_outputs()
samples = kinematics.allocate_outputs()

# Repeat these calls after updating the state.
dynamics.launch(q, v, outputs=terms)
kinematics.launch(q, outputs=samples)
```

The first call writes `terms.inertia`, `terms.bias` and `terms.gravity`.
The second writes the base and tip poses and their inertial Jacobians.
Specify material points in meters along the reference rod. For distances
that change at each step, prepare with `num_samples` and pass `s=` to
`kinematics.launch`.

## Evaluate multiple rods

For rods that share a model, set `batch_size` to the number of rows in each
input array. For different models, use `WarpEvaluator.from_models(models)`
and pass `q` and `v` as sequences of single-row arrays in model order. Each
rod uses its own `num_coordinates` and `num_velocities`, so a batch can mix
fixed and floating bases. Group PCS and GVS models separately.

## Capture a CUDA graph

Before capturing a CUDA graph, run the prepared operation once with the same
input and output arrays and keep it alive throughout replay.

## Differentiate an evaluation

Use the same `dynamics` and `kinematics` operations from [Evaluate a rod](#evaluate-a-rod).
Both modes support fixed and floating bases. For kinematics, specify fixed
`material_points` when preparing the operation.

### Follow a change in the state

Use forward mode to see how a change in `q` or `v` affects several outputs.
Pass directions `dq` and `dv` with the same shapes and device as `q` and `v`.
Each call returns the values and their directional derivatives.

```python
terms, dterms = dynamics.jvp(q, v, dq, dv)
samples, dsamples = kinematics.jvp(q, dq)
```

For example, `dterms.bias` gives the change in velocity bias and
`dsamples.poses` gives the change in the base and tip poses. Prepare
kinematics with the default `outputs="both"` and call `jvp` outside a tape.

For spatial PCS and GVS, pass `parameters=` to either call to vary physical
properties across the entire batch. Import `RodJetParameters` from
`soromox.execution.warp` or use [`GVSDesignParameters.prepare_jvp`](gvs.md)
to derive a direction from changes in geometry or material.

### Compute a loss gradient

Use reverse mode to differentiate a scalar loss with respect to many inputs.
For a loss on the sampled poses, create `q` with `requires_grad=True` and
supply the derivative of the loss with respect to `samples.poses` as
`pose_seed`. Keep the inputs fixed until the backward pass finishes.

```python
import warp as wp

with wp.Tape() as tape:
    terms = dynamics.record(q, v, retain_kinematics=True)
    samples = kinematics.record_from(terms)

tape.backward(grads={samples.poses: pose_seed})
q_grad = q.grad
```

For a loss on dynamics alone, call `dynamics.record(q, v)` and seed the
relevant terms directly. Set `requires_grad=True` on `v` as well if you
need its gradient. If the loss depends only on bias or gravity, use
`dynamics.record(q, v, include_inertia=False)` for a batch that shares one
model. This option requires `retain_kinematics=False`.

### Batch dynamics directions

For states that share one model, prepare a callable for each mode you need.
This example evaluates four directions per state for bias and gravity.

```python
push = dynamics.prepare_jvp(directions=4, include_inertia=False)
terms, dterms = push(q, v, dq_batch, dv_batch)

pull = dynamics.prepare_vjp(directions=4)
q_grad, v_grad = pull(q, v, bias=bias_seeds, gravity=gravity_seeds)
```

For `E` states, keep `E` rows in `q` and `v`. Each seed and result array has
`4 * E` rows, with the four directions for each state stored consecutively.
The forward call reuses its result arrays, so copy any values you need
before calling it again. Here both inertia fields are `None`. The reverse
call returns fresh gradients. Pass an `inertia` seed to include the mass
matrix in the reverse calculation.

Use separate callables for concurrent evaluations. Before CUDA capture,
run the reverse call once with each combination you need, with or without
an inertia seed.

## API reference

::: soromox.execution.warp.evaluator
    options:
      show_root_heading: false
      heading_level: 3
      members: [WarpEvaluator, DynamicsEvaluator, KinematicsEvaluator, DynamicsTerms, Kinematics]

::: soromox.execution.warp.rod.jets.spatial.RodJetParameters
    options:
      heading_level: 3
      show_root_full_path: false

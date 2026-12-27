# GVS Warp Integration API

Use the [Warp evaluator](index.md) for GVS dynamics and kinematics with
native Warp arrays. The kernels below also support custom launch schedules.

## Native recorded differentiation

See [Vary geometry and material](index.md#vary-geometry-and-material) for
physical inputs, material response and gradients shared by the rod families.

Use `DifferentiableGVSMaterial.evaluate(q_internal=...)` for material response.
For a floating base, omit the base pose from this input. For repeated gradients,
`soromox.execution.warp.common.recorded` provides `RecordedSeeds` for
reusing output seeds and `RecordedGraph` for CUDA graph replay.

## Batch layouts and naming

The evaluator takes full `q` and `v` arrays. Kernels that operate on the
internal state use `q_internal` and `v_internal`. These arrays contain both
joint coordinates and link strain coefficients, or their rates.
`JointTermsData` takes the internal arrays and selects individual joint values
(`q_joint`, `v_joint`) through the joint index map. `SpatialCellTermsData` from
`soromox.execution.warp.rod.cells.spatial` takes the padded arrays `q_link` and
`v_link` gathered for each link.

Cell integration and dense sampling share `link_constant_strain`, one INT32
flag per link. For fixed bases, the flag is set when every active strain
component has order zero.

Kernels named `homogeneous_*` take one `*Data` struct for a batch with a common
coordinate layout. Arrays with a world axis can vary by rod. The remaining
arrays, such as geometry and weighted masses, are shared.

Kernels named `packed_*` accept one struct per rod and an INT32 work map. Each struct
describes one world and may reference shared arrays. Keep the arrays alive
while the kernels or captured graphs use them. If you replace an array,
update its descriptor and capture the graph again.

## Packed chain dynamics

For packed dynamics, pass `GVSMixedChainData` descriptors to
`launch_packed_mixed_chain`. Build the sweep map with
`make_packed_chain_sweep_work(velocity_counts, block_dim)`. On CUDA, also
build the projection map with `make_packed_chain_projection_work(velocity_counts)`.
Include base velocities in the counts and select the same rods in both maps.
Set `lanes_per_block[0]` to one on CPU or a multiple of 32 up to 256 on CUDA.

## Configuration-dependent strain

Built-in strain parameterizations support native dynamics, sampling and
fixed-routing actuation. Custom parameterizations need a native implementation.
Use JAX for straight-span relative kinematics with configuration-dependent strain.

For direct launches, convert the `strain_parameterization` field of
`GVSOperands` or `GVSKinematicsOperands` with `native_strain_data`.
Bind the result to `SpatialCellTermsData.strain` or pass it as
`strain_parameterization=` to a directional launcher.

## Linear threadlike actuation

Prepare the routing data with `GVSThreadlikeOperands.from_model(model)`
and allocate the buffers specified by `GVSThreadlikeShapes`.
Use `launch_homogeneous_gvs_threadlike_actuation_matrix` to compute the
actuation matrix or `launch_homogeneous_gvs_threadlike_actuation_force`
to apply controls directly. The two operations can share the strain
workspace when their launches do not overlap.

## API reference

::: soromox.execution.warp.gvs.material
    options:
      show_root_heading: false
      heading_level: 3
      members: [GVSMaterialOperands, DifferentiableGVSMaterial]

::: soromox.execution.warp.gvs.packed
    options:
      show_root_heading: false
      heading_level: 3
      members: [GVSMixedChainData, make_packed_chain_sweep_work, make_packed_chain_projection_work, launch_packed_mixed_chain]

::: soromox.execution.warp.gvs.actuation.operands
    options:
      show_root_heading: false
      heading_level: 3
      members: [GVSThreadlikeOperands, GVSThreadlikeShapes]

::: soromox.execution.warp.gvs.actuation.threadlike
    options:
      show_root_heading: false
      heading_level: 3
      members: [launch_homogeneous_gvs_threadlike_actuation_matrix, launch_homogeneous_gvs_threadlike_actuation_force]

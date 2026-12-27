# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Write user-facing notes under the section that best describes the change. Keep
entries concise, link to relevant pull requests or documentation when useful,
and include benchmark baseline and measurement context for performance claims.
Describe the delta from the last release, not intermediate development changes.

## [Unreleased]

### Added

- Warp supports analytical motion derivatives for PlanarPCS, PCS and GVS
  with fixed or floating bases. Dynamics can combine the local derivatives
  with Jets. The inverse dynamics and acceleration JVPs can differentiate
  the full inertial force analytically for a fixed strain basis and fixed
  physical parameters. PlanarPCS and spatial PCS evaluate quadrature points
  directly from each segment entrance and share point data across forward
  and derivative operations. All three models share state calculations across
  directions. The acceleration JVP reuses one mass matrix factorization per state
  ([#336](https://github.com/phi-lab-research/soromox/pull/336),
  [#339](https://github.com/phi-lab-research/soromox/pull/339),
  [#346](https://github.com/phi-lab-research/soromox/pull/346),
  [#347](https://github.com/phi-lab-research/soromox/pull/347)).
- Warp supports analytical inertial force JVPs for
  [planar and spatial GVS cell grids](../api/execution/warp/index.md#differentiate-products-and-solves)
  with fixed or floating bases and sparse or dense strain bases
  ([#358](https://github.com/phi-lab-research/soromox/pull/358),
  [#364](https://github.com/phi-lab-research/soromox/pull/364)).
- `WarpEvaluator` accepts a `PlanarGVS` view of an XY rod for dynamics,
  material point sampling, Jets, tape recording and physical derivatives.
  Both base types support analytical inverse dynamics and acceleration JVPs
  ([#365](https://github.com/phi-lab-research/soromox/pull/365),
  [#366](https://github.com/phi-lab-research/soromox/pull/366),
  [#367](https://github.com/phi-lab-research/soromox/pull/367)).

### Changed

### Performance

- Warp acceleration JVPs for PlanarPCS, spatial PCS and GVS share a tiled
  CUDA solver. Across 36 cases on an RTX 5090 with Warp 1.20.1 and FP64,
  median graph replay time fell by 17.5% for analytical derivatives and
  17.9% for Jets compared with `2b3f978d`.

### Deprecated

### Breaking changes

- In direct Warp kernels, use `SpatialCellSamplesData` from
  `soromox.execution.warp.rod.samples.spatial_cells` in place of
  `RodSamplesData`. Import `material_sample_at` and `segment_start_at`
  from that same module. The PCS sampling kernels now live in
  `rod.samples.planar_points` and `rod.samples.spatial_points`.
  Their public imports from `soromox.execution.warp.pcs` are unchanged.

- In the PCS and GVS `prepared_launches` modules, use
  `kinematics(grid, batch_size, num_samples, operation)` and
  `dynamics(grid, batch_size)`. Replace the model and device arguments with
  `point_grid(model, device)` for PCS or `cell_grid(model, device)` for GVS.
  Pass the same PCS grid to `PlanarPointRecording(model, grid)`.
  In `PCSFloatingKinematicsOperands` and `GVSFloatingKinematicsOperands`,
  replace `relative` with `base_relative_kinematics`
  ([#365](https://github.com/phi-lab-research/soromox/pull/365),
  [#366](https://github.com/phi-lab-research/soromox/pull/366)).
- In custom spatial kernels, replace `RodCellTermsData` with
  `SpatialCellTermsData` from `soromox.execution.warp.rod.cells.spatial` ([#365](https://github.com/phi-lab-research/soromox/pull/365)).
- Custom Warp kernels that import `Vec6d` from `soromox.execution.warp.common.se3`
  or `soromox.execution.warp.cross_sections` should use `wp.spatial_vectord`
  directly. Twists still store angular components first, and wrenches still
  store moments first.
- Replace direct imports of `InverseDynamicsJVP` from `rod.jets.inertia`
  with `JetInverseDynamicsJVP` from `rod.inverse_dynamics`, and
  `AccelerationJVP` from `rod.jets.acceleration` with `JetAccelerationJVP`
  from `rod.forward_dynamics`. Both constructors take the number of
  `directions` per state by keyword
  ([#339](https://github.com/phi-lab-research/soromox/pull/339),
  [#346](https://github.com/phi-lab-research/soromox/pull/346)).
- In `soromox.execution.warp.rod.operands`, use `SpatialCellOperands` for
  both `RodOperands` and `FloatingRodOperands`. In `soromox.execution.warp.gvs`,
  replace `GVSFloatingOperands` and `GVSFloatingPipelineShapes` with
  `GVSOperands` and `GVSPipelineShapes`. Use `floating` and `gravity` on
  the operands, `num_internal_dofs` for internal coordinates and
  `num_velocities` for [dynamics output shapes](../api/execution/warp/index.md#evaluate-a-rod)
  ([#339](https://github.com/phi-lab-research/soromox/pull/339),
  [#358](https://github.com/phi-lab-research/soromox/pull/358)).
- For planar PCS Jets, use `PlanarPointJetData` from
  `soromox.execution.warp.rod.jets.points.planar` in place of `PlanarRodJetData`.
  Planar GVS uses `PlanarCellJetData` from `rod.jets.cells.planar`.
- Custom Warp kernels should import `SpatialRodJetData` from
  `soromox.execution.warp.rod.jets` in place of `RodJetData`. For spatial
  sampling, replace `rod.samples._DirectionalSamples` with
  `rod.jets.samples.spatial._SpatialSamplingData`
  ([#336](https://github.com/phi-lab-research/soromox/pull/336),
  [#339](https://github.com/phi-lab-research/soromox/pull/339)).

### Fixed

- Warp sampling JVPs retain physical Jet buffers across CUDA graph replays,
  including batches that mix designed rods with model defaults
  ([#366](https://github.com/phi-lab-research/soromox/pull/366)).
- The Warp Jet acceleration JVP of PlanarPCS now uses the physical directions
  of each state's first direction. With several states and directions, it
  previously read the physical Jets of another row
  ([#374](https://github.com/phi-lab-research/soromox/pull/374)).

### Documentation

### Contributors

## [0.8.2] - 2026-12-23

SoRoMoX now supports both forward and reverse mode in Warp for PlanarPCS,
PCS and GVS. You can differentiate dynamics with respect to the state or
physical design in several directions at once. If you use `WarpEvaluator` or
the GVS design classes, see **Breaking changes** for migration steps.
**Warp users need `warp-lang>=1.20.0`** (previously 1.16.0).
See the [changes since v0.8.1](https://github.com/phi-lab-research/soromox/compare/v0.8.1...v0.8.2).

### Added

- Use [`WarpEvaluator`](https://phi-lab-research.github.io/soromox/api/execution/warp/#differentiate-an-evaluation)
  to compute a Jacobian–vector product (`jvp`) for the mass matrix, bias and
  gravity, or for poses and inertial Jacobians at fixed material points.
  PlanarPCS, PCS and GVS support fixed and floating bases
  ([#313](https://github.com/phi-lab-research/soromox/pull/313)).
- Bind [`RodDesignParameters`](https://phi-lab-research.github.io/soromox/api/execution/warp/#vary-geometry-and-material)
  to `WarpEvaluator` with `design_parameters=` to vary geometry, density and
  material properties in PlanarPCS, PCS and GVS. The same design drives
  dynamics, kinematics and `material_response()`, which computes elastic
  energy, elastic force and damping. Call `evaluate()` inside a Warp tape
  for gradients or pass `dq=`, `dv=` and `dparameters=` to
  `dynamics.jvp()` to vary state and design together
  ([#322](https://github.com/phi-lab-research/soromox/pull/322),
  [#330](https://github.com/phi-lab-research/soromox/pull/330)).
- Use [`dynamics.prepare_material_jacobian()`](https://phi-lab-research.github.io/soromox/api/execution/warp/#differentiate-each-segments-material-properties)
  with a bound design to compute how each segment’s density, Young’s modulus,
  shear modulus and material damping affect inertia, bias, gravity and the
  constant internal stiffness and damping matrices. At fixed state and
  geometry, each robot has four columns per segment, grouped by property
  ([#333](https://github.com/phi-lab-research/soromox/pull/333)).
- [`WarpEvaluator.from_models`](https://phi-lab-research.github.io/soromox/api/execution/warp/#batch-worlds-and-directions)
  can now mix PlanarPCS, PCS and GVS in one batch. Use
  `RodDesignParametersBatch` to supply a design and several directions per
  robot. When robots share a design, reverse mode sums their gradients
  ([#322](https://github.com/phi-lab-research/soromox/pull/322)).
- Use [`prepare_acceleration_jvp`](https://phi-lab-research.github.io/soromox/api/execution/warp/#differentiate-products-and-solves)
  to differentiate forward dynamics. All directions for a state share one
  mass matrix factorization. Warp computes the effect of inertia changes
  on acceleration directly. You can also differentiate inverse dynamics,
  kinetic energy and mass matrix products. Use `a` and `da` for prescribed
  acceleration and its direction, and `dapplied_force` or `dpassive_force`
  for force directions
  ([#320](https://github.com/phi-lab-research/soromox/pull/320),
  [#330](https://github.com/phi-lab-research/soromox/pull/330)).
- Use `prepare_jvp` or `prepare_vjp` to batch state directions or output
  seeds for dynamics. Repeated reverse calls reuse the recorded graph.
  When only bias and gravity matter, both modes can skip the mass matrix
  ([#317](https://github.com/phi-lab-research/soromox/pull/317),
  [#318](https://github.com/phi-lab-research/soromox/pull/318)).
- The JAX functions `motion_subspace_with_derivatives` and
  `motion_subspace_wrench_jacobian` now accept planar SE(2) twists in
  addition to the spatial SE(3) twists supported in v0.8.1. PlanarPCS
  still uses autodiff for JAX dynamics
  ([#308](https://github.com/phi-lab-research/soromox/pull/308)).
- Warp adds directional derivatives of planar and spatial motion subspaces
  and projected wrenches, as well as local motion for planar segments,
  spatial joints and Magnus cells
  ([#308](https://github.com/phi-lab-research/soromox/pull/308),
  [#311](https://github.com/phi-lab-research/soromox/pull/311),
  [#316](https://github.com/phi-lab-research/soromox/pull/316)).

### Changed

- Use `design.prepare_evaluation()` and `design.prepare_jvp(directions=...)`
  to reuse physical inputs across repeated calls. Pass design directions
  through `dparameters=`. Material derivatives reuse section properties
  across inertia, stiffness and damping
  ([#330](https://github.com/phi-lab-research/soromox/pull/330),
  [#333](https://github.com/phi-lab-research/soromox/pull/333)).
- Warp reuses rotation and segment calculations across forward derivatives
  and distributes planar quadrature across GPU threads
  ([#319](https://github.com/phi-lab-research/soromox/pull/319)).
- With `custom_jvp_mode(True)`, Helicoidal arms and other GVS subclasses
  that inherit the relevant equations can use the existing GVS analytical
  rules for dynamics and tendon derivatives. Compatible subclasses also
  support combined passive forces and explicit selection of the spatial
  inertia solver. Automatic selection still uses the dense solver for
  subclasses ([#310](https://github.com/phi-lab-research/soromox/pull/310)).
- Importing SoRoMoX defers JAX backend initialization until first use
  ([#304](https://github.com/phi-lab-research/soromox/pull/304)).

### Breaking changes

- On [`WarpEvaluator`](https://phi-lab-research.github.io/soromox/api/execution/warp/#evaluate-a-rod),
  replace `prepare_dynamics_terms()` with `dynamics()` and
  `prepare_kinematics(...)` with `kinematics(...)`. Replace `launch(...)`
  on either operation with `evaluate(...)`. Outside a tape, pass `outputs=`
  to reuse buffers ([#330](https://github.com/phi-lab-research/soromox/pull/330)).
- For [Warp design parameters](https://github.com/phi-lab-research/soromox/pull/322),
  update imports from `soromox.execution.warp.gvs` or
  `soromox.execution.warp.gvs.parameters` to `soromox.execution.warp`.
  Replace `GVSDesignParameters` with `RodDesignParameters`,
  `GVSDesignParametersBatch` with `RodDesignParametersBatch` and
  `PreparedGVSParameters` with `PreparedRodParameters`.
- Replace `design.prepare()` or `batch.prepare()` with `evaluate()` on the
  same object for fresh physical inputs. For reusable buffers, create
  `refresh = batch.prepare_evaluation()` once. Call `refresh()` in place of
  `batch.refresh()` or `refresh.record()` in place of `batch.prepare_and_refresh()`
  ([#330](https://github.com/phi-lab-research/soromox/pull/330)).

### Fixed

- Warp now evaluates forward kinematics and inertial Jacobians for GVS
  subclasses at one or several backbone coordinates
  ([#310](https://github.com/phi-lab-research/soromox/pull/310)).
- SE(2) and SE(3) left Jacobians and their derivatives are more accurate near
  zero rotation in JAX and Warp. Batched JAX motion subspace and wrench
  derivatives preserve float32 precision on CUDA
  ([#307](https://github.com/phi-lab-research/soromox/pull/307),
  [#308](https://github.com/phi-lab-research/soromox/pull/308)).

### Documentation

- The [paper citation](https://phi-lab-research.github.io/soromox/citation/)
  now uses the updated title and includes Johanna Probst as a coauthor
  ([#337](https://github.com/phi-lab-research/soromox/pull/337)).

### Contributors

- [@Dejian0](https://github.com/Dejian0) deferred JAX initialization and
  preserved quadrature precision with omitted interval bounds
  ([#304](https://github.com/phi-lab-research/soromox/pull/304),
  [#305](https://github.com/phi-lab-research/soromox/pull/305)).
- [@NickNair](https://github.com/NickNair) contributed Warp directional
  derivatives for spatial motion subspaces, joints and Magnus cells
  ([#308](https://github.com/phi-lab-research/soromox/pull/308),
  [#311](https://github.com/phi-lab-research/soromox/pull/311)).

## [0.8.1] - 2026-12-16

SoRoMoX extends Warp autodiff to PlanarPCS and PCS and fixes synergistic
control for robots with a floating base. If you call Warp kernels or recording
classes directly, see the migration steps under **Breaking changes**.
See the [full changes since v0.8.0](https://github.com/phi-lab-research/soromox/compare/v0.8.0...v0.8.1).

### Added

- [WarpEvaluator](https://phi-lab-research.github.io/soromox/api/execution/warp/#differentiate-an-evaluation)
  now records PlanarPCS and PCS dynamics, poses and inertial Jacobians on
  a single Warp tape for gradients with respect to configuration and velocity.

### Changed

- The package metadata now credits all 13 software authors and lists the
  development status as Beta ([PR #294](https://github.com/phi-lab-research/soromox/pull/294)).

### Performance

- Warp skips the second Magnus node on GVS links with constant strain.
  In the [PR #302 benchmark](https://github.com/phi-lab-research/soromox/pull/302),
  replaying the forward and backward passes for 64 GVS rods with two order-zero
  segments took 12.8% less time on CPU and 14.7% less on CUDA than at `07b2d308`.

### Breaking changes

- For [direct GVS launches](https://phi-lab-research.github.io/soromox/api/execution/warp/gvs/#batch-layouts-and-naming),
  replace `order_zero` with `link_constant_strain` (one flag per link) and
  pass the same array to dense sampling.
- Under `soromox.execution`, import `RodCellTermsData`, `RodSamplesData`
  and `RodStrainData` from `warp.rod.cell`, `warp.rod.samples` and
  `warp.rod.strain` respectively.
- Replace `DifferentiableGVSDynamics` and `DifferentiableGVSKinematics` with
  `warp.gvs.recording.dynamics(model, device)` and
  `warp.gvs.recording.kinematics(model, material_points, dynamics)`.
  The same factories in `warp.pcs.recording` support PlanarPCS and PCS.
  Import `RecordedDynamicsBatch` from `warp.recording.dynamics` and
  `RecordedKinematicsBatch` from `warp.recording.kinematics` in place of the GVS
  batch aliases.

### Fixed

- Fixed a configuration size error in `SynergisticController` for robots with a
  floating base. The controller evaluates the internal dynamics at the current
  base pose and neglects base motion
  ([PR #295](https://github.com/phi-lab-research/soromox/pull/295)).

## [0.8.0] - 2026-12-14

SoRoMoX now supports GVS strain fields that change with the robot's
configuration, hollow elliptical links, and a common Warp evaluator for
PlanarPCS, PCS, and GVS. When upgrading, check the velocity and acceleration
keywords and the strain component selections below.
See the [full changes since v0.7.0](https://github.com/phi-lab-research/soromox/compare/v0.7.0...v0.8.0).

### Added

- `SigmoidStrainParameterization` and `GaussianPulseStrainParameterization`
  let a GVS link's strain profile move and change shape with the robot's
  configuration. Combine fields with `SumStrainParameterization`. JAX and
  Warp support these fields and their derivatives. Use `CoordinateImpedance`
  to add springs or dampers on selected coordinates
  ([PR #280](https://github.com/phi-lab-research/soromox/pull/280),
  [PR #282](https://github.com/phi-lab-research/soromox/pull/282)).
- GVS supports hollow elliptical links in JAX and Warp. Specify
  `wall_thickness` or `inner_semiaxes`. Solid ellipses also support
  effective shear areas ([PR #283](https://github.com/phi-lab-research/soromox/pull/283)).
- [`WarpEvaluator`](https://phi-lab-research.github.io/soromox/api/execution/warp/)
  evaluates dynamics and kinematics on Warp arrays for PlanarPCS, PCS, and GVS.
  All three support JAX gradients through their system methods. For GVS, one
  `wp.Tape` can record dynamics together with poses and Jacobians at material
  points. Use `WarpEvaluator.from_models` to batch GVS rods with different
  coordinate counts, base types, and strain parameterizations
  ([PR #274](https://github.com/phi-lab-research/soromox/pull/274),
  [PR #284](https://github.com/phi-lab-research/soromox/pull/284),
  [PR #286](https://github.com/phi-lab-research/soromox/pull/286)).

### Changed

- GVS prepares sectional stiffness and damping when you build or update
  a model. Use `robot.make_parameter_updater()` for repeated design changes
  ([PR #283](https://github.com/phi-lab-research/soromox/pull/283)).

### Performance

- In the [PR #280 benchmark](https://github.com/phi-lab-research/soromox/pull/280),
  JAX forward dynamics on GPU took 1.01 ms per state for a GVS rod with
  32 segments and a fixed Legendre basis, down from 7.24 ms in v0.7.0.

### Breaking changes

- Replace `qd=` and `qdd=` with `v=` and `a=` in calls and custom implementations.
  Use `pack_velocity(v_internal=...)` in place of `pack_velocity(qd_internal=...)`.
  For a spatial floating base, the stored configuration and generalized
  velocity have different dimensions. Use
  [`robot.configuration_derivative(q, v)`](https://phi-lab-research.github.io/soromox/user-guide/floating-base-systems/#state-convention)
  to compute `qdot`. Warp evaluators take the full `q` and `v`. Direct kernels
  that exclude the base take `q_internal` and `v_internal`
  ([PR #285](https://github.com/phi-lab-research/soromox/pull/285)).
- For PCS, PlanarPCS, PlanarHSA, and I-SUPPORT, replace `strain_selector`
  masks with [`strain_components`](https://phi-lab-research.github.io/soromox/api/systems/continuum-components/#selecting-strain-components).
  For example, use `("kappa_z", "sigma_x")` for bending and extension on
  every segment, or `(("kappa_z",), ())` for a bending segment followed
  by a rigid one. I-SUPPORT counts segments after subdivision.
- In `GVSSegment`, replace `basis=StrainBasisSpec(...)` with
  `strain_parameterization=FixedBasisStrainParameterization(...)`.
  Use `family` for the former `type` and `strain_components` for the names
  selected by `strain_selector`. Replace `basis_order` with `order`, either
  a single integer or a tuple with one entry per selected component.
  See the [GVS example](https://phi-lab-research.github.io/soromox/api/systems/gvs/gvs/#quick-start).
- List active components once, in the order `kappa_x`, `kappa_y`, `kappa_z`,
  `sigma_x`, `sigma_y`, `sigma_z`. Planar models use `kappa_z`, `sigma_x`,
  `sigma_y`. This preserves the v0.7.0 coordinate order. Supplying names
  out of order raises a `ValueError`
  ([PR #288](https://github.com/phi-lab-research/soromox/pull/288)).
- Migrate GVS parameters and optimizer state from the batched `params.link`
  and `params.joint` arrays to `params.segments[i].link`, `.joint`, and
  `.strain_parameterization`. For bulk stiffness and damping updates, pass
  one unpadded matrix per segment. See the
  [migration guide in PR #280](https://github.com/phi-lab-research/soromox/pull/280).

### Fixed

- For GVS models with a fixed basis, pose derivatives with respect to arc
  length now use the derivative from inside the cell at its endpoints.
  Polynomial bases also support reverse mode and higher derivatives with
  respect to arc length ([PR #280](https://github.com/phi-lab-research/soromox/pull/280)).

## [0.7.0] - 2026-12-10

This release adds analytical PCS and GVS dynamics derivatives, selectable
inertia solvers, and faster recursive GVS dynamics and GVS model construction. It
improves numerical accuracy for long chains and floating bases. Autodiff is now
the default; migration notes are listed below. See the
[full changes since v0.6.0](https://github.com/phi-lab-research/soromox/compare/v0.6.0...v0.7.0).

### Added

- PCS and GVS accept `inertia_solver="auto"`, `"dense"`, or `"spatial"`, and
  `robot.with_inertia_solver(...)` creates a copy with a different selection.
  Automatic selection uses spatial elimination for supported JAX models on CPU
  and dense solves on accelerators; explicit spatial execution supports both
  CPU and GPU. See [PR #279](https://github.com/phi-lab-research/soromox/pull/279).
- Analytical PCS and GVS dynamics derivatives for fixed and floating bases,
  shared component force derivatives for standalone queries, matrices and
  directional rules including Euclidean routing, shared configuration-rate
  derivatives including floating-base quaternions, and state/input matrix assembly
  controlled by the derivative-mode setting
  ([PR #273](https://github.com/phi-lab-research/soromox/pull/273)).
- `SoftRobot.inverse_dynamics(q, qd, a)` for required generalized effort, including
  elastic and damping forces, and `passive_force(q, qd)` for their combined effort.

### Changed

- Paper experiments, datasets, checkpoints, figures, and their tests now live in
  [soromox-paper-experiments](https://github.com/phi-lab-research/soromox-paper-experiments),
  including the sampling-based MPC case study contributed in
  [PR #253](https://github.com/phi-lab-research/soromox/pull/253).
- Consolidated derivative benchmarking in `benchmark_derivatives.py`, covering
  all soft-robot model families, kinematics, dynamics, and energies, with JVPs,
  VJPs, full Jacobians, and CPU/GPU device selection.
- Computed-torque and feedforward controllers use the shared inverse-dynamics
  operation; operational-space impedance compensation uses `passive_force`.
- Scalar geometric-Jacobian APIs share derivative routing. Custom energy rules
  compose kinetic, gravitational, and elastic contributions; PCS gravitational
  energy and GVS pose arc-length derivatives use autodiff.

### Performance

- GVS spatial elimination speeds up long-chain CPU dynamics and derivatives.
  Smaller cases can be slower; see
  [PR #276](https://github.com/phi-lab-research/soromox/pull/276).
- Compact PCS motion preparation reduces repeated SE(3) calculations in forward
  dynamics and derivatives, improving runtime and reducing temporary storage.
  Some derivative queries remain slower; see
  [PR #279](https://github.com/phi-lab-research/soromox/pull/279).
- Eager validation of links, materials, pneumatic chambers, helicoidal
  backbones, tendon routing, friction and poses uses host array checks to avoid
  small JAX compilations. Input dtypes follow JAX's normalization policy, and
  JIT/autodiff parameter updates retain their existing structure checks
  ([PR #270](https://github.com/phi-lab-research/soromox/pull/270)).
- GVS `with_params()` preserves the explicit array types used by fresh
  construction, avoiding extra JAX compilation when fresh and updated models
  share geometry calculations
  ([PR #269](https://github.com/phi-lab-research/soromox/pull/269)).
- GVS construction reuses compiled quadrature and strain-basis evaluations and
  selects joint families directly, reducing repeated compilation when robot
  parameters change ([PR #267](https://github.com/phi-lab-research/soromox/pull/267)).
- GVS construction reuses compiled segment material and runtime calculations,
  stacks padded segment arrays, and caches quaternion pose conversion
  ([PR #268](https://github.com/phi-lab-research/soromox/pull/268)).
- Faster recursive GVS dynamics in JAX and Warp, including native packed batches
  with heterogeneous sizes and mixed fixed/floating roots. Small GPU systems
  can remain slower. See
  [PR #263](https://github.com/phi-lab-research/soromox/pull/263) and
  [PR #265](https://github.com/phi-lab-research/soromox/pull/265).
- PCS and GVS dynamics derivatives reuse inertia factors. Shared spatial
  recurrences compute inertia-term values and their directions together, and
  inverse-dynamics products without assembling a mass matrix. Local motion
  derivatives contract polynomial actions into vectors; wrench projection
  derivatives and node forces are evaluated in batches around the serial sweeps.
  PCS and GVS forward and inverse rules select scalar inertia actions for
  individual JVPs/VJPs and share column assembly for full Jacobians. Scalar
  recurrences use body pose variations and combine gravity with acceleration
  during the motion sweep. Forward and inverse VJPs use a shared virtual-work
  reverse recurrence, while batched cotangents share column preparation.
  Kinetic-energy values and velocity derivatives share the
  efficient `inertia_matrix` computation for PCS, PlanarPCS, and GVS.

### Breaking changes

- Removed the `paper_results` installation extra and `paper-benchmarks`
  dependency group. Use the environment and reproduction instructions in
  [soromox-paper-experiments](https://github.com/phi-lab-research/soromox-paper-experiments)
  for paper workflows; their former scripts and data paths have moved there.
- Autodiff is now the default for ordinary JAX transformations of system methods.
  Enable optional analytical rules with `custom_jvp_mode(True)`
  or `set_custom_jvp_enabled(True)` before tracing. Existing compiled functions
  retain their traced mode. See [Differentiation](../user-guide/differentiation.md).

### Fixed

- Spatial inertia elimination reduces amplified roundoff in long, fully active
  PCS and GVS chains. Floating-base PCS solves use body coordinates internally
  to correct sensitive quaternion gradients and Hessian-vector products while
  preserving world-frame acceleration outputs. See
  [PR #276](https://github.com/phi-lab-research/soromox/pull/276) and
  [PR #279](https://github.com/phi-lab-research/soromox/pull/279).
- GPU inertia solves apply scale equilibration to improve numerical stability
  ([PR #264](https://github.com/phi-lab-research/soromox/pull/264)).
- Cached Open3D wheels use portable CPU dispatch; Windows builds install the
  required shader compiler and report native build failures
  ([PR #259](https://github.com/phi-lab-research/soromox/pull/259),
  [PR #260](https://github.com/phi-lab-research/soromox/pull/260)).
- Disabling custom derivatives also bypasses optional analytical kinematics rules
  in shared execution adapters.

### Documentation

- CPU benchmark tables report simulation throughput and SoRoMoX–SoRoSim
  tip-position agreement. See
  [Paper & Results](../research.md#sequential-cpu-rollouts).

- Added a differentiation guide with workload recommendations, analytical
  support tables, and examples covering kinematics, dynamics, and energy.

### Contributors

- Thanks to [@mohammedtarnini](https://github.com/mohammedtarnini) for contributing
  analytical dynamics derivatives in
  [PR #273](https://github.com/phi-lab-research/soromox/pull/273).
- Thanks to [@Johannap1](https://github.com/Johannap1) for the sampling-based MPC
  case study in [PR #253](https://github.com/phi-lab-research/soromox/pull/253),
  now maintained in the paper experiments repository.

## [0.6.0] - 2026-11-10

This release adds configuration-dependent tendon routing, continuum Capstan
friction, helicoidal robots, hollow GVS links, and configurable rod constitutive
laws. It also expands Warp execution and shared rendering, and supports Python
3.15. API migration notes are listed below; see the
[full changes since v0.5.0](https://github.com/phi-lab-research/soromox/compare/v0.5.0...v0.6.0).

### Added

- Shared rendering of installed and standalone fixed, free-space, and implicit
  threadlike paths in Matplotlib, Open3D, Viser (including Helicoidal), and planar
  OpenCV, with reuse of routing solutions for frames, batches, and playback. The
  hollow-tendon example saves complete routing solutions for replay with all four
  backends.

- Configuration-dependent threadlike routing for PlanarPCS, PCS, and GVS:
  straight spans between prescribed guides, or differentiable shortest paths
  inside circular lumens using `slsqp-jax`. Both integrate with
  `ThreadlikeActuator`, `ThreadlikeTransmission`, and `ThreadlikeImpedance` for
  lengths, actuator coordinates, and force maps, including mixed routing groups,
  moving joints, and floating bases; see
  [PR #238](https://github.com/phi-lab-research/soromox/pull/238) and
  [PR #248](https://github.com/phi-lab-research/soromox/pull/248).
- Native FP64 Warp kernels for free-space threadlike routing and actuation,
  with batched execution, reusable buffers, and CUDA graph support.

- Added optional continuum Capstan friction for active threadlike actuation in
  PCS, PlanarPCS, and GVS, with analytical routed-path turn and custom friction
  laws; see [threadlike actuation](https://phi-lab-research.github.io/soromox/api/actuation/threadlike/#continuum-capstan-friction).

- Native Warp GVS kernels for heterogeneous worlds, with FP64 dynamics,
  kinematics and actuation across different joints and strain bases; see
  [PR #227](https://github.com/phi-lab-research/soromox/pull/227).

- GVS-based `Helicoidal` models for trimmed-helicoid robots, with analytic
  sectional mechanics, per-strain damping, helix-domain material inputs,
  strand-derived inertia, a simulation example, and a dedicated Viser renderer.
  Shared `StrandCrossSection` geometry supports solid and hollow circular and
  rectangular strands for mechanics and viewer configuration. Strand mechanics
  use the shared `RodConstitutiveLaw`, defaulting to effective shear areas and
  Saint-Venant torsion. Properties follow geometry/material updates, while
  explicit calibration overrides persist until cleared; see
  [Helicoidal](https://phi-lab-research.github.io/soromox/api/systems/gvs/helicoidal/) and
  [PR #229](https://github.com/phi-lab-research/soromox/pull/229).
- Hollow circular and rectangular GVS links through `LinkSpec`'s optional
  `wall_thickness`, with constant or linear profiles. Shared section geometry
  drives inertia, stiffness, damping, and cavity surfaces in Open3D and Viser;
  discrete markers remain outer proxies. Hollow links require an explicit
  constitutive law supporting their geometry. See
  [continuum components](https://phi-lab-research.github.io/soromox/api/systems/continuum-components/).
- Configurable GVS `RodConstitutiveLaw` with independent `TransverseShearRodModel`
  and `TorsionRodModel` choices. Effective shear uses
  material-dependent Cowper factors for circles and Jourawski shear energy for
  rectangles. Saint-Venant torsion uses Marshall for rectangular solids/tubes
  and exact formulas for circles, annuli, and solid ellipses. Differentiable
  Warp kernels support these laws and their projection through GVS strain bases.
  Defaults preserve the released uniform shear and polar-moment torsion for
  solids; hollow links require effective shear and Saint-Venant torsion. Paper
  configurations select
  the released models explicitly. See
  [rod constitutive laws](https://phi-lab-research.github.io/soromox/api/systems/continuum-components/#rod-constitutive-laws).
- Python 3.15 support, with numerical tests and patched Open3D source-build
  and rendering checks in Ubuntu CI.

### Changed

- `ActuationSpaceDynamics` now uses the actuator-coordinate Jacobian for its
  coordinate map and explicitly transforms potentially lossy actuation matrices.

- Shared PCS/GVS dynamics support full sectional and tip inertia in JAX and Warp;
  see [PR #229](https://github.com/phi-lab-research/soromox/pull/229).
- Refreshed the numerical and rendering dependency lock for Python 3.15,
  including compatible Viser, `rpds-py`, Matplotlib, `msgspec`, Numba, and
  llvmlite releases.

### Breaking changes

- Replaced `Transmission.moment_matrix(...)` with `coordinate_jacobian(...)`
  and `actuation_matrix(...)`, and added `SoftRobot.actuator_coordinate_jacobian(...)`.
  The matrices are transposes for ideal transmissions; lossy transmissions may
  differ. No compatibility alias is retained.

- Renamed direct GVS Warp kernels and launchers to `homogeneous_*_kernel`
  and `launch_homogeneous_*`; homogeneous kernels take the shared `*Data`
  structs, while host launchers retain array arguments. Integration callers
  must use the explicit names and updated kernel signatures.
  See the [batch layout contracts](https://phi-lab-research.github.io/soromox/api/execution/warp/gvs/#batch-layouts-and-naming)
  and [PR #227](https://github.com/phi-lab-research/soromox/pull/227).
- `SoftRobot.cross_section_geometry(q, s)` now returns
  `(geometry, outer_dimensions, inner_dimensions)` instead of a pair.
  Update custom implementations to return `None` as the third value for solid
  models, and update callers to unpack all three values.
- Rendering `CrossSection.dimensions` is now `outer_dimensions`.
  `contour(resolution)` is replaced by `contours(resolution)`, returning all
  boundary loops with shape `(1 or 2, resolution, 3)`. Select `[0]` explicitly
  when only the outer boundary is needed. `loft_cross_section_contours()` now
  accepts that same loop-array shape at each endpoint.

### Fixed

- Corrected the optional Viser dependency error message; see
  [PR #237](https://github.com/phi-lab-research/soromox/pull/237).
- Fixed patched Open3D compilation with GCC 15 in Ubuntu CI; see
  [PR #255](https://github.com/phi-lab-research/soromox/pull/255).
- Viser live mode initializes the camera and lighting on its first state and
  rebuilds static meshes as editable surfaces when switching from a static
  view, so subsequent geometry updates reach the browser. Resizing a live
  robot batch removes obsolete meshes.
- Open3D scene meshes explicitly initialize missing texture coordinates,
  preventing white surface artifacts with unpatched Open3D wheels.
- Corrected rectangular cross-section orientation in Open3D and Viser: height
  now spans local material y and width spans z, matching the existing GVS
  bending stiffness and inertia. Both swept surfaces and discrete boxes use
  this convention.
- Restored the Section IVa PyElastica benchmarks using COOMM, with
  PyElastica 1.0 support and short rollout tests in CI; see
  [PR #220](https://github.com/phi-lab-research/soromox/pull/220).
- Recognized the current patched Open3D 0.20 `.soromox3` build in the macOS
  rendering guard, allowing image/video export and modern windows.

### Documentation

- Updated parallel reinforcement-learning training scripts, results, and paper
  plots, including a CPU JAX comparison; see
  [PR #250](https://github.com/phi-lab-research/soromox/pull/250) and
  [PR #251](https://github.com/phi-lab-research/soromox/pull/251).
- Added a [configuration-dependent routing guide](https://phi-lab-research.github.io/soromox/api/actuation/threadlike/#configuration-dependent-routing)
  covering the common actuator APIs, explicit solutions, and a hollow-tendon
  example with static equilibrium, dynamic simulation, and rendering of resolved
  paths through guides at segment transitions.

- Documented the continuum Capstan derivation, actuator-coordinate scales,
  local length-gradient notation, and distinction from discrete spacer disks.

- Updated the [sequential CPU rollout results](https://phi-lab-research.github.io/soromox/research/#sequential-cpu-rollouts)
  to match the latest paper version, reporting up to 27.0× speedup over SoRoSim for
  three-second rollouts on an Intel Core Ultra 7 165H CPU, with solver context
  and tip-position agreement.

### Contributors

- @Danielfeliutalegon restored PyElastica benchmarks
  ([#220](https://github.com/phi-lab-research/soromox/pull/220)) and reviewed the
  Capstan formulation and rod constitutive guidance
  ([#203](https://github.com/phi-lab-research/soromox/pull/203),
  [#234](https://github.com/phi-lab-research/soromox/pull/234)).
- @iansun19 contributed shared strand geometry and cavity rendering
  ([#231](https://github.com/phi-lab-research/soromox/pull/231)) and checked
  helicoidal routing visualization and actuator integration
  ([#244](https://github.com/phi-lab-research/soromox/pull/244),
  [#248](https://github.com/phi-lab-research/soromox/pull/248)).
- @ivrolan corrected the Viser dependency error message
  ([#237](https://github.com/phi-lab-research/soromox/pull/237)).
- @Hhannzch updated reinforcement-learning training and paper results
  ([#250](https://github.com/phi-lab-research/soromox/pull/250),
  [#251](https://github.com/phi-lab-research/soromox/pull/251)) and reviewed
  the Warp inertia changes
  ([#245](https://github.com/phi-lab-research/soromox/pull/245)).
- @anupteejo reviewed the routing formulation and highlighted discretization
  convergence considerations
  ([#238](https://github.com/phi-lab-research/soromox/pull/238)).

## [0.5.0] - 2026-09-18

This release introduces shared renderer configuration and studio scenes, upgrades
Open3D support, and adds UMArm operational-space tracking. Renderer API and default
changes are listed below; see the [full changes since v0.4.1](https://github.com/phi-lab-research/soromox/compare/v0.4.1...v0.5.0).

### Added

- Shared lighting, materials, shadows and curved backdrops, with technical,
  neutral/bright/dark studio, flat and clay presets for Open3D and Viser.
  Preset lights and backdrops follow the ground orientation for upright, hanging
  and tilted scenes. Mount options now include beveled disks, truncated cones
  and flared collars; `GroundPlaneConfig(height_reference="base_mounting_face")`
  aligns scenery with the mounting face. See
  [PR #210](https://github.com/phi-lab-research/soromox/pull/210) and
  [PR #212](https://github.com/phi-lab-research/soromox/pull/212).
- A UMArm operational-space circle-tracking example using
  `OperationalSpaceImpedanceControlTracker` and balanced antagonistic pressures,
  extending the joint-space tracking examples available in v0.4.1; see
  [PR #211](https://github.com/phi-lab-research/soromox/pull/211).
- A reproducible Figure 13 assembler for the safety-control and reinforcement
  learning studies, exporting PDF, SVG and PNG with a source-hash manifest; see
  the [paper reproduction instructions](https://github.com/phi-lab-research/soromox/blob/v0.5.0/paper_results/README.md).

### Changed

- Source checkouts using `uv` now build pinned, patched Open3D 0.20.0 on macOS,
  Linux x86-64/ARM64 and Windows x86-64. The build supports Metal rendering on
  macOS and Vulkan image/video exports on Linux and Windows, with neutral color
  grading, selectable linear/ACES tone mapping and a fix for uninitialized mesh
  texture coordinates. Plain `pip install soromox[rendering]` uses PyPI packages;
  see the [installation guide](../installation.md),
  [PR #213](https://github.com/phi-lab-research/soromox/pull/213) and
  [PR #214](https://github.com/phi-lab-research/soromox/pull/214).
- Open3D static `show()` now uses the modern renderer, matching image exports.
  Interactive animation retains the legacy renderer with matching camera
  projection and warnings about appearance differences. Simulation and control
  examples export videos by default. Viser adapts the shared scene settings;
  Matplotlib and OpenCV use white backgrounds and ignore scene appearance.
- Refreshed Section V videos, snapshots and website media with studio styling.
  Figures 11 and 13 improve trajectory visibility, reference-surface contrast,
  legend labels and transparent backgrounds; see
  [PR #212](https://github.com/phi-lab-research/soromox/pull/212).
- Section Vf policy rollouts now default to 20 seconds instead of 7; the step
  count derives from duration and control FPS unless `--n-steps` is supplied.

### Breaking changes

- Renderer constructor settings move into `config=RendererConfig(...)`, with
  `scene`, `camera`, `colors`, `geometry` and `output` sections. For example,
  replace `Open3DRenderer(robot, width=1920, height=1080)` with:

  ```python
  from soromox.rendering import Open3DRenderer, RendererConfig, RenderOutputConfig

  renderer = Open3DRenderer(
      robot,
      config=RendererConfig(output=RenderOutputConfig(width=1920, height=1080)),
  )
  ```

  Camera and color modules move from `rendering.camera_config` and
  `rendering.color_config` to `rendering.config.camera` and
  `rendering.config.colors`. Import public configuration types, including
  `VideoEncodingConfig`, from `soromox.rendering` or `soromox.rendering.config`.
  Per-call camera, color and video overrides replace entire configuration
  sections; see the [configuration guide](../api/rendering/configuration.md).
- Output defaults are now shared: 800 × 600 pixels, 80 backbone samples and
  48 cross-section samples. Compared with v0.4.1, Open3D and Viser output shrinks
  from 1920 × 1200, OpenCV output changes from 700 × 700, Matplotlib and OpenCV
  backbone sampling increases from 50 to 80, and Open3D cross-section sampling
  increases from 20 to 48. Set `config.output` and `config.geometry` explicitly
  to retain previous dimensions and sampling.
- The automatic camera distance factor changes from 10.0 to 1.5. Ground planes
  default to world alignment (+Z spatial, +Y planar); select
  `GroundPlaneConfig(alignment="base")` for base alignment. Open3D and Viser
  default to flared collar mounts; use `config.geometry.base_plate_style="disk"`
  for the previous cylindrical shape.
- Open3D `render_sequence(..., record_path=...)` now exports synchronously through
  the modern renderer and returns without interactive playback. `record_every_n`
  reduces both frame count and FPS; playback controls do not affect exports.
  OpenCV sequence options become keyword-only and require `record_path`.
- Extras that include Open3D now require `open3d>=0.20`, up from `>=0.18`.
  Checkout-based `uv` installs additionally need native build tools and graphics
  dependencies for the patched source build; see the
  [installation guide](../installation.md).
- Renamed the joint-space example `track_mckibben_umarm.py` to
  `track_umarm_with_feedforward_compensation.py` in
  `examples/control/configuration_space/`.

### Fixed

- Removed artificial seams and dark rings at matching swept-link boundaries in
  Open3D and Viser by smoothing normals and removing buried end caps, while
  preserving actual cross-section steps.
- Open3D static viewing probes Linux window creation in a separate process and
  reports native display failures with logs before initializing the viewer.
- Matplotlib video exports honor configured pixel dimensions independently of
  global DPI. Static ground surfaces no longer hide robot lines above the floor,
  and rounded joins remove gaps between backbone segments.

### Documentation

- Added a [preset gallery](../api/rendering/presets.md) with upright and hanging
  Open3D/Viser comparisons, and expanded the
  [configuration guide](../api/rendering/configuration.md) with shared settings
  and backend differences.

### Contributors

- Thanks to [@Johannap1](https://github.com/Johannap1) for identifying unused
  ground-plane code, native window-creation failures and Open3D segment seams in
  [PR #210](https://github.com/phi-lab-research/soromox/pull/210).
- Thanks to [@zuorunze](https://github.com/zuorunze) for reviewing the UMArm
  pressure-coordinate formulation and validating the tracking example in
  [PR #211](https://github.com/phi-lab-research/soromox/pull/211).
- Thanks to [@vdperfetta01](https://github.com/vdperfetta01) for suggestions that
  improved trajectory visibility, reference surfaces and figure legends in
  [PR #212](https://github.com/phi-lab-research/soromox/pull/212).

## [0.4.1] - 2026-09-06

### Added

- Added `soromox.simulation.SemiImplicitEuler`, a Diffrax-compatible kick–drift
  integrator for `SoftRobot` rollouts that supports unequal floating-base
  configuration and velocity dimensions, manifold retraction, and trailing
  auxiliary state; see the [Simulation Integrators](../api/simulation/integrators.md)
  guide and [PR #201](https://github.com/phi-lab-research/soromox/pull/201).
- Added reproducible six-start Section Vd control-gain optimization results,
  with a shared dimensionless objective, tuned settings, schema-v3 archives,
  and regression coverage; see [PR #204](https://github.com/phi-lab-research/soromox/pull/204)
  and [issue #154](https://github.com/phi-lab-research/soromox/issues/154).
- Added a dynamic UMArm joint-space tracking example with
  `FeedforwardCompensationTracker`, balanced antagonistic pressure offsets,
  tracking plots, and pressure-colored Viser recording; see
  [PR #207](https://github.com/phi-lab-research/soromox/pull/207).
- Added the generic signed direct `AffineGeneralizedCoordinateActuator`, with
  affine generalized-coordinate routing and metadata-only input bounds; see
  [PR #187](https://github.com/phi-lab-research/soromox/pull/187).
- Added affine-curvature GVS examples for the R-SIP, force-actuated Soft
  Cart-Pole, Soft Pendubot, and Soft Furuta Pendulum, including semantic
  upright/hanging configurations, open-loop simulations, summary plots, and
  Viser rendering; see [PR #187](https://github.com/phi-lab-research/soromox/pull/187).
- Added renderer-neutral cross-section contours and loft construction, with a
  registration hook for extending both swept 3D renderers with new geometries;
  see [PR #200](https://github.com/phi-lab-research/soromox/pull/200).

### Changed

- Extended the parallel-rollout benchmark tooling with explicit solver
  selection, including `semi-implicit-euler`, per-case checkpointing, and
  expected out-of-memory reporting.
- Updated the Section Vd workflow with one generator and tuning study, retuned
  controller and optimizer settings, strict device selection, regenerated
  figures, and distinct optimized-best and initial-median animations with a
  shared gravity-down camera.
- Unified fixed- and floating-base gravity with shared analytical point-mass
  quadrature, avoiding runtime autodiff and full spatial gravity contractions;
  see [PR #209](https://github.com/phi-lab-research/soromox/pull/209).
- Standardized example mounting declarations with named poses and conventional
  world-down gravity, and aligned Section Vf rendering with zero gravity; see
  [PR #208](https://github.com/phi-lab-research/soromox/pull/208).
- Open3D and Viser swept backbones now preserve circular, elliptical, and
  rectangular cross-sections, including dimensions that vary with abscissa;
  see [PR #200](https://github.com/phi-lab-research/soromox/pull/200).

### Performance

- Refreshed the committed FP64 parallel-rollout measurements on an NVIDIA RTX
  5090 through batch size 1,024. Automatic backend selection resolves to Warp
  for GVS; relative to batch size 1, GVS throughput reaches 679.7× for one
  segment and 133.6× for 32 segments at batch size 1,024. The 32-segment case
  peaks at batch size 512 and is 1.2% lower at 1,024; see the [benchmark
  protocol](https://github.com/phi-lab-research/soromox/blob/v0.4.1/paper_results/secIVb_parallel_rollouts_gpu/README.md) and
  [PR #205](https://github.com/phi-lab-research/soromox/pull/205).

### Breaking changes

- Corrected the `PlanarPCS` threadlike routing convention so a positive
  material-`y` offset shortens under positive `kappa_z`. Existing planar
  threadlike models that compensated for the previous sign must update their
  routing offsets or actuator directions.
- Renamed the Viser `cylinder_sections` and Open3D `tube_resolution` options to
  the geometry-neutral `cross_section_resolution`; see
  [PR #200](https://github.com/phi-lab-research/soromox/pull/200).
- Renamed `AffineJointTransmission` and `AffineJointTransmissionParams` to
  `AffineGeneralizedCoordinateTransmission` and
  `AffineGeneralizedCoordinateTransmissionParams` to reflect support for
  rigid-joint, continuum, and hybrid generalized coordinates; see
  [PR #187](https://github.com/phi-lab-research/soromox/pull/187).

### Fixed

- Fixed analytical gravitational forces for rotated mounts in
  `ArticulatedSoftRobot` and `PlanarHSA`; see
  [PR #209](https://github.com/phi-lab-research/soromox/pull/209).
- Set Viser scenes to +Z-up while preserving explicit camera-up selections; see
  [PR #208](https://github.com/phi-lab-research/soromox/pull/208).
- Corrected the Section Ve camera and render artifacts so +Z gravity appears
  downward; see [PR #208](https://github.com/phi-lab-research/soromox/pull/208).
- Fixed `DynamicalSystem` API documentation to avoid assuming second-order
  `[q, qd]` states or configuration-only projection; see
  [PR #206](https://github.com/phi-lab-research/soromox/pull/206).
- Fixed Viser discrete cross-section markers to match Open3D: circular,
  rectangular, and elliptical sections now use spheres, boxes, and ellipsoids,
  respectively; see [PR #200](https://github.com/phi-lab-research/soromox/pull/200).
- Fixed Open3D and Viser lofting across link boundaries, which produced a short
  shape-morphing funnel when adjacent links used different cross-sections.
- Fixed Open3D swept meshes reusing the first endpoint cross-section at both
  ends, which previously rendered tapered profiles as piecewise-constant.

### Documentation

- Added the [Simulation Integrators](../api/simulation/integrators.md) API guide,
  including solver compatibility and floating-base integration caveats.
- Documented the low-dimensional soft-pendulum coordinate, actuation, material,
  and rigid-body-assumption conventions; see
  [PR #187](https://github.com/phi-lab-research/soromox/pull/187).

## [0.4.0] - 2026-09-01

### Added

- Added explicit JAX and Warp execution backends for `PlanarPCS`, `PCS`, and
  `GVS`, with automatic backend selection, typed launch parameters, reusable
  APIs under `soromox.execution`, and arbitrary positive PCS quadrature counts.
  The Warp implementation provides fused forward-kinematics, full inertial
  Jacobian, dynamics-term, and forward-dynamics paths; allocation-free,
  CUDA-graph-capturable launchers; and direct-effort fusion for built-in linear
  threadlike actuation.
- Added native matrix-free Warp products for `J(q, s) @ qd` and
  `sum_s J(q, s).T @ wrench_s`. These paths reuse caller-owned workspace and
  floating-frame state instead of materializing a Jacobian at every spatial
  sample.
- Added fixed and floating-base configurations across all system families,
  including planar and quaternion base poses, distinct configuration and
  velocity dimensions, world-frame base velocities and wrenches, vectorized
  JAX composition, and specialized Warp execution; see
  [Floating-base systems](../user-guide/floating-base-systems.md).

### Changed

- Reworked the execution layer around shared quaternion, `SO(2)`, `SO(3)`,
  `SE(2)`, and `SE(3)` primitives and explicit operand/output contracts, so the
  same public model methods can dispatch to optimized JAX or Warp paths without
  changing the model definition.
- Reduced GVS dynamics assembly to compact strain bases and bounded active-DOF
  prefixes, and reused intermediate velocity and floating-root rotation terms.
- Made effort laws declare which transmission states they need. `DirectEffort`
  now skips unused actuator-coordinate and velocity evaluation, and each
  actuator moment matrix is assembled only once.
- Made the system-method and parallel-rollout benchmarks device-selectable and
  reproducible. Results now record source revision, software versions,
  precision, accelerator, CPU affinity, warmup, and synchronized sample data;
  GPU requests no longer fall back silently to CPU.

### Performance

- Fresh FP64 comparisons against v0.3.0 used Python 3.12.13, JAX 0.11.0, and
  Warp 1.16.0. CPU runs were restricted to an otherwise-idle performance core
  of an Intel Core Ultra 9 285K with all library thread counts set to one; GPU
  runs used an otherwise-idle NVIDIA RTX 5090. The main grid covered
  `PlanarPCS`, `PCS`, and order-1 `GVS`; 1, 2, 8, 16, and 32 segments; batches
  1, 16, 64, 256, and 1024; five-point quadrature; and forward kinematics,
  full inertial Jacobians, fused pose-plus-Jacobian evaluation, JVP, VJP,
  dynamics terms, and forward dynamics. Kinematics cases evaluated 60 spatial
  samples per system, whereas each dynamics case evaluated one batched state,
  so their absolute times are not directly comparable. Results are medians of
  seven synchronized samples after five warmups.
- Relative to v0.3.0 across the 25 segment/batch combinations, JAX GVS
  dynamics terms and forward dynamics improved by geometric means of 1.17× and
  1.14× on CPU and 1.10× and 1.08× on GPU. At 32 segments and batch 1024,
  terms/forward time fell 15.5%/14.1% on CPU and 21.2%/17.7% on GPU. GVS
  kinematics, JVP, and VJP remained near parity, as did the corresponding
  release-over-release `PlanarPCS` and `PCS` paths.
- An eight-segment discretization sweep used batches 1, 256, and 1024; three-
  and nine-point quadrature for `PlanarPCS` and `PCS`; and GVS strain-order/
  quadrature pairs 0/5, 3/7, and 5/9. At batch 1024, order-5 GVS JAX dynamics
  terms/forward dynamics improved 15.0%/14.1% on CPU and 29.8%/22.8% on GPU
  relative to v0.3.0. `PlanarPCS` and `PCS` quadrature sweeps showed no
  consistent release-over-release shift beyond run-to-run variation.
- For the main grid, current Warp versus current JAX improved full inertial
  GVS Jacobians by a 3.38× geometric mean on CPU and 10.88× across the 24
  matched GPU cases; fused GVS pose-plus-Jacobian evaluation improved 3.37×
  and 11.17×. GPU Warp also
  improved full Jacobians by 1.35× for `PlanarPCS` and 2.53× for `PCS`. Across
  all 25 matched GPU segment/batch cases, Warp/JAX geometric-mean speedups for
  dynamics terms/forward dynamics were 1.00×/1.62× for `PlanarPCS`,
  0.94×/1.16× for `PCS`, and 2.00×/1.77× for `GVS`; the value below one means
  that PCS dynamics terms alone were about 7% slower under Warp even though PCS
  forward dynamics was 16% faster. Individual terms/forward cases ranged from
  0.22–3.29×/0.89–2.80× for `PlanarPCS`, 0.33–2.47×/0.33–2.24× for `PCS`, and
  0.35–5.53×/0.41–4.44× for `GVS`. At batch 256 across the five segment counts,
  the corresponding geometric means were 1.11×/1.93×, 1.25×/1.43×, and
  2.70×/2.22×. The minima principally expose fixed launch cost for one-segment
  terms and under-occupied persistent chain kernels at 32 segments and batch 1;
  the maxima occurred at batch 1024. At 32 segments and batch 1024, the dense
  JAX GVS Jacobian case exhausted the RTX 5090's 32-GB memory while Warp
  completed it; Warp also improved terms/forward time by 1.27×/1.20×.
  In the quadrature sweep, GPU Warp terms/forward geometric-mean speedups were
  1.93×/2.66× at three points and 1.87×/1.80× at nine points for `PlanarPCS`,
  and 1.46×/2.05× and 1.42×/1.78× for `PCS`. Small GPU workloads can still
  favor JAX.
- CPU Warp is primarily a dense-kinematics optimization: its full Jacobian
  geometric means improved 1.46× for `PlanarPCS`, 1.50× for `PCS`, and 3.38×
  for `GVS`, but JAX was 1.82×/1.78× faster overall for GVS dynamics terms /
  forward dynamics. In the high-order sweep at batch 1024, Warp improved
  order-0 terms/forward dynamics by 1.38×/1.34×, but was 1.46×/1.41× slower at
  order 3 and 1.79×/1.70× slower at order 5. The CPU `auto` policy therefore
  continues to select JAX. On GPU at the same batch, Warp's terms/forward
  speedups tapered from 4.25×/3.68× at order 0 to 2.02×/1.64× at order 3 and
  1.21×/1.14× at order 5; the smallest order-5 cases still favored JAX.
- Native matrix-free Warp JVP/VJP was compared with dense Warp Jacobian
  materialization at eight segments, 60 samples, and batches 1, 16, 64, 256,
  and 1024. CPU JVP/VJP speedups ranged from 1.60–4.22×/1.31–5.47× for
  `PlanarPCS`, 4.05–6.90×/3.02–5.18× for `PCS`, and
  3.27–5.58×/1.59–1.98× for `GVS`; GPU ranges were
  3.43–4.62×/3.22–4.67×, 1.77–7.22×/1.91–5.15×, and
  2.08–7.89×/2.00–5.29×, respectively. Directional workspace was 21.5×,
  43.0×, and 83.6× smaller than dense materialization. These measurements used
  five warmups and the median of seven runs with 20 synchronized iterations.

### Breaking changes

- Changed all SoRoMoX quaternion coordinates to the scalar-last Hamilton
  convention `[qx, qy, qz, qw]`, including spatial base poses, operational-space
  poses, floating-base state, and JAX and Warp execution. Code that constructs
  or indexes quaternions directly must use the new coordinate order.
- Replaced the ambiguous `SoftRobot.num_dofs` attribute with explicit
  `num_internal_dofs`, `num_coordinates`, and `num_velocities` dimensions.
  Code that allocates configurations, velocities, or internal controller state
  must now select the corresponding dimension explicitly.
- Removed mounting poses from physical parameter PyTrees. Constructors retain
  the `base_pose` argument for fixed mounting, models expose the resolved value
  as `fixed_base_pose`, and `with_fixed_base_pose(...)` updates a fixed
  mounting independently of `with_params(...)` and `update_params(...)`.
- Renamed abscissa-only batch APIs to identify their mapped argument:
  `forward_kinematics_batched(...)` is now
  `forward_kinematics_abscissa_batched(...)`, `jacobian_batched(...)` is now
  `jacobian_abscissa_batched(...)`, and the body-frame, inertial-frame, and
  Jacobian-time-derivative variants follow the same `*_abscissa_batched`
  convention. The old names have been removed.
- Moved generic actuator-visualization adaptation out of
  `SoftRobot.actuator_visual_layers(...)` and into
  `soromox.rendering.actuator_visual_layers(...)`. Renderers continue to adapt
  standard `SoftRobot` systems automatically, while robot-defined hooks remain
  available for specialized visualization behavior.

### Fixed

- Fixed forward-kinematics, Jacobian, and energy custom JVPs to preserve
  derivatives with respect to dynamic model leaves, including fixed mounting
  poses and gravity updated inside compiled functions, across JAX and
  accelerated execution paths.
- Fixed GVS abscissa-batched partial-cell poses and inertial Jacobians so
  rotational strain-basis values consistently honor
  `scale_rotational_basis_by_length` for every supported basis family.

### Documentation

- Added an
  [Execution Devices and Backends](../user-guide/execution-devices-and-backends.md)
  guide, a backend-selection example in the Quick Start, and API reference
  pages for execution configuration and the reusable GVS and PCS Warp
  interfaces.
- Documented the low-dimensional soft-pendulum coordinate, actuation, material,
  and rigid-body-assumption conventions.

### Contributors

- Thanks to [@vdperfetta01](https://github.com/vdperfetta01) for sustained
  review of the GVS optimization, execution-backend, floating-base, and API
  changes in [PR #174](https://github.com/phi-lab-research/soromox/pull/174),
  [#177](https://github.com/phi-lab-research/soromox/pull/177),
  [#181](https://github.com/phi-lab-research/soromox/pull/181),
  [#183](https://github.com/phi-lab-research/soromox/pull/183),
  [#184](https://github.com/phi-lab-research/soromox/pull/184),
  [#185](https://github.com/phi-lab-research/soromox/pull/185), and
  [#186](https://github.com/phi-lab-research/soromox/pull/186), including identifying a
  test failure before merge.
- Thanks to [@mohammedtarnini](https://github.com/mohammedtarnini) and
  [@Johannap1](https://github.com/Johannap1) for reviewing the GVS assembly
  optimization in [PR #174](https://github.com/phi-lab-research/soromox/pull/174).

## [0.3.0] - 2026-08-25

### Added

- Shared continuum-component APIs under `soromox.systems.components` for link,
  joint, cross-section, and isotropic-material parameters and specifications.
- Common `from_links`, `params_from_links`, `update_link_params`,
  `link_matrices_from_material`, and `with_isotropic_material` workflows for
  PCS and PlanarPCS, with the same material/update APIs on GVS.
- GVS joint stiffness and damping parameters that participate in global matrix
  assembly, plus `update_joint_params` for immutable joint-local updates.
- Differentiable unit-response mappings from Young's modulus with either shear
  modulus or Poisson's ratio, plus optional material damping, to canonical
  generalized link matrices.
- Continuum-component, parameter-update, and material-optimization
  documentation with complete PCS and GVS examples.

- Compiled parameter-update examples and regression coverage for every public
  system family, routed actuators, passive elements, gradients, eager cache
  refreshes, static-structure rejection, and no-retrace same-layout updates.

### Changed

- Accelerated PlanarPCS, PCS, and GVS forward dynamics through fused dynamics
  assembly, causal Jacobian propagation, and matrix-free Lie-algebra actions.
  Compared with v0.2.3 across one-environment CPU and 256-environment GPU
  benchmarks with 1, 4, 8, and 16 segments, warm runtime improved in every
  measured case: 1.06–2.21x for PlanarPCS, 1.32–8.28x for PCS, and 1.30–5.36x
  for GVS. At 16 segments on GPU, temporary memory decreased from 459 MB to
  95 MB, 1.73 GB to 270 MB, and 3.02 GB to 128 MB, respectively.
- Routed exact inverse-dynamics controllers through the contracted
  `dynamics_terms` interface and fused actuation- and operational-space term
  transformations to avoid repeated inertia, Coriolis, gravity, Jacobian, and
  matrix-factorization work. Across affected PCS and GVS controller paths with
  one and four segments, this reduced runtime by 38.3% on a geometric-mean
  basis (up to 55.9%).

### Fixed

- Made the Open3D viewer's Q/Esc shortcuts close windows cleanly so execution
  continues after the viewer exits.
- Made bound-aware finite-difference Jacobians compatible with JAX immutable
  arrays and documented the `numerical_jacobian` utility.

### Contributors

- Thanks to [@matteodv99tn](https://github.com/matteodv99tn) for his
  contributions to [PR #156](https://github.com/phi-lab-research/soromox/pull/156).
- Thanks to [@ivrolan](https://github.com/ivrolan) for his contributions to
  [PR #162](https://github.com/phi-lab-research/soromox/pull/162).
- Thanks to [@mohammedtarnini](https://github.com/mohammedtarnini) for his
  suggesting the improvement implemented in
  [PR #166](https://github.com/phi-lab-research/soromox/pull/166).

## [0.2.3] - 2026-08-19

### Added

- Reverse-mode-safe numerical primitives, strict singularity diagnostics, and
  pytree finiteness reporting for locating and handling degenerate model
  configurations.
- Public, dtype-aware ``jacobian_coefficients`` for forward and inverse
  Lie-group Jacobians, together with a reproducible Lie-algebra benchmark
  covering primal, Jacobian, Hessian, and analytic constant-strain derivative
  paths.
- Public ``constant_strain.se2.operators`` and
  ``constant_strain.se3.operators`` bundles with a fixed named result for
  callers that need adjoints, tangents, and an optional analytic tangent
  derivative at the same strain and arclength.
- Public ``se2`` and ``se3`` left Jacobians and analytic directional
  derivatives for accumulated Lie-algebra coordinates, independent of any
  constant-strain rod interpretation.
- Public ``constant_strain.se3.tangent_and_derivative`` for callers that need
  the selective tangent pair without constructing unused adjoint operators.
- An offline Section Vd post-processing renderer for saved optimization
  trajectories, with reproducible tracking plots, MP4 animations, optional GIF
  conversion, and intermediate metrics.

### Changed

- Harmonized PCS, PlanarPCS, and GVS around nested `params.link` ownership,
  descriptive public construction names, shared link/joint specifications, and
  canonical per-link generalized stiffness and damping matrices.
- Moved shared `LinkSpec` and `JointSpec` functionality out of the GVS package;
  GVS now retains only segment, strain-basis, quadrature, and runtime concepts
  specific to variable-strain mechanics.
- Simplified cross-section parameters to coefficient arrays populated by link
  factories; constant values and `LinearProfile` cover constant and linearly
  varying geometry without a profile-parameter class hierarchy.
- Made isotropic material parameters caller-owned construction/optimization
  PyTrees instead of duplicating material and generalized-matrix
  representations inside system parameters.
- Made geometry updates refresh material unit-response operators without
  silently replacing explicitly supplied canonical matrices.
- Reworked ``SO(3)``, ``SE(2)``, and ``SE(3)`` exponential/logarithmic maps,
  constant-strain adjoint and tangent operators, and PlanarPCS pose integration
  around stable closed forms and high-order near-zero series. Constant-strain
  tangent derivatives remain explicit analytic production paths; runtime
  autodiff is used only as a test oracle.
- Organized constant-strain operators into dedicated ``se2`` and ``se3``
  modules with unsuffixed names. General left-Jacobian machinery now belongs
  to the rigid-body Lie-algebra modules; the constant-strain package retains
  arclength scaling, prepared powers, rod-specific adjoints, and the shared
  ``ConstantStrainOperators`` result.
- Fused repeated constant-strain operator evaluation in PlanarPCS, PCS, and
  GVS. The planar path uses direct SE(2) blocks; the spatial operators share
  exact fourth-order matrix powers and tangent coefficients. PCS additionally
  prepares arclength-independent powers once per segment, assembles transported
  tangents directly, and propagates the contracted ``Jd @ qd`` needed by
  forward dynamics instead of materializing unused matrices. PlanarPCS and GVS
  now use the same contracted-derivative strategy in their dynamics-only
  recurrences while preserving full Jacobian derivatives in public kinematics.
- Replaced generated symbolic PlanarHSA expressions with a JAX-native
  PlanarPCS implementation, reusing shared planar kinematics, Jacobians,
  quadrature, and dynamics; migrated parameter files to the descriptive
  ``reference_strain`` schema and removed the obsolete symbolic and
  legacy-parameter modules.
- Compared with ``main`` on CPU/JAX 0.11.0 across five fresh processes, the
  40-case Lie benchmark reduced geometric-mean steady-state and compile time by
  24.3% and 5.3%. A fresh raw before/after table is reported in this PR for
  PlanarPCS, PCS, and GVS.

- Updated the dependency metadata and lockfile for a CUDA 13-enabled JAX and
  PyTorch stack, and declared `ipywidgets` with the optional Open3D extras.
- Simplified rendering, example, paper-result, and complete installations by
  removing an unused video-encoding package; video output continues to use the
  system `ffmpeg` executable.
- Consolidated the Section Vd control-gain optimization scripts around a shared,
  testable optimization loop and independently configured collocated and
  synergistic cases, with shared CLI/output helpers, explicit output locations,
  overwrite protection, paper-result iteration defaults, ``gamma`` derived from
  a configurable tendon-length error scale for collocated integral saturation
  (default 10 mm), finite saturation-parameter validation, stale-artifact
  documentation, and consistent NumPy archive, pickle, and diagnostic-figure
  handling. Diagnostic figures are always saved,
  the obsolete ``--save-figures`` switch is no longer needed, and the primary
  optimization data is persisted before plotting or interactive rendering
  begins; saved trajectory diagnostics can be rendered without rerunning
  optimization.
- Normalized explicit continuous-rollout `save_ts` sequences to JAX arrays and
  preserved traced initial times for JIT-compiled and vectorized open- and
  closed-loop rollouts.

### Fixed

- Made same-PyTree, same-shape, same-dtype system, environment, actuator,
  passive-element, and isotropic-material replacements usable inside
  JIT-compiled code. Concrete eager calls retain value validation, while traced
  calls enforce the statically observable type and shape contract.
- Split parameter validation into explicit `validate_structure()` and
  `validate_values()` subclass hooks, with framework-owned eager and traced
  dispatch for intrinsic and model-structure-dependent validation. Closed-over
  concrete values are checked at JAX trace time, while dynamic leaves retain
  structure-only validation. Component-to-robot checks use the same structural
  and concrete-value phases.
- Reused I-SUPPORT routing spans and McKibben joint-pair topology during
  compiled numeric updates, and kept GVS cross-section index dtypes stable when
  refreshing parameter-dependent caches.
- Included stored GVS joint stiffness and damping in global stiffness and
  damping assembly.
- Resolved omitted GVS padding values in the advanced `GVS(params, structure)`
  constructor and aligned rectangular geometry output with the shared
  `[height, width]` cross-section convention.
- Normalized caller-provided isotropic material sequences to JAX arrays and
  rejected non-finite or nonphysical link geometry, density, and material
  values during concrete construction and replacement.
- Migrated examples, benchmarks, and paper case studies to the harmonized PCS
  and GVS parameter APIs.
- Kept values and reverse-mode gradients finite at degenerate normalization,
  division, square-root, inverse-kinematics, and thread-routing sites across
  PCS, GVS, Planar HSA, articulated, McKibben, rotation, and reference-trajectory
  code paths.
- Sanitized inactive square-root and quotient inputs in SO(3)/SE(3) magnitude
  and quaternion-conversion branches, preventing batched selection from
  exposing NaNs under nested JVP/reverse-mode transforms; the SoftRobot
  forward-kinematics and spatial-Jacobian regressions from PR #148 now pass.
- Kept Lie exponential/logarithmic values, first derivatives, and Hessians
  finite and accurate at zero and small rotations, including batched SE(2) and
  arbitrary-axis SE(3) inputs, without adding autodiff to production paths.
- Made simulation benchmark timing treat Python solver/save parameters as static
  JAX arguments so the existing rollout benchmark can compile and run.
- Prevented automatically generated continuous-rollout save grids from
  overshooting the requested final time, while always including that endpoint
  exactly for both divisible and non-divisible save intervals.
- Set the Section Vd collocated and synergistic optimization defaults to the
  100 iterations used by the paper-result histories, and document that setting
  in the reproduction commands.
- Corrected Section Vd loss/parameter history pairing, rejected non-finite
  optimization candidates, and selected the best collocated and synergistic
  plotting batches independently.
- Guarded the collocated optimization reference against transient setpoints and
  collapsed tendon paths by using stable asymmetric tensions and failing fast
  when the generated steady state is unsuitable for reverse-mode optimization.
- Reported Open3D window-creation failures explicitly, with a clear error for
  environments that lack a usable display or OpenGL context.

### Breaking changes

- Removed flat PCS and PlanarPCS link/material fields. Access link data through
  `params.link`, and construct systems with `from_links` or
  `params_from_links`.
- Removed the global PCS damping matrix and cross-link damping coupling. Supply
  one generalized damping block per link.
- Removed `GVSLinkParams` and GVS-local exports of shared link, joint, and
  cross-section specifications. Import shared types from `soromox.systems` or
  `soromox.systems.components`.
- Replaced abbreviated GVS construction fields such as `E`, `nu`, `rho`,
  `eta`, `L`, `r_i`, and `r_f` with descriptive material, geometry, and profile
  arguments.
- Moved `reference_strain` from `StrainBasisSpec` to `LinkSpec`; basis specs now
  describe only the selected strains and basis order.
- No compatibility aliases are provided.

## [0.2.2] - 2026-08-11

### Added

- Configurable, base-aligned ground planes for the Matplotlib, Open3D, and Viser
  renderers, including inherited support in the I-SUPPORT and UMArm renderers.
- A top-level Paper & Results documentation page with CPU and GPU benchmarks,
  all six application case studies, reproduction pointers, and curated
  web-optimized figures, animations, and videos from the SoRoMoX paper.
- A responsive core-renderer gallery, system-specific rendering samples, and a
  concise top-level contributor guide.

### Changed

- Improved Open3D and Viser efficiency for multi-robot animations with
  renderer-owned vectorized actuator geometry, batched actuator and sphere
  scene objects, automatically merged multi-robot Open3D backbones, and
  instanced or merged Viser geometry with one atomic transaction per frame.
  Viser ground planes now follow the complete batched layout. This substantially
  reduces backend registrations and browser scene handles without adding
  trajectory-rendering concerns to soft-robot mechanics. In a 16-robot,
  80-point, eight-frame
  benchmark, merged Open3D improved initial/frame rendering by 21.0x/2.7x
  (6.51 s to 0.31 s and 41.2 ms to 15.1 ms), while batched Viser improved full
  swept-video/browser-capture time by 2.3x/3.6x (27.9 s to 12.0 s and 2.98 s
  to 0.83 s) with 38.5x fewer live handles.
- Separated Section Vf reinforcement-learning rollout generation from rendering:
  trained and uniform-random baseline trajectories now retain the full parallel
  batch under `data/traj`, while the shared offline renderer derives single-arm
  or automatically framed grid MP4/GIF names from its input data under
  `outputs` and uses the paper's visual style. Renamed the canonical artifacts
  around policy state and environment count, versioned the current trajectory
  and render artifacts, and moved Section Vf MP4/GIF storage to Git LFS.
- Applied the shared camera field of view and tighter scene framing to
  Matplotlib's 3D renderer, bringing its gallery view closer to Open3D and
  Viser while retaining metric axes.
- Standardized the renderer gallery around consistent robot geometry, colors,
  ground planes, and framing, with tighter I-SUPPORT and UMArm close-ups.
- Refocused the README and documentation home on the JAX-native model
  implementations for articulated and continuum soft robots, their
  control-oriented interface, installation, performance, and first use.
- Reorganized the rendering documentation into an overview and gallery,
  backend API guide, and shared configuration reference; normalized Python
  examples throughout the generated package documentation as fenced code.
- Made the SoRoMoX arXiv preprint the primary academic citation, centralized
  citation guidance, and retained an exact-release software citation for
  reproducibility-sensitive work.
- Kept Citation at the top level of the documentation navigation immediately
  after Paper & Results, and grouped the supported systems following the paper.
- Placed Actuation before Control in the API navigation and removed the
  outdated symbolic-derivation documentation page.
- Moved detailed contributor and documentation tooling into the development
  guide and made `VERSION_BUMP_README.md` the authoritative maintainer release
  workflow, including the branch, pull-request, tag, and recovery procedures.
- Added Twine to the development dependency set so the documented distribution
  validation command is available in the project environment.
- Separated backend-specific renderer coverage into dedicated Matplotlib,
  Open3D, and Viser test modules, leaving the shared base-renderer tests focused
  on backend-independent behavior.
- Removed the obsolete duplicate actuation overview page in favor of the
  structured actuation documentation section.

### Fixed

- Renamed the operational-space Viser renderer test module and made Section Vf
  tests skip cleanly when optional paper dependencies are unavailable,
  preventing full-suite collection failures.
- Corrected the I-SUPPORT dynamic-model DOI and added platform references to
  the I-SUPPORT and McKibben UMArm system pages.

## [0.2.1] - 2026-08-03

### Added

- Section-scoped `paper_results/` workflows that colocate generation and
  plotting code, source or generated data, canonical figures and videos, and
  reproduction instructions for the results reported in the paper.
- Reproducible PCS configuration- and operational-space control case studies
  with shared simulation, plotting, serialization, Viser, phase-separated RMSE,
  and canonical paper-figure workflows.
- A shared Matplotlib publication style and case-specific figure composers for
  consistent typography, sizing, colors, labels, grids, and legends.
- Focused Section Vc tests for case-relative paths, NPZ schemas, overwrite
  protection, plotting, controller setup, trajectory primitives, and rendering.
- Complete Section IVa, IVb, Va, Vd, Ve, and Vf generation workflows alongside
  their paper data and outputs, including released RL checkpoints.
- Reproducible Section Vc evaluation metrics for all six configuration
  coordinates and geometric operational-space pose tracking, with canonical
  NPZ and JSON artifacts and a human- or machine-readable reporting CLI.
- A publication-sized Section Vc composite figure combining configuration-space
  comparisons, operational-space tracking and errors, and chronological
  experiment snapshots in committed PDF and SVG outputs.

### Changed

- Separated lightweight demonstrations under `examples/` from complete
  publication reproduction workflows and datasets under `paper_results/`.
- Made generated example figures and videos topic-local instead of writing them
  to the repository root, and organized paper sections into independent
  `code/`, `data/`, and `outputs/` ownership.
- Made affected example and paper entry points independent of the current
  working directory, added configurable artifact paths and overwrite guards,
  and migrated visualization workflows to the current renderer APIs.
- Standardized the Section Vc paper figures around full-width
  configuration-space tracking and partial-feedback-linearization
  operational-space tracking, with explicit strain labels and prominent
  reference trajectories.
- Store trained model checkpoints through Git LFS while leaving generated
  example artifacts and noncanonical paper diagnostics ignored.
- Made the built-in `tanh` PID integral-error saturation unit preserving as
  `Gamma^-1 tanh(Gamma e)`, retained unit slope at the origin, and validated
  scalar, vector, and matrix saturation parameters against their required
  positivity and shape constraints.
- Applied separate physical integral-error saturation scales to rotational and
  linear Section Vc strains, regenerated the canonical data and figures, and
  added steady-state regulation MAE over the final 10% of each evaluated
  setpoint interval.
- Refactored Viser sequence rendering around deterministic scene and frame
  hooks, synchronized video and lossless snapshot capture, explicit snapshot
  validation, and a render-only workflow for the operational-space paper scene.

### Fixed

- Rejected paused or looping playback modes for finite Viser video exports.
- Included `cbfpy` in the test dependency set so the Section Ve rendering tests
  collect across every supported Python version.
- Corrected the documented Section Vc steady-state evaluation window from the
  final quarter to the final 10% (0.3 s) of each 3 s setpoint interval.

## [0.2.0] - 2026-07-29

### Added

- First SoRoMoX package release published to PyPI.
- `ArticulatedSoftRobot` spatial serial-chain system with optional joint
  stiffness and damping, dense matrix dynamics, ABA forward dynamics, examples,
  documentation, and benchmark coverage.
- Geometric Variable-Strain (GVS), tendon-actuated GVS, I-SUPPORT, and
  McKibben-actuated UMArm models.
- Model-based control, system-identification, residual-learning, reinforcement
  learning, rendering, and CPU/GPU benchmarking examples.
- Open3D and Viser renderers with trajectory, actuator, and video support.

### Changed

- Generalized continuum actuation around composable threadlike actuation models.
- Standardized system, geometry, Lie algebra, operational-space, actuation-space,
  parameter, and base-pose APIs.
- Declared support for Python 3.11 through 3.14 and migrated the documentation
  build to Zensical.
- Set JAX 0.10.0 and Diffrax 0.7.2 as the minimum numerical dependency
  versions validated by CI.
- Expanded the software authorship and citation metadata.

### Fixed

- Corrected dynamics, Jacobian, rendering, control, rollout, and multi-segment
  I-SUPPORT behavior across the supported systems.

## [0.1.0] - 2025-09-01

### Added

- Initial SoRoMoX development milestone.

### Features

- Fast, parallelizable, and differentiable soft robot models implemented in JAX
- Implemented systems:
  - N-link pendulum
  - Planar Piecewise Constant Strain (PCS) continuum soft robot
  - Spatial Piecewise Constant Strain (PCS) continuum soft robot
  - Planar Handed Shearing Auxetics (HSA) robot

---

## Version History

- **v0.1.0**: Initial release with core functionality
<!-- - **Future**: Planned additions include 3D robot models, additional soft robot types, and enhanced visualization tools -->

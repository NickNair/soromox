<div align="center">
  <img src="docs/assets/logo/soromox_logo.png" alt="SoRoMoX logo" width="400"/>

  # Soft Robot Models in jaX (SoRoMoX)
</div>

<div align="center">

[![Test](https://github.com/phi-lab-research/soromox/actions/workflows/test.yml/badge.svg)](https://github.com/phi-lab-research/soromox/actions/workflows/test.yml)
[![PyPI version](https://badge.fury.io/py/soromox.svg)](https://pypi.org/project/soromox/)
[![arXiv](https://img.shields.io/badge/arXiv-2608.06650-b31b1b.svg)](https://arxiv.org/abs/2608.06650)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/github/license/phi-lab-research/soromox.svg)](https://github.com/phi-lab-research/soromox/blob/main/LICENSE.txt)
[![Documentation](https://img.shields.io/badge/docs-live-brightgreen.svg)](https://phi-lab-research.github.io/soromox/)

</div>

SoRoMoX is a fully numerical, JIT-compilable Python/JAX implementation of
control-oriented models for articulated and continuum soft robots. It provides
articulated soft-robot, piecewise-constant strain (PCS), and geometric variable
strain (GVS) models through a common interface for kinematics, dynamics,
energies, Jacobians and derivatives, and forward dynamics. Because the
numerical core is JAX-native, these model computations can be JIT-compiled,
automatically differentiated with respect to states, inputs, and physical
parameters, batched, and executed on CPUs, GPUs, and TPUs.

<p align="center">
  <img src="docs/assets/paper/soromox-overview.png" alt="Overview of SoRoMoX model families, JAX-native numerical infrastructure, and application case studies" width="900"/>
</p>

Model-based controllers and rendering backends complement the core model
implementations. The accompanying paper benchmarks the numerical stack and
uses six application case studies to demonstrate differentiability,
parallelization, and the control-oriented model interface.

## Reproduce the paper

The **[SoRoMoX paper experiments](https://github.com/phi-lab-research/soromox-paper-experiments)** repository contains the experiment
code, datasets, checkpoints, and publication figures. Its
[experiment index](https://github.com/phi-lab-research/soromox-paper-experiments/blob/main/paper_results/README.md)
maps each paper section to reproduction instructions and a pinned environment.
Use this repository for the reusable library and API examples.

## Models and numerical interface

- **Soft robot model implementations:** articulated soft-robot, PCS, and GVS
  formulations implemented numerically in Python/JAX.
- **JAX-native execution:** JIT compilation, automatic differentiation with
  respect to states, inputs, and parameters, vectorization with `vmap`, and
  CPU/GPU/TPU execution.
- **Control-oriented quantities:** backbone kinematics, Jacobians and their
  derivatives, inertia matrices, Coriolis, gravitational, elastic, and damping
  terms, energies, actuation maps, and forward dynamics.
- **Composable actuation and systems:** generalized-coordinate/strain,
  threadlike, McKibben, and functional-metamaterial actuation across planar and
  spatial examples.
- **Model-based control implementations:** configuration-, operational-, and
  actuation-space controllers, including potential compensation,
  computed-torque, and impedance controllers.
- **Rendering:** Matplotlib, Open3D, Viser, and OpenCV backends for static,
  interactive, real-time, and recorded visualizations.

Following the model organization in Table II of the paper:

| Model family | Planar implementation | Actuation modalities | Example instantiations |
| --- | --- | --- | --- |
| Articulated soft robot | [Soft pendulum](https://github.com/phi-lab-research/soromox/tree/main/examples/simulation/pendulum) | Generalized-coordinate (joint-torque), articulated-tendon, and McKibben actuation | [UMArm](https://phi-lab-research.github.io/soromox/api/systems/articulated/mckibben-umarm/) |
| Piecewise constant strain (PCS) | [Planar PCS](https://github.com/phi-lab-research/soromox/blob/main/examples/simulation/pcs/simulate_planar_pcs.py) | Generalized-strain, threadlike, and functional-metamaterial (HSA) actuation | [I-SUPPORT](https://phi-lab-research.github.io/soromox/api/systems/pcs/isupport/) and [planar HSA](https://phi-lab-research.github.io/soromox/api/systems/pcs/planar-hsa/) |
| Geometric variable strain (GVS) | — | Generalized-coordinate and threadlike actuation | [Tapered cable-driven soft tentacle](https://github.com/phi-lab-research/soromox/blob/main/examples/simulation/gvs/simulate_tendon_actuated_gvs.py) |

## Renderer examples

The renderer gallery uses the same soft-tentacle scene to compare backends and
scene presets. These examples show the neutral studio preset in Open3D and the
technical preset in Viser:

<p align="center">
  <a href="https://phi-lab-research.github.io/soromox/api/rendering/presets/">
    <img src="docs/assets/rendering/presets/open3d_neutral.png" alt="Open3D neutral studio preset" width="48%"/>
  </a>
  <a href="https://phi-lab-research.github.io/soromox/api/rendering/presets/">
    <img src="docs/assets/rendering/presets/viser_technical.png" alt="Viser technical preset" width="48%"/>
  </a>
</p>

Generate the gallery with
`python examples/rendering/preset_gallery.py --backend open3d` or
`--backend viser`. See the [full preset gallery](https://phi-lab-research.github.io/soromox/api/rendering/presets/)
for all six styles and both backends.

## Installation

Install the core package from PyPI:

```bash
python -m pip install soromox
```

With [uv](https://docs.astral.sh/uv/):

```bash
uv pip install soromox
```

Optional extras add the dependencies needed for a workflow:

```bash
python -m pip install "soromox[rendering]"     # all rendering backends
python -m pip install "soromox[examples]"      # runnable examples
python -m pip install "soromox[rl]"            # reinforcement learning examples
```

For an editable source installation:

```bash
git clone https://github.com/phi-lab-research/soromox.git
cd soromox
python -m pip install -e .
```

Contributors can add development extras with
`python -m pip install -e ".[dev,docs,examples]"`; see
[CONTRIBUTING.md](https://github.com/phi-lab-research/soromox/blob/main/CONTRIBUTING.md)
for tests and tooling.

## Quick start

Run a simulation from the example catalogue:

```bash
python examples/simulation/pendulum/simulate_pendulum.py
python examples/simulation/pcs/simulate_planar_pcs.py
```

The [Quick Start](https://phi-lab-research.github.io/soromox/user-guide/quick-start/)
introduces model construction, simulation, control, and rendering. The
[examples catalogue](https://phi-lab-research.github.io/soromox/user-guide/examples/)
maps complete scripts to the supported models and workflows.

## Performance

SoRoMoX reaches up to **26.4× the simulation throughput of SoRoSim** using
JAX on one Intel Core Ultra 9 285K performance core. Throughput is simulated
seconds per wall-clock second: higher is faster, and one means real time.

| Case | PyElastica | SoRoSim | SoRoMoX | SoRoMoX / SoRoSim |
| --- | ---: | ---: | ---: | ---: |
| Planar PCS | 8.955 | 0.105 | 2.761 | 26.4× |
| Spatial PCS | 8.989 | 0.099 | 1.068 | 10.8× |
| Complex GVS | 6.620 | 0.145 | 0.783 | 5.4× |
| Tendon-driven GVS | 0.597 | 0.107 | 0.728 | 6.8× |

See the [CPU benchmark report](https://github.com/phi-lab-research/soromox-paper-experiments/tree/294016a1345b950f23945489ed5f3305f7362762/paper_results/secIVa_benchmarking_sequential_cpu) for measurement details and reproduction instructions.

<p align="center">
  <img src="docs/assets/paper/gpu-batch-scaling.png" alt="GPU batch simulation throughput scaling through 1,024 environments for articulated, PCS, and GVS models" width="760"/>
</p>

On the reported RTX 5090 benchmark, increasing the leading batch size from 1 to
1,024 raises GVS simulation throughput by up to 679.7×. See
[Paper & Results](https://phi-lab-research.github.io/soromox/research/) for the full
benchmark context and reproduction pointers.

## Application case studies

The paper's six application case studies demonstrate how the model layer can
support parameter identification, residual learning, model-based control,
controller gain optimization, safety-constrained control, and parallel
reinforcement learning.

<p align="center">
  <img src="docs/assets/paper/application-workflows.png" alt="Six application case studies from the SoRoMoX paper" width="900"/>
</p>

### Operational-space model-based control

<p align="center">
  <img src="docs/assets/paper/model-based-control.gif" alt="Operational-space impedance control using a two-segment PCS model" width="760"/>
</p>

### Safety-constrained control

<p align="center">
  <img src="docs/assets/paper/safety-constrained-control.gif" alt="Comparison of safety-unaware and HOCBF-constrained continuum-robot control" width="760"/>
</p>

### Parallel reinforcement learning

<p align="center">
  <img src="docs/assets/paper/parallel-rl-trained-64-envs.gif" alt="Trained reinforcement-learning policy in an 8-by-8 grid of 64 parallel tendon-driven PCS robot environments" width="760"/>
</p>

See all six studies on the
[Paper & Results](https://phi-lab-research.github.io/soromox/research/) page.

## Documentation

- [Documentation home](https://phi-lab-research.github.io/soromox/)
- [Installation guide](https://phi-lab-research.github.io/soromox/installation/)
- [Quick Start](https://phi-lab-research.github.io/soromox/user-guide/quick-start/)
- [API reference](https://phi-lab-research.github.io/soromox/api/overview/)
- [Rendering guide and gallery](https://phi-lab-research.github.io/soromox/api/rendering/)
- [Paper & Results](https://phi-lab-research.github.io/soromox/research/)
- [Citation guidance](https://phi-lab-research.github.io/soromox/citation/)

## Citation

If you use SoRoMoX in academic work, please cite the associated preprint:

```bibtex
@misc{stolzle2026soromox,
  title = {{SoRoMoX}: Fast, Differentiable, and Scalable Soft Robot Models for Control, Optimization, and Learning},
  author = {Maximilian St{\"o}lzle and Solange Gribonval and Daniel {Feliu-Talegon} and Vito Daniele Perfetta and Michele Martini and Chuhan Zhang and Johanna Probst and Kiwan Wong and Mohammed Tarnini and Anup Teejo Mathew and Federico Renda and Daniela Rus and Cosimo {Della Santina}},
  year = {2026},
  eprint = {2608.06650},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  doi = {10.48550/arXiv.2608.06650},
  url = {https://arxiv.org/abs/2608.06650},
}
```

For reproducible computational work, also report `soromox.__version__`.
The [full citation guide](https://phi-lab-research.github.io/soromox/citation/)
contains exact-version software citations and model- or controller-specific
references.

## Contributing and license

Contributions are welcome; start with
[CONTRIBUTING.md](https://github.com/phi-lab-research/soromox/blob/main/CONTRIBUTING.md).
SoRoMoX is distributed under the
[MIT License](https://github.com/phi-lab-research/soromox/blob/main/LICENSE.txt).

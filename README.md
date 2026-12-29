<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/logo-light.png">
    <img alt="waymaxFX" src="docs/assets/logo-light.png" width="420">
  </picture>
</p>

<p align="center">
  <a href="https://pypi.org/project/waymaxFX/"><img src="https://img.shields.io/pypi/v/waymaxFX" alt="PyPI" /></a>
  <img src="https://img.shields.io/badge/python-3.12+-important" alt="Python version" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Waymax%20Non--Commercial-orange.svg" alt="Waymax Non-Commercial License" /></a>
  <a href="https://arxiv.org/abs/2310.08710"><img src="https://img.shields.io/badge/arXiv-2310.08710-b31b1b.svg" alt="Waymax Paper" /></a>
</p>

<p align="center">
  <img alt="waymaxFX WOMD validation speed comparison" src="docs/assets/benchmark.png" width="680"><br>
  <sub>Full WOMD validation (44,097 scenarios, exclusive RTX 4090 · 0.000000 offroad/overlap/kinematic diff) · <a href="benchmarks/README.md">Full methodology, tuned baselines, external models &amp; parity &rarr; benchmarks/README.md</a></sub>
</p>

## waymaxFX: Fast, Dual-Mode Autonomous Driving Simulator in JAX

`waymaxFX` is a drop-in fork of [`waymo-research/waymax`](https://github.com/waymo-research/waymax) for large-scale JAX simulation on the Waymo Open Motion Dataset.

- **Fast**: [up to 519x faster end-to-end](benchmarks/README.md) full-split evaluation (`145x` with external PyTorch models)
- **Drop-in compatible**: keeps `import waymax`, dataloaders, environments, dynamics, agents, metrics, and `dm-env`/`brax` wrappers unchanged
- **Dual numerical modes**: matches upstream Waymax across all 7 built-in metrics (`0.000000` offroad, overlap, and kinematic diff) in `algo_exact`, or reduces 80-step bicycle ODE error by `10.2x` in `math_exact`

See the tutorials in [docs/notebooks/](docs/notebooks/).

## Execution modes

`waymaxFX` supports two numerical modes with isolated compiled caches (see [src/waymax/mode.py](src/waymax/mode.py)):

- `algo_exact`: matches upstream Waymax discrete dynamics, roadgraph checks, and metric numerics.
- `math_exact`: uses analytical bicycle ODE integration and continuous point-to-polyline roadgraph and route geometry.

Switch modes via environment variable (`WAYMAX_PRECISION_MODE=math_exact`), `EnvironmentConfig(precision_mode=...)`, or Python context manager:

```python
import waymax

with waymax.precision_mode("math_exact"):
    state_exact = step_fn(state, action)
```

## Installation

```bash
# With uv (CPU)
uv pip install waymaxFX

# Or pip with NVIDIA GPU support
pip install "waymaxFX[cuda13]"
```

Configure access to the [Waymo Open Motion Dataset](https://waymo.com/open/) TFRecord shards before running simulations.

## Usage

Load WOMD TFRecord shards via `config.DatasetConfig.auto(...)`, step an environment under `waymax.jit`, and compute built-in metrics using the standard Waymax API:

```python
import jax.numpy as jnp
import waymax
from waymax import config, dataloader, datatypes, dynamics, env

data_cfg = config.DatasetConfig.auto(
    path="validation_tfexample.tfrecord@150",
    max_num_objects=128,
)
batch_size = data_cfg.batch_dims[0]
scenario = next(dataloader.simulator_state_generator(data_cfg))

sim_env = env.PlanningAgentEnvironment(
    dynamics_model=dynamics.InvertibleBicycleModel(),
    config=config.EnvironmentConfig(max_num_objects=128),
)
step_fn = waymax.jit(sim_env.step)

state = sim_env.reset(scenario)
action = datatypes.Action(
    data=jnp.zeros((batch_size, 2), dtype=jnp.float32),
    valid=jnp.ones((batch_size, 1), dtype=jnp.bool_),
)
state = step_fn(state, action)
metrics = sim_env.metrics(state)
```

Notebook walkthroughs in [docs/notebooks/](docs/notebooks/) cover [data loading](docs/notebooks/data_demo.ipynb), [datatypes](docs/notebooks/datatypes_demo.ipynb), [multi-actor control](docs/notebooks/multi_actors_demo.ipynb), [SDC paths](docs/notebooks/sdc_paths_demo.ipynb), and [WOSAC submission](docs/notebooks/wosac_submission_via_waymax.ipynb). Full validation timings and parity details are in [benchmarks/README.md](benchmarks/README.md).

## Acknowledgments

- [Waymax](https://github.com/waymo-research/waymax)
- [JAX](https://github.com/jax-ml/jax)
- [Waymo Open Motion Dataset](https://waymo.com/open/)

## License

Upstream [`waymo-research/waymax`](https://github.com/waymo-research/waymax) and this fork are licensed under the [Waymax License Agreement for Non-Commercial Use](LICENSE).

> This software (`waymaxFX`) was made using the Waymax Licensed Materials, provided by Waymo LLC under the Waymax License Agreement for Non-Commercial Use, available at https://github.com/waymo-research/waymax/blob/main/LICENSE, and your access and use of the Waymax Licensed Materials and any Derivative IP are governed by the terms and conditions contained therein.

```bibtex
@inproceedings{waymax,
  title     = {Waymax: An Accelerated, Data-Driven Simulator for Large-Scale Autonomous Driving Research},
  author    = {Cole Gulino and Justin Fu and Wenjie Luo and George Tucker and Eli Bronstein and Yiren Lu and Jean Harb and Xinlei Pan and Yan Wang and Xiangyu Chen and John D. Co-Reyes and Rishabh Agarwal and Rebecca Roelofs and Yao Lu and Nico Montali and Paul Mougin and Zoey Yang and Brandyn White and Aleksandra Faust and Rowan McAllister and Dragomir Anguelov and Benjamin Sapp},
  booktitle = {Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks},
  year      = {2023},
}
```

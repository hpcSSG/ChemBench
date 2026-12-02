# ChemBench

GPU operator benchmarks for cuEquivariance, cuPotential and cuEST, together with
pinned application benchmarks from FastEq, FastPo and FastEST, and the vendored
NVIDIA ALCHEMI Toolkit-Ops benchmark suite.

ChemBench brings **26 operator families** into a shared structure, command-line
interface and output format. See the [coverage matrix](docs/coverage.md) and
validation records in `reports/` for implemented and verified workloads.
The additional NVIDIA ALCHEMI workloads are available through their upstream
entry points, separately from this 26-family catalog.

## Quick start

Python 3.10+ is required. The base installation depends only on NumPy. Install
GPU libraries separately for each suite; three isolated environments are recommended.

```bash
python -m pip install -e . pytest
python -m chembench list
python -m pytest tests -q

# Run in a Linux/CUDA environment with the corresponding NVIDIA libraries installed.
python -m chembench run --config configs/equivariance-smoke.json --output results/equivariance.json
python -m chembench run --config configs/potential-smoke.json --output results/potential.json
python -m chembench run --config configs/est-smoke.json --output results/est.json

# Select individual operators. Command-line options override the configuration file.
python -m chembench run --suite est --operators multipole nabla --size 1 --dtype float64
```

See [environment.md](docs/environment.md) for dependencies and setup instructions.
Select a GPU with `--device cuda:N`, or set `CUDA_VISIBLE_DEVICES` and use `cuda:0`.
The meaning of `size` depends on the suite: equivariant feature batch size,
interaction or particle count for potential operators, and water molecule count
for electronic structure operators.

## Upstream application benchmarks

[sources.lock.json](chembench/sources.lock.json) pins upstream commits for
on-demand checkout. Model weights, historical results and code with unresolved
licensing are not vendored. Standalone operator tests do not require upstream checkouts.

```bash
python -m chembench fetch fastpo
python -m chembench fetch fastest
python -m chembench fetch fasteq

# Place launcher options before the project name; arguments after -- go to upstream.
python -m chembench application --python /path/to/cupo/python fastpo -- --help
python -m chembench application --python /path/to/cuest/python fastest -- --config configs/suites/extended.json --gpu 0 --out results/extended
```

FastPo retains four NPT scenarios, scaling and profiling. FastEST retains
HF/PBE0, PCM/ECP, application gradients and density replay. The pinned FastEq
MACE entry depends on an upstream helper, `_operator_sweep.py`, that is absent
from its published tree. The launcher reports this explicitly; the corresponding
four operator families can run through the standalone adapters in this repository.
See [upstream integration](docs/upstream.md) for details.

## NVIDIA ALCHEMI Toolkit-Ops

The complete upstream benchmark directory is included at
[`third_party/nvalchemi-toolkit-ops/benchmarks`](third_party/nvalchemi-toolkit-ops/benchmarks).
It covers neighbor lists, electrostatics, dispersion, dynamics and segment
operations. The snapshot is pinned to commit `834ba910`, with its Apache-2.0
license, required DFT-D3 helper and file hashes preserved.

See the [setup and running instructions](third_party/nvalchemi-toolkit-ops/README.md).
This suite requires a separate environment with Python 3.11+ and matching upstream
GPU dependencies. Its workloads retain upstream entry points and output formats.

```bash
cd third_party/nvalchemi-toolkit-ops
python -m benchmarks.benchmark_suite --help
```

## Repository layout

```text
chembench/catalog.py           Operator inventory and lazy imports
chembench/runner.py            Timing, numerical checks and cleanup
chembench/worker.py            Process isolation and timeouts
chembench/adapters/            Native backends and reference implementations
chembench/application.py       Pinned upstream sources and application launchers
configs/                      Smoke configurations for the three suites
tests/                        CPU contract tests and optional GPU tests
reports/                      Validation records and limitations
docs/                         Environments, coverage, methods and provenance
third_party/nvalchemi-toolkit-ops/  Pinned NVIDIA ALCHEMI benchmarks and license
```

# NVIDIA ALCHEMI Toolkit-Ops benchmarks

This directory vendors the complete upstream `benchmarks/` tree from
[NVIDIA/nvalchemi-toolkit-ops](https://github.com/NVIDIA/nvalchemi-toolkit-ops/tree/834ba91060b51aa944571a5f84c7321dfd915cfd/benchmarks),
commit `834ba91060b51aa944571a5f84c7321dfd915cfd`, under Apache-2.0.
Upstream files and copyright notices are unchanged. `UPSTREAM.json` records
SHA256 values for every imported file. The upstream LICENSE is included.
`examples/dispersion/utils.py` is also included because DFT-D3 benchmarks import
it when creating the reference parameter cache.

## Included workloads

| Directory | Workloads |
|---|---|
| benchmarks/neighborlist | Naive, cell-list and cluster-tile neighbor construction |
| benchmarks/interactions/electrostatics | Ewald, PME, DSF, multipoles, accuracy and component benchmarks |
| benchmarks/interactions/dispersion | DFT-D3 and Fourier DFT-D3 |
| benchmarks/dynamics | Single/batched MD, FIRE/FIRE2 and L-BFGS |
| benchmarks/segment_ops | Segmented reductions and broadcasts |
| benchmarks/nh3 | Ammonia template and periodic-system generator |

## Setup

Use a separate Linux/CUDA environment. This upstream revision requires
Python >=3.11,<3.15, Warp >=1.16.0 and, for its Torch backend, PyTorch >=2.10.0.
Install the matching implementation rather than assuming an older PyPI release
exposes the same benchmark APIs:

```bash
python -m pip install "nvalchemi-toolkit-ops[torch] @ git+https://github.com/NVIDIA/nvalchemi-toolkit-ops.git@834ba91060b51aa944571a5f84c7321dfd915cfd"
python -m pip install -r third_party/nvalchemi-toolkit-ops/benchmarks/benchmark-requires.txt
python -m pip install pandas matplotlib scipy
```

JAX, torchpme and other comparison backends are optional and require their own
compatible installations. Consult upstream module documentation for each run.

## Run

Run from this directory so Python resolves the vendored `benchmarks` package:

```bash
cd third_party/nvalchemi-toolkit-ops

# Unified suite: neighbor lists, DFT-D3 and electrostatics.
python -m benchmarks.benchmark_suite --help
python -m benchmarks.benchmark_suite --benchmark nl --system cscl --mode system_size --no-plot

# Dynamics and segment operations have separate upstream entry points.
python -m benchmarks.dynamics.benchmark_md_single --help
python -m benchmarks.segment_ops.benchmark_segment_ops --help
```

The unified suite's `all` selection covers NL/D3/electrostatics; it does not
include every standalone dynamics, segment or Fourier benchmark. Use upstream
per-module YAML files and README files to configure those entry points.

Large NH3 PDBs are generated inputs and are not part of the upstream Git tree.
Generate them with `benchmarks/nh3/generate_pbc_pdbs.sh` (Packmol 21.1.4), write
them outside the source tree, and point the suite to them with `--nh3-dir`.
DFT-D3 parameter generation may download the reference Grimme data on first use.
Use a separate output directory for benchmark results.

This integration preserves upstream configurations and output formats. It does
not add these workloads to ChemBench's original 26-operator `chembench run`
catalog, and the earlier 26-family GPU reports do not validate these new files.
Snapshot integrity and Python syntax are checked by `tests/test_nvalchemi_vendor.py`.
All three snapshot checks passed under Python 3.12 during integration. The new
GPU workloads have not been executed as part of this import.

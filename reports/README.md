# First-version validation — 2026-12-02

| Suite | Passed operator families | Workload | Raw synchronized samples |
|---|---:|---|---|
| cuEquivariance | 8/8 | batch 4, 2x0e+2x1o+2x2e, float32 | equivariance-gpu-smoke.json / .csv |
| cuPotential | 9/9 | size 8, float32 | potential-gpu-smoke.json / .csv |
| cuEST | 9/9 | one water, sto-3g, float64 | est-gpu-smoke.json / .csv |
| cuEST analytic derivatives | 3/3 | overlap, kinetic, potential; same molecule | est-derivatives.json / .csv |

GPU runs used H100 GPUs 1/2/3 respectively, checked idle before starting.
Main smoke runs use seed 2026, three warmups and ten samples. Derivative runs
use one warmup and three samples. All 26 final operator rows have passed initial
and final replay validation. Full JSON records numerical errors, thresholds,
raw samples, installed packages, source SHA256 and GPU inventory. Each report's
source snapshot is recorded at run start; unrelated adapters may have changed
between suites, but the relevant adapter and common runner match the final source.

These are small-workload correctness and execution checks. They do not establish
large-system speedup, maximum memory capacity, broad scientific parameter coverage,
or production trajectory stability. See [coverage limits](../docs/coverage.md).

## Supporting checks

- equivariance-api-validation.json: all eight families with float32 and float64,
  default 16-channel irreps; optimized CUDA vs same-library CPU naive reference.
- potential/potential_gpu_report.json: all nine at size 8 and size 32, plus a
  reciprocal mesh refinement experiment. Energy convergence is not established;
  maximum force error decreased from .001464 to .00009126 with mesh32 -> mesh64.
- Local framework checks: 35 passed, 18 skipped (GPU dependencies absent).
  Local Anaconda pytest also emits an unrelated pyreadline shutdown warning.
- Python compile and git whitespace checks pass.
- Modern setuptools 84.2.1 built chembench_hpcssg-0.1.0-py3-none-any.whl;
  inspected module inventory includes sources.lock.json and all adapters.
- FastPo application --help and FastEST extended suite --list executed from
  clean pinned local clones. Original application GPU cohorts were not rerun.
- Independent review found no blocking numerical/reference issues. Direct
  NativeStage construction failures can retain resources until process exit;
  the CLI bounds this with a fresh process per operator.

## Actual validation environments

cuEquivariance: Python 3.10.18, PyTorch 2.7.0+cu128, cuEquivariance and ops 0.8.0,
NumPy 1.26.4. A native wheel path avoids a separately installed patched FastEq.

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/home/malixian/workspace/four-ops-20261116/native-wheel:$PWD \
  /public-data/malixian/conda/fasteq/bin/python -m chembench run \
  --config configs/equivariance-smoke.json --device cuda:0 --output reports/equivariance-gpu-smoke.json
```

cuPotential: Python 3.12.16, OpenMM 8.4, loaded libcupo 0.3.5, native ABI 32.
The existing private python-cupo ELF launcher supplies its environment's libc
and CUDA compatibility search paths. No host driver or loader was changed.

```bash
/public-data/malixian/npt-benchmark/env/bin/python-cupo -m chembench run \
  --config configs/potential-smoke.json --device cuda:2 --output reports/potential-gpu-smoke.json
```

cuEST: Python 3.12.16, nvidia-cuest-cu12 0.3.0, gpu4pyscf-cuda12x 1.9.3,
CuPy 14.2.0, PySCF 2.15.1, NumPy 2.5.5. The existing remote.sh discovers wheel
library directories and sets the CUDA 12.8 runtime search path.

```bash
CUDA_VISIBLE_DEVICES=3 PYTHONPATH=$PWD bash /public-data/malixian/cuest-benchmark/remote.sh \
  -m chembench run --config configs/est-smoke.json --device cuda:0 --output reports/est-gpu-smoke.json
```

These absolute paths document the measured host, not installation requirements.
Install the corresponding libraries on a new host and use its interpreter.

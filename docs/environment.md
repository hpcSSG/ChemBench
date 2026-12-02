# Environments

Use separate environments for the three suites. GPU timing requires an NVIDIA
GPU and compatible CUDA driver/runtime; CPU CI does not certify GPU kernels.

## Framework

```bash
python -m pip install -e . pytest
python -m pytest tests -q
```

Python >=3.10, NumPy >=1.23. No GPU package is imported by `chembench list`.

## cuEquivariance

Install matching native NVIDIA cuequivariance, cuequivariance-torch and
cuequivariance-ops-torch-cu12 wheels, plus compatible CUDA PyTorch.
Initial validation uses cuEquivariance 0.8.0. FastEq-patched constructors are
rejected to avoid silently measuring a different backend. BatchNorm is in
cuequivariance_torch.layers. See [adapter details](equivariance.md).

## cuPotential

Use OpenMM and official NVIDIA nv-openmm-plugin with libcupo and CUDA runtime.
Initial validation uses OpenMM 8.4 and plugin 0.3.5. Native APIs are version-sensitive.
Follow [official instructions](https://docs.nvidia.com/cuda/cupotential/).
See [adapter details](potential.md) for native library discovery and ABI.

## cuEST

Use official cuEST, GPU4PySCF, CuPy and PySCF. Match the bridge to cuEST bindings.
Python signatures vary across bridge revisions; reports record the runtime.
See [adapter details](est.md) and [official installation](https://docs.nvidia.com/cuda/cuest/installation.html).

No single lock file is claimed portable across CUDA versions. Each run records
installed versions; source application commits are pinned in sources.lock.json.

## Reproducibility

- Check nvidia-smi and use a free device. Avoid overlapping jobs.
- Keep seed, precision, basis/irreps, warmup and repeats fixed.
- Scale each suite separately; smoke cases do not establish large-system performance.
- Preserve failed rows and raw samples; process success is not numerical acceptance.
- Historical reports upstream are not fresh ChemBench measurements.

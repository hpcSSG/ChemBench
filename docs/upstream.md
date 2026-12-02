# Application integration and provenance

| Suite | Pinned source | Entry | Preserved scope |
|---|---|---|---|
| FastPo | d2217898d6104a98048a263a7459dce83656403f | benchmark/benchmark.py | Four NPT scenarios, scaling, Nsight classification |
| FastEST | c196077adabce0d66dbdf445cff9a695cf039b45 | benchmark/cuest/run_suite.py | 12 molecular/method/basis cases, HF/PBE0, PCM/ECP, replay |
| FastEq | feb4d744874478c3466d7e043f945b2b553ca0c8 | benchmark/benchmark_mace_off_operators.py | MACE-OFF23 CWTP, FCTP, linear, symmetric contraction |

chembench fetch materializes the exact commit. Existing checkout drift or dirty
files are rejected rather than overwritten. application forwards an argument
list without a shell and runs in the upstream entry directory to preserve its
relative data/config paths. Provide an interpreter with upstream dependencies
and explicitly supply the required model weights/data.

The pinned FastEq entry imports _operator_sweep, absent from its published tree.
Its launcher fails explicitly; corresponding standalone adapters do not depend
on this helper. This is an upstream integration limit, not application success.

No root license was observed in FastPo/FastEST at the pinned revisions, so their
code is fetched instead of vendored. FastEq has component notices in LICENSES.
NVIDIA libraries retain their licenses; ChemBench does not bundle their binaries.

## Correction to initial coverage assessment

Retaining OpenMM HarmonicBondForce, HarmonicAngleForce or PeriodicTorsionForce
in a System does not prove stock execution. cuPotential may select its tuples
implementation at Context creation when its nonbonded force is installed and
grouped bonded support is enabled. See the [official description](https://docs.nvidia.com/cuda/cupotential/)
and [routing tests](https://github.com/NVIDIA/cuPotential/blob/fbfc4cb6282cd52d33f7adbbcbaeaa5c19b47d74/plugins/openmm/tests/test_grouped_bonded.py).
ChemBench distinguishes force-group latency and backend selection from actual
observed kernel trace evidence.

# ChemBench first version

User approved a first version on 2026-12-02, with adjustments to follow.
Unify the FastPo, FastEST and FastEq benchmarks and add independent adapters
for the 26 operator families shown in the supplied inventory (8+9+9).

Use Python 3.10+, a dependency-light CLI and lazy optional GPU dependencies.
Each adapter owns deterministic inputs, native execution, synchronization,
CPU snapshots, a reference computation, metadata and cleanup. Setup, reference
computation and CPU transfers are outside synchronized host-latency samples.
Record every sample, numerical comparisons, dependency versions and failures.
Missing dependencies, unsupported APIs, numerical failures and runtime errors
must remain distinct. A catalog entry is not execution evidence.

Keep original application benchmarks as pinned upstream checkouts launched by
an explicit command, preserving their dependencies and historical protocols.
Do not redistribute upstream code with unresolved licensing, model weights or
large historical outputs. Record the exact upstream commits in a source lock.

Approaches considered: copying all code risks stale dependencies and licenses;
rewriting the application benchmarks loses their validation history. Selected
approach: independent unified operator adapters plus pinned upstream launchers.
This is an implementation decision under the user's permission to make v1.

GPU acceptance requires execution on a compatible NVIDIA host. Local CPU tests
prove framework behavior only. Unsupported stages remain visible and fail
strict acceptance rather than appearing as successful benchmark results.

# ChemBench Implementation Plan

> For agentic workers: use executing-plans; independent domain adapters may be delegated under dispatching-parallel-agents.

**Goal:** Integrate three application suites and implement a truthful 26-family operator suite.
**Architecture:** Lazy adapters share a synchronized timing and validation runner; pinned upstream applications retain their original entry points.
**Tech Stack:** Python, NumPy; optional PyTorch/e3nn/cuEquivariance, OpenMM/cuPotential, CuPy/PySCF/cuEST.
**Spec:** ../specs/2026-12-02-chembench-design.md

## Global constraints
- Never label an unavailable backend, composite operation or unvalidated run as independently verified.
- Do not copy model weights, local credentials or historical outputs.
- Keep source revisions and licensing information.

## Review focus
Missing optional packages; numerical NaNs; invalid measurements; cleanup on failure; upstream dependency drift.

## Tasks
- [x] Add failing CPU tests for catalog completeness, numerical comparison, execution statuses, cleanup and CLI validation.
- [x] Implement catalog.py, runner.py and __main__.py, passing those tests.
- [x] Implement adapters/equivariance.py, potential.py and est.py with independent domain tests and explicit API limits.
- [x] Add sources.lock.json and application.py to materialize pinned upstream checkouts and forward explicit commands without a shell.
- [x] Add configuration examples, coverage matrix, environment instructions and CI.
- [x] Run CPU suite, compile checks and missing-dependency smoke; review complete change.
- [x] Commit and push authorized branch (delivery branch: codex/initial-benchmark-suite).

## Execution ledger
2026-12-02: isolated fresh ChemBench clone, branch codex/initial-benchmark-suite.
Ruling: v1 scope and implementation details are authorized by '先做一版后面再调整'; no further design approval round.
Ruling: direct Git connections override a dead configured localhost proxy for task commands only.
Local environment has NumPy but no torch/CuPy/OpenMM. Prior GPU SSH host is unreachable; GPU acceptance cannot be asserted locally.
Later connectivity check with sandbox escalation succeeded. User explicitly authorized
code upload and GPU1/2/3 verification. Final reports: 26/26 families and three
analytic derivative cases passed. The initial Git 403 resolved after user action.
Ruling: use loaded libcupo version+ABI rather than missing conda distribution
metadata to guard ctypes descriptors. Native API 0.3.5/ABI32 is explicitly pinned.
Review fixes: recheck upstream pins before application execution; reject CSV
destination collisions and invalid seed/numeric configurations; isolate native
workers with timeouts. No blocking findings in independent adapter review.

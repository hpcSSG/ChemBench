# cuEST independent adapter

All nine IDs execute real cuEST: overlap, kinetic, potential, multipole,
angular_momentum, nabla, coulomb, exchange, jk_gradient. Lazy dependencies:
CuPy, PySCF, GPU4PySCF and cuEST. No CPU candidate fallback.

size counts separated water molecules; default sto-3g, spherical AOs, float64.
Seeded positive density is held fixed. Properties contain three Cartesian components
at origin zero. Native real angular momentum is compared to -int1e_cg_irxp;
nabla to -int1e_ipovlp. J/K use DF with weigend auxiliary basis on both sides.
JK gradient is the derivative of 0.5 D:J - 0.25 D:K at fixed density.
First derivatives of overlap, kinetic and potential return density-contracted
(natom,3) analytic gradients. References use centered coordinate finite differences
in Bohr, step 1e-4. Other derivative variants explicitly raise NotImplementedError.

GPU3 validation (2026-12-02): all nine full CLI smoke cases passed. Matrix max
absolute errors <=5.1e-14; JK gradient error 2.0e-9; first derivative errors:
overlap 5.9e-10, kinetic 5.5e-10, potential 1.4e-8. These validate the water
sto-3g workload only. Native helper workspace allocations and property workspace
queries remain timed; these are library-call timings, not allocation-free kernels.

Source: https://github.com/pyscf/gpu4pyscf/blob/master/gpu4pyscf/lib/cuest_wrapper.py
API: https://docs.nvidia.com/cuda/cuest/python-api/

Run opt-in tests with CHEMBENCH_TEST_CUEST=1 on a configured CUDA host.

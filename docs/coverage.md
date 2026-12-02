# Operator coverage — first version

All 26 family adapters executed on H100 GPUs on 2026-12-02. These are small,
deterministic smoke workloads, not full parameter-space or large-system validation.
Raw samples and numerical comparisons are in the three `reports/*-gpu-smoke.json` files.

| Family | Independent entry | Reference / validation scope |
|---|---|---|
| ChannelWiseTensorProduct | equivariance.cwtp | Native fused_tp vs CPU naive |
| FullyConnectedTensorProduct | equivariance.fctp | Native fused_tp vs CPU naive |
| Linear | equivariance.linear | Native fused_tp vs CPU naive |
| SymmetricContraction | equivariance.symmetric_contraction | Native uniform_1d vs CPU naive |
| SphericalHarmonics | equivariance.spherical_harmonics | Native uniform_1d vs CPU naive |
| Rotation | equivariance.rotation | Native uniform_1d vs CPU naive |
| Inversion | equivariance.inversion | Native uniform_1d vs CPU naive |
| BatchNorm | equivariance.batchnorm | Native layer vs CPU layer, evaluation mode |
| Harmonic Bond | potential.harmonic_bond | Isolated force group vs OpenMM Reference |
| Harmonic Angle | potential.harmonic_angle | Isolated force group vs OpenMM Reference |
| Periodic Torsion | potential.periodic_torsion | Isolated force group vs OpenMM Reference |
| Coulomb–LJ Pair | potential.coulomb_lj_pair | Specified disjoint exception pairs vs OpenMM Reference |
| Cell List | potential.cell_list | Native stage; untimed downstream direct energy/force check |
| Direct-space Pair Evaluation | potential.direct_space | Native prepare/execute/finish vs CPU erfc Coulomb sum |
| Spread | potential.spread | Native stage; untimed downstream reciprocal energy/force check |
| Convolve | potential.convolve | Native stage; untimed downstream interpolation check |
| Interpolate | potential.interpolate | Native stage vs continuum reciprocal Ewald sum |
| Overlap | est.overlap | Separate overlap call vs PySCF integral |
| Kinetic | est.kinetic | Separate kinetic call vs PySCF integral |
| Potential | est.potential | Nuclear point-charge potential vs PySCF integral |
| Multipole | est.multipole | Three dipole components, origin zero, vs PySCF |
| Angular Momentum | est.angular_momentum | Real three-component native convention vs PySCF |
| Nabla | est.nabla | Three-component native convention vs PySCF |
| Coulomb | est.coulomb | Separate J call; matched weigend DF reference |
| Exchange | est.exchange | Separate K call; matched weigend DF reference |
| Unified Coulomb/Exchange Gradient | est.jk_gradient | Fixed-density DF JK energy finite differences |

## Limits that matter

- cuEquivariance references use the library's CPU naive path, not an independent
  e3nn oracle. Forward only; BatchNorm training/running-stat updates are not covered.
- Native cuPotential descriptors are pinned to plugin 0.3.5. Other versions fail
  explicitly. Native stages currently use float32, neutral alternating charges,
  orthorhombic boxes, no LJ dispersion in the direct-stage reference, and fixed Ewald
  settings. Reciprocal mesh outputs approximate the continuum reference; thresholds
  include discretization error. Cell list validation checks its downstream effect,
  not internal membership arrays. See [potential.md](potential.md).
- cuEST tests spherical sto-3g water, property origin zero, first-order multipoles,
  and matched density fitting. They do not establish arbitrary basis, angular
  momentum, external charge placement or multipole-order coverage.
- `--derivative 1` is supported for cuEST overlap/kinetic/potential; other
  derivative requests fail explicitly. `est.jk_gradient` already denotes a gradient.
- The original MACE application entry has a missing upstream helper; it is not
  counted as a passing application run. Historical application reports remain upstream.

Use each domain's config as the starting point, then expand sizes and scientific
parameters deliberately. Successful smoke cases do not imply every documented
NVIDIA feature or derivative is covered.

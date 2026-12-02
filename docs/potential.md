# cuPotential adapter

Nine operators execute real CUDA cuPotential code. Install OpenMM CUDA,
`nv_openmm_plugin`, libcupo.so.0.3 and CUDA runtime. No CPU candidate fallback.
The CUDA device is explicit (`cuda:N`); reference arithmetic uses CPU only.

## OpenMM force-group paths

harmonic_bond, harmonic_angle, periodic_torsion use disjoint nonperiodic tuples
of 2/3/4 atoms per size unit. `CUPO_PLUGIN_BONDED=1` and a zero-parameter plugin
PME NonbondedForce activate documented bonded routing. Energy/forces select the
bonded group. Kernel routing is delegated to the plugin, not independently
proven by a profiler. coulomb_lj_pair uses size disjoint pair exceptions (2*size
particles); all ordinary particle charges and LJ epsilon are zero. This includes
zero-parameter PME dispatch overhead, but only specified pairs have physical
nonzero interactions. Reference uses independently constructed OpenMM Reference
contexts. run() synchronously downloads energy and forces; timing includes host
transfer and OpenMM state allocation. Setup is outside timing.

## Native C ABI paths

cell_list, direct_space, spread, convolve and interpolate call exported libcupo
C entrypoints via ctypes. CUDA runtime owns device buffers. Descriptors mirror
public pair ABI6, dspace ABI9 and kspace ABI1. Native size means particle count;
positions are deterministic perturbed lattice points, charges alternate +/-0.1,
LJ epsilon is zero, Ewald cutoff is 1 nm, mesh is at least 24 and approximately
8 nodes/nm. Only float32 native position/parameter storage is supported.

cell_list times only cell-list rebuild, then snapshot evaluates direct space.
spread times only charge spreading, then snapshot convolves/interpolates.
convolve starts with prepared charge grid, times convolution including reciprocal
energy and potential, then snapshot interpolates. interpolate starts with
prepared potential; timing includes clearing its fixed64 force accumulator.
direct_space times clear/prepare/execute/finish as one explicit direct-space
composite. Each native constructor warms direct and reciprocal stages before
measurement. synchronize() waits for CUDA default stream work. snapshot executes
untimed downstream stages and downloads results; these opaque internal stages
are validated by downstream physical outputs, not internal buffer comparisons.

Direct CPU reference sums erfc-screened Coulomb pairs inside cutoff with periodic
minimum images. Reciprocal CPU reference sums continuum Ewald Fourier modes,
truncated when Gaussian mode weight is below approximately 1e-12. It intentionally
does not reproduce the plugin B-spline mesh discretization. Therefore reciprocal
comparison tolerance includes mesh approximation error, not just roundoff. No
self or neutralizing-background correction is added to either reciprocal side.
Snapshots use kJ/mol and kJ/mol/nm, signed fixed64 forces decoded by 2^32.

CPU tests: `python -m unittest discover -s tests -p test_potential.py`.
Opt-in GPU checks: set CHEMBENCH_GPU_TESTS=1 and run the same command. The native
ABI is verified on the authorized GPU2 host with plugin 0.3.5/OpenMM 8.4. All nine
operators passed size8 using energy atol=.005 rtol=.001 and force atol=.01
rtol=.001. These tolerances allow continuum-versus-mesh error while detecting
wrong charge scaling, missing stages, or sign errors. Size32 results are recorded
in reports/potential/potential_gpu_report.json when available.

Mesh refinement check at size32: mesh32 maximum force error .001464;
mesh64 maximum force error .00009126, a 16x reduction. Energy absolute error
was .00006743 at mesh32 and .0002491 at mesh64 (not monotonic); this comparison
supports force discretization convergence but does not establish energy
convergence. The continuum reference and finite mesh convention remain a stated
validation limitation. Optional `mesh` config controls the native mesh dimension.
Native float64 requests explicitly raise NotImplementedError rather than silently downcast.

Contract guards: derivative modes other than 0 raise NotImplementedError.
Native unsupported dtype also raises NotImplementedError. Native descriptor ABI
is accepted only for loaded libcupo 0.3.5 and runtime ABI 32; other
versions return unsupported before any native descriptor call. Runtime metadata
records plugin version, actual parameter dtype, requested OpenMM precision and
SHA256 of this adapter source. The native size minimum is two particles so the
direct reference contains nonzero pair interactions.

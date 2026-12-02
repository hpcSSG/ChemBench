"""CUDA cuPotential/OpenMM force benchmarks; no CPU candidate fallback."""
import os
import hashlib
import importlib.metadata
from pathlib import Path
import numpy as np

OPERATORS = ('harmonic_bond', 'harmonic_angle', 'periodic_torsion', 'coulomb_lj_pair',
             'cell_list', 'direct_space', 'spread', 'convolve', 'interpolate')


def build(operator, config):
    if operator not in OPERATORS:
        raise ValueError(f'Unknown cuPotential operator: {operator}')
    if config.get('derivative', 0) != 0:
        raise NotImplementedError('cuPotential adapter exposes energy and physical forces; derivative modes are not implemented')
    if operator in OPERATORS[4:]:
        return _build_native(operator, config)
    size = int(config.get('size', 256))
    if size < 1:
        raise ValueError('size must be positive')
    device = config.get('device', 'cuda:0')
    if not device.startswith('cuda:') or not device[5:].isdigit():
        raise ValueError('cuPotential requires device cuda:N')
    dtype = config.get('dtype', 'float32')
    if dtype not in ('float32', 'float64'):
        raise ValueError('dtype must be float32 or float64')
    import openmm as mm
    from openmm import unit
    import nv_openmm_plugin as plugin
    os.environ['CUPO_PLUGIN_BONDED'] = '1'
    width = {'harmonic_bond': 2, 'harmonic_angle': 3, 'periodic_torsion': 4, 'coulomb_lj_pair': 2}[operator]
    n = size * width
    rng = np.random.default_rng(int(config.get('seed', 2026)))
    positions = np.zeros((n, 3))
    for g in range(size):
        positions[g*width:(g+1)*width] = np.array([[0,0,0],[.16,0,0],[.22,.14,0],[.31,.18,.13]])[:width] + [g*.8,0,0]
    positions += rng.normal(0, .002, positions.shape)
    system = mm.System()
    for _ in range(n):
        system.addParticle(12)
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.PME)
    nb.setCutoffDistance(.9)
    nb.setUseDispersionCorrection(False)
    system.setDefaultPeriodicBoxVectors(mm.Vec3(max(size*.8+1,3),0,0), mm.Vec3(0,3,0), mm.Vec3(0,0,3))
    for i in range(n):
        nb.addParticle(0, .12, 0)
    if operator == 'coulomb_lj_pair':
        for i in range(0, n, 2):
            nb.addException(i, i+1, -.01, .12, .05)
    nb.setForceGroup(1)
    system.addForce(nb)
    if operator == 'harmonic_bond':
        force = mm.HarmonicBondForce()
        for i in range(0,n,2): force.addBond(i,i+1,.15,1000)
    elif operator == 'harmonic_angle':
        force = mm.HarmonicAngleForce()
        for i in range(0,n,3): force.addAngle(i,i+1,i+2,1.9,100)
    elif operator == 'periodic_torsion':
        force = mm.PeriodicTorsionForce()
        for i in range(0,n,4): force.addTorsion(i,i+1,i+2,i+3,3,.3,2)
    else:
        force = None
    if force is not None:
        force.setForceGroup(0)
        system.addForce(force)
    baseline = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    cupo_nb = plugin.NonbondedForce(nb)
    system.removeForce(0)
    cupo_nb.setForceGroup(1)
    system.addForce(cupo_nb)
    return PotentialBenchmark(mm, unit, system, baseline, positions, operator, device, dtype)


class PotentialBenchmark:
    def __init__(self, mm, unit, system, baseline, positions, operator, device, dtype):
        self.unit = unit
        self.integrator = mm.VerletIntegrator(.001)
        self.ref_integrator = mm.VerletIntegrator(.001)
        self.context = mm.Context(system, self.integrator, mm.Platform.getPlatformByName('CUDA'), {'DeviceIndex': device[5:], 'Precision': 'double' if dtype == 'float64' else 'single'})
        self.ref_context = mm.Context(baseline, self.ref_integrator, mm.Platform.getPlatformByName('Reference'))
        self.context.setPositions(positions)
        self.ref_context.setPositions(positions)
        self.groups = 2 if operator == 'coulomb_lj_pair' else 1
        self.metadata = {'backend': 'nv_openmm_plugin', 'platform': 'CUDA', 'dtype': dtype, 'openmm_precision': 'double' if dtype == 'float64' else 'single', 'plugin_internal_parameters': 'float32', 'adapter_source_sha256': _source_hash(), 'operator': operator, 'measurement': 'force-group energy and forces including host transfer', 'isolation': 'specified disjoint pair exceptions' if operator == 'coulomb_lj_pair' else 'bonded force group', 'backend_evidence': 'plugin NonbondedForce installed; CUPO_PLUGIN_BONDED=1; bonded routing delegated to plugin', 'size_particles': len(positions)}

    def _evaluate(self, context):
        return context.getState(getEnergy=True, getForces=True, groups=self.groups)

    def run(self):
        return self._evaluate(self.context)

    def synchronize(self):
        # getState downloads energy and forces synchronously.
        pass

    def snapshot(self, result):
        return {'energy': np.asarray(result.getPotentialEnergy().value_in_unit(self.unit.kilojoule_per_mole)), 'forces': np.asarray(result.getForces(asNumpy=True).value_in_unit(self.unit.kilojoule_per_mole/self.unit.nanometer))}

    def reference(self):
        return self.snapshot(self._evaluate(self.ref_context))

    def close(self):
        self.context = self.ref_context = None
        self.integrator = self.ref_integrator = None

# Native descriptors mirror the public cuPotential 0.3 C ABI (pair v6,
# direct v9, reciprocal v1). CUDA allocations and prerequisite stages are setup.
def _build_native(operator, config):
    import ctypes as C
    import ctypes.util
    from pathlib import Path
    if config.get('dtype', 'float32') != 'float32':
        raise NotImplementedError('native cuPotential stages require float32')
    n = int(config.get('size', 256))
    if n < 2:
        raise ValueError('native stages require size >= 2 particles')
    device = config.get('device', 'cuda:0')
    if not device.startswith('cuda:') or not device[5:].isdigit():
        raise ValueError('device must be cuda:N')
    import nv_openmm_plugin
    libdir = Path(nv_openmm_plugin.__file__).parent / 'lib'
    library = next(iter(libdir.glob('libcupo.so*')), None)
    if library is None:
        raise ModuleNotFoundError('native libcupo shared library not found')
    native = C.CDLL(str(library))
    native.cupo_version_string.restype = C.c_char_p
    version = native.cupo_version_string().decode('ascii')
    _check_native_version(version)
    if native.cupo_abi_version() != 32:
        raise NotImplementedError('native cuPotential requires verified C ABI 32')
    benchmark = NativeStage(C, native, C.CDLL(C.util.find_library('cudart') or 'libcudart.so.12'), operator, config, n)
    benchmark.metadata.update(plugin_version=version, adapter_source_sha256=_source_hash())
    return benchmark


def _source_hash():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _check_native_version(version):
    # Exact release ABI verified against the official 0.3.5 headers/library.
    # Permit wheel local-build suffixes, but never infer ABI compatibility.
    if version.split('+', 1)[0] != '0.3.5':
        raise NotImplementedError(f'native C ABI verified only with nv-openmm-plugin 0.3.5; found {version}')


class NativeStage:
    def __init__(self, C, lib, cuda, operator, config, n):
        self.C, self.lib, self.cuda, self.operator, self.n = C, lib, cuda, operator, n
        P, U, I = C.c_void_p, C.c_uint64, C.c_int
        class Standard(C.Structure):
            _fields_ = [('plan', P), ('combining', I), ('switching', I), ('switch_distance', C.c_double), ('dispersion', P)]
        class Custom(C.Structure):
            _fields_ = [('modules', P), ('count', C.c_uint32), ('bytes', C.c_uint32), ('alignment', C.c_uint32), ('globals', P), ('global_bytes', U)]
        class Model(C.Union):
            _fields_ = [('standard', Standard), ('custom', Custom)]
        class Pair(C.Structure):
            _fields_ = [('bytes', C.c_uint32), ('abi', C.c_uint32), ('kind', I), ('model', Model)]
        class Weights(C.Structure):
            _fields_ = [('plan', P), ('weights', P), ('stride', U), ('count', U)]
        class Direct(C.Structure):
            _fields_ = [('bytes', C.c_uint32), ('abi', C.c_uint32), ('pair', Pair), ('cell', P), ('exclusion_count', I), ('exclusions', P), ('reciprocal_exclusions', I), ('coulomb', Weights), ('dispersion', Weights)]
        class Reciprocal(C.Structure):
            _fields_ = [('bytes', C.c_uint32), ('abi', C.c_uint32), ('nx', I), ('ny', I), ('nz', I), ('plan', P), ('cell', P), ('charges', P), ('stride', U), ('count', U)]
        signatures = {
            'cupo_splitting_plan_create_ewald': [C.c_double,C.c_double,C.POINTER(P)],
            'cupo_cell_list_create': [C.c_float,C.c_float,I,P,P,P,U,C.POINTER(P)],
            'cupo_cell_list_execute': [P,P,P,I,P,U,P],
            'cupo_dspace_workspace_size':[P,C.POINTER(U)], 'cupo_dspace_create':[P,P,U,C.POINTER(P)],
            'cupo_dspace_prepare':[P,I,I,P], 'cupo_dspace_execute':[P,P,I,I,P],
            'cupo_dspace_finish':[P,P,P,I,C.c_float,P],
            'cupo_kspace_workspace_size':[P,C.POINTER(U),C.POINTER(U)],
            'cupo_kspace_create':[P,P,U,C.POINTER(P)],
            'cupo_kspace_refresh_influence':[P,P,P], 'cupo_kspace_spread':[P,P,P],
            'cupo_kspace_convolve':[P,P,I,P], 'cupo_kspace_interpolate':[P,P,P,I,P],
        }
        for name, args in signatures.items():
            getattr(lib,name).argtypes=args
        cuda.cudaMalloc.argtypes=[C.POINTER(P),C.c_size_t]
        cuda.cudaMemcpy.argtypes=[P,P,C.c_size_t,I]
        cuda.cudaMemset.argtypes=[P,I,C.c_size_t]
        cuda.cudaFree.argtypes=[P]
        self.allocations=[]
        self._check(cuda.cudaSetDevice(int(config.get('device','cuda:0')[5:])))
        self.plan, self.cell, self.direct, self.recip = P(), P(), P(), P()
        self._call('cupo_splitting_plan_create_ewald',1.,138.93545764438198,C.byref(self.plan))
        pair=Pair(); pair.bytes=C.sizeof(pair); pair.abi=6; pair.model.standard.plan=self.plan
        side=int(np.ceil(n**(1/3))); length=max(4.,side*.5+1.)
        self.length=length
        rng=np.random.default_rng(int(config.get('seed',2026)))
        self.positions=np.array([(i%side,(i//side)%side,i//(side*side)) for i in range(n)],dtype=np.float32)*.5 + .5
        self.positions += rng.uniform(-.015,.015,self.positions.shape).astype(np.float32)
        self.charges=np.where(np.arange(n)%2,.1,-.1).astype(np.float32)
        self.box=self._upload(np.array([length,length,length,0,0,0],np.float32))
        self.xyz=self._upload(self.positions)
        self.params=self._upload(np.stack([self.charges,np.full(n,.12),np.zeros(n)],axis=1).astype(np.float32))
        hostbox=np.array([length,length,length,0,0,0],np.float32)
        self._call('cupo_cell_list_create',1.,1.,n,P(hostbox.ctypes.data),C.byref(pair),None,0,C.byref(self.cell))
        self._cells()
        direct=Direct(); direct.bytes=C.sizeof(direct); direct.abi=9; direct.pair=pair; direct.cell=self.cell
        count=U(); self._call('cupo_dspace_workspace_size',C.byref(direct),C.byref(count))
        self._call('cupo_dspace_create',C.byref(direct),self._alloc(count.value),count,C.byref(self.direct))
        mesh=int(config.get('mesh',max(24,int(np.ceil(length*8)))))
        if mesh < 5: raise ValueError('Ewald mesh must be >= 5')
        self.mesh=mesh
        reciprocal=Reciprocal(); reciprocal.bytes=C.sizeof(reciprocal); reciprocal.abi=1
        reciprocal.nx=reciprocal.ny=reciprocal.nz=mesh; reciprocal.plan=self.plan; reciprocal.cell=self.cell
        self._call('cupo_kspace_workspace_size',C.byref(reciprocal),C.byref(count),None)
        self._call('cupo_kspace_create',C.byref(reciprocal),self._alloc(count.value),count,C.byref(self.recip))
        self.energy=self._alloc(8); self.forces=self._alloc(n*3*8)
        self._call('cupo_kspace_refresh_influence',self.recip,self.box,None)
        self._direct(); self._spread(); self._convolve(); self.synchronize()
        self.metadata={'backend':'libcupo C ABI','operator':operator,'isolation':'independent native stage', 'validation_scope':'untimed downstream physical output', 'dtype':'float32','size_particles':n,'mesh':mesh,'timing_includes':'ctypes dispatch; direct prepare/execute/finish or interpolation accumulator clear'}

    def _check(self, status):
        if status:
            raise RuntimeError(f'CUDA/cuPotential returned status {status}')

    def _call(self,name,*args):
        self._check(getattr(self.lib,name)(*args))

    def _alloc(self,count):
        p=self.C.c_void_p(); self._check(self.cuda.cudaMalloc(self.C.byref(p),max(256,count))); self.allocations.append(p); return p

    def _upload(self,a):
        p=self._alloc(a.nbytes); self._check(self.cuda.cudaMemcpy(p,self.C.c_void_p(a.ctypes.data),a.nbytes,1)); return p

    def _cells(self):
        self._call('cupo_cell_list_execute',self.cell,self.box,self.xyz,3,self.params,12,None)

    def _spread(self):
        self._call('cupo_kspace_spread',self.recip,self.box,None)

    def _convolve(self):
        self._call('cupo_kspace_convolve',self.recip,self.energy,1,None)

    def _interpolate(self):
        self._check(self.cuda.cudaMemset(self.forces,0,self.n*24))
        self._call('cupo_kspace_interpolate',self.recip,self.box,self.forces,self.n,None)

    def _direct(self):
        self._check(self.cuda.cudaMemset(self.forces,0,self.n*24))
        self._call('cupo_dspace_prepare',self.direct,1,1,None)
        self._call('cupo_dspace_execute',self.direct,self.box,1,1,None)
        self._call('cupo_dspace_finish',self.direct,self.energy,self.forces,self.n,1.,None)

    def run(self):
        {'cell_list':self._cells,'direct_space':self._direct,'spread':self._spread,'convolve':self._convolve,'interpolate':self._interpolate}[self.operator]()
        return None

    def synchronize(self):
        self._check(self.cuda.cudaDeviceSynchronize())

    def snapshot(self,result):
        if self.operator=='cell_list': self._direct()
        elif self.operator=='spread': self._convolve(); self._interpolate()
        elif self.operator=='convolve': self._interpolate()
        self.synchronize()
        energy=np.empty(1,np.float64); forces=np.empty((3,self.n),np.int64)
        for dst,src in ((energy,self.energy),(forces,self.forces)):
            self._check(self.cuda.cudaMemcpy(self.C.c_void_p(dst.ctypes.data),src,dst.nbytes,2))
        return {'energy':energy.reshape(()), 'forces':forces.T.astype(np.float64)/2**32}

    def reference(self):
        import math
        x=self.positions.astype(np.float64); q=self.charges.astype(np.float64)
        n=self.n; length=self.length; alpha=math.sqrt(-math.log(.001)); coupling=138.93545764438198
        energy=0.; forces=np.zeros_like(x)
        if self.operator in ('cell_list','direct_space'):
            for i in range(n):
                for j in range(i):
                    d=x[i]-x[j]; d-=length*np.rint(d/length); r=np.linalg.norm(d)
                    if r>=1.: continue
                    qq=coupling*q[i]*q[j]; erfc=math.erfc(alpha*r)
                    energy+=qq*erfc/r
                    f=qq*(erfc/r**3+2*alpha/math.sqrt(math.pi)*math.exp(-(alpha*r)**2)/r**2)*d
                    forces[i]+=f; forces[j]-=f
        else:
            # Independent continuum Ewald reciprocal sum. Mesh discretization is
            # approximate; convergence tolerance must reflect the B-spline mesh.
            limit=int(np.ceil(alpha*length*math.sqrt(-math.log(1e-12))/math.pi))
            for a in range(-limit,limit+1):
                for b in range(-limit,limit+1):
                    modes=np.array([(a,b,c) for c in range(-limit,limit+1) if (a,b,c)!=(0,0,0)],float)
                    if not len(modes): continue
                    k=modes*(2*math.pi/length); k2=np.sum(k*k,axis=1)
                    weight=coupling*2*math.pi/length**3*np.exp(-k2/(4*alpha**2))/k2
                    phase=x@k.T; exp=np.exp(1j*phase); rho=q@exp
                    energy+=float(np.sum(weight*abs(rho)**2))
                    forces+= (2*q[:,None]*np.imag(exp*np.conj(rho))*weight)@k
        return {'energy':np.asarray(energy),'forces':forces}

    def close(self):
        self.synchronize()
        for name,handle in (('kspace',self.recip),('dspace',self.direct),('cell_list',self.cell),('splitting_plan',self.plan)):
            function=getattr(self.lib,'cupo_'+name+'_destroy'); function.argtypes=[self.C.c_void_p]; self._check(function(handle))
        for p in self.allocations: self._check(self.cuda.cudaFree(p))
        self.allocations=[]

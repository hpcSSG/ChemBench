"""cuEST operators through the upstream GPU4PySCF handle bridge.

Imports are lazy: CPU-only discovery must not initialize CUDA.
"""
import numpy as np

OPERATORS = ('overlap', 'kinetic', 'potential', 'multipole', 'angular_momentum',
             'nabla', 'coulomb', 'exchange', 'jk_gradient')


def build(operator: str, config: dict):
    if operator not in OPERATORS:
        raise ValueError(f'Unknown cuEST operator: {operator}')
    if config.get('dtype', 'float64') != 'float64':
        raise NotImplementedError('cuEST bridge currently supports float64 only')
    if config.get('derivative', 0) not in (0, 1):
        raise NotImplementedError('Only first derivatives are supported')
    if config.get('derivative', 0) and operator not in ('overlap', 'kinetic', 'potential'):
        raise NotImplementedError('First derivatives currently support overlap, kinetic, potential; use jk_gradient for JK')
    return CuESTCase(operator, config)


class CuESTCase:
    def __init__(self, operator, config):
        import cupy as cp
        from pyscf import gto
        from gpu4pyscf.lib import cuest_wrapper as cw
        self.cp, self.cw, self.operator = cp, cw, operator
        self.derivative = config.get('derivative', 0)
        device = config.get('device', 'cuda:0')
        if not device.startswith('cuda:'):
            raise ValueError('cuEST requires cuda:N')
        self.device = cp.cuda.Device(int(device.split(':')[1]))
        self.device.use()
        size = int(config.get('size', 1))
        if size < 1:
            raise ValueError('size must be positive')
        # Separated water molecules; size counts molecules, not AOs.
        atoms = [(s, (x + 4*i, y, z)) for i in range(size)
                 for s, x, y, z in [('O',0,0,0),('H',0,.757,.587),('H',0,-.757,.587)]]
        self.mol = gto.M(atom=atoms, basis=config.get('basis', 'sto-3g'), verbose=0)
        self.mf = cw.apply_cuest_wrapper(self.mol.RHF().density_fit(auxbasis='weigend').to_gpu())
        self.mf.handles.build_oeintplan(self.mf)
        rng = np.random.default_rng(config.get('seed', 0))
        a = rng.normal(size=(self.mol.nao, self.mol.nao))
        self.dm_cpu = (a @ a.T) / self.mol.nao
        self.dm = cp.asarray(self.dm_cpu)
        self.xyz = cp.asarray(self.mol.atom_coords(), dtype=cp.float64)
        self.charges = cp.asarray(-self.mol.atom_charges(), dtype=cp.float64)
        self.metadata = dict(backend='cuest', operator=operator, size=size,
                             nao=self.mol.nao, basis=self.mol.basis, dtype='float64',
                             device=device, density_fitting='weigend',
                             jk_energy_weights={'j': 0.5, 'k': -0.25},
                             property_origin_bohr=[0., 0., 0.],
                             multipole_orders=[[1,0,0],[0,1,0],[0,0,1]])

    def run(self):
        self.device.use()
        op, cw, mol = self.operator, self.cw, self.mol
        if op in ('multipole', 'angular_momentum', 'nabla'):
            return {op: self._property()}
        if op == 'jk_gradient':
            return {op: self.cp.asarray(self.mf.Gradients().get_jk_grad(self.dm))}
        h = self.mf.handles
        if self.derivative:
            dm = cw.pyscf_to_cuest_input_reorder_spherical(mol, self.dm.copy())
            if op in ('overlap', 'kinetic'):
                fn = getattr(cw, 'cuest_compute_' + op + '_gradient')
                return {op: fn(mol, dm, h.cuest_handle, h.oeintplan_handle)}
            if op == 'potential':
                parts = cw.cuest_compute_potential_gradeint(mol, dm, self.xyz, self.charges, h.cuest_handle, h.oeintplan_handle)
                return {op: parts[0] + parts[1]}
            raise NotImplementedError('Use jk_gradient for contracted JK derivative')
        if op in ('coulomb', 'exchange'):
            j, k = self.mf.get_jk(dm=self.dm, with_j=op == 'coulomb', with_k=op == 'exchange')
            return {op: j if op == 'coulomb' else k}
        args = (mol, h.cuest_handle, h.oeintplan_handle)
        if op == 'potential':
            value = cw.cuest_compute_potentialint(mol, self.xyz, self.charges,
                    h.cuest_handle, h.oeintplan_handle,
                    **({'additional_precision_control_parameters': self.mf.additional_precision_control_parameters} if 'additional_precision_control_parameters' in __import__('inspect').signature(cw.cuest_compute_potentialint).parameters else {}))
        else:
            fn = cw.cuest_compute_overlapint if op == 'overlap' else cw.cuest_compute_kineticint
            value = fn(*args)
        value = cw.cuest_to_pyscf_output_reorder_spherical(mol, value)
        return {op: value}

    def synchronize(self):
        self.device.synchronize()

    def snapshot(self, result):
        return {k: self.cp.asnumpy(v) for k, v in result.items()}

    def reference(self):
        op = self.operator
        if self.derivative:
            return {op: self._one_reference_gradient()}
        if op in ('multipole', 'angular_momentum', 'nabla'):
            integral = {'multipole':'int1e_r', 'nabla':'int1e_ipovlp', 'angular_momentum':'int1e_cg_irxp'}[op]
            value = self.mol.intor(integral, comp=3)
            return {op: -value if op in ('nabla', 'angular_momentum') else value}
        if op in ('coulomb', 'exchange'):
            j, k = self.mol.RHF().density_fit(auxbasis='weigend').get_jk(dm=self.dm_cpu)
            return {op: j if op == 'coulomb' else k}
        if op == 'jk_gradient':
            return {op: self._jk_reference_gradient()}
        return {op: self.mol.intor({'overlap':'int1e_ovlp', 'kinetic':'int1e_kin',
                                   'potential':'int1e_nuc'}[op])}

    def close(self):
        if self.mf is not None:
            self.synchronize()
            self.mf.handles.reset()
            self.mf = None
            self.dm = self.xyz = self.charges = None


    def _property(self):
        import cuest.bindings as ce
        op = self.operator
        name = {'multipole':'Multipole', 'nabla':'Nabla', 'angular_momentum':'AngularMomentum'}[op]
        ptype = getattr(ce.CuestParametersType, 'CUEST_' + name.upper() + 'COMPUTE_PARAMETERS')
        parameters = getattr(ce, 'cuest' + name + 'ComputeParameters')()
        check = self.cw.cuest_check
        check('property parameters', ce.cuestParametersCreate(parametersType=ptype, outParameters=parameters))
        values = []
        try:
            for component in range(3):
                value = self.cp.empty((self.mol.nao, self.mol.nao), dtype=self.cp.float64)
                ptr = ce.Pointer(); ptr.value = value.data.ptr
                kwargs = dict(handle=self.mf.handles.cuest_handle, plan=self.mf.handles.oeintplan_handle,
                              parameters=parameters, outMatrix=ptr)
                if op == 'multipole':
                    kwargs.update(multipoleOrder=[int(i == component) for i in range(3)], origin=[0.,0.,0.])
                else:
                    kwargs['component'] = component
                    if op == 'angular_momentum':
                        kwargs['origin'] = [0.,0.,0.]
                desc = self.cw.WorkspaceDescriptor()
                check('property query', getattr(ce, 'cuest'+name+'ComputeWorkspaceQuery')(
                    **kwargs, temporaryWorkspaceDescriptor=desc.pointer))
                workspace = self.cw.Workspace(workspaceDescriptor=desc)
                check('property compute', getattr(ce, 'cuest'+name+'Compute')(
                    **kwargs, temporaryWorkspace=workspace.pointer))
                values.append(self.cw.cuest_to_pyscf_output_reorder_spherical(self.mol, value))
            return self.cp.stack(values)
        finally:
            check('property destroy', ce.cuestParametersDestroy(parametersType=ptype, parameters=parameters))


    def _jk_reference_gradient(self):
        # Derivative of fixed-density DF RHF two-electron energy, Bohr coordinates.
        coords = self.mol.atom_coords()
        grad = np.empty_like(coords)
        step = 1e-4
        for atom in range(self.mol.natm):
            for axis in range(3):
                energies = []
                for sign in (-1, 1):
                    xyz = coords.copy(); xyz[atom, axis] += sign * step
                    mol = self.mol.copy().set_geom_(xyz, unit='Bohr')
                    j, k = mol.RHF().density_fit(auxbasis='weigend').get_jk(dm=self.dm_cpu)
                    energies.append(np.einsum('ij,ji', self.dm_cpu, .5*j-.25*k))
                grad[atom, axis] = (energies[1]-energies[0])/(2*step)
        return grad


    def _one_reference_gradient(self):
        coords = self.mol.atom_coords()
        step = 1e-4
        integral = {'overlap':'int1e_ovlp', 'kinetic':'int1e_kin', 'potential':'int1e_nuc'}[self.operator]
        gradient = np.empty_like(coords)
        for atom in range(self.mol.natm):
            for axis in range(3):
                energies = []
                for sign in (-1, 1):
                    xyz = coords.copy(); xyz[atom, axis] += sign*step
                    mol = self.mol.copy().set_geom_(xyz, unit='Bohr')
                    energies.append(np.einsum('ij,ji', self.dm_cpu, mol.intor(integral)))
                gradient[atom, axis] = (energies[1]-energies[0])/(2*step)
        return gradient




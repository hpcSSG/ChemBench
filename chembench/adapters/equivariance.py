"""Standalone cuEquivariance operations. Imports are deferred until build."""
import inspect

OPERATORS = {'cwtp', 'fctp', 'linear', 'symmetric_contraction', 'spherical_harmonics', 'rotation', 'inversion', 'batchnorm'}


def validate_config(config):
    c = dict(size=128, seed=0, dtype='float32', device='cuda:0', irreps='16x0e + 16x1o + 16x2e')
    c.update(config)
    if c.get('derivative', 0) != 0:
        raise NotImplementedError('Equivariance derivative benchmarks are not implemented; derivative must be 0')
    if not isinstance(c['size'], int) or c['size'] <= 0:
        raise ValueError('size must be a positive integer')
    if c['dtype'] not in ('float32', 'float64'):
        raise ValueError('dtype must be float32 or float64')
    if not str(c['device']).startswith('cuda:'):
        raise ValueError('device must be an explicit CUDA device, e.g. cuda:0')
    return c


class Case:
    def run(self):
        with self.torch.no_grad():
            return {'output': self.module(*self.inputs)}

    def synchronize(self):
        self.torch.cuda.synchronize(self.device)

    def snapshot(self, result):
        return {k: v.detach().cpu().numpy().copy() for k, v in result.items()}

    def reference(self):
        with self.torch.no_grad():
            return self.snapshot({'output': self.reference_module(*self.cpu_inputs)})

    def close(self):
        self.module = self.reference_module = None
        self.inputs = self.cpu_inputs = ()


def build(operator, config):
    if operator not in OPERATORS:
        raise ValueError('Unknown equivariance operator: ' + operator)
    c = validate_config(config)
    import torch
    import cuequivariance as cue
    import cuequivariance_torch as cuet
    case = Case()
    case.torch, case.device = torch, c['device']
    dtype = getattr(torch, c['dtype'])
    generator = torch.Generator(device='cpu').manual_seed(c['seed'])
    irreps = cue.Irreps('O3', c['irreps'])
    def rand(*shape):
        return torch.randn(*shape, generator=generator, dtype=dtype)
    kw = dict(device=c['device'], math_dtype=dtype)
    recipe = {}
    def construct(cls, *args, **kwargs):
        if 'use_fasteq' in inspect.signature(cls).parameters:
            raise RuntimeError('Patched FastEq cuEquivariance detected; use the native NVIDIA package')
        kwargs['method'] = c.get('method', 'uniform_1d')
        if operator in ('linear', 'fctp', 'cwtp'):
            kwargs['method'] = c.get('method', 'fused_tp')
        recipe.update(cls=cls, args=args, kwargs=kwargs.copy())
        return cls(*args, **kwargs)
    inputs = (rand(c['size'], irreps.dim),)
    if operator == 'spherical_harmonics':
        module = construct(cuet.SphericalHarmonics, list(range(c.get('lmax', 3) + 1)), normalize=True, method='naive', **kw)
        inputs = (rand(c['size'], 3),)
    elif operator in ('rotation', 'inversion'):
        cls = cuet.Rotation if operator == 'rotation' else cuet.Inversion
        module = construct(cls, irreps, layout=cue.ir_mul, method='naive', **kw)
        if operator == 'rotation':
            inputs = (rand(c['size']), rand(c['size']), rand(c['size'])) + inputs
    elif operator == 'linear':
        module = construct(cuet.Linear, irreps, irreps, layout=cue.ir_mul, dtype=dtype, method='naive', **kw)
    elif operator in ('cwtp', 'fctp'):
        cls = cuet.ChannelWiseTensorProduct if operator == 'cwtp' else cuet.FullyConnectedTensorProduct
        args = (irreps, irreps) if operator == 'cwtp' else (irreps, irreps, irreps)
        module = construct(cls, *args, layout=cue.ir_mul, dtype=dtype, method='naive', **kw)
        inputs += (rand(c['size'], irreps.dim),)
    elif operator == 'symmetric_contraction':
        module = construct(cuet.SymmetricContraction, irreps, irreps, contraction_degree=c.get('degree', 3), num_elements=1, layout=cue.ir_mul, dtype=dtype, method='naive', **kw)
        inputs += (torch.zeros(c['size'], dtype=torch.int32),)
    else:
        try:
            from cuequivariance_torch.layers import BatchNorm
        except ImportError as exc:
            raise NotImplementedError('Installed cuEquivariance has no layers.BatchNorm API') from exc
        module = BatchNorm(irreps, layout=cue.ir_mul).to(device=c['device'], dtype=dtype).eval()
        recipe.update(cls=BatchNorm, args=(irreps,), kwargs={'layout': cue.ir_mul})
    # Explicitly seed parameters without modifying the caller's global RNG state.
    with torch.no_grad():
        for p in module.parameters():
            p.copy_(rand(*p.shape).to(p.device))
    ref_kw = recipe['kwargs'].copy()
    if operator != 'batchnorm':
        ref_kw.update(device='cpu', method='naive')
    reference = recipe['cls'](*recipe['args'], **ref_kw).to(dtype=dtype).eval()
    with torch.no_grad():
        for name, parameter in module.named_parameters():
            dict(reference.named_parameters())[name].copy_(parameter.cpu())
    if operator == 'batchnorm':
        reference.load_state_dict({k: v.cpu() for k, v in module.state_dict().items()})
    case.reference_module = reference
    case.cpu_inputs = inputs
    case.module = module.eval()
    case.inputs = tuple(t.to(c['device']) for t in inputs)
    case.metadata = dict(c, operator=operator, implementation='cuequivariance_torch', method=recipe['kwargs'].get('method', 'native'), package_path=cuet.__file__, batchnorm_mode='eval' if operator == 'batchnorm' else None, reference='cuEquivariance CPU PyTorch naive; not independent e3nn')
    return case


"""The 26 operator families from the requested NVIDIA library inventory."""
import importlib

_FAMILIES = {
    'equivariance': ('cwtp', 'fctp', 'linear', 'symmetric_contraction',
                     'spherical_harmonics', 'rotation', 'inversion', 'batchnorm'),
    'potential': ('harmonic_bond', 'harmonic_angle', 'periodic_torsion',
                  'coulomb_lj_pair', 'cell_list', 'direct_space', 'spread',
                  'convolve', 'interpolate'),
    'est': ('overlap', 'kinetic', 'potential', 'multipole', 'angular_momentum',
            'nabla', 'coulomb', 'exchange', 'jk_gradient'),
}
OPERATORS = tuple({'id': f'{suite}.{name}', 'suite': suite, 'operator': name}
                  for suite, names in _FAMILIES.items() for name in names)


def select(suite='all', operators=None):
    rows = [x for x in OPERATORS if suite == 'all' or x['suite'] == suite]
    if operators:
        requested = set(operators)
        rows = [x for x in rows if x['id'] in requested or x['operator'] in requested]
        found = {x['id'] for x in rows} | {x['operator'] for x in rows}
        if requested - found:
            raise ValueError('Unknown operators: ' + ', '.join(sorted(requested - found)))
    return rows


def build(entry, config):
    module = importlib.import_module('chembench.adapters.' + entry['suite'])
    return module.build(entry['operator'], config)

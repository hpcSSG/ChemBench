import unittest
from chembench.adapters.potential import build

class PotentialContractTests(unittest.TestCase):
    def test_unknown_operator(self):
        with self.assertRaises(ValueError): build('unknown', {})

    def test_native_stages_reject_invalid_size(self):
        for name in ('cell_list', 'direct_space', 'spread', 'convolve', 'interpolate'):
            with self.subTest(name=name), self.assertRaises(ValueError): build(name, {'size': 0})

    def test_derivative_modes_are_explicitly_unsupported(self):
        for op in ('harmonic_bond', 'spread'):
            with self.assertRaises(NotImplementedError): build(op, {'derivative': 1})

    def test_native_dtype_is_unsupported(self):
        with self.assertRaises(NotImplementedError): build('spread', {'dtype': 'float64'})

    def test_native_version_guard(self):
        from chembench.adapters.potential import _check_native_version, _source_hash
        for version in ('0.3.5', '0.3.5+cuda12'):
            _check_native_version(version)
        for version in ('0.3.4', '0.3.50', '0.4.0', '0.3.5rc1'):
            with self.assertRaises(NotImplementedError): _check_native_version(version)
        self.assertEqual(len(_source_hash()), 64)

    def test_invalid_config_before_dependencies(self):
        for config in ({'size': 0}, {'device': 'cpu'}, {'dtype': 'float16'}):
            with self.subTest(config=config), self.assertRaises(ValueError): build('harmonic_bond', config)
import os

@unittest.skipUnless(os.environ.get('CHEMBENCH_GPU_TESTS') == '1', 'opt-in CUDA/plugin test')
class PotentialGPUTests(unittest.TestCase):
    def test_energy_forces(self):
        import numpy as np
        for op in ('harmonic_bond', 'harmonic_angle', 'periodic_torsion', 'coulomb_lj_pair', 'cell_list', 'direct_space', 'spread', 'convolve', 'interpolate'):
            with self.subTest(operator=op):
                bench = build(op, {'size': 8})
                try:
                    candidate = bench.snapshot(bench.run())
                    reference = bench.reference()
                    np.testing.assert_allclose(candidate['energy'], reference['energy'], atol=.005, rtol=1e-3)
                    np.testing.assert_allclose(candidate['forces'], reference['forces'], atol=.01, rtol=1e-3)
                finally:
                    bench.close()

import unittest
import numpy as np
from chembench.catalog import OPERATORS
from chembench.runner import compare, execute


class Adapter:
    metadata = {'coverage': 'independent', 'backend': 'test-only'}
    def __init__(self, bad=False):
        self.calls = 0
        self.closed = False
        self.bad = bad
    def run(self):
        self.calls += 1
        return {'x': np.array([float('nan') if self.bad else 2.])}
    def synchronize(self): pass
    def snapshot(self, out): return out
    def reference(self): return {'x': np.array([2.])}
    def close(self): self.closed = True


class RunnerTests(unittest.TestCase):
    def test_catalog_has_exactly_26_distinct_families(self):
        self.assertEqual(len(OPERATORS), 26)
        self.assertEqual(len({x['id'] for x in OPERATORS}), 26)
        self.assertEqual(sorted(sum(x['suite'] == s for x in OPERATORS)
                                for s in ('equivariance', 'potential', 'est')), [8, 9, 9])

    def test_compare_rejects_nan_and_shape_mismatch(self):
        for actual in (np.array([np.nan]), np.array([[2.]])):
            self.assertFalse(compare({'x': actual}, {'x': np.array([2.])}, 1e-6, 1e-5)['passed'])

    def test_output_keys_must_match(self):
        self.assertFalse(compare({'x': np.ones(1)}, {'y': np.ones(1)}, 1e-6, 1e-5)['passed'])

    def test_timing_samples_and_cleanup(self):
        adapter = Adapter()
        result = execute(lambda: adapter, warmup=2, repeats=3)
        self.assertEqual(result['status'], 'passed')
        self.assertEqual(len(result['samples_ms']), 3)
        self.assertEqual(adapter.calls, 6)  # one untimed correctness evaluation
        self.assertTrue(adapter.closed)

    def test_numerical_failure_is_not_timed(self):
        adapter = Adapter(bad=True)
        result = execute(lambda: adapter)
        self.assertEqual(result['status'], 'numerical_failure')
        self.assertNotIn('samples_ms', result)
        self.assertTrue(adapter.closed)

    def test_dependency_unsupported_and_error_are_distinct(self):
        for exc, status in ((ModuleNotFoundError('missing'), 'unavailable'),
                            (NotImplementedError('not exposed'), 'unsupported'),
                            (RuntimeError('kernel failed'), 'error')):
            def fail(): raise exc
            self.assertEqual(execute(fail)['status'], status)

    def test_cleanup_after_runtime_error(self):
        adapter = Adapter()
        def fail(): raise RuntimeError('execution failure')
        adapter.run = fail
        self.assertEqual(execute(lambda: adapter)['status'], 'error')
        self.assertTrue(adapter.closed)

    def test_invalid_measurements_rejected(self):
        for kwargs in ({'repeats': 0}, {'warmup': -1}, {'atol': -1}, {'rtol': float('nan')}):
            with self.assertRaises(ValueError): execute(Adapter, **kwargs)

    def test_cleanup_failure_cannot_report_success(self):
        adapter = Adapter()
        def fail(): raise RuntimeError('cleanup failed')
        adapter.close = fail
        self.assertEqual(execute(lambda: adapter)['status'], 'error')

    def test_final_output_is_checked_after_stateful_replay(self):
        adapter = Adapter()
        def drift():
            adapter.calls += 1
            return {'x': np.array([2. if adapter.calls == 1 else 99.])}
        adapter.run = drift
        self.assertEqual(execute(lambda: adapter)['status'], 'numerical_failure')


if __name__ == '__main__': unittest.main()

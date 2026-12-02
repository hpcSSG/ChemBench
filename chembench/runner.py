"""Synchronized host latency, outside-timing references, and explicit outcomes."""
import math
import statistics
import time
import traceback
import numpy as np


def compare(actual, expected, atol, rtol):
    result = {'passed': False, 'outputs': {}}
    if set(actual) != set(expected):
        result['reason'] = 'output keys differ'
        return result
    if not actual:
        result['reason'] = 'no outputs'
        return result
    for key, value in actual.items():
        a, b = np.asarray(value), np.asarray(expected[key])
        row = {'shape': list(a.shape), 'reference_shape': list(b.shape)}
        finite = bool(np.isfinite(a).all() and np.isfinite(b).all())
        row['finite'] = finite
        row['passed'] = bool(a.shape == b.shape and finite and
                             np.allclose(a, b, atol=atol, rtol=rtol))
        if a.shape == b.shape and finite:
            delta = np.abs(a.astype(np.complex128) - b.astype(np.complex128))
            row['max_abs_error'] = float(delta.max()) if delta.size else 0.0
        result['outputs'][key] = row
    result['passed'] = all(x['passed'] for x in result['outputs'].values())
    return result


def execute(factory, *, warmup=3, repeats=10, atol=1e-5, rtol=1e-4):
    if (not isinstance(warmup, int) or warmup < 0 or
        not isinstance(repeats, int) or repeats < 1 or
        not math.isfinite(atol) or atol < 0 or not math.isfinite(rtol) or rtol < 0):
        raise ValueError('warmup >= 0, repeats >= 1 and finite nonnegative tolerances required')
    record = {'timing': 'synchronized host latency; setup, reference and snapshots excluded',
              'warmup': warmup, 'repeats': repeats, 'atol': atol, 'rtol': rtol}
    adapter = None
    try:
        started = time.perf_counter()
        adapter = factory()
        adapter.synchronize()
        record['setup_ms'] = (time.perf_counter() - started) * 1000
        record['metadata'] = adapter.metadata
        expected = adapter.reference()
        actual = adapter.run()
        adapter.synchronize()
        record['validation'] = compare(adapter.snapshot(actual), expected, atol, rtol)
        if not record['validation']['passed']:
            record['status'] = 'numerical_failure'
            return record
        for _ in range(warmup):
            adapter.run()
        adapter.synchronize()
        samples = []
        for _ in range(repeats):
            adapter.synchronize()
            start = time.perf_counter()
            actual = adapter.run()
            adapter.synchronize()
            samples.append((time.perf_counter() - start) * 1000)
        # Check final output too: stateful adapters may drift during replay.
        record['final_validation'] = compare(adapter.snapshot(actual), expected, atol, rtol)
        record.update(samples_ms=samples, median_ms=statistics.median(samples),
                      min_ms=min(samples), max_ms=max(samples),
                      status='passed' if record['final_validation']['passed'] else 'numerical_failure')
    except Exception as exc:
        status = ('unavailable' if isinstance(exc, (ModuleNotFoundError, ImportError)) else
                  'unsupported' if isinstance(exc, NotImplementedError) else 'error')
        record.update(status=status, error=str(exc), error_type=type(exc).__name__,
                      traceback=traceback.format_exc())
    finally:
        if adapter is not None:
            try:
                adapter.close()
            except Exception as exc:
                record.update(status='error', cleanup_error=str(exc))
    return record

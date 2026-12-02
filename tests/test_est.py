import importlib.util
import os
import pytest
from chembench.adapters.est import build, OPERATORS


def test_operator_contract():
    assert len(OPERATORS) == 9
    with pytest.raises(ValueError):
        build('hcore', {})
    with pytest.raises(NotImplementedError):
        build('overlap', {'dtype': 'float32'})


@pytest.mark.skipif(os.environ.get('CHEMBENCH_TEST_CUEST') != '1', reason='opt-in CUDA test')
@pytest.mark.parametrize('op', list(OPERATORS))
def test_gpu_reference(op):
    pytest.importorskip('cupy')
    pytest.importorskip('pyscf')
    pytest.importorskip('cuest.bindings')
    import numpy as np
    case = build(op, {'size': 1, 'seed': 7})
    try:
        result = case.run()
        case.synchronize()
        np.testing.assert_allclose(case.snapshot(result)[op], case.reference()[op], atol=1e-8, rtol=1e-8)
    finally:
        case.close()


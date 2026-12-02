import pytest
from chembench.adapters.equivariance import build, validate_config


def test_invalid_operator():
    with pytest.raises(ValueError):
        build('bogus', {})


@pytest.mark.parametrize('config', [{'size': 0}, {'dtype': 'half'}, {'device': 'cpu'}])
def test_invalid_config(config):
    with pytest.raises(ValueError):
        validate_config(config)


def test_defaults():
    assert validate_config({})['size'] == 128

@pytest.mark.parametrize('operator', sorted(__import__('chembench.adapters.equivariance', fromlist=['OPERATORS']).OPERATORS))
def test_cuda_integration(operator):
    torch = pytest.importorskip('torch')
    pytest.importorskip('cuequivariance')
    cuet = pytest.importorskip('cuequivariance_torch')
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    import numpy as np
    case = build(operator, {'size': 4, 'irreps': '2x0e + 2x1o'})
    try:
        actual = case.snapshot(case.run())
        expected = case.reference()
        np.testing.assert_allclose(actual['output'], expected['output'], rtol=2e-4, atol=2e-5)
    finally:
        case.close()


def test_derivative_rejected():
    with pytest.raises(NotImplementedError, match="derivative"):
        build("linear", {"derivative": 1})

"""CPU native unique dimensions and mint concatenation regression tests."""

from unittest import mock

import numpy as np
import pytest
import mindspore as ms
import msadapter as torch
from msadapter import configs
import msadapter.ops.array as array_ops
import msadapter.ops.reduction as reduction_ops


@pytest.fixture(params=[False, True])
def native_cpu(request):
    old_mode = ms.get_context('mode')
    old_device = ms.get_context('device_target')
    old_boost = configs.use_pyboost()
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target='CPU')
    configs.set_pyboost(request.param)
    with mock.patch.object(array_ops, 'HAS_OP_PLUGIN', False), \
            mock.patch.object(reduction_ops, 'HAS_OP_PLUGIN', False):
        yield
    configs.set_pyboost(old_boost)
    ms.set_context(mode=old_mode, device_target=old_device)


@pytest.mark.parametrize('dim', [0, 1, -1])
def test_unique_dim_requires_plugin(native_cpu, dim):
    """
    Feature: unique cpu dim.
    Description: Call unique with a dimension while the op-plugin is unavailable.
    Expectation: The operation raises the expected unsupported-operation error.
    """
    data = torch.tensor([[2, 1], [1, 2], [2, 1]])
    with pytest.raises(NotImplementedError, match="CPU without ms_op_plugin"):
        torch.unique(data, dim=dim, return_inverse=True, return_counts=True)


@pytest.mark.parametrize('return_inverse', [False, True])
@pytest.mark.parametrize('return_counts', [False, True])
def test_unique_without_dim(native_cpu, return_inverse, return_counts):
    """
    Feature: unique cpu dim.
    Description: Compute unique values without specifying a dimension.
    Expectation: Values and optional outputs match the asserted results.
    """
    data = torch.tensor([2**60 + 2, 2**60 + 1, 2**60 + 2])
    result = torch.unique(data, dim=None, return_inverse=return_inverse, return_counts=return_counts)
    outputs = result if isinstance(result, tuple) else (result,)
    expected = [[2**60 + 1, 2**60 + 2]]
    if return_inverse:
        expected.append([1, 0, 1])
    if return_counts:
        expected.append([1, 2])
    for actual, values in zip(outputs, expected):
        np.testing.assert_array_equal(actual.asnumpy(), values)
        assert actual.dtype == torch.int64


@pytest.mark.parametrize('plugin,device', [(True, 'CPU'), (False, 'Ascend')])
def test_unique_dim_forwarded_to_mint(native_cpu, plugin, device):
    """
    Feature: unique cpu dim.
    Description: Call unique with a dimension and a mocked mint implementation.
    Expectation: Arguments and results are forwarded to mint.unique.
    """
    data = torch.tensor([[2, 1], [2, 1]])
    expected = object()
    with mock.patch.object(reduction_ops, 'HAS_OP_PLUGIN', plugin), \
            mock.patch.object(ms, 'get_context', return_value=device), \
            mock.patch.object(ms.mint, 'unique', return_value=expected) as mint_unique:
        assert reduction_ops.unique(data, dim=0) is expected
    mint_unique.assert_called_once_with(data, True, False, False, 0)


@pytest.mark.parametrize('name', ['cat', 'concat', 'concatenate'])
def test_cpu_concat_uses_mint(native_cpu, name):
    """
    Feature: unique cpu dim.
    Description: Concatenate CPU tensors through a mocked mint implementation.
    Expectation: The adapter calls mint.cat with the expected inputs.
    """
    inputs = (torch.tensor([1, 2]), torch.tensor([3, 4]))
    with mock.patch.object(ms.mint, 'cat', wraps=ms.mint.cat) as mint_cat:
        result = getattr(torch, name)(inputs)
    mint_cat.assert_called_once()
    np.testing.assert_array_equal(result.asnumpy(), [1, 2, 3, 4])

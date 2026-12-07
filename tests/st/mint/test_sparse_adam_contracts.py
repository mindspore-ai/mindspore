# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""SparseAdam masked updates, lazy state and checkpoint continuity."""
import math

import numpy as np
import pytest
import mindspore as ms
from mindspore import mint
from tests.mark_utils import arg_mark


@pytest.fixture(autouse=True)
def cpu_pynative():
    """Use the unified sparse CPU implementation."""
    ms.set_device('CPU')
    ms.set_context(mode=ms.PYNATIVE_MODE)


def _sparse(indices, values, shape=(4, 2), dtype=ms.float32):
    return ms.sparse_coo_tensor(ms.Tensor(np.asarray(indices).reshape(1, -1), ms.int64),
                               ms.Tensor(np.asarray(values).reshape(-1, shape[1]), dtype), shape)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', mem_peak=1024)
def test_sparse_adam_validation():
    """
    Feature: SparseAdam contract validation.
    Description: Constructor rejects invalid hyperparameters, complex parameters and empty parameters.
    Expectation: Invalid inputs fail and a dense gradient is rejected without allocating state.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    parameter = ms.Parameter(ms.Tensor(np.ones((4, 2)), ms.float32))
    for kwargs in [{'lr': 0.}, {'eps': 0.}, {'betas': (1., .9)}, {'lr': ms.Tensor([1., 2.])},
                   {'lr': float('nan')}, {'eps': float('nan')}]:
        with pytest.raises(ValueError):
            mint.optim.SparseAdam([parameter], **kwargs)
            ms.runtime.synchronize()
    with pytest.raises(ValueError):
        mint.optim.SparseAdam([])
        ms.runtime.synchronize()
    with pytest.raises(ValueError):
        mint.optim.SparseAdam([ms.Parameter(ms.Tensor(np.ones((2, 2)), ms.complex64))])
        ms.runtime.synchronize()
    with pytest.raises(TypeError):
        mint.optim.SparseAdam([parameter], amsgrad=True)
        ms.runtime.synchronize()
    with pytest.raises(TypeError):
        mint.optim.SparseAdam(None)
        ms.runtime.synchronize()
    with pytest.raises(TypeError, match='can only optimize Tensors'):
        mint.optim.SparseAdam([1, 2, 3])
        ms.runtime.synchronize()
    with pytest.raises(ValueError, match='requires dense parameter tensors'):
        mint.optim.SparseAdam([_sparse([1], [[1., 1.]])])
        ms.runtime.synchronize()
    optimizer = mint.optim.SparseAdam([parameter])
    with pytest.raises(RuntimeError, match='dense gradients'):
        optimizer((mint.ones_like(parameter),))
        ms.runtime.synchronize()
    assert not optimizer.state


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', mem_peak=1024)
def test_sparse_adam_fp16_update_order():
    """
    Feature: SparseAdam low-precision update order.
    Description: A small learning rate must be multiplied after dividing the moments.
    Expectation: A valid FP16 update remains nonzero rather than underflowing early.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    parameter = ms.Parameter(ms.Tensor(np.zeros((2, 1)), ms.float16))
    optimizer = mint.optim.SparseAdam([parameter], lr=1e-5, betas=(0., 0.), eps=1e-4)
    gradient = ms.sparse_coo_tensor(ms.Tensor([[1]], ms.int64), ms.Tensor([[1e-3]], ms.float16), (2, 1))
    optimizer((gradient,))
    np.testing.assert_allclose(parameter.asnumpy()[1, 0], -9.059906e-6, rtol=0, atol=6e-8)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', mem_peak=1024)
@pytest.mark.parametrize('case', ['same_group_dense', 'cross_group_dense', 'missing_moment'])
def test_sparse_adam_group_error_order(case):
    """
    Feature: SparseAdam parameter-group error order.
    Description: Collect the entire group before computing updates and keep prior groups' completed updates.
    Expectation: Step initialization and parameter/moment side effects match the fixed upstream order.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    first = ms.Parameter(ms.Tensor(np.ones((4, 2)), ms.float32), name='error_first')
    second = ms.Parameter(ms.Tensor(np.ones((4, 2)), ms.float32), name='error_second')
    groups = [{'params': [first]}, {'params': [second]}] if case == 'cross_group_dense' else [first, second]
    optimizer = mint.optim.SparseAdam(groups, lr=0.1)
    gradient = _sparse([1], [[1., -1.]])
    if case == 'cross_group_dense':
        optimizer.state[first] = {'step': 0, 'exp_avg': mint.full_like(first, 0.05),
                                  'exp_avg_sq': mint.full_like(first, 2.25)}
    if case == 'missing_moment':
        optimizer.state[second] = {'step': 0, 'exp_avg': mint.zeros_like(second)}
        second_gradient = gradient
        error = KeyError
    else:
        second_gradient = mint.ones_like(second)
        error = RuntimeError
    with pytest.raises(error):
        optimizer((gradient, second_gradient))
        ms.runtime.synchronize()
    state = optimizer.state[first]
    assert state['step'] == 1
    if case == 'cross_group_dense':
        expected = np.ones((4, 2), np.float32)
        avg = np.array([0.145, -0.055], np.float32)
        variance = 2.24875
        expected[1] -= 0.1 * math.sqrt(0.001) / 0.1 * avg / (math.sqrt(variance) + 1e-8)
        np.testing.assert_allclose(first.asnumpy(), expected, rtol=1e-6)
        np.testing.assert_allclose(state['exp_avg'].asnumpy()[1], avg, rtol=1e-6)
    else:
        np.testing.assert_array_equal(first.asnumpy(), 1.)
        np.testing.assert_array_equal(state['exp_avg'].asnumpy(), 0.)
        np.testing.assert_array_equal(state['exp_avg_sq'].asnumpy(), 0.)
    if case == 'missing_moment':
        assert optimizer.state[second]['step'] == 0
    else:
        assert second not in optimizer.state


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', mem_peak=1024)
def test_sparse_adam_duplicate_parameter_steps():
    """
    Feature: SparseAdam duplicate parameter step snapshots.
    Description: The same parameter occurs twice in a group, sharing moments but using steps one and two.
    Expectation: Two bias-corrected updates are applied with distinct step snapshots.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    parameter = ms.Parameter(ms.Tensor(np.ones((4, 2)), ms.float32))
    optimizer = mint.optim.SparseAdam([parameter, parameter], lr=0.1, betas=(0.5, 0.75))
    gradient = _sparse([1], [[1., -1.]])
    optimizer((gradient, gradient))
    expected = np.ones((4, 2), np.float32)
    expected[1] = [0.8, 1.2]
    np.testing.assert_allclose(parameter.asnumpy(), expected, rtol=1e-6)
    assert optimizer.state[parameter]['step'] == 2


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', mem_peak=1024)
def test_sparse_adam_named_groups_and_loaded_metadata():
    """
    Feature: SparseAdam named parameter groups and state metadata.
    Description: Preserve names when the saved state omits them, replace group objects and discard stale fields.
    Expectation: Loaded legacy maximize defaults to False and parameter aliases remain intact.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    parameter = ms.Parameter(ms.Tensor(np.ones((4, 2)), ms.float32), name='named_weight')
    optimizer = mint.optim.SparseAdam([('weight', parameter)], lr=0.1, maximize=True)
    assert optimizer.param_groups[0]['param_names'] == ['weight']
    previous_group = optimizer.param_groups[0]
    saved = optimizer.state_dict()
    saved['param_groups'][0].pop('param_names')
    saved['param_groups'][0].pop('maximize')
    previous_group['current_only'] = True
    optimizer.load_state_dict(saved)
    assert optimizer.param_groups[0] is not previous_group
    assert optimizer.param_groups[0]['params'][0] is parameter
    assert optimizer.param_groups[0]['param_names'] == ['weight']
    assert 'current_only' not in optimizer.param_groups[0]
    assert not optimizer.param_groups[0].get('maximize', False)
    optimizer((_sparse([1], [[1., 1.]]),))
    np.testing.assert_allclose(parameter.asnumpy()[1], [0.9, 0.9], rtol=1e-6)
    second = ms.Parameter(ms.Tensor(np.ones((4, 2)), ms.float32), name='unnamed_weight')
    with pytest.raises(ValueError):
        optimizer.add_param_group({'params': [second]})
        ms.runtime.synchronize()
    with pytest.raises(ValueError):
        mint.optim.SparseAdam([('weight', parameter), second])
        ms.runtime.synchronize()


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', mem_peak=1024)
def test_sparse_adam_tensor_lr_dtype():
    """
    Feature: SparseAdam Tensor learning-rate dtype semantics.
    Description: Use a one-element FP64 Tensor lr with FP16 parameters and seeded moments.
    Expectation: The public Tensor lr is retained and parameter updates match the fixed low-precision recurrence.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    parameter = ms.Parameter(ms.Tensor(np.ones((3, 2)), ms.float16))
    rate = ms.Tensor([0.1], ms.float64)
    optimizer = mint.optim.SparseAdam([parameter], lr=rate)
    optimizer.state[parameter] = {'step': 0, 'exp_avg': mint.full_like(parameter, 0.05),
                                'exp_avg_sq': mint.full_like(parameter, 2.25)}
    gradient = _sparse([1], [[1., -1.]], shape=(3, 2), dtype=ms.float16)
    optimizer((gradient,))
    assert optimizer.param_groups[0]['lr'] is rate
    assert parameter.dtype == ms.float16
    np.testing.assert_allclose(parameter.asnumpy()[1], [0.9970703125, 1.0009765625], rtol=1e-3, atol=1e-3)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', mem_peak=1024)
def test_sparse_adam_loaded_shared_tensor_lr():
    """
    Feature: SparseAdam shared Tensor learning-rate state.
    Description: Two groups share the same Tensor lr before and after loading a state dictionary.
    Expectation: Loading clones the saved groups once and preserves their cross-group Tensor aliases.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    first = ms.Parameter(ms.Tensor(np.ones((4, 2)), ms.float32), name='lr_first')
    second = ms.Parameter(ms.Tensor(np.ones((4, 2)), ms.float32), name='lr_second')
    rate = ms.Tensor(0.1, ms.float32)
    optimizer = mint.optim.SparseAdam([{'params': [first]}, {'params': [second]}], lr=rate)
    assert optimizer.param_groups[0]['lr'] is optimizer.param_groups[1]['lr']
    saved = optimizer.state_dict()
    optimizer.load_state_dict(saved)
    restored_rate = optimizer.param_groups[0]['lr']
    assert restored_rate is optimizer.param_groups[1]['lr']
    assert restored_rate is not rate
    restored_rate.copy_(ms.Tensor(0.02, ms.float32))
    np.testing.assert_allclose(optimizer.param_groups[1]['lr'].asnumpy(), 0.02, rtol=1e-6)
    np.testing.assert_allclose(rate.asnumpy(), 0.1, rtol=1e-6)

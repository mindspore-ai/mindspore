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
"""Fused AdamW list and optimizer-state contracts."""
import numpy as np
import pytest
import mindspore as ms
from mindspore.mint import _fused_adamw_
from tests.mark_utils import arg_mark


def _numpy(tensor):
    return tensor.astype(ms.float32).asnumpy()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=8.0)
@pytest.mark.parametrize('dtype', [ms.float16, ms.float32, ms.bfloat16])
@pytest.mark.parametrize('amsgrad,maximize', [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize('amp', [None, 'grad_scale', 'found_inf'])
def test_fused_adamw_full_lists(dtype, amsgrad, maximize, amp):
    """
    Feature: Native fused AdamW tensor lists.
    Description: Update every list entry over two calls and preserve gradients/steps.
    Expectation: Parameters and moment states match the AdamW formula; return is None.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    params = [ms.Tensor(np.linspace(0.5, 2., n).reshape(shape), dtype)
              for n, shape in [(6, (2, 3)), (5, (5,)), (1, ())]]
    grads = [ms.Tensor(np.full(p.shape, 0.25), dtype) for p in params]
    moments = [ms.Tensor(np.full(p.shape, 0.1), dtype) for p in params]
    variances = [ms.Tensor(np.full(p.shape, 0.02), dtype) for p in params]
    maxima = [ms.Tensor(np.full(p.shape, 0.03), dtype) for p in params] if amsgrad else []
    steps = [ms.Tensor(float(i + 1), ms.float32) for i in range(len(params))]
    params, grads, moments, variances, maxima, steps = [
        [tensor.move_to("Ascend") for tensor in values]
        for values in (params, grads, moments, variances, maxima, steps)]
    grad_before = [_numpy(g).copy() for g in grads]
    opts = {"lr": 0.01, "beta1": 0.9, "beta2": 0.999, "weight_decay": 0.01,
            "eps": 1e-8, "amsgrad": amsgrad, "maximize": maximize}
    if amp is not None:
        opts[amp] = ms.Tensor(2. if amp == 'grad_scale' else 1., ms.float32)
    for _ in range(2):
        expected = []
        for i, (p, g, m, v) in enumerate(zip(params, grads, moments, variances)):
            grad = -_numpy(g) if maximize else _numpy(g)
            new_m = np.float32(0.9) * _numpy(m) + np.float32(1. - np.float32(0.9)) * grad
            new_v = np.float32(0.999) * _numpy(v) + np.float32(1. - np.float32(0.999)) * grad * grad
            denom_v = np.maximum(_numpy(maxima[i]), new_v) if amsgrad else new_v
            step = i + 1
            new_p = _numpy(p) * (1. - 0.01 * 0.01) - 0.01 * (new_m / (1. - 0.9 ** step)) / (
                np.sqrt(denom_v / (1. - 0.999 ** step)) + 1e-8)
            expected.append((new_p, new_m, new_v, denom_v))
        assert _fused_adamw_(params, grads, moments, variances, maxima, steps, **opts) is None
        ms.runtime.synchronize()
        tolerance = 8e-3 if dtype == ms.bfloat16 else 2e-3 if dtype == ms.float16 else 2e-5
        for i, values in enumerate(expected):
            for actual, reference in zip((params[i], moments[i], variances[i]), values[:3]):
                np.testing.assert_allclose(_numpy(actual), reference, rtol=tolerance, atol=tolerance * 0.01)
            if amsgrad:
                np.testing.assert_allclose(_numpy(maxima[i]), values[3], rtol=tolerance, atol=tolerance * 0.01)
            np.testing.assert_array_equal(_numpy(grads[i]), grad_before[i])
            assert float(steps[i].asnumpy()) == i + 1


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
@pytest.mark.parametrize('short_list', [1, 2, 3, 4, 5])
def test_fused_adamw_list_lengths(short_list):
    """
    Feature: Native fused AdamW tensor lists.
    Description: Reject inconsistent state-list lengths before modifying parameters.
    Expectation: RuntimeError is raised.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    args = [[ms.Tensor([1.], ms.float32), ms.Tensor([2.], ms.float32)] for _ in range(6)]
    args[short_list] = args[short_list][:1]
    ms.runtime.synchronize()
    with pytest.raises(RuntimeError, match='size of tensor list should be same'):
        _fused_adamw_(*args, lr=0.01, beta1=0.9, beta2=0.999, weight_decay=0.01,
                          eps=1e-8, amsgrad=False, maximize=False)
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=4.0)
def test_fused_adamw_device_mismatch():
    """
    Feature: Fused AdamW common-device contract.
    Description: Reject CPU steps mixed with Ascend parameters before any update.
    Expectation: RuntimeError is raised and the parameter remains unchanged.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    values = [[ms.Tensor([1.], ms.float32).move_to("Ascend")] for _ in range(4)]
    values.extend([[], [ms.Tensor(1., ms.float32, device="CPU")]])
    ms.runtime.synchronize()
    with pytest.raises(RuntimeError, match="same device"):
        _fused_adamw_(*values, lr=0.01, beta1=0.9, beta2=0.999, weight_decay=0.01,
                     eps=1e-8, amsgrad=False, maximize=False)
        ms.runtime.synchronize()
    np.testing.assert_array_equal(values[0][0].asnumpy(), np.array([1.], np.float32))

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
"""AdamW regressions through the MSAdapter Torch proxy."""

import importlib

import numpy as np
import pytest

import mindspore as ms


@pytest.fixture(scope="module", name="cpu_torch")
def _load_cpu_torch():
    """Load the compatibility frontend on CPU."""
    ms.set_device("CPU")
    importlib.import_module("msadapter")
    return importlib.import_module("torch")


@pytest.fixture(scope="module", name="ascend_torch")
def _load_ascend_torch():
    """Load the compatibility frontend on Ascend."""
    ms.set_device("Ascend")
    importlib.import_module("msadapter")
    return importlib.import_module("torch")


@pytest.mark.parametrize("maximize", [False, True])
@pytest.mark.parametrize("amsgrad", [False, True])
def test_cpu_adamw_skip_none_grad(cpu_torch, maximize, amsgrad):
    """
    Feature: MSAdapter AdamW with missing gradients.
    Description: Step with missing gradients before and after state initialization.
    Expectation: Parameters without gradients keep their values, steps and moments.
    """
    p0 = cpu_torch.nn.Parameter(ms.Tensor([1.0, 2.0], ms.float32))
    p1 = cpu_torch.nn.Parameter(ms.Tensor([3.0, 4.0], ms.float32))
    optimizer = cpu_torch.optim.AdamW([p0, p1], lr=0.01, weight_decay=0.1, amsgrad=amsgrad, maximize=maximize)
    original_p0 = p0.asnumpy().copy()
    original_p1 = p1.asnumpy().copy()

    p0.grad = p1.grad = None
    optimizer.step()
    assert not optimizer.state
    np.testing.assert_array_equal(p0.asnumpy(), original_p0)
    np.testing.assert_array_equal(p1.asnumpy(), original_p1)

    p0.grad = ms.Tensor([0.1, -0.2], ms.float32)
    optimizer.step()
    assert optimizer.state[p0]["step"] == 1
    assert not np.array_equal(p0.asnumpy(), original_p0)
    assert p1 not in optimizer.state
    np.testing.assert_array_equal(p1.asnumpy(), original_p1)

    p1.grad = ms.Tensor([-0.4, 0.2], ms.float32)
    optimizer.step()
    assert optimizer.state[p1]["step"] == 1
    assert not np.array_equal(p1.asnumpy(), original_p1)
    p1_before = p1.asnumpy().copy()
    p1_moments = {key: value.asnumpy().copy() for key, value in optimizer.state[p1].items() if key != "step"}

    p1.grad = None
    optimizer.step()
    assert optimizer.state[p0]["step"] == 3
    assert optimizer.state[p1]["step"] == 1
    np.testing.assert_array_equal(p1.asnumpy(), p1_before)
    for key, value in p1_moments.items():
        np.testing.assert_array_equal(optimizer.state[p1][key].asnumpy(), value)


_LR = 0.01
_BETA1 = 0.9
_BETA2 = 0.999
_DECAY = 0.1
_EPS = 1e-8


def _apply_fused_adamw(torch, data, *, lr=_LR, amsgrad=False, maximize=False, **amp):
    torch._fused_adamw_(  # pylint: disable=protected-access
        *data, lr=lr, beta1=_BETA1, beta2=_BETA2, weight_decay=_DECAY, eps=_EPS,
        amsgrad=amsgrad, maximize=maximize, **amp,
    )


def _ascend_tensor(value, dtype):
    return ms.Tensor(value, dtype).move_to("Ascend")


def _make_states(dtype):
    values = (np.array([1.0, 2.0]), np.array([3.0, 4.0, 5.0]))
    params = [ms.Parameter(_ascend_tensor(value, dtype)) for value in values]
    moments = [[ms.Parameter(_ascend_tensor(np.zeros_like(value), dtype)) for value in values] for _ in range(3)]
    return values, params, moments


def _reference_adamw(param, grad, moments, step, amsgrad, maximize):
    """Calculate one AdamW step in NumPy, including optional AMSGrad and maximize."""
    exp_avg, exp_avg_sq, max_exp_avg_sq = moments
    if maximize:
        grad = -grad
    exp_avg = _BETA1 * exp_avg + (1 - _BETA1) * grad
    exp_avg_sq = _BETA2 * exp_avg_sq + (1 - _BETA2) * grad**2
    variance = exp_avg_sq
    if amsgrad:
        max_exp_avg_sq = np.maximum(max_exp_avg_sq, exp_avg_sq)
        variance = max_exp_avg_sq
    denom = np.sqrt(variance / (1 - _BETA2**step)) + _EPS
    param = param * (1 - _LR * _DECAY) - (_LR / (1 - _BETA1**step)) * exp_avg / denom
    return param, (exp_avg, exp_avg_sq, max_exp_avg_sq)


@pytest.mark.parametrize("amsgrad", [False, True])
@pytest.mark.parametrize("maximize", [False, True])
@pytest.mark.parametrize("tensor_lr", [False, True])
def test_ascend_fused_adamw_multiple_steps(ascend_torch, amsgrad, maximize, tensor_lr):
    """
    Feature: MSAdapter fused AdamW with multiple parameters.
    Description: Update distinct parameters twice with scalar or tensor learning rates, AMSGrad and maximize.
    Expectation: Every parameter and its moments match the NumPy reference after each step.
    """
    values, params, (exp_avgs, exp_avg_sqs, max_exp_avg_sqs) = _make_states(ms.float32)
    ref_params = list(values)
    ref_moments = [tuple(np.zeros_like(value) for _ in range(3)) for value in values]
    lr = _ascend_tensor(_LR, ms.float32) if tensor_lr else _LR
    for step in (1, 2):
        grads = [np.array([0.1, -0.4]) * step, np.array([-0.7, 0.2, 0.3]) / step]
        grad_tensors = [_ascend_tensor(grad, ms.float32) for grad in grads]
        state_steps = [_ascend_tensor(float(step), ms.float32) for _ in params]
        max_states = max_exp_avg_sqs if amsgrad else []
        _apply_fused_adamw(
            ascend_torch, (params, grad_tensors, exp_avgs, exp_avg_sqs, max_states, state_steps),
            lr=lr, amsgrad=amsgrad, maximize=maximize,
        )
        for i, grad in enumerate(grads):
            ref_params[i], ref_moments[i] = _reference_adamw(
                ref_params[i], grad, ref_moments[i], step, amsgrad, maximize,
            )
            np.testing.assert_allclose(params[i].asnumpy(), ref_params[i], rtol=1e-4, atol=1e-5)
            actual = [exp_avgs[i], exp_avg_sqs[i]]
            if amsgrad:
                actual.append(max_exp_avg_sqs[i])
            for state, reference in zip(actual, ref_moments[i]):
                np.testing.assert_allclose(state.asnumpy(), reference, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_ascend_fused_adamw_low_precision(ascend_torch, dtype):
    """
    Feature: MSAdapter fused AdamW in low precision.
    Description: Update multiple parameters in float16 and bfloat16 and skip entries with None gradients.
    Expectation: Parameters with gradients match the NumPy reference and None-grad entries remain unchanged.
    """
    dtype = getattr(ms, dtype)
    values, params, (exp_avgs, exp_avg_sqs, _) = _make_states(dtype)
    grads = [_ascend_tensor(value * 0.02, dtype) for value in values]
    original_grads = [grad.astype(ms.float32).asnumpy().copy() for grad in grads]
    state_steps = [_ascend_tensor(1.0, ms.float32) for _ in params]

    _apply_fused_adamw(ascend_torch, (params, [grads[0], None], exp_avgs, exp_avg_sqs, [], state_steps))
    reference_param, (reference_exp_avg, reference_exp_avg_sq, _) = _reference_adamw(
        values[0], original_grads[0], tuple(np.zeros_like(values[0]) for _ in range(3)), 1, False, False,
    )
    np.testing.assert_allclose(params[0].astype(ms.float32).asnumpy(), reference_param, rtol=0.04, atol=1e-4)
    np.testing.assert_allclose(exp_avgs[0].astype(ms.float32).asnumpy(), reference_exp_avg, rtol=0.04, atol=1e-4)
    np.testing.assert_allclose(exp_avg_sqs[0].astype(ms.float32).asnumpy(), reference_exp_avg_sq, rtol=0.04, atol=1e-6)
    np.testing.assert_array_equal(params[1].astype(ms.float32).asnumpy(), values[1])
    np.testing.assert_array_equal(exp_avgs[1].astype(ms.float32).asnumpy(), np.zeros_like(values[1]))
    np.testing.assert_array_equal(exp_avg_sqs[1].astype(ms.float32).asnumpy(), np.zeros_like(values[1]))
    assert state_steps[0].item() == 1.0


def test_ascend_fused_adamw_validation(ascend_torch):
    """
    Feature: MSAdapter fused AdamW input validation.
    Description: Supply empty lists, missing required lists, unequal lengths or missing AMSGrad states.
    Expectation: Empty lists return successfully and invalid inputs raise ValueError.
    """
    _apply_fused_adamw(ascend_torch, ([], [], [], [], [], []))
    with pytest.raises(ValueError, match="expects non-None sequences"):
        _apply_fused_adamw(ascend_torch, (None, [], [], [], [], []))
    with pytest.raises(ValueError, match="the size of tensor list should be same"):
        _apply_fused_adamw(ascend_torch, ([None, None], [None], [None, None], [None, None], [], [None, None]))
    with pytest.raises(ValueError, match="amsgrad=True requires max_exp_avg_sqs"):
        _apply_fused_adamw(ascend_torch, ([None], [None], [None], [None], [], [None]), amsgrad=True)


def test_ascend_fused_adamw_autograd_boundary(ascend_torch):
    """
    Feature: MSAdapter fused AdamW autograd boundary.
    Description: Run two gradient-enabled forward/backward/update iterations on Ascend.
    Expectation: The update stays out of the autograd graph and each step matches the AdamW reference.
    """
    parameter = ascend_torch.tensor([1.0, -2.0], dtype=ascend_torch.float32)
    parameter = parameter.to("npu:0").requires_grad_()
    exp_avg = ascend_torch.zeros_like(parameter)
    exp_avg_sq = ascend_torch.zeros_like(parameter)
    ref_param = np.array([1.0, -2.0], np.float64)
    ref_moments = (np.zeros([2], np.float64), np.zeros([2], np.float64), np.zeros([2], np.float64))
    for step in (1, 2):
        loss = (parameter * parameter).sum()
        loss.backward()
        grad = parameter.grad.asnumpy().astype(np.float64)
        _apply_fused_adamw(
            ascend_torch,
            ([parameter], [parameter.grad], [exp_avg], [exp_avg_sq], [],
             [ascend_torch.tensor(float(step), dtype=ascend_torch.float32).to("npu:0")]))
        ref_param, ref_moments = _reference_adamw(ref_param, grad, ref_moments, step, False, False)
        np.testing.assert_allclose(parameter.asnumpy(), ref_param, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(exp_avg.asnumpy(), ref_moments[0], rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(exp_avg_sq.asnumpy(), ref_moments[1], rtol=1e-4, atol=1e-6)
        parameter.grad = None

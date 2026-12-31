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


@pytest.mark.parametrize("fused", [None, False, True])
def test_cpu_adamw_fused_options(cpu_torch, fused):
    """
    Feature: AdamW fused option and checkpoint compatibility.
    Description: Construct two groups with different settings, step once and restore with and without the fused key.
    Expectation: Group overrides survive loading and legacy groups default to fused=None.
    """
    p = cpu_torch.nn.Parameter(cpu_torch.ones(2))
    q = cpu_torch.nn.Parameter(cpu_torch.ones(2))
    optimizer = cpu_torch.optim.AdamW([{"params": [p]}, {"params": [q], "fused": False}], lr=0.1, fused=fused)
    assert optimizer.defaults["fused"] is fused
    assert optimizer.param_groups[0]["fused"] is fused
    assert optimizer.param_groups[1]["fused"] is False
    p.grad = cpu_torch.tensor([0.1, -0.4])
    optimizer.step()
    assert q not in optimizer.state
    np.testing.assert_allclose(p.asnumpy(), [0.899, 1.099], atol=1e-6)
    checkpoint = optimizer.state_dict()
    restored = cpu_torch.optim.AdamW([{"params": [p]}, {"params": [q]}])
    restored.load_state_dict(checkpoint)
    assert restored.param_groups[0]["fused"] is fused
    if fused:
        assert restored.state[p]["step"].item() == 1
        restored.step()
        assert restored.state[p]["step"].item() == 2
    checkpoint["param_groups"][0].pop("fused")
    restored.load_state_dict(checkpoint)
    assert restored.param_groups[0]["fused"] is None


def test_cpu_adamw_fused_conflicts(cpu_torch):
    """
    Feature: AdamW fused option validation.
    Description: Enable fused together with foreach or differentiable at construction.
    Expectation: The constructor rejects each conflicting pair with a RuntimeError.
    """
    param = cpu_torch.nn.Parameter(cpu_torch.ones(2))
    with pytest.raises(RuntimeError, match="foreach"):
        cpu_torch.optim.AdamW([param], fused=True, foreach=True)
    with pytest.raises(RuntimeError, match="differentiable"):
        cpu_torch.optim.AdamW([param], fused=True, differentiable=True)


def test_cpu_adamw_enable_fused(cpu_torch):
    """
    Feature: Switching an existing AdamW group to fused updates.
    Description: Perform a regular step and then enable fused on the same group.
    Expectation: The second update preserves the previous moments and advances the step to two.
    """
    p = cpu_torch.nn.Parameter(cpu_torch.ones(2))
    optimizer = cpu_torch.optim.AdamW([p], lr=0.1, weight_decay=0.)
    p.grad = cpu_torch.tensor([0.1, -0.4])
    optimizer.step()
    optimizer.param_groups[0]["fused"] = True
    optimizer.step()
    assert optimizer.state[p]["step"].item() == 2
    np.testing.assert_allclose(p.asnumpy(), [0.8, 1.2], atol=1e-6)


def test_cpu_adamw_fused_small_gradient(cpu_torch):
    """
    Feature: Bias correction in the CPU fused AdamW fallback.
    Description: Apply gradients close to epsilon without weight decay.
    Expectation: The update uses epsilon after bias correction.
    """
    p = cpu_torch.nn.Parameter(cpu_torch.ones(2))
    optimizer = cpu_torch.optim.AdamW([p], lr=0.1, fused=True, weight_decay=0.)
    p.grad = cpu_torch.tensor([1e-7, -1e-8])
    optimizer.step()
    np.testing.assert_allclose(p.asnumpy(), [1. - 0.1 / 1.1, 1.05], atol=1e-6)


@pytest.mark.parametrize("amsgrad", [False, True])
@pytest.mark.parametrize("maximize", [False, True])
def test_ascend_public_adamw_fused(ascend_torch, monkeypatch, amsgrad, maximize):
    """
    Feature: Public fused AdamW dispatch on Ascend.
    Description: Trace two steps with AMSGrad and maximize toggled, omitting one gradient in the second step.
    Expectation: Only active parameters are dispatched under no_grad and all states match the NumPy reference.
    """
    values = (np.array([1.0, 2.0]), np.array([3.0, 4.0, 5.0]))
    params = [ms.Parameter(_ascend_tensor(value, ms.float32)) for value in values]
    calls = []
    original = ms.msadapter._fused_adamw_  # pylint: disable=protected-access

    def record(active, *args, **kwargs):
        assert not ascend_torch.is_grad_enabled()
        calls.append(len(active))
        return original(active, *args, **kwargs)

    monkeypatch.setattr(ms.msadapter, "_fused_adamw_", record)
    optimizer = ascend_torch.optim.AdamW(params, lr=_LR, weight_decay=_DECAY, amsgrad=amsgrad,
                                        maximize=maximize, fused=True)
    optimizer.step()
    assert not optimizer.state
    expected = list(values)
    moments = [tuple(np.zeros_like(value) for _ in range(3)) for value in values]
    for step, grad in enumerate(([0.1, -0.4], [-0.3, 0.2]), 1):
        grads = [np.array(grad), np.array([-0.7, 0.2, 0.3]) if step == 1 else None]
        for param, g in zip(params, grads):
            param.grad = _ascend_tensor(g, ms.float32) if g is not None else None
        optimizer.step()
        for i, param in enumerate(params):
            if grads[i] is not None:
                expected[i], moments[i] = _reference_adamw(expected[i], grads[i], moments[i], step, amsgrad, maximize)
            state = optimizer.state[param]
            assert state["step"].item() == (step if i == 0 else 1)
            np.testing.assert_allclose(param.asnumpy(), expected[i], rtol=1e-4, atol=1e-5)
            keys = ["exp_avg", "exp_avg_sq"] + (["max_exp_avg_sq"] if amsgrad else [])
            for key, ref in zip(keys, moments[i]):
                np.testing.assert_allclose(state[key].asnumpy(), ref, rtol=1e-4, atol=1e-5)
    assert calls == [2, 1]


@pytest.mark.parametrize("invalid", ["sparse", "complex", "integer"])
def test_cpu_adamw_fused_rejects_invalid_group(cpu_torch, invalid):
    """
    Feature: Validation before a fused AdamW group update.
    Description: Add a sparse gradient or an invalid parameter after a valid one, then retry without it.
    Expectation: The failed step preserves the first parameter and its state, and the retry advances exactly once.
    """
    p = cpu_torch.nn.Parameter(cpu_torch.ones(2))
    dtype = {"integer": cpu_torch.int32, "complex": cpu_torch.complex64}.get(invalid, cpu_torch.float32)
    q = cpu_torch.nn.Parameter(cpu_torch.ones(2, dtype=dtype), requires_grad=invalid != "integer")
    optimizer = cpu_torch.optim.AdamW([p, q], lr=0.1, weight_decay=0., fused=True)
    p.grad = cpu_torch.ones_like(p)
    optimizer.step()
    state = optimizer.state[p]
    before = [value.asnumpy().copy() for value in (p, state["step"], state["exp_avg"], state["exp_avg_sq"])]
    if invalid == "sparse":
        q.grad = cpu_torch.sparse_coo_tensor(cpu_torch.tensor([[1]]), cpu_torch.tensor([1.]), (2,))
    else:
        q.grad = cpu_torch.ones_like(q)
    with pytest.raises(RuntimeError, match="sparse" if invalid == "sparse" else "floating point"):
        optimizer.step()
    for value, expected in zip((p, state["step"], state["exp_avg"], state["exp_avg_sq"]), before):
        np.testing.assert_array_equal(value.asnumpy(), expected)
    q.grad = None
    optimizer.step()
    assert state["step"].item() == 2
    np.testing.assert_allclose(p.asnumpy(), [0.8, 0.8], atol=1e-6)


def test_cpu_adamw_fused_group_precedence(cpu_torch):
    """
    Feature: Per-group fused AdamW dispatch priority.
    Description: Set both fused and foreach in a parameter group and apply small gradients.
    Expectation: The group uses the fused update and its bias-corrected denominator.
    """
    p = cpu_torch.nn.Parameter(cpu_torch.ones(2))
    optimizer = cpu_torch.optim.AdamW([{"params": [p], "fused": True, "foreach": True}], lr=0.1, weight_decay=0.)
    p.grad = cpu_torch.tensor([1e-7, -1e-8])
    optimizer.step()
    np.testing.assert_allclose(p.asnumpy(), [1. - 0.1 / 1.1, 1.05], atol=1e-6)


def test_cpu_adamw_fused_large_gradient(cpu_torch):
    """
    Feature: Numerical stability of the CPU fused AdamW second moment.
    Description: Update AMSGrad with large finite FP32 gradients of opposite signs.
    Expectation: Both second moments stay finite and both parameters move in the expected direction.
    """
    p = cpu_torch.nn.Parameter(cpu_torch.ones(2))
    optimizer = cpu_torch.optim.AdamW([p], lr=0.1, weight_decay=0., fused=True, amsgrad=True)
    p.grad = cpu_torch.tensor([1e20, -1e20])
    optimizer.step()
    for key in ("exp_avg_sq", "max_exp_avg_sq"):
        np.testing.assert_allclose(optimizer.state[p][key].asnumpy(), [1e37, 1e37], rtol=1e-6)
    np.testing.assert_allclose(p.asnumpy(), [0.9, 1.1], atol=1e-6)


@pytest.mark.parametrize("amsgrad", [False, True])
def test_ascend_adamw_fused_host_checkpoint(ascend_torch, amsgrad):
    """
    Feature: Cross-device fused AdamW checkpoint recovery.
    Description: Load CPU state on Ascend and continue training with AMSGrad enabled or disabled.
    Expectation: All states are on the target device and the next step matches uninterrupted training.
    """
    def make_optimizer(param):
        return ascend_torch.optim.AdamW([param], lr=_LR, weight_decay=_DECAY, fused=True, amsgrad=amsgrad)

    cpu = ascend_torch.nn.Parameter(ascend_torch.ones(2, device="cpu"))
    source = make_optimizer(cpu)
    cpu.grad = ascend_torch.tensor([0.2, -0.3], device="cpu")
    source.step()
    checkpoint = source.state_dict()
    param = ms.Parameter(_ascend_tensor(cpu.asnumpy(), ms.float32))
    restored = make_optimizer(param)
    restored.load_state_dict(checkpoint)
    for value in restored.state[param].values():
        assert value.device == param.device
    cpu.grad = ascend_torch.tensor([-0.4, 0.2], device="cpu")
    param.grad = _ascend_tensor([-0.4, 0.2], ms.float32)
    source.step()
    restored.step()
    np.testing.assert_allclose(param.asnumpy(), cpu.asnumpy(), rtol=1e-4, atol=1e-5)
    assert restored.state[param]["step"].item() == 2
    for key, value in source.state[cpu].items():
        np.testing.assert_allclose(restored.state[param][key].asnumpy(), value.asnumpy(), rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("bad", [float("inf"), float("nan")])
@pytest.mark.parametrize("dtype", [ms.float16, ms.float32])
def test_ascend_adamw_fused_grad_scaler(ascend_torch, bad, dtype):
    """
    Feature: GradScaler overflow recovery with fused AdamW on Ascend.
    Description: Inject Inf or NaN into one FP16 or FP32 gradient, then perform two finite updates.
    Expectation: Overflow preserves both parameters and all states, and finite steps restore the scale and moments.
    """
    params = [ms.Parameter(_ascend_tensor([1., 2.], dtype)) for _ in range(2)]
    optimizer = ascend_torch.optim.AdamW(params, lr=_LR, weight_decay=_DECAY, fused=True, amsgrad=True)
    scaler = ascend_torch.amp.GradScaler("npu", init_scale=8., growth_interval=2)
    assert scaler.is_enabled()
    initial_grad = [0.1, -0.4]
    for param in params:
        param.grad = _ascend_tensor(initial_grad, dtype)
    optimizer.step()

    def snapshot():
        return [v.asnumpy().copy() for p in params for v in (p, *optimizer.state[p].values())]

    before = snapshot()
    for param in params:
        param.grad = None
    loss = (params[0] * _ascend_tensor([bad, 0.5], dtype)).sum() + params[1].sum()
    scaler.scale(loss).backward()
    assert all(param.grad.dtype == dtype for param in params)
    scaler.step(optimizer)
    for value, expected in zip(snapshot(), before):
        np.testing.assert_array_equal(value, expected)
    scaler.update()
    assert scaler.get_scale() == 4.

    # The skipped step contributes nothing to the first moment.
    expected_avg = (1 - _BETA1) * np.array(initial_grad)
    for _ in range(2):
        for param in params:
            param.grad = None
        scaler.scale(params[0].sum() + params[1].sum()).backward()
        scaler.step(optimizer)
        scaler.update()
        # Each sum contributes an unscaled unit gradient.
        expected_avg = _BETA1 * expected_avg + (1 - _BETA1)
    assert scaler.get_scale() == 8.
    for param in params:
        np.testing.assert_allclose(optimizer.state[param]["exp_avg"].asnumpy(), expected_avg,
                                   rtol=1e-3 if dtype == ms.float16 else 1e-5)
        assert optimizer.state[param]["step"].item() == 3
        assert np.isfinite(param.asnumpy()).all()


@pytest.mark.parametrize("dtype,explicit", [(ms.float16, False), (ms.float32, True)])
def test_ascend_adamw_scaled_update(ascend_torch, dtype, explicit):
    """
    Feature: Gradient unscaling for a finite fused AdamW step.
    Description: Apply a scaled FP16 gradient or explicitly unscale an FP32 gradient before stepping.
    Expectation: Weights and AMSGrad states match one update with the original unscaled gradient.
    """
    values = np.array([1., 2.])
    param = ms.Parameter(_ascend_tensor(values, dtype))
    optimizer = ascend_torch.optim.AdamW([param], lr=_LR, weight_decay=_DECAY, fused=True, amsgrad=True)
    scaler = ascend_torch.amp.GradScaler("npu", init_scale=8.)
    grad = np.array([0.25, -0.5])
    scaler.scale((param * _ascend_tensor(grad, dtype)).sum()).backward()
    assert param.grad.dtype == dtype
    np.testing.assert_array_equal(param.grad.asnumpy(), grad * 8)
    if explicit:
        scaler.unscale_(optimizer)
    scaler.step(optimizer)
    scaler.update()
    assert scaler.get_scale() == 8.
    expected, moments = _reference_adamw(values, grad, (np.zeros_like(values),) * 3, 1, True, False)
    state = optimizer.state[param]
    assert state["step"].item() == 1
    rtol = 1e-3 if dtype == ms.float16 else 1e-4
    np.testing.assert_allclose(param.asnumpy(), expected, rtol=rtol)
    for key, ref in zip(("exp_avg", "exp_avg_sq", "max_exp_avg_sq"), moments):
        np.testing.assert_allclose(state[key].asnumpy(), ref, rtol=rtol, atol=1e-7)


def test_ascend_adamw_unfused_half_gradient(ascend_torch):
    """
    Feature: GradScaler validation for non-fused AdamW.
    Description: Pass an FP16 gradient to the ordinary optimizer through GradScaler.step.
    Expectation: Unscaling raises ValueError before creating any optimizer state.
    """
    param = ms.Parameter(_ascend_tensor([1., 2.], ms.float16))
    optimizer = ascend_torch.optim.AdamW([param], fused=False)
    scaler = ascend_torch.amp.GradScaler("npu", init_scale=8.)
    scaler.scale(param.sum()).backward()
    with pytest.raises(ValueError, match="Attempting to unscale FP16 gradients"):
        scaler.step(optimizer)
    assert not optimizer.state


def test_cpu_adamw_amp_overflow_accumulates(cpu_torch):
    """
    Feature: AMP overflow detection across gradient buckets.
    Description: Check a nonfinite bucket followed by a finite one with the same overflow flag.
    Expectation: The flag stays set and the finite bucket is still unscaled.
    """
    found_inf = cpu_torch.zeros(())
    inv_scale = cpu_torch.tensor(0.125)
    check = ms.msadapter._amp_foreach_non_finite_check_and_unscale_  # pylint: disable=protected-access
    check([cpu_torch.tensor([float("inf"), 1.])], found_inf, inv_scale)
    assert found_inf.item() == 1
    grad = cpu_torch.tensor([8., -16.])
    check([grad], found_inf, inv_scale)
    assert found_inf.item() == 1
    np.testing.assert_array_equal(grad.asnumpy(), [1., -2.])

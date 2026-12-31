"""MSAdapter-side public contract and DUT execution for TextGatedResidual."""
import os

import numpy as np
import pytest

from runtime_contract import is_a5

from tests.mark_utils import arg_mark


def _device():
    return int(os.environ.get("DEVICE_ID", "0"))


def _require_a5():
    """Skip kernel launch on chips that have no shipped TextGatedResidual binary."""
    if not is_a5():
        pytest.skip("TextGatedResidual kernel is shipped only for Ascend950 (A5); A2 has no kernel binary")


def _import_entry():
    import mindspore as ms
    import msadapter as torch
    from mindspore.msa_thirdparty import cann_ops_transformer as adapter

    return ms, torch, adapter.text_gated_residual


def _case(dtype, batch=2, seq=8, channels=4, hidden=256, rank=64, with_gate=True, with_gamma=False,
          eps=1e-6):
    """Legal upstream shape: D=C*H, w_down=[R,D], w_up=[D,R], w_gate=[C,D], gamma=[D]."""
    import msadapter as torch

    dim = channels * hidden
    inputs = {
        "x": torch.randn((batch, seq, dim), dtype=dtype),
        "w_down": torch.randn((rank, dim), dtype=dtype),
        "w_up": torch.randn((dim, rank), dtype=dtype),
        "w_gate": torch.randn((channels, dim), dtype=dtype) if with_gate else None,
        "channels": channels,
        "gamma": torch.randn((dim,), dtype=torch.float32) if with_gamma else None,
        "eps": eps,
    }
    return inputs


def _call(entry, values):
    return entry(values["x"], values["w_down"], values["w_up"], values["w_gate"],
                 values["channels"], values["gamma"], values["eps"])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_alias_and_signature():
    """
    Feature: cann_ops_transformer.text_gated_residual public contract.
    Description: Check the top-level, nested and module import aliases and the exact upstream signature.
    Expectation: Every public spelling resolves to one function with the frozen upstream signature.
    """
    import inspect
    from pathlib import Path

    import mindspore as ms

    from mindspore.msa_thirdparty import cann_ops_transformer
    from mindspore.msa_thirdparty.cann_ops_transformer import text_gated_residual
    from mindspore.msa_thirdparty.cann_ops_transformer.ops import text_gated_residual as ops_entry
    from mindspore.msa_thirdparty.cann_ops_transformer.ops.mhc.text_gated_residual import \
        text_gated_residual as nested_entry

    assert cann_ops_transformer.text_gated_residual is text_gated_residual
    assert text_gated_residual is ops_entry is nested_entry
    assert str(inspect.signature(text_gated_residual)) == \
        "(x, w_down, w_up, w_gate=None, channels=4, gamma=None, eps=1e-06)"
    assert Path(text_gated_residual.__code__.co_filename).name == "text_gated_residual.py"
    assert "cann_ops_transformer" in Path(text_gated_residual.__code__.co_filename).parts
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", _device())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=260.0)
def test_rejects_invalid_arguments():
    """
    Feature: Documented dtype/rank/shape validation.
    Description: Check portable contract checks before the native launch.
    Expectation: Shared violations fail with clear TypeError/ValueError.
    """
    ms, torch, entry = _import_entry()
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", _device())
    good = _case(torch.float16, with_gamma=True)

    with pytest.raises(TypeError, match="x dtype must be float16 or bfloat16"):
        _call(entry, {**good, "x": good["x"].astype(torch.float32)})
    with pytest.raises(TypeError, match="w_down dtype must be same as x dtype"):
        _call(entry, {**good, "w_down": good["w_down"].astype(torch.bfloat16)})
    with pytest.raises(TypeError, match="w_gate dtype must be same as x dtype"):
        _call(entry, {**good, "w_gate": good["w_gate"].astype(torch.bfloat16)})
    with pytest.raises(TypeError, match="gamma dtype must be float32"):
        _call(entry, {**good, "gamma": good["gamma"].astype(torch.float16)})
    with pytest.raises(ValueError, match="x must be a 3D tensor"):
        _call(entry, {**good, "x": torch.zeros((8, 1024), dtype=torch.float16)})
    with pytest.raises(ValueError, match="channels must be a positive int"):
        _call(entry, {**good, "channels": 0})
    with pytest.raises(ValueError, match="x.shape\\[-1\\] must be divisible by channels"):
        _call(entry, {**good, "channels": 3})
    with pytest.raises(ValueError, match="eps must be a finite non-negative"):
        _call(entry, {**good, "eps": -1.0})
    with pytest.raises(ValueError, match="eps must be a finite non-negative"):
        _call(entry, {**good, "eps": 1e300})
    with pytest.raises(ValueError, match="eps must be a finite non-negative"):
        _call(entry, {**good, "eps": True})
    with pytest.raises(ValueError, match="gamma must have shape"):
        _call(entry, {**good, "gamma": torch.zeros((512,), dtype=torch.float32)})
    with pytest.raises(ValueError, match="w_down must have shape"):
        _call(entry, {**good, "w_down": torch.zeros((64, 512), dtype=torch.float16)})
    with pytest.raises(ValueError, match="w_up must have shape"):
        _call(entry, {**good, "w_up": torch.zeros((4, 64), dtype=torch.float16)})
    with pytest.raises(ValueError, match="w_gate must have shape"):
        _call(entry, {**good, "w_gate": torch.zeros((8, 1024), dtype=torch.float16)})


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=292.0)
def test_dut_output_contract():
    """
    Feature: Real DUT execution and output contract on the allocated device.
    Description: Run FP16 and BF16 cases with/without w_gate and gamma, checking shape/dtype/device.
    Expectation: The adapter returns mixed or (mixed, inject) with the frozen contract on npu:0.
    """
    import conftest
    from common.artifacts import check_output_devices

    ms, torch, entry = _import_entry()
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", _device())
    _require_a5()
    for dtype in (torch.float16, torch.bfloat16):
        for with_gate, with_gamma in ((False, False), (True, False), (True, True)):
            values = _case(dtype, with_gate=with_gate, with_gamma=with_gamma)
            result = _call(entry, values)
            if with_gate:
                assert isinstance(result, tuple) and len(result) == 2
                mixed, inject = result
                check_output_devices(inject, torch.Tensor, _device())
                assert tuple(inject.shape) == (values["x"].shape[0], values["x"].shape[1], values["channels"])
                assert inject.dtype == dtype
            else:
                mixed = result
                assert not isinstance(mixed, tuple)
            check_output_devices(mixed, torch.Tensor, _device())
            assert tuple(mixed.shape) == (values["x"].shape[0], values["x"].shape[1],
                                          values["x"].shape[2] // values["channels"])
            assert mixed.dtype == dtype
            assert np.isfinite(mixed.astype(ms.float32).asnumpy()).all()
            conftest.DEVICE_PROOF["verified"] += 1


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=292.0)
def test_dut_first_order_gradients():
    """
    Feature: First-order autograd through the shared native bridge.
    Description: Verify gradient dispatch with/without w_gate and with only a subset of inputs requiring grad.
    Expectation: Every differentiable input receives a finite gradient of the same shape/dtype; frozen
                 inputs and non-tensor arguments receive None.
    """
    import mindspore as ms

    ms, torch, entry = _import_entry()
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", _device())
    _require_a5()
    for with_gate, with_gamma in ((False, False), (True, True)):
        values = _case(torch.float16, with_gate=with_gate, with_gamma=with_gamma)
        x = values["x"]
        w_down = values["w_down"]
        w_up = values["w_up"]
        w_gate = values["w_gate"]
        gamma = values["gamma"]
        for tensor in (x, w_down, w_up, w_gate, gamma):
            if tensor is not None:
                tensor.requires_grad_(True)
        result = entry(x, w_down, w_up, w_gate, values["channels"], gamma, values["eps"])
        # mixed alone does not depend on w_gate; include inject so w_gate gets a real gradient.
        loss = (result[0].sum() + result[1].sum()) if with_gate else result.sum()
        loss.backward()
        for tensor in (x, w_down, w_up, w_gate, gamma):
            if tensor is not None:
                assert tensor.grad is not None
                assert tuple(tensor.grad.shape) == tuple(tensor.shape)
                assert tensor.grad.dtype == tensor.dtype
                assert np.isfinite(tensor.grad.astype(ms.float32).asnumpy()).all()

    # Partial differentiability: only x requires grad, so frozen weights must stay grad-free.
    values = _case(torch.float16, with_gate=True, with_gamma=True)
    values["x"].requires_grad_(True)
    result = entry(values["x"], values["w_down"], values["w_up"], values["w_gate"],
                   values["channels"], values["gamma"], values["eps"])
    (result[0].sum() + result[1].sum()).backward()
    assert values["x"].grad is not None
    for name in ("w_down", "w_up", "w_gate", "gamma"):
        assert values[name].grad is None


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=292.0)
def test_dut_non_contiguous_inputs():
    """
    Feature: Non-contiguous inputs, which the shared bridge descriptors preserve.
    Description: Feed the same logical values through a strided view.
    Expectation: The output has the contract shape/dtype and stays on npu:0.
    """
    import mindspore as ms
    import conftest
    from common.artifacts import check_output_devices

    ms, torch, entry = _import_entry()
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", _device())
    _require_a5()
    values = _case(torch.float16, with_gate=False)
    batch, seq, last = values["x"].shape
    padded = torch.zeros((batch, seq, last * 2), dtype=values["x"].dtype)
    padded[..., ::2] = values["x"]
    view = padded[..., ::2]
    assert not view.is_contiguous()
    result = entry(view, values["w_down"], values["w_up"], None, values["channels"], None, values["eps"])
    check_output_devices(result, torch.Tensor, _device())
    assert tuple(result.shape) == (batch, seq, last // values["channels"])
    assert result.dtype == torch.float16
    conftest.DEVICE_PROOF["verified"] += 1


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=292.0)
def test_dut_edge_shapes():
    """
    Feature: Non-default channels, single token and eps lower bound.
    Description: Run legal edge combinations (C=2/H=512, B=S=1/C=3, eps=0.0) through the adapter.
    Expectation: Each returns the frozen shape/dtype on npu:0 with finite values.
    """
    import mindspore as ms
    import conftest
    from common.artifacts import check_output_devices

    ms, torch, entry = _import_entry()
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", _device())
    _require_a5()
    configs = (
        {"channels": 2, "hidden": 512, "rank": 64, "batch": 2, "seq": 8, "eps": 1e-6},
        {"channels": 3, "hidden": 256, "rank": 64, "batch": 1, "seq": 1, "eps": 1e-6},
        {"channels": 4, "hidden": 256, "rank": 128, "batch": 3, "seq": 5, "eps": 0.0},
    )
    for cfg in configs:
        values = _case(torch.float16, with_gate=True, with_gamma=True, **cfg)
        mixed, inject = _call(entry, values)
        check_output_devices(mixed, torch.Tensor, _device())
        assert tuple(mixed.shape) == (cfg["batch"], cfg["seq"],
                                      values["x"].shape[2] // cfg["channels"])
        assert tuple(inject.shape) == (cfg["batch"], cfg["seq"], cfg["channels"])
        assert mixed.dtype == torch.float16 and inject.dtype == torch.float16
        assert np.isfinite(mixed.astype(ms.float32).asnumpy()).all()
        assert np.isfinite(inject.astype(ms.float32).asnumpy()).all()
        conftest.DEVICE_PROOF["verified"] += 1

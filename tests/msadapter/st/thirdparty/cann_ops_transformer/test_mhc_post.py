"""MSAdapter-side public contract and DUT execution for MhcPost."""
import os

import numpy as np
import pytest

from runtime_contract import is_a5

from tests.mark_utils import arg_mark


def _device():
    return int(os.environ.get("DEVICE_ID", "0"))


def _import_entry():
    import mindspore as ms
    import msadapter as torch
    from mindspore.msa_thirdparty import cann_ops_transformer as adapter

    return ms, torch, adapter.mhc_post


def _case(dtype, layout="TND", tokens=8, dim=128):
    """Small legal inputs: n is fixed to 4 and D is 128-aligned on A2/A3."""
    import msadapter as torch

    n = 4
    if layout == "TND":
        shape = (tokens, n, dim)
        h_res = (tokens, n, n)
        h_out = (tokens, dim)
        h_post = (tokens, n)
    else:
        shape = (2, tokens, n, dim)
        h_res = (2, tokens, n, n)
        h_out = (2, tokens, dim)
        h_post = (2, tokens, n)
    return {
        "x": torch.randn(shape, dtype=dtype),
        "h_res": torch.randn(h_res, dtype=torch.float32),
        "h_out": torch.randn(h_out, dtype=dtype),
        "h_post": torch.randn(h_post, dtype=torch.float32),
    }


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_alias_and_signature():
    """
    Feature: cann_ops_transformer.mhc_post public contract.
    Description: Check the top-level, nested and module import aliases, the exact upstream signature,
                 and that the package resolves inside the installed adapter package.
    Expectation: Every public spelling resolves to one function with the frozen upstream signature.
    """
    import inspect
    from pathlib import Path

    import mindspore as ms

    from mindspore.msa_thirdparty import cann_ops_transformer
    from mindspore.msa_thirdparty.cann_ops_transformer import mhc_post
    from mindspore.msa_thirdparty.cann_ops_transformer.ops import mhc_post as ops_entry
    from mindspore.msa_thirdparty.cann_ops_transformer.ops.mhc.mhc_post import mhc_post as nested_entry

    assert cann_ops_transformer.mhc_post is mhc_post
    assert mhc_post is ops_entry is nested_entry
    assert str(inspect.signature(mhc_post)) == "(x, h_res, h_out, h_post)"
    assert Path(mhc_post.__code__.co_filename).name == "mhc_post.py"
    assert "cann_ops_transformer" in Path(mhc_post.__code__.co_filename).parts
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", _device())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=260.0)
def test_rejects_invalid_arguments():
    """
    Feature: Documented dtype/rank/shape validation.
    Description: Check shared dtype/rank/shape validation and the A2 native D upper bound.
    Expectation: Shared violations fail before launch; A2 rejects D=100000 with native RuntimeError.
    """
    ms, torch, entry = _import_entry()
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", _device())
    good = _case(torch.float16)

    # dtype violations
    with pytest.raises(TypeError, match="x dtype must be float16 or bfloat16"):
        entry(good["x"].astype(torch.float32), good["h_res"], good["h_out"].astype(torch.float32),
              good["h_post"])
    with pytest.raises(TypeError, match="h_res dtype must be float32"):
        entry(good["x"], good["h_res"].astype(torch.float16), good["h_out"], good["h_post"])
    with pytest.raises(TypeError, match="h_post dtype must be float32"):
        entry(good["x"], good["h_res"], good["h_out"], good["h_post"].astype(torch.float16))
    with pytest.raises(TypeError, match="h_out dtype must be same as x dtype"):
        entry(good["x"], good["h_res"], good["h_out"].astype(torch.bfloat16), good["h_post"])
    # rank violations
    with pytest.raises(ValueError, match="x must be a 3D \\(TND\\) or 4D \\(BSND\\) tensor"):
        entry(torch.zeros((8, 128), dtype=torch.float16), good["h_res"],
              torch.zeros((8, 128), dtype=torch.float16), torch.zeros((8, 4), dtype=torch.float32))
    with pytest.raises(ValueError, match="h_res must be a 3D \\(TND\\) or 4D \\(BSND\\) tensor"):
        entry(good["x"], torch.zeros((8, 4, 4, 4), dtype=torch.float32), good["h_out"], good["h_post"])
    # shape violations
    with pytest.raises(ValueError, match="h_res must have shape"):
        entry(good["x"], torch.zeros((8, 4, 8), dtype=torch.float32), good["h_out"], good["h_post"])
    with pytest.raises(ValueError, match="h_out must have shape"):
        entry(good["x"], good["h_res"], torch.zeros((8, 256), dtype=torch.float16), good["h_post"])
    with pytest.raises(ValueError, match="h_post must have shape"):
        entry(good["x"], good["h_res"], good["h_out"], torch.zeros((8, 8), dtype=torch.float32))

    # Retain the original A2 upper-bound input; this is an arch22 constraint.
    if not is_a5():
        with pytest.raises(RuntimeError, match="> 0, < 100000"):
            entry(torch.zeros((1, 4, 100000), dtype=torch.float16), torch.zeros((1, 4, 4), dtype=torch.float32),
                  torch.zeros((1, 100000), dtype=torch.float16), torch.zeros((1, 4), dtype=torch.float32))
            ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=292.0)
def test_dut_output_contract():
    """
    Feature: Real DUT execution and output contract on the allocated device.
    Description: Run FP16 TND and BF16 BSND cases through the adapter, verifying the single output's
                 shape, dtype and the reported device of the returned tensor before any host copy.
    Expectation: The adapter returns one npu:0 tensor whose dtype/shape follow the frozen contract.
    """
    import mindspore as ms
    from mindspore.msa_thirdparty._extension import load_extension

    from common.artifacts import check_output_devices

    _, torch, entry = _import_entry()
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", _device())
    for dtype, layout in ((torch.float16, "TND"), (torch.bfloat16, "BSND")):
        values = _case(dtype, layout=layout)
        result = entry(values["x"], values["h_res"], values["h_out"], values["h_post"])
        check_output_devices(result, torch.Tensor, _device())
        import conftest
        conftest.DEVICE_PROOF["verified"] += 1
        assert tuple(result.shape) == tuple(values["x"].shape)
        assert result.dtype == dtype
        assert np.isfinite(result.astype(ms.float32).asnumpy()).all()
        extension = load_extension()
        assert extension.cann_ops_transformer is not None
        assert callable(extension.cann_ops_transformer.mhc_post)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=292.0)
def test_dut_edge_shapes():
    """
    Feature: Empty batch, single token, D sweep and small BSND, on both dtypes.
    Description: Exercise T=0, T=1, D in {128,256,5120} and B/S non-power-of-two
                 through the real DUT. These are the sizes the frozen ACLNN example
                 and the arch22 tiling rules explicitly name as legal.
    Expectation: Every legal shape returns the contract shape/dtype on npu:0, and the
                 T=0 case returns an empty tensor without a device fault.
    """
    import mindspore as ms
    import conftest
    from common.artifacts import check_output_devices

    _, torch, entry = _import_entry()
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", _device())
    for dtype in (torch.float16, torch.bfloat16):
        empty = _case(dtype, "TND", tokens=0, dim=128)
        result = entry(empty["x"], empty["h_res"], empty["h_out"], empty["h_post"])
        ms.runtime.synchronize()
        check_output_devices(result, torch.Tensor, _device())
        assert tuple(result.shape) == (0, 4, 128)
        conftest.DEVICE_PROOF["verified"] += 1
        for tokens, dim in ((1, 128), (5, 128), (5, 256), (5, 5120)):
            values = _case(dtype, "TND", tokens=tokens, dim=dim)
            out = entry(values["x"], values["h_res"], values["h_out"], values["h_post"])
            check_output_devices(out, torch.Tensor, _device())
            assert tuple(out.shape) == (tokens, 4, dim)
            assert out.dtype == dtype
            assert np.isfinite(out.astype(ms.float32).asnumpy()).all()
            conftest.DEVICE_PROOF["verified"] += 1
    for dtype in (torch.float16, torch.bfloat16):
        for batch, seq in ((1, 1), (2, 3)):
            values = {
                "x": torch.randn((batch, seq, 4, 128), dtype=dtype),
                "h_res": torch.randn((batch, seq, 4, 4), dtype=torch.float32),
                "h_out": torch.randn((batch, seq, 128), dtype=dtype),
                "h_post": torch.randn((batch, seq, 4), dtype=torch.float32),
            }
            out = entry(values["x"], values["h_res"], values["h_out"], values["h_post"])
            check_output_devices(out, torch.Tensor, _device())
            assert tuple(out.shape) == (batch, seq, 4, 128)
            assert out.dtype == dtype
            conftest.DEVICE_PROOF["verified"] += 1


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=292.0)
def test_dut_non_contiguous_inputs():
    """
    Feature: Non-contiguous inputs, which the frozen contract allows.
    Description: Feed the same logical values through a strided view; the ACLNN layer makes them contiguous internally.
    Expectation: The output has the contract shape/dtype and stays on npu:0.
    """
    import mindspore as ms
    from common.artifacts import check_output_devices

    _, torch, entry = _import_entry()
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", _device())
    values = _case(torch.float16, "TND", tokens=8, dim=256)
    last = values["x"].shape[-1]
    padded = torch.zeros(tuple(values["x"].shape[:-1]) + (last * 2,), dtype=values["x"].dtype)
    padded[..., ::2] = values["x"]
    view = padded[..., ::2]
    assert not view.is_contiguous()
    result = entry(view, values["h_res"], values["h_out"], values["h_post"])
    check_output_devices(result, torch.Tensor, _device())
    assert tuple(result.shape) == tuple(values["x"].shape)
    assert result.dtype == torch.float16

"""MSAdapter-side public contract and DUT execution for MhcPostBackward."""
import os
from runtime_contract import is_a5

import numpy as np
import pytest

from tests.mark_utils import arg_mark


def _device():
    return int(os.environ.get("DEVICE_ID", "0"))


def _import_entry():
    import mindspore as ms
    import msadapter as torch
    from cann_ops_transformer import mhc_post_backward

    return ms, torch, mhc_post_backward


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
        "grad_output": torch.randn(shape, dtype=dtype),
        "x": torch.randn(shape, dtype=dtype),
        "h_res": torch.randn(h_res, dtype=torch.float32),
        "h_out": torch.randn(h_out, dtype=dtype),
        "h_post": torch.randn(h_post, dtype=torch.float32),
    }


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_alias_and_signature():
    """
    Feature: cann_ops_transformer.mhc_post_backward public contract.
    Description: Check the top-level, nested and module import aliases, the exact upstream signature,
                 and that the package resolves inside the installed adapter package.
    Expectation: Every public spelling resolves to one function with the frozen upstream signature.
    """
    import inspect
    from pathlib import Path

    import mindspore as ms

    from cann_ops_transformer import mhc_post_backward
    from cann_ops_transformer.ops import mhc_post_backward as ops_entry
    from cann_ops_transformer.ops.mhc.mhc_post_backward import mhc_post_backward as nested_entry

    assert mhc_post_backward is ops_entry is nested_entry
    assert str(inspect.signature(mhc_post_backward)) == "(grad_output, x, h_res, h_out, h_post)"
    assert Path(mhc_post_backward.__code__.co_filename).name == "mhc_post_backward.py"
    assert "cann_ops_transformer" in Path(mhc_post_backward.__code__.co_filename).parts
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", _device())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=292.0)
def test_rejects_invalid_arguments():
    """
    Feature: Documented dtype/rank/shape validation and provider-level chip-dependent gates.
    Description: Feed inputs that violate the frozen README and ACLNN constraint table; the chip-independent
                 dtype/rank/shape cases fail in the adapter before a device launch, and the chip-dependent
                 n / D-alignment / missing-h_res cases reach the provider: A2 rejects them and A5 accepts them.
    Expectation: Each adapter violation raises its documented class before launch, and the chip-dependent
                 cases succeed on A5 or surface the A2 RuntimeError at the synchronization point.
    """
    ms, torch, entry = _import_entry()
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", _device())
    good = _case(torch.float16)

    # Missing h_res is only legal on Ascend 950. A2/A3 must reject it inside the
    # native operator, so the adapter forwards the absence unchanged and the
    # provider's RuntimeError surfaces at the PyNative synchronization point.
    if is_a5():
        entry(good["grad_output"], good["x"], None, good["h_out"], good["h_post"])
        ms.runtime.synchronize()
    else:
        with pytest.raises(RuntimeError, match="hRes must not be nullptr"):
            entry(good["grad_output"], good["x"], None, good["h_out"], good["h_post"])
            ms.runtime.synchronize()
    # dtype violations
    with pytest.raises(TypeError, match="x dtype must be float16 or bfloat16"):
        entry(good["grad_output"].astype(torch.float32), good["x"].astype(torch.float32),
              good["h_res"], good["h_out"].astype(torch.float32), good["h_post"])
    with pytest.raises(TypeError, match="h_res dtype must be float32"):
        entry(good["grad_output"], good["x"], good["h_res"].astype(torch.float16),
              good["h_out"], good["h_post"])
    with pytest.raises(TypeError, match="h_post dtype must be float32"):
        entry(good["grad_output"], good["x"], good["h_res"], good["h_out"],
              good["h_post"].astype(torch.float16))
    with pytest.raises(TypeError, match="grad_output dtype must be same as x dtype"):
        entry(good["grad_output"].astype(torch.bfloat16), good["x"],
              good["h_res"], good["h_out"], good["h_post"])
    # rank violations
    with pytest.raises(ValueError, match="x must be a 3D \\(TND\\) or 4D \\(BSND\\) tensor"):
        entry(torch.zeros((8, 128), dtype=torch.float16), torch.zeros((8, 128), dtype=torch.float16),
              good["h_res"], torch.zeros((8, 128), dtype=torch.float16), torch.zeros((8, 4), dtype=torch.float32))
    # shape violations
    with pytest.raises(ValueError, match="grad_output must have shape"):
        entry(torch.zeros((8, 4, 256), dtype=torch.float16), good["x"], good["h_res"],
              good["h_out"], good["h_post"])
    with pytest.raises(ValueError, match="h_res must have shape"):
        entry(good["grad_output"], good["x"], torch.zeros((8, 4, 8), dtype=torch.float32),
              good["h_out"], good["h_post"])
    with pytest.raises(ValueError, match="h_out must have shape"):
        entry(good["grad_output"], good["x"], good["h_res"],
              torch.zeros((8, 256), dtype=torch.float16), good["h_post"])
    with pytest.raises(ValueError, match="h_post must have shape"):
        entry(good["grad_output"], good["x"], good["h_res"], good["h_out"],
              torch.zeros((8, 8), dtype=torch.float32))
    # Chip-dependent native gates: n and D alignment are enforced by the
    # provider (A2/A3 here), so the adapter forwards them and the ACLNN
    # rejection surfaces at the PyNative synchronization point.
    if is_a5():
        entry(torch.zeros((8, 6, 128), dtype=torch.float16), torch.zeros((8, 6, 128), dtype=torch.float16),
              torch.zeros((8, 6, 6), dtype=torch.float32), torch.zeros((8, 128), dtype=torch.float16),
              torch.zeros((8, 6), dtype=torch.float32))
        ms.runtime.synchronize()
    else:
        with pytest.raises(RuntimeError, match="the dim n should be 4"):
            entry(torch.zeros((8, 6, 128), dtype=torch.float16), torch.zeros((8, 6, 128), dtype=torch.float16),
                  torch.zeros((8, 6, 6), dtype=torch.float32), torch.zeros((8, 128), dtype=torch.float16),
                  torch.zeros((8, 6), dtype=torch.float32))
            ms.runtime.synchronize()
    if is_a5():
        entry(torch.zeros((8, 4, 130), dtype=torch.float16), torch.zeros((8, 4, 130), dtype=torch.float16),
              torch.zeros((8, 4, 4), dtype=torch.float32), torch.zeros((8, 130), dtype=torch.float16),
              torch.zeros((8, 4), dtype=torch.float32))
        ms.runtime.synchronize()


    else:
        with pytest.raises(RuntimeError, match="the dim D should be aligned to 128"):
            entry(torch.zeros((8, 4, 130), dtype=torch.float16), torch.zeros((8, 4, 130), dtype=torch.float16),
                  torch.zeros((8, 4, 4), dtype=torch.float32), torch.zeros((8, 130), dtype=torch.float16),
                  torch.zeros((8, 4), dtype=torch.float32))
            ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=292.0)
def test_dut_output_contract():
    """
    Feature: Real DUT execution and output contract on the allocated device.
    Description: Run FP16 TND and BF16 BSND cases through the adapter, verifying four outputs,
                 shapes, dtypes and the reported device of the returned tensors before any host copy.
    Expectation: The adapter returns four npu:0 tensors whose dtype/shape follow the frozen contract.
    """
    import mindspore as ms
    from mindspore.msa_thirdparty._extension import load_extension

    from common.artifacts import check_output_devices

    _, torch, entry = _import_entry()
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", _device())
    for dtype, layout in ((torch.float16, "TND"), (torch.bfloat16, "BSND")):
        values = _case(dtype, layout=layout)
        result = entry(values["grad_output"], values["x"], values["h_res"], values["h_out"], values["h_post"])
        check_output_devices(result, torch.Tensor, _device())
        import conftest
        conftest.DEVICE_PROOF["verified"] += 1
        assert isinstance(result, tuple) and len(result) == 4
        expected = [tuple(values["x"].shape), tuple(values["x"].shape[:-1]) + (4,),
                    tuple(values["h_out"].shape), tuple(values["h_post"].shape)]
        expected_dtypes = [dtype, torch.float32, dtype, torch.float32]
        for index, (value, shape, wanted) in enumerate(zip(result, expected, expected_dtypes)):
            assert tuple(value.shape) == shape, f"output {index}"
            assert value.dtype == wanted, f"output {index}"
            assert np.isfinite(value.astype(ms.float32).asnumpy()).all(), f"output {index}"
        extension = load_extension()
        assert extension.cann_ops_transformer is not None
        assert callable(extension.cann_ops_transformer.mhc_post_backward)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=292.0)
def test_dut_non_contiguous_inputs():
    """
    Feature: Non-contiguous inputs, which the frozen contract allows.
    Description: Feed the same logical values through a strided view; the ACLNN layer makes them contiguous internally.
    Expectation: The four gradients have the contract shapes/dtypes and stay on npu:0.
    """
    import mindspore as ms
    from common.artifacts import check_output_devices

    _, torch, entry = _import_entry()
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", _device())
    values = _case(torch.float16, layout="TND", tokens=16, dim=256)
    padded = torch.zeros((16, 4, 512), dtype=torch.float16)
    padded[..., ::2] = values["x"]
    x_view = padded[..., ::2]
    assert not x_view.is_contiguous()
    result = entry(values["grad_output"], x_view, values["h_res"], values["h_out"], values["h_post"])
    check_output_devices(result, torch.Tensor, _device())
    import conftest
    conftest.DEVICE_PROOF["verified"] += 1
    assert isinstance(result, tuple) and len(result) == 4
    assert tuple(result[0].shape) == (16, 4, 256)
    assert result[1].dtype == torch.float32

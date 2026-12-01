"""Paired ATK/network acceptance and public SiTU contracts."""
import os
from pathlib import Path

import numpy as np
import pytest

from common.runner import run_paired

from tests.mark_utils import arg_mark


def test_situ_glu_accuracy(request, record_property):
    """
    Feature: SiTU paired third-party accuracy on A2/A5.
    Description: Run the pinned cases through real torch_npu and MSAdapter using the same saved inputs.
    Expectation: All 90 ATK, 6 network and 24 extra outputs meet the fixed paired standards.
    """
    run_paired(request, record_property, Path(__file__).with_name("situ_paired.py"),
               "situ_glu", {"atk": 90, "network": 6, "extra": 24})


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=292.0)
def test_situ_glu_contract():
    """
    Feature: cann_ops_nn.situ_glu public contract.
    Description: Check import aliases, omitted defaults, invalid argument types and split shapes.
    Expectation: Aliases match and invalid inputs raise the documented exceptions.
    """
    import inspect
    import mindspore as ms
    import msadapter as torch
    from cann_ops_nn import situ_glu
    from cann_ops_nn.ops import situ_glu as ops_situ
    from cann_ops_nn.ops.activation.situ_glu import situ_glu as nested_situ

    assert situ_glu is ops_situ is nested_situ
    assert str(inspect.signature(situ_glu)) == (
        '(x, *, dim=-1, beta=1.0, linear_beta=0.0, activate_left=True)')
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", int(os.environ.get("DEVICE_ID", "0")))
    x = torch.ones((2, 8), dtype=torch.float32)
    default = situ_glu(x).asnumpy()
    explicit = situ_glu(x, dim=-1, beta=1.0, linear_beta=0.0, activate_left=True).asnumpy()
    np.testing.assert_array_equal(default, explicit)
    for attrs in ({"dim": None}, {"dim": 1.5}, {"beta": None}, {"beta": "1"},
                  {"linear_beta": None}, {"linear_beta": "0"}, {"activate_left": "false"}):
        with pytest.raises(TypeError):
            situ_glu(x, **attrs)
    with pytest.raises(TypeError):
        situ_glu(x, -1)
    with pytest.raises(RuntimeError, match="defined Tensor"):
        situ_glu(None)
    for shape, dim, message in (((), -1, "rank"), ((2, 8), 2, "dim"),
                                ((2, 8), -3, "dim"), ((2, 7), -1, "even"),
                                ((2,) * 9, -1, "rank")):
        with pytest.raises(RuntimeError, match=message):
            situ_glu(torch.zeros(shape), dim=dim).asnumpy()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=260.0)
def test_situ_glu_empty():
    """
    Feature: cann_ops_nn.situ_glu empty input support.
    Description: Execute two empty shapes for all three supported dtypes.
    Expectation: Preserve dtype and halve only the selected axis with an empty result.
    """
    import mindspore as ms
    import msadapter as torch
    from cann_ops_nn import situ_glu

    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", int(os.environ.get("DEVICE_ID", "0")))
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        for shape in ((0, 8), (2, 0)):
            out = situ_glu(torch.zeros(shape, dtype=dtype))
            assert out.shape == (shape[0], shape[1] // 2)
            assert out.dtype == dtype
            assert out.astype(ms.float32).asnumpy().size == 0

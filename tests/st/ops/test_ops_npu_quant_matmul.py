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
"""Ascend PyNative tests for mint.npu.npu_quant_matmul."""
import numpy as np
import pytest

import mindspore as ms
from mindspore import Tensor, mint
from mindspore._c_expression import MSContext
from mindspore.mint.npu import npu_quant_matmul
from tests.mark_utils import arg_mark


@pytest.fixture(autouse=True)
def pynative_context():
    """Use the public eager path."""
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")


def operands():
    """Prepare a simple exact reference for per-tensor quantization."""
    return Tensor(np.ones((32, 128), np.int8)), Tensor(np.ones((128, 64), np.int8)), Tensor([0.25], ms.float32)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
@pytest.mark.parametrize("dtype, expected", [(None, ms.int8), (ms.float16, ms.float16), (5, ms.float16),
                                            ([5], ms.float16),
                                            (ms.bfloat16, ms.bfloat16), (ms.int32, ms.int32)])
def test_npu_quant_matmul_output(dtype, expected):
    """
    Feature: Quantized matrix multiplication.
    Description: Compare the default output and requested dtypes with a reference matrix multiplication.
    Expectation: Return the exact product, applying scale for quantized or floating results.
    """
    assert npu_quant_matmul is mint.npu.npu_quant_matmul
    assert "npu_quant_matmul" in mint.npu.__all__
    a = np.tile(np.arange(-3, 5, dtype=np.int8), (32, 16))
    b = np.tile(np.arange(-2, 2, dtype=np.int8), (128, 16))
    scale = Tensor([0.25], ms.float32)
    if isinstance(dtype, list):
        dtype = Tensor(dtype, ms.int32)
    kwargs = {} if dtype is None else {"output_dtype": dtype}
    y = npu_quant_matmul(Tensor(a), Tensor(b), scale, **kwargs)
    ref = a.astype(np.int32) @ b.astype(np.int32)
    assert y.dtype == expected
    np.testing.assert_array_equal(y.astype(ms.float32).asnumpy(), ref if expected == ms.int32 else ref * 0.25)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
@pytest.mark.parametrize("mode, result", [("offset", 33), ("bias", 33), ("token", 64), ("transpose", 32),
                                         ("batch", 32), ("int64_scale", 32)])
def test_npu_quant_matmul_optional(mode, result):
    """
    Feature: Optional parameters, view strides and broadcasting.
    Description: Quantize using explicit offsets, additive bias, token scales or a precomputed scale.
    Expectation: The dtype, values and batch shape agree with the upstream implementation.
    """
    x1, x2, scale = operands()
    kwargs = {"output_dtype": ms.float16}
    shape = (32, 64)
    if mode == "offset":
        kwargs = {"offset": Tensor(np.ones(64, np.float32))}
    elif mode == "bias":
        kwargs["bias"] = Tensor(np.full(64, 4, np.int32))
    elif mode == "token":
        kwargs["pertoken_scale"] = Tensor(np.full(32, 2, np.float32))
    elif mode == "transpose":
        x2 = Tensor(np.ones((64, 128), np.int8)).T
    elif mode == "batch":
        x1 = Tensor(np.ones((2, 32, 128), np.int8))
        shape = (2, 32, 64)
    else:
        scale = Tensor(np.array([0.25], np.float32).view(np.uint32).astype(np.int64))
    y = npu_quant_matmul(x1=x1, x2=x2, scale=scale, **kwargs)
    assert y.dtype == kwargs.get("output_dtype", ms.int8)
    np.testing.assert_array_equal(y.asnumpy(), np.full(shape, result))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
def test_npu_quant_matmul_packed_int4():
    """
    Feature: Signed int4 words.
    Description: Multiply packed ones with a token scale on Ascend 910B.
    Expectation: The physical width of the weight is expanded by eight.
    """
    if "910b" not in MSContext.get_instance().get_ascend_soc_version().lower():
        pytest.skip("The upstream packed int4 case targets Ascend 910B.")
    x1 = Tensor(np.full((32, 16), 0x11111111, np.int32))
    x2 = Tensor(np.full((128, 8), 0x11111111, np.int32))
    y = npu_quant_matmul(x1, x2, Tensor([0.25], ms.float32), pertoken_scale=Tensor(np.full(32, 2, np.float32)),
                         output_dtype=ms.float16)
    np.testing.assert_array_equal(y.asnumpy(), np.full((32, 64), 64))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
def test_npu_quant_matmul_packed_nz():
    """
    Feature: Packed A4W4 with an NZ weight on Ascend 910B.
    Description: Transpose after creating the NZ weight and compare both scale paths with the public reference.
    Expectation: Converted scales use the NZ kernel. The precomputed scale reaches the V5 shape check.
    """
    if "910b" not in MSContext.get_instance().get_ascend_soc_version().lower():
        pytest.skip("This packed A4W4 layout check targets Ascend 910B.")
    x1 = Tensor(np.full((32, 16), 0x11111111, np.int32))
    rows = np.arange(64, dtype=np.int32) % 7 + 1
    packed = np.broadcast_to(rows[:, None] * 0x11111111, (64, 16)).copy()
    # WeightNz consumes 16 x 8 blocks of int32 words. A single 16-word-wide
    # FormatCast tile stores both K blocks, so arrange them in K-major order.
    blocks = packed.reshape(4, 16, 2, 8).transpose(2, 0, 1, 3)
    weight = Tensor(blocks.copy().reshape(64, 16)).move_to("Ascend")
    x2 = ms.ops.auto_generate.format_cast(weight, 29).transpose(1, 0)
    result = npu_quant_matmul(x1, x2, Tensor([0.25], ms.float32), output_dtype=ms.float16)
    np.testing.assert_array_equal(result.asnumpy(), np.broadcast_to(rows * 32, (32, 64)))
    encoded = Tensor([(1 << 46) | 0x3E800000], ms.int64)
    with pytest.raises(RuntimeError, match="aclnnQuantMatmulV5"):
        npu_quant_matmul(x1, x2, encoded, output_dtype=ms.float16)
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
@pytest.mark.parametrize("packed", [True, False])
def test_npu_quant_matmul_mx(packed):
    """
    Feature: Ascend 950 MXFP8 and MXFP4 quantization.
    Description: Multiply unit matrices with E8M0 scale bytes encoding one.
    Expectation: Each result equals the logical reduction dimension.
    """
    if "950" not in MSContext.get_instance().get_ascend_soc_version().lower():
        pytest.skip("MX quantization requires Ascend 950.")
    overrides = {}
    if packed:
        a = Tensor(np.full((32, 64), 0x22, np.uint8))
        b = Tensor(np.full((128, 32), 0x22, np.uint8))
        overrides = {"x1_dtype": 296, "x2_dtype": 296}
    else:
        a = Tensor(np.ones((32, 128), np.float32)).astype(ms.dtype.float8_e4m3fn)
        b = Tensor(np.ones((128, 64), np.float32)).astype(ms.dtype.float8_e4m3fn)
    scale = Tensor(np.full((2, 64, 2), 127, np.uint8))
    tokens = Tensor(np.full((32, 2, 2), 127, np.uint8))
    y = npu_quant_matmul(a, b, scale, pertoken_scale=tokens, output_dtype=ms.float16, scale_dtype=293,
                         pertoken_scale_dtype=ms.dtype.float8_e8m0fnu, **overrides)
    np.testing.assert_array_equal(y.asnumpy(), np.full((32, 64), 128))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
def test_npu_quant_matmul_rejects_byte_activation_with_n_packed_fp4():
    """
    Feature: Mixed FP8 and FP4 storage validation.
    Description: A byte activation with an FP8 hint cannot select the native FP8 output shape.
    Expectation: Reject it before dispatching a 64-column weight with a 32-column output.
    """
    x1 = Tensor(np.full((16, 64), 0x38, np.uint8))
    x2 = Tensor(np.full((64, 32), 0x22, np.uint8))
    scale = Tensor(np.ones((2, 64), np.float16))
    with pytest.raises(RuntimeError, match="packed along N"):
        npu_quant_matmul(x1, x2, scale, x1_dtype=292, x2_dtype=296, output_dtype=ms.float16)
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
@pytest.mark.parametrize("groups", [[64], [-1, 0, 1], [0, 0, 65536]])
def test_npu_quant_matmul_invalid_groups(groups):
    """
    Feature: Group parameter validation.
    Description: Pass an invalid group count, negative group or out-of-range group.
    Expectation: Reject the value before encoding the group sizes.
    """
    with pytest.raises(RuntimeError, match="group"):
        npu_quant_matmul(*operands(), group_sizes=groups)
        ms.runtime.synchronize()

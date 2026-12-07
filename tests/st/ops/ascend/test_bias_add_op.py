# Copyright 2022 Huawei Technologies Co., Ltd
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
"""Tests for BiasAdd on Ascend."""

import numpy as np

import mindspore.context as context
from mindspore import Tensor
from mindspore.ops import functional as F
from tests.mark_utils import arg_mark


# all cases tested against dchip


def test_bias_add_forward_functional(nptype):
    """
    Feature: test bias_add forward for given input dtype.
    Description: test inputs for given input dtype.
    Expectation: the result match with expected result.
    """
    input_x = Tensor(np.arange(6).reshape((2, 3)).astype(nptype))
    bias = Tensor(np.arange(3).reshape((3)).astype(nptype))
    output = F.bias_add(input_x, bias)
    expected = np.array([[0., 2., 4.], [3., 5., 7.]]).astype(nptype)
    np.testing.assert_array_almost_equal(output.asnumpy(), expected)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=2048.01)
def test_bias_add_forward_float32_functional():
    """
    Feature: test bias_add forward.
    Description: test float32 inputs.
    Expectation: the result match with expected result.
    """
    context.set_context(mode=context.GRAPH_MODE, device_target="Ascend")
    test_bias_add_forward_functional(np.float32)
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    test_bias_add_forward_functional(np.float32)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=2048.01)
def test_bias_add_zero_dim_and_rank3_ascend():
    """
    Feature: BiasAdd Ascend zero-dim and rank-3 support.
    Description: Test BiasAdd with zero batch/channel dims and rank-3 inputs across NCHW/NHWC and dtypes.
    Expectation: No divide-by-zero crash and outputs match numpy reference.
    """
    import mindspore as ms
    from mindspore import ops

    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    for fmt, x_shape, b_shape in [
        ("NCHW", (0, 4, 2, 2), (4,)),
        ("NCHW", (2, 0, 2, 2), (0,)),
        ("NHWC", (0, 2, 2, 4), (4,)),
        ("NHWC", (2, 2, 2, 0), (0,)),
    ]:
        op = ops.BiasAdd(data_format=fmt)
        out = op(Tensor(np.zeros(x_shape, dtype=np.float32)), Tensor(np.zeros(b_shape, dtype=np.float32)))
        assert out.shape == x_shape
        assert out.asnumpy().shape == x_shape

    for dtype, np_dtype in [(ms.float32, np.float32), (ms.int64, np.int64), (ms.complex64, np.complex64)]:
        for fmt, shape in [("NCHW", (2, 3, 5)), ("NHWC", (2, 5, 3))]:
            x_np = np.arange(int(np.prod(shape))).reshape(shape).astype(np_dtype)
            b_np = np.array([10, 20, 30], dtype=np_dtype)
            out = ops.BiasAdd(data_format=fmt)(Tensor(x_np, dtype), Tensor(b_np, dtype)).asnumpy()
            expected = x_np + (b_np.reshape((1, 3, 1)) if fmt == "NCHW" else b_np)
            np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-5)

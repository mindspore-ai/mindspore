# Copyright 2019 Huawei Technologies Co., Ltd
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
"""Tests for BiasAddGrad on Ascend."""

import numpy as np

from tests.mark_utils import arg_mark
import mindspore.context as context
import mindspore.nn as nn
from mindspore import Tensor
from mindspore.graph.api import jit
from mindspore.ops.operations import _grad_ops as G

context.set_context(device_target="Ascend")


class Net(nn.Cell):
    def __init__(self):
        super().__init__()
        self.bias_add_grad = G.BiasAddGrad()

    @jit
    def construct(self, dout):
        return self.bias_add_grad(dout)


def test_net():
    """A single batch contributes one gradient value per bias channel."""
    dout = np.random.rand(1, 1001).astype(np.float32)
    bias_add_grad = Net()

    output = bias_add_grad(Tensor(dout))

    np.testing.assert_array_equal(output.asnumpy(), dout[0])


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=2048.01)
def test_bias_add_grad_rank3_to_rank5():
    """
    Feature: BiasAddGrad Ascend rank-3/4/5 support.
    Description: Test BiasAddGrad on rank-3, rank-4, and rank-5 inputs across NCHW/NHWC and dtypes.
    Expectation: No out-of-bounds dimension read and outputs match numpy reference.
    """
    import mindspore as ms

    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    for dtype, np_dtype in [(ms.float32, np.float32), (ms.int64, np.int64), (ms.complex64, np.complex64)]:
        for fmt, shape, reduce_axes in [
            ("NCHW", (2, 3, 5), (0, 2)),
            ("NHWC", (2, 5, 3), (0, 1)),
            ("NCHW", (2, 3, 4, 5), (0, 2, 3)),
            ("NHWC", (2, 4, 5, 3), (0, 1, 2)),
            ("NCHW", (2, 3, 2, 4, 5), (0, 2, 3, 4)),
            ("NHWC", (2, 2, 4, 5, 3), (0, 1, 2, 3)),
        ]:
            x_np = np.arange(int(np.prod(shape))).reshape(shape).astype(np_dtype)
            out = G.BiasAddGrad(data_format=fmt)(Tensor(x_np, dtype)).asnumpy()
            expected = x_np.sum(axis=reduce_axes)
            np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-5,
                                       err_msg=f"{fmt}, shape={shape}, dtype={np_dtype.__name__}")


@arg_mark(plat_marks=["platform_ascend"], level_mark="level1", card_mark="onecard", mem_peak=2048.01)
def test_bias_add_grad_empty_batch_returns_zero_for_each_channel():
    """
    Feature: Ascend BiasAddGrad on an empty batch.
    Description: Reduce a float32 NCHW tensor of shape (0, 3, 2, 2).
    Expectation: The three channel gradients are [0.0, 0.0, 0.0].
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    dout = Tensor(np.empty((0, 3, 2, 2), dtype=np.float32))

    gradient = G.BiasAddGrad(data_format="NCHW")(dout)

    np.testing.assert_array_equal(gradient.asnumpy(), [0.0, 0.0, 0.0])

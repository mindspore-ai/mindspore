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
"""Check mHC Post autograd dispatch without a native CANN installation."""
from importlib import import_module
from unittest.mock import patch

import numpy as np

from mindspore import msadapter as torch
from tests.mark_utils import arg_mark


def _inputs():
    """Use the optional residual matrix form supported on Ascend 950."""
    x = torch.ones((2, 4, 128), dtype=torch.float16)
    h_out = torch.ones((2, 128), dtype=torch.float16)
    h_post = torch.ones((2, 4), dtype=torch.float32)
    return x, None, h_out, h_post


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_mhc_post_optional_residual():
    """
    Feature: Autograd for mHC Post without a residual matrix.
    Description: Simulate the four native outputs, including a placeholder for the missing matrix.
    Expectation: Propagate the other three gradients in the correct slots without a gradient for None.
    """
    post = import_module("cann_ops_transformer.ops.mhc.mhc_post.mhc_post")
    x, h_res, h_out, h_post = _inputs()
    grads = (x * 2, torch.zeros((2, 4, 4)), h_out * 3, h_post * 4)
    with patch.object(post, "_extension") as extension:
        native = extension.return_value
        native.mhc_post.return_value = torch.zeros_like(x)
        native.mhc_post_backward.return_value = grads
        for tensor in (x, h_out, h_post):
            tensor.requires_grad_(True)
        output = post.mhc_post(x, h_res, h_out, h_post)
        output.backward(torch.ones_like(output))
        native.mhc_post_backward.assert_called_once()
        assert native.mhc_post_backward.call_args.args[2] is None
        for tensor, expected in ((x, grads[0]), (h_out, grads[2]), (h_post, grads[3])):
            np.testing.assert_array_equal(tensor.grad.asnumpy(), expected.asnumpy())


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_mhc_post_inference():
    """
    Feature: Direct mHC Post inference.
    Description: Call the operator with frozen inputs and then with gradient recording disabled.
    Expectation: Both paths bypass the custom autograd function.
    """
    post = import_module("cann_ops_transformer.ops.mhc.mhc_post.mhc_post")
    inputs = _inputs()
    with patch.object(post, "_extension") as extension, patch.object(post, "_MhcPost") as function:
        native = extension.return_value
        native.mhc_post.return_value = torch.zeros_like(inputs[0])
        assert not post.mhc_post(*inputs).requires_grad
        inputs[0].requires_grad_(True)
        with torch.no_grad():
            assert not post.mhc_post(*inputs).requires_grad
        assert native.mhc_post.call_count == 2
        function.apply.assert_not_called()

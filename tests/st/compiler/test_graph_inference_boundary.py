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
"""Graph inference keeps native Tensor metadata and its supported extension APIs."""
import importlib

import numpy as np
import pytest
import mindspore as ms
from mindspore import Tensor, graph, ops
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard')
def test_graph_extension_exports():
    """
    Feature: Graph extension API boundary.
    Description: Check removed inference registries and the retained graph extensions.
    Expectation: Removed APIs cannot be imported; custom pass and backend registration remain available.
    """
    for name in ('register_op_infer', 'register_op_wrapper', 'clear_op_infer', 'clear_op_wrapper'):
        assert not hasattr(graph, name)
        assert name not in graph.__all__
    native = importlib.import_module('mindspore._c_expression')
    for name in ('OpInferRegistry', 'OpWrapperRegistry'):
        assert not hasattr(native, name)
    with pytest.raises(ModuleNotFoundError, match=r'mindspore\.graph\.custom_infer'):
        importlib.import_module('mindspore.graph.custom_infer')
    assert callable(graph.register_custom_pass)
    assert callable(graph.register_custom_backend)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard')
def test_graph_arithmetic_preserves_native_tensor_layout():
    """
    Feature: Native Tensor layout across graph inference.
    Description: Compile Add/Sub and differentiate it without custom metadata injection.
    Expectation: Correct values and gradients, and a read-only strided output layout.
    """
    @ms.jit(backend='ms_backend')
    def net(x, y, z):
        return ops.Sub()(ops.Add()(x, z), y)

    x = Tensor(np.arange(6, dtype=np.float32).reshape(2, 3))
    y = Tensor(np.ones((2, 3), dtype=np.float32))
    z = Tensor(np.full((2, 3), 2, dtype=np.float32))
    output, grads = ms.value_and_grad(net, grad_position=(0, 1, 2))(x, y, z)
    np.testing.assert_array_equal(output.asnumpy(), x.asnumpy() + 1)
    assert output.shape == (2, 3)
    assert output.dtype == ms.float32
    assert output.layout == ms.strided
    for actual, expected in zip(grads, (1, -1, 1)):
        np.testing.assert_array_equal(actual.asnumpy(), np.full((2, 3), expected, dtype=np.float32))
    with pytest.raises(AttributeError):
        output.layout = (2, 3, 2, 3)

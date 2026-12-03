# Copyright 2024 Huawei Technologies Co., Ltd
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
"""Tests for the SELU operator and its gradient."""
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, jit
from mindspore.mint.nn import SELU
from mindspore.mint.nn.functional import selu
from mindspore.ops.auto_generate import selu_grad
from tests.st.utils import test_utils
from tests.mark_utils import arg_mark
from tests.st.ops.test_tools.test_op import TEST_OP


def generate_random_input(shape, dtype):
    return np.random.randn(*shape).astype(dtype)


def generate_expect_forward_output(x):
    alpha = 1.67326324
    scale = 1.05070098
    return np.where(x >= 0, scale * x, scale * alpha * (np.exp(x) - 1))


def generate_expect_backward_output(x):
    alpha = 1.67326324
    scale = 1.05070098
    return np.where(x >= 0, scale, scale * alpha * np.exp(x))


def selu_forward_nn(x):
    op = SELU()
    return op(x)


@test_utils.run_with_cell
def selu_forward_func(x):
    return selu(x)


@test_utils.run_with_cell
def selu_backward_func(x):
    return ms.grad(selu_forward_func, (0))(x)


@jit(backend="ms_backend")
@test_utils.run_with_cell
def selu_vmap_func(x):
    return ops.vmap(selu_forward_func)(x)


@arg_mark(plat_marks=['platform_ascend'],
          level_mark='level0', card_mark='onecard', mem_peak=2048.01)
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@test_utils.run_test_with_On
def test_ops_selu_normal(context_mode):
    """
    Feature: pyboost function.
    Description: test function selu forward and backward.
    Expectation: expect correct result.
    """
    ms.set_context(jit_level='O0')
    ms.context.set_context(mode=context_mode)
    # forward
    x = generate_random_input((2, 3, 4, 5), np.float32)
    output_f1 = selu_forward_func(ms.Tensor(x))
    output_f2 = selu_forward_nn(ms.Tensor(x))
    expect_f = generate_expect_forward_output(x)
    np.testing.assert_allclose(output_f1.asnumpy(), expect_f, rtol=1e-3)
    np.testing.assert_allclose(output_f2.asnumpy(), expect_f, rtol=1e-3)

    # backward
    output_b = selu_backward_func(ms.Tensor(x))
    expect_b = generate_expect_backward_output(x)
    np.testing.assert_allclose(output_b.asnumpy(), expect_b, rtol=1e-3)


@arg_mark(plat_marks=['platform_ascend', 'platform_ascend910b'],
          level_mark='level0', card_mark='onecard', mem_peak=2048.01)
@pytest.mark.parametrize('context_mode, dynamic_rank', [(ms.PYNATIVE_MODE, False),
                                                        (ms.GRAPH_MODE, False),
                                                        (ms.GRAPH_MODE, True)])
def test_ops_selu_scalar_grad(context_mode, dynamic_rank):
    """
    Feature: SELU gradient for scalar tensors.
    Description: Check scalar gradients with a known or dynamic input rank.
    Expectation: The gradients match the expected values and input shapes.
    """
    ms.set_context(mode=context_mode, jit_level='O0')
    grad_net = test_utils.to_cell_obj(ms.grad(selu_forward_func))
    inputs = [np.array(-0.5, np.float32), np.array(0.5, np.float32)]
    if dynamic_rank:
        grad_net.set_inputs(ms.Tensor(shape=None, dtype=ms.float32))
        inputs.extend([np.array([-0.5, 0.5], np.float32), np.empty((1, 0, 4), np.float32)])

    for x in inputs:
        gradient = grad_net(ms.Tensor(x))
        assert gradient.shape == x.shape
        np.testing.assert_allclose(gradient.asnumpy(), generate_expect_backward_output(x), rtol=1e-3)


@arg_mark(plat_marks=['platform_ascend', 'platform_ascend910b'],
          level_mark='level0', card_mark='onecard', mem_peak=2048.01)
@pytest.mark.parametrize('context_mode', [ms.PYNATIVE_MODE, ms.GRAPH_MODE])
def test_selu_grad_scalar_view(context_mode):
    """
    Feature: SeluGrad ACLNN kernel.
    Description: Pass scalar views with a nonzero storage offset directly to SeluGrad.
    Expectation: The result is a scalar with the expected gradient value.
    """
    ms.set_context(mode=context_mode, jit_level='O0')
    x = np.array(-0.5, dtype=np.float32)
    result = ms.Tensor(np.array([1.0, generate_expect_forward_output(x)], dtype=np.float32))
    gradient = ms.Tensor([1.0, 2.0], ms.float32)

    @test_utils.run_with_cell
    def scalar_grad(dout, out):
        return selu_grad(dout.select(0, 1), out.select(0, 1))

    dx = scalar_grad(gradient, result)
    assert dx.shape == ()
    np.testing.assert_allclose(dx.asnumpy(), 2 * generate_expect_backward_output(x), rtol=1e-3)


@arg_mark(plat_marks=['platform_ascend', 'platform_ascend910b'],
          level_mark='level1', card_mark='onecard', mem_peak=2048.00)
@pytest.mark.parametrize('context_mode', [ms.GRAPH_MODE, ms.PYNATIVE_MODE])
@test_utils.run_test_with_On
def test_ops_selu_vmap(context_mode):
    """
    Feature: pyboost function.
    Description: test function selu vmap feature.
    Expectation: expect correct result.
    """
    ms.set_context(jit_level='O0')
    ms.context.set_context(mode=context_mode)
    x = generate_random_input((2, 3, 4, 5), np.float32)
    output = selu_vmap_func(ms.Tensor(x))
    expect = generate_expect_forward_output(x)
    np.testing.assert_allclose(output.asnumpy(), expect, rtol=1e-3)


@arg_mark(plat_marks=['platform_ascend', 'platform_ascend910b'],
          level_mark='level1', card_mark='onecard', mem_peak=2048.00)
def test_ops_selu_dynamic_shape():
    """
    Feature: pyboost function.
    Description: test function selu with dynamic shape and dynamic rank.
    Expectation: return the correct value.
    """
    x1 = generate_random_input((2, 3, 4, 5), np.float32)
    x2 = generate_random_input((4, 5), np.float32)
    TEST_OP(selu_forward_func, [[ms.Tensor(x1)], [ms.Tensor(x2)]], disable_mode=['GRAPH_MODE_GE'])

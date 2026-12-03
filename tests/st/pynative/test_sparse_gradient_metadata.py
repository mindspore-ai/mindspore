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
"""Sparse backward metadata survives missing gradients without saving buffers."""
# pylint: disable=protected-access
import numpy as np
import pytest
import mindspore as ms
from mindspore import Tensor, mint
from tests.mark_utils import arg_mark


@pytest.fixture(autouse=True)
def cpu_pynative():
    """Explicitly select the sparse bridge's supported runtime."""
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device('CPU')


def make_sparse(value, layout):
    """Construct different sparse layouts with a shared logical zero contract."""
    if layout == 'hybrid':
        return ms.sparse_coo_tensor(Tensor([[1]], ms.int64), value.reshape(1, 2),
                                    (4, 2), is_coalesced=True)
    if layout == 'csr':
        return ms.sparse_csr_tensor(Tensor([0, 1, 1], ms.int32), Tensor([1], ms.int32),
                                    value[:1], (2, 3))
    return ms.sparse_coo_tensor(Tensor([[1], [2]], ms.int64), value[:1],
                                (4, 3), is_coalesced=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard')
@pytest.mark.parametrize('layout', ['coo', 'hybrid', 'csr'])
@pytest.mark.parametrize('materialize', [True, False])
@pytest.mark.parametrize('non_differentiable', [True, False])
def test_custom_function_unused_sparse_output(layout, materialize, non_differentiable):
    """
    Feature: Sparse gradient metadata independent of AbstractTensor.
    Description: Leave mixed dense/sparse outputs unused without save_for_backward.
    Expectation: None policy, output positions, layout and numerical gradients are preserved.
    """
    observed = []

    class MixedOutputs(ms._Function):
        @staticmethod
        def forward(ctx, value):
            ctx.set_materialize_grads(materialize)
            sparse = make_sparse(value, layout)
            if non_differentiable:
                ctx.mark_non_differentiable(sparse)
            return value * 2, value * 3, sparse, value * 4

        @staticmethod
        def backward(ctx, used_grad, dense_grad, sparse_grad, last_grad):
            assert len(ctx.saved_tensors) == 0
            if materialize:
                expected_layout = ms.sparse_csr if layout == 'csr' else ms.sparse_coo
                assert sparse_grad.layout == expected_layout
                assert sparse_grad._nnz() == 0
                expected_shape = {'coo': (4, 3), 'hybrid': (4, 2), 'csr': (2, 3)}[layout]
                assert sparse_grad.shape == expected_shape
                np.testing.assert_array_equal(sparse_grad.to_dense().asnumpy(), np.zeros(expected_shape))
                if layout == 'csr':
                    assert sparse_grad.crow_indices().dtype == ms.int32
                    np.testing.assert_array_equal(sparse_grad.crow_indices().asnumpy(), [0, 0, 0])
                for grad in (dense_grad, last_grad):
                    assert grad.layout == ms.strided
                    np.testing.assert_array_equal(grad.asnumpy(), [0, 0])
            else:
                assert dense_grad is None and sparse_grad is None and last_grad is None
            observed.append(True)
            return used_grad * 2

    def forward(value):
        used, _, _, _ = MixedOutputs.apply(value)
        return used.sum()

    grad = ms.grad(forward)(Tensor([2., 3.], ms.float32))
    np.testing.assert_array_equal(grad.asnumpy(), [2, 2])
    assert observed == [True]


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard')
def test_sparse_backward_accepts_dense_sensitivity():
    """
    Feature: Actual gradient layout takes precedence over forward metadata.
    Description: Supply a dense sensitivity to sparse neg and accumulate a dense contribution.
    Expectation: The explicitly supplied gradient is not mistaken for a missing sparse gradient.
    """
    sparse = make_sparse(Tensor([2., 3.], ms.float32), 'coo')
    sensitivity = mint.ones((4, 3), dtype=ms.float32)
    gradient = ms.ops.GradOperation(sens_param=True)(lambda value: value.neg())(sparse, sensitivity)
    assert gradient.layout == ms.strided
    np.testing.assert_array_equal(gradient.asnumpy(), -np.ones((4, 3), np.float32))


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard')
@pytest.mark.parametrize('layout', ['coo', 'hybrid', 'csr'])
def test_sparse_missing_gradient_through_backward_formula(layout):
    """
    Feature: Sparse zero descriptors survive native backward expansion.
    Description: Differentiate zero_ after neg on a sparse leaf.
    Expectation: The zero gradient stays sparse and preserves the logical shape.
    """
    sparse = make_sparse(Tensor([2., 3.], ms.float32), layout)
    result = ms.grad(lambda value: value.neg().zero_().values().sum())(sparse)
    assert result.layout == sparse.layout
    assert result.shape == sparse.shape and result._nnz() == 0

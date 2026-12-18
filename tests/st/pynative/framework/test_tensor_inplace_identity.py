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
"""Pynative in-place Tensor identity and storage contract tests."""

import numpy as np
import pytest

import mindspore as ms
from mindspore import Tensor
from mindspore.common._sparse_tensor import COOTensor
from tests.mark_utils import arg_mark


def _device_tensor(value, device, dtype=np.float32):
    tensor = Tensor(np.asarray(value, dtype=dtype))
    return tensor.to(device) if device in ("Ascend", "GPU") else tensor


def _run_inplace_identity_cases(device, include_functional_fallbacks=False,
                                include_ascend_ops=False):
    """Check write-back, view aliasing and returned identity for in-place methods."""
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device(device)
    add_value = _device_tensor(np.ones(4), device)
    copy_value = _device_tensor(np.full(4, 9.0), device)
    cases = [
        ("add_", (1,), [2.0, 3.0, 4.0, 5.0]),
        ("add_", (add_value,), [2.0, 3.0, 4.0, 5.0]),
        ("sub_", (1,), [0.0, 1.0, 2.0, 3.0]),
        ("mul_", (2,), [2.0, 4.0, 6.0, 8.0]),
        ("copy_", (copy_value,), [9.0, 9.0, 9.0, 9.0]),
    ]
    if include_functional_fallbacks:
        cases += [
            ("div_", (2,), [0.5, 1.0, 1.5, 2.0]),
            ("exp_", (), np.exp([1.0, 2.0, 3.0, 4.0])),
            ("floor_divide_", (2,), [0.0, 1.0, 1.0, 2.0]),
            ("remainder_", (2,), [1.0, 0.0, 1.0, 0.0]),
        ]
    if include_ascend_ops:
        mask = _device_tensor([True, False, True, False], device, np.bool_)
        index = _device_tensor([0, 2], device, np.int64)
        selected = _device_tensor([9.0, 8.0], device)
        cases += [
            ("fill_", (7.0,), [7.0, 7.0, 7.0, 7.0]),
            ("masked_fill_", (mask, 0.0), [0.0, 2.0, 0.0, 4.0]),
            ("masked_scatter_", (mask, selected), [9.0, 2.0, 8.0, 4.0]),
            ("scatter_", (0, index, selected), [9.0, 2.0, 8.0, 4.0]),
            ("index_fill_", (0, index, 7.0), [7.0, 2.0, 7.0, 4.0]),
            ("index_copy_", (0, index, selected), [9.0, 2.0, 8.0, 4.0]),
            ("log_", (), np.log([1.0, 2.0, 3.0, 4.0])),
            ("sigmoid_", (), 1.0 / (1.0 + np.exp(-np.array([1.0, 2.0, 3.0, 4.0])))),
        ]
    for method, args, expected in cases:
        source = _device_tensor([[1.0, 2.0], [3.0, 4.0]], device)
        first = source.view(4)
        second = source.view(4)
        returned = getattr(first, method)(*args)
        expected = np.asarray(expected, dtype=np.float32)

        assert returned is first
        np.testing.assert_allclose(source.asnumpy(), expected.reshape(2, 2), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(second.asnumpy(), expected, rtol=1e-5, atol=1e-6)


def _run_nonleaf_gradient_case(device):
    """Autograd on a non-leaf tensor must stay correct for in-place fallbacks.

    Pynative autograd does not track the functional fallback's copy-back, so
    tensors requiring grad keep the legacy functional result instead.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device(device)
    base = ms.Parameter(_device_tensor([[1.0, 2.0]], device), requires_grad=True)

    def forward():
        branch = base * 2
        returned = branch.mul_(3)
        return returned.sum()

    _, grad = ms.value_and_grad(forward, grad_position=None, weights=base)()
    if isinstance(grad, tuple):
        grad = grad[0]
    np.testing.assert_array_equal(grad.asnumpy(), [[6.0, 6.0]])


def _run_tensor_requires_grad_case():
    """Native Tensor.requires_grad_ must prevent an untracked write-back."""
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("CPU")
    source = Tensor([[1.0, 2.0]], ms.float32)
    source.requires_grad_()

    def forward(value):
        return value.mul_(3).sum()

    _, grad = ms.value_and_grad(forward)(source)
    np.testing.assert_array_equal(source.asnumpy(), [[1.0, 2.0]])
    np.testing.assert_array_equal(grad.asnumpy(), [[3.0, 3.0]])

def _run_functional_add_case(device):
    """Functional add and the add operator must leave their input untouched."""
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device(device)
    for operation in ("method", "operator"):
        source = _device_tensor([[1.0, 2.0]], device)
        if operation == "method":
            result = source.add(1)
        else:
            result = source + 1

        assert result is not source
        np.testing.assert_array_equal(source.asnumpy(), [[1.0, 2.0]])
        np.testing.assert_array_equal(result.asnumpy(), [[2.0, 3.0]])


def _run_nonblocking_copy_case(device):
    """A non-blocking copy remains ordered before subsequent reads and operations."""
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device(device)
    source = _device_tensor([[1.0, 2.0], [3.0, 4.0]], device)
    first = source.view(4)
    second = source.view(4)
    value = _device_tensor(np.full(4, 9.0), device)

    returned = first.copy_(value, non_blocking=True)
    following = first + 1

    assert returned is first
    np.testing.assert_array_equal(source.asnumpy(), np.full((2, 2), 9.0, dtype=np.float32))
    np.testing.assert_array_equal(second.asnumpy(), np.full(4, 9.0, dtype=np.float32))
    np.testing.assert_array_equal(following.asnumpy(), np.full(4, 10.0, dtype=np.float32))


def _run_dtype_cast_error_case():
    """In-place arithmetic must reject dtype-changing results, as torch does."""
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("CPU")
    source = Tensor([[1, 2]], ms.int32)
    with pytest.raises(RuntimeError, match="can't be cast"):
        source.div_(2)

    float_other = Tensor([[0.5, 0.5]], ms.float32)
    with pytest.raises(RuntimeError, match="can't be cast"):
        source.add_(float_other)


def _run_fill_diagonal_case(device):
    """Ascend's pyboost path writes back and returns self for fill_diagonal_."""
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device(device)
    source = _device_tensor([[1.0, 2.0], [3.0, 4.0]], device)
    returned = source.fill_diagonal_(7.0)
    assert returned is source
    np.testing.assert_array_equal(source.asnumpy(), [[7.0, 2.0], [3.0, 7.0]])


def _run_put_case(device):
    """Ascend's pyboost path writes back and returns self for put_."""
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device(device)
    source = _device_tensor([1.0, 2.0, 3.0, 4.0], device)
    index = _device_tensor([0, 2], device, np.int64)
    values = _device_tensor([9.0, 8.0], device)
    returned = source.put_(index, values)
    assert returned is source
    np.testing.assert_array_equal(source.asnumpy(), [9.0, 2.0, 8.0, 4.0])


def _run_deprecated_sub_case(device):
    """The deprecated sub_ overload selected by a 2-D COOTensor writes back."""
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device(device)
    source = _device_tensor([[1.0, 2.0], [3.0, 4.0]], device)
    sparse = COOTensor(Tensor([[0, 0]], ms.int32), Tensor([1.0]), (2, 2))
    returned = source.sub_(sparse)
    assert returned is source
    np.testing.assert_array_equal(source.asnumpy(), [[0.0, 2.0], [3.0, 4.0]])


@pytest.mark.level0
@pytest.mark.platform_x86_cpu
@pytest.mark.env_onecard
def test_cpu_inplace_identity_and_writeback():
    """
    Feature: in-place Tensor contract.
    Description: Exercise CPU fallback write-back, returned identity, aliases and dtype errors.
    Expectation: Supported calls return self and update storage; dtype-changing calls raise.
    """
    _run_inplace_identity_cases("CPU", include_functional_fallbacks=True)
    _run_deprecated_sub_case("CPU")
    _run_nonleaf_gradient_case("CPU")
    _run_tensor_requires_grad_case()
    _run_functional_add_case("CPU")
    _run_nonblocking_copy_case("CPU")
    _run_dtype_cast_error_case()


@arg_mark(plat_marks=['platform_ascend'], level_mark='level0', card_mark='onecard', mem_peak=1.0)
def test_ascend_inplace_identity_and_writeback():
    """
    Feature: in-place Tensor contract.
    Description: Exercise Ascend pyboost write-back and returned identity for supported in-place methods.
    Expectation: Every supported call returns self and updates the shared storage.
    """
    _run_inplace_identity_cases("Ascend", include_functional_fallbacks=True, include_ascend_ops=True)
    _run_nonleaf_gradient_case("Ascend")
    _run_nonblocking_copy_case("Ascend")
    _run_fill_diagonal_case("Ascend")
    _run_put_case("Ascend")


@arg_mark(plat_marks=['platform_gpu'], level_mark='level0', card_mark='onecard', mem_peak=1.0)
def test_gpu_inplace_fallback_keeps_functional_behavior():
    """
    Feature: legacy GPU fallback characterization.
    Description: Exercise GPU in-place fallbacks that have no copy kernel.
    Expectation: Calls keep the legacy functional result behavior; this does not match torch in-place semantics.
    """
    # Keep GPU out of this fix's scope until an in-place copy kernel is available.
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("GPU")
    add_value = _device_tensor([[1.0, 1.0], [1.0, 1.0]], "GPU")
    cases = (
        ("add_", (1,), [2.0, 3.0, 4.0, 5.0]),
        ("add_", (add_value,), [2.0, 3.0, 4.0, 5.0]),
        ("sub_", (1,), [0.0, 1.0, 2.0, 3.0]),
        ("mul_", (2,), [2.0, 4.0, 6.0, 8.0]),
    )
    for method, args, expected in cases:
        source = _device_tensor([[1.0, 2.0], [3.0, 4.0]], "GPU")
        returned = getattr(source, method)(*args)

        assert returned is not source
        np.testing.assert_array_equal(source.asnumpy(), [[1.0, 2.0], [3.0, 4.0]])
        np.testing.assert_allclose(returned.asnumpy(), np.asarray(expected).reshape(2, 2),
                                   rtol=1e-5, atol=1e-6)

    for method, args, expected in (
            ("div_", (2.0,), [3.5, 2.5]),
            ("floor_divide_", (2.0,), [3.0, 2.0]),
            ("remainder_", (2.0,), [1.0, 1.0])):
        source = _device_tensor([[7.0, 5.0]], "GPU")
        returned = getattr(source, method)(*args)
        assert returned is not source
        np.testing.assert_array_equal(source.asnumpy(), [[7.0, 5.0]])
        np.testing.assert_allclose(returned.asnumpy(), np.asarray(expected).reshape(1, 2),
                                   rtol=1e-5, atol=1e-6)

    source = _device_tensor([[0.0, 0.0]], "GPU")
    returned = source.exp_()
    assert returned is not source
    np.testing.assert_array_equal(source.asnumpy(), [[0.0, 0.0]])
    np.testing.assert_allclose(returned.asnumpy(), [[1.0, 1.0]], rtol=1e-6, atol=1e-6)

    _run_functional_add_case("GPU")

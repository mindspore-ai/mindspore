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
"""Contract tests for ``torch._C._swap_tensor_impl`` and ``torch.utils.swap_tensors``.

MSAdapter keeps two swap entry points because upstream libraries call both:

* ``torch._C._swap_tensor_impl(t1, t2)`` exchanges only the native tensor implementation, so
  the Python object identity and the Python-side state of ``t1``/``t2`` stay where they are.
  DTensor-style subclasses need exactly this, because their Python bookkeeping must not move.
* ``torch.utils.swap_tensors(t1, t2)`` exchanges the Python state (class, ``__dict__``,
  slots) and then the native implementation. Module parameter conversion needs this one,
  because the parameter keeps every Python attribute it had.
"""

# These tests deliberately probe private torch/msadapter symbols.
# pylint: disable=protected-access

import mindspore
from mindspore import msadapter  # noqa: F401  # pylint: disable=unused-import
import msadapter._C as msa_c
import msadapter.utils as msa_utils


def test_swap_impl_is_the_native_primitive():
    """
    Feature: torch._C._swap_tensor_impl name parity.
    Description: msadapter._C forwards the primitive exported by mindspore._c_expression.
    Expectation: The attribute is that very object, not a Python reimplementation.
    """
    from mindspore._c_expression import _swap_tensor_impl

    assert msa_c._swap_tensor_impl is _swap_tensor_impl


def test_swap_tensors_is_the_mindspore_helper():
    """
    Feature: torch.utils.swap_tensors name parity.
    Description: torch defines swap_tensors() under torch/utils, MindSpore under common/tensor.
    Expectation: msadapter.utils re-exports the MindSpore function unchanged.
    """
    from mindspore.common.tensor import swap_tensors

    assert msa_utils.swap_tensors is swap_tensors


def test_swap_names_reachable_through_torch_proxy():
    """
    Feature: two read paths, one object.
    Description: Upstream code writes torch._C._swap_tensor_impl and torch.utils.swap_tensors,
        which the proxy resolves to the msadapter modules.
    Expectation: Both paths return the same objects as the direct msadapter import.
    """
    import torch

    assert torch._C._swap_tensor_impl is msa_c._swap_tensor_impl
    assert torch.utils.swap_tensors is msa_utils.swap_tensors


def test_raw_swap_preserves_python_identity():
    """
    Feature: in-place native swap.
    Description: The raw primitive exchanges shape and content of two tensors.
    Expectation: id() of both tensors and their Python objects are untouched; the shapes and
        the values are the ones the other tensor had.

    Note: the operands are deliberately not views. The raw primitive does not move the
    Python-side view bookkeeping (``_base`` and the view offset), so a view would keep
    resolving against its old parent; swap_tensors() is the entry point that also moves it.
    """
    left = mindspore.Tensor([[0.0, 1.0], [2.0, 3.0]])
    right = mindspore.Tensor([7.0, 7.0, 7.0])
    left_id, right_id = id(left), id(right)

    msa_c._swap_tensor_impl(left, right)

    assert id(left) == left_id and id(right) == right_id
    assert left.shape == (3,) and right.shape == (2, 2)
    assert left.asnumpy().tolist() == [7.0, 7.0, 7.0]
    assert right.asnumpy().tolist() == [[0.0, 1.0], [2.0, 3.0]]


def test_raw_swap_keeps_python_state_in_place():
    """
    Feature: native-only swap.
    Description: The raw primitive must not touch Python attributes of either object.
    Expectation: Attributes stay attached to the object they were set on.
    """
    left = mindspore.Tensor([1.0, 2.0])
    right = mindspore.Tensor([3.0, 4.0])
    left.owner = "left"
    right.owner = "right"

    msa_c._swap_tensor_impl(left, right)

    assert left.owner == "left"
    assert right.owner == "right"


def test_swap_tensors_exchanges_python_state():
    """
    Feature: full in-place swap.
    Description: swap_tensors() moves class, __dict__ and slots together with the native
        implementation, which is what nn.Module parameter conversion relies on.
    Expectation: Each object ends up with the other one's attributes and data.
    """
    left = mindspore.Tensor([1.0, 2.0])
    right = mindspore.Tensor([3.0, 4.0, 5.0])
    left.owner = "left"
    right.owner = "right"

    msa_utils.swap_tensors(left, right)

    assert left.shape == (3,) and right.shape == (2,)
    assert left.owner == "right" and right.owner == "left"
    assert left.asnumpy().tolist() == [3.0, 4.0, 5.0]
    assert right.asnumpy().tolist() == [1.0, 2.0]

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
"""Eager training interfaces used by sharded models."""
import gc
import weakref

import pytest

import mindspore as ms
from mindspore import msadapter as msa
from mindspore.msadapter._prims_common import make_contiguous_strides_for
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_contiguous_strides():
    """
    Feature: FSDP parameter stride calculation.
    Description: Build contiguous strides for scalar, empty and column-major layouts.
    Expectation: A zero-sized axis does not zero out earlier strides.
    """
    assert not make_contiguous_strides_for(())
    assert make_contiguous_strides_for((4, 0, 3)) == (3, 3, 1)
    assert make_contiguous_strides_for((2, 3, 4), row_major=False) == (12, 1, 3)
    with pytest.raises(RuntimeError, match="Expected -1 to be >= 0"):
        make_contiguous_strides_for((2, -1))


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_new_empty_history():
    """
    Feature: Tensor.new_empty calling conventions.
    Description: Allocate a zero-length activation history with separate dimensions.
    Expectation: Sizes, dtype and the active device agree across calling conventions.
    """
    with msa.device("cpu"):
        source = msa.ones(2, dtype=ms.float32)
        for result in (source.new_empty(0, 3), source.new_empty(size=(0, 3))):
            assert result.shape == (0, 3)
            assert result.dtype == source.dtype and result.device == source.device
        assert source.new_empty(2).shape == (2,)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_zeros_like_sharded_moment():
    """
    Feature: Sharded optimizer checkpoint state.
    Description: Initialize an optimizer moment on a rank whose local shard is empty.
    Expectation: The subclass can propagate the global shape through zeros_like.
    """
    # The test exercises the Tensor subclass construction protocol directly.
    # pylint: disable=protected-access,too-few-public-methods
    class Shard(msa.Tensor):
        """Simulate the layout propagation used by distributed tensors."""

        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            if func is not msa.zeros_like:
                return NotImplemented
            assert types == (cls,)
            assert kwargs["memory_format"] == msa.preserve_format
            local = func(args[0].local, **kwargs)
            result = msa.Tensor._make_subclass(cls, local)
            result.local = local
            result.global_shape = args[0].global_shape
            return result

    local = msa.empty(0)
    grad = msa.Tensor._make_subclass(Shard, local)
    grad.local, grad.global_shape = local, (3,)
    param = msa.nn.Parameter(msa.empty(0))
    param.grad = grad
    reference = weakref.ref(grad)
    del grad
    assert param.grad is reference() and param.grad is not None
    moment = msa.zeros_like(param.grad, dtype=ms.float32, memory_format=msa.preserve_format)
    assert isinstance(moment, Shard)
    assert moment.global_shape == (3,) and moment.local.shape == (0,)
    assert moment.local.dtype == ms.float32
    param.grad = None
    gc.collect()
    assert reference() is None


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard")
def test_set_grad_rejects_reference_cycles():
    """
    Feature: Explicit assignment of dispatch gradients.
    Description: Assign the target and a wrapper sharing its autograd metadata as gradients.
    Expectation: Rejected assignments preserve the current gradient. Sharing storage alone is valid.
    """
    # pylint: disable=protected-access,too-few-public-methods
    class Wrapper(msa.Tensor):
        """Dispatch wrapper for a local tensor."""

        @classmethod
        def __torch_function__(cls, *_args, **_kwargs):
            return NotImplemented

    with msa.device("cpu"):
        param = msa.nn.Parameter(msa.ones(3))
        # The explicit third argument gives this storage alias independent autograd metadata.
        grad = msa.Tensor._make_subclass(Wrapper, param, False)
        param.grad = grad
        assert param.grad is grad

        with pytest.raises(RuntimeError, match="its own gradient"):
            param.grad = param
        shared = msa.Tensor._make_subclass(Wrapper, param)
        with pytest.raises(RuntimeError, match="share autograd metadata"):
            param.grad = shared
        assert param.grad is grad

        refs = [weakref.ref(grad), weakref.ref(shared)]
        del grad, shared
        param.grad = msa.ones(3)
        gc.collect()
        assert all(ref() is None for ref in refs)
        param.grad = None
        assert param.grad is None

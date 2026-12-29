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
"""Storage identity checks through Tensor.is_set_to."""

from pathlib import Path

import pytest

import mindspore as ms
from mindspore import mint
from mindspore.ops import CustomOpBuilder
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
def test_is_set_to_layout(tmp_path):
    """
    Feature: Storage identity across dense format labels.
    Description: Compare matching views of one buffer with dense, channel-last and blocked layouts.
    Expectation: Dense aliases match in both directions. Different physical layouts remain distinct.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")
    source = Path(__file__).with_name("is_set_to_layout.cpp")
    builder = CustomOpBuilder("is_set_to_layout", [str(source)], backend="Ascend", build_dir=str(tmp_path),
                              cflags="-DENABLE_PYTHON", ldflags="-lmindspore_common")
    x = mint.empty((2, 16, 7, 7), dtype=ms.float16, device="Ascend")
    alias = mint.empty((0,), dtype=x.dtype, device="Ascend")
    alias.set_(x)
    nd, nchw, nhwc, blocked = builder.load().layouts(x)
    for other in (nd, nchw, nhwc, blocked):
        assert other.data_ptr() == alias.data_ptr()
        assert other.is_set_to(other) is True
    for other in (nd, nchw):
        assert alias.is_set_to(other) is True
        assert other.is_set_to(alias) is True
    for other in (nhwc, blocked):
        assert alias.is_set_to(other) is False
        assert other.is_set_to(alias) is False


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
@pytest.mark.parametrize("dtype", [ms.bool_, ms.int32, ms.int64, ms.float16, ms.bfloat16, ms.float32, ms.float64])
def test_is_set_to_storage(dtype):
    """
    Feature: Tensor.is_set_to.
    Description: Compare aliases, including an alias created by set_, and independent allocations.
    Expectation: Only views of the same storage with equal metadata match.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = mint.empty((2, 3), dtype=dtype, device="Ascend")
    alias = mint.empty((0,), dtype=dtype, device="Ascend")
    alias.set_(x)
    assert x.is_set_to(x) is True
    assert x.is_set_to(tensor=alias) is True
    assert alias.is_set_to(x) is True
    assert x.is_set_to(x.view(2, 3)) is True
    assert x.is_set_to(mint.empty((2, 3), dtype=dtype, device="Ascend")) is False


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
def test_is_set_to_views():
    """
    Feature: Tensor.is_set_to.
    Description: Vary offset, shape and strides separately without changing storage.
    Expectation: A difference in any one view attribute makes the result false.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = mint.ones((4, 4), device="Ascend")
    assert x.is_set_to(x.clone()) is False
    assert x.is_set_to(x.view(16)) is False
    assert x.is_set_to(x.transpose(0, 1)) is False
    assert x[1:].is_set_to(x[:-1]) is False
    assert x[1:].is_set_to(x[1:]) is True
    assert x.is_set_to(x.detach()) is True


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
def test_is_set_to_empty_and_scalar():
    """
    Feature: Tensor.is_set_to.
    Description: Compare empty tensors and scalar views.
    Expectation: Empty tensors retain storage identity independently of their element count.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = mint.empty((2, 5, 0), device="Ascend")
    assert x.is_set_to(mint.empty((2, 5, 0), device="Ascend")) is False
    assert x.is_set_to(x.view(0)) is False
    assert x.is_set_to(x.view(2, 5, 0)) is True
    scalar = mint.ones((), device="Ascend")
    assert scalar.is_set_to(scalar.detach()) is True


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
@pytest.mark.parametrize("value", [3, None])
def test_is_set_to_type_error(value):
    """
    Feature: Tensor.is_set_to.
    Description: Pass a non-Tensor argument.
    Expectation: TypeError is raised.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    x = mint.ones((2, 3), device="Ascend")
    with pytest.raises(TypeError):
        x.is_set_to(value)
        ms.runtime.synchronize()

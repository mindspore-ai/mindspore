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
"""Contract tests for PyTorch-compatible random overloads and CPU device routing."""

# Import order intentionally installs the MSAdapter Torch proxy first.
# pylint: disable=wrong-import-order,protected-access

import pytest

import mindspore as ms
from mindspore import msadapter as msa
import torch


@pytest.fixture(autouse=True)
def _cpu_device_context():
    with ms.DeviceCtx("CPU", 0):
        yield


def _values(tensor):
    return tensor.tolist() if tensor.numel() > 1 else [tensor.item()]


def test_randint_overloads_and_bounds():
    """
    Feature: torch.randint positional/keyword overloads.
    Description: Cover (high, size), (low, high, size), keywords, list/empty size.
    Expectation: Shapes/dtypes/range match PyTorch and invalid size/bounds raise expected errors.
    """
    assert torch.randint is msa.randint
    result = torch.randint(8, (2, 3))
    assert result.shape == (2, 3) and result.dtype == msa.int64
    assert all(0 <= value < 8 for value in _values(result.reshape(-1)))
    assert torch.randint(8, size=(2,)).shape == (2,)
    assert torch.randint(8, [2]).shape == (2,)
    assert torch.randint(8, ()).shape == ()
    low_high = torch.randint(-2, 3, (5,))
    assert all(-2 <= value < 3 for value in _values(low_high))
    assert torch.randint(low=-2, high=3, size=(5,)).shape == (5,)
    assert torch.randint(1, high=4, size=(4,)).shape == (4,)
    with pytest.raises(TypeError, match="size"):
        torch.randint(8, 3)
    with pytest.raises(RuntimeError, match="from=3 >= to=3"):
        torch.randint(3, 3, (2,))
    with pytest.raises(RuntimeError, match="from=4 >= to=3"):
        torch.randint(4, 3, (2,))
    with pytest.raises(RuntimeError, match="from=0 >= to=-1"):
        torch.randint(-1, (3,))
    with pytest.raises(TypeError):
        torch.randint(0, 3, (2,), unknown_kwarg=True)
    with pytest.raises(TypeError):
        torch.randint(0, 3, (2,), 4)


def test_randint_dtype_requires_grad_out_and_meta():
    """
    Feature: randint options.
    Description: Check float/int/bool dtypes, requires_grad, out= and meta device.
    Expectation: Options follow PyTorch validation and return semantics.
    """
    float_result = torch.randint(0, 5, (3,), dtype=msa.float32)
    assert float_result.dtype == msa.float32
    assert all(0.0 <= value < 5.0 for value in _values(float_result))
    with pytest.raises(RuntimeError, match="out of bounds for bool"):
        torch.randint(0, 5, (2,), dtype=msa.bool_)
    with pytest.raises(RuntimeError, match="Only Tensors of floating point and complex dtype"):
        torch.randint(0, 5, (2,), dtype=msa.int32, requires_grad=True)
    grad_result = torch.randint(0, 5, (2,), dtype=msa.float32, requires_grad=True)
    assert grad_result.requires_grad
    out = msa.empty(3, dtype=msa.int64)
    returned = torch.randint(0, 5, (3,), out=out)
    assert returned is out
    assert all(0 <= value < 5 for value in _values(out))
    meta_result = torch.randint(0, 5, (2,), device="meta")
    assert str(meta_result.device) == "meta"
    assert meta_result.shape == (2,)


def test_randint_generator_reproducibility():
    """
    Feature: randint generator reproducibility.
    Description: Sample twice with generators seeded identically.
    Expectation: Sequences match for identical seeds and differ across seeds.
    """
    gen_a = msa.Generator()
    gen_b = msa.Generator()
    gen_a.manual_seed(123)
    gen_b.manual_seed(123)
    first = torch.randint(0, 1000, (8,), generator=gen_a)
    second = torch.randint(0, 1000, (8,), generator=gen_b)
    assert first.tolist() == second.tolist()
    gen_c = msa.Generator()
    gen_c.manual_seed(124)
    third = torch.randint(0, 1000, (8,), generator=gen_c)
    assert first.tolist() != third.tolist()


def test_randint_like_overloads_and_options():
    """
    Feature: randint_like overloads and dtype defaults.
    Description: Cover high-only, low/high, keyword low/high and dtype overrides.
    Expectation: Output shape follows input; default dtype follows input; options validate.
    """
    base = msa.zeros((2, 3), dtype=msa.int32)
    default = torch.randint_like(base, 10)
    assert default.shape == base.shape
    assert default.dtype == msa.int32
    assert all(0 <= value < 10 for value in _values(default.reshape(-1)))
    ranged = torch.randint_like(base, -2, 5)
    assert all(-2 <= value < 5 for value in _values(ranged.reshape(-1)))
    kw = torch.randint_like(base, low=1, high=6)
    assert all(1 <= value < 6 for value in _values(kw.reshape(-1)))
    typed = torch.randint_like(base, 10, dtype=msa.int64)
    assert typed.dtype == msa.int64
    with pytest.raises(RuntimeError, match="from=3 >= to=3"):
        torch.randint_like(base, 3, 3)
    with pytest.raises(RuntimeError, match="Only Tensors of floating point and complex dtype"):
        torch.randint_like(base, 10, requires_grad=True)
    with pytest.raises(TypeError):
        torch.randint_like(base, 10, size=(2,))


def test_random_creation_explicit_cpu_device():
    """
    Feature: Explicit device='cpu' routing for random creation ops.
    Description: Call rand/randn/rand_like/randn_like/randperm/randint/normal on CPU.
    Expectation: Results reside on CPU instead of routing to mint-only CPU-unsupported kernels.
    """
    base = msa.tensor([1.0, 2.0])
    for tensor in (
            msa.rand(2, device="cpu"),
            msa.randn(2, device="cpu"),
            msa.rand_like(base, device="cpu"),
            msa.randn_like(base, device="cpu"),
            msa.randperm(5, device="cpu"),
            msa.randint(0, 5, (3,), device="cpu"),
            msa.normal(size=(2,), device="cpu"),
    ):
        assert tensor.device.type == "cpu"
    assert sorted(msa.randperm(5, device="cpu").tolist()) == [0, 1, 2, 3, 4]
    assert msa.rand(2, device="cpu:0").device.type == "cpu"

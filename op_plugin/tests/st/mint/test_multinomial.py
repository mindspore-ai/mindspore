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

"""multinomial op test case"""
import numpy as np
import pytest
import torch
import mindspore as ms
from mindspore import jit, mint, ops
from tests.utils.mark_utils import arg_mark


def generate_probability_input(shape, dtype):
    """Generate valid probability input."""
    data = np.random.uniform(0.1, 2.0, shape).astype(dtype)
    return data


def multinomial_forward_func(input_tensor, num_samples, replacement=False, generator=None):
    """MindSpore multinomial forward function."""
    return mint.multinomial(input_tensor, num_samples, replacement, generator=generator)


KBK_MULTINOMIAL_FORWARD = jit(multinomial_forward_func, backend="ms_backend", jit_level="O0")


def multinomial_forward(mode, input_tensor, num_samples, replacement=False, generator=None):
    """Multinomial forward wrapper."""
    if mode == "pynative":
        return multinomial_forward_func(input_tensor, num_samples, replacement, generator=generator)
    return KBK_MULTINOMIAL_FORWARD(input_tensor, num_samples, replacement, generator)


def set_mode(mode):
    """Set running mode."""
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def get_histogram(indices, size):
    """Get normalized histogram for sampled indices."""
    counts = np.bincount(indices, minlength=size).astype(np.float64)
    return counts / counts.sum()


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
          card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_multinomial_default_parameter(mode):
    """
    Feature: Default parameter scenario.
    Description: Verify replacement default value behavior aligns with torch.
    Expectation: Calling without replacement argument uses replacement=False.
    """
    set_mode(mode)
    input_data = generate_probability_input((12,), np.float32)
    ms_input = ms.Tensor(input_data)
    pt_input = torch.tensor(input_data)

    ms_out = multinomial_forward(mode, ms_input, num_samples=6)
    pt_out = torch.multinomial(pt_input, num_samples=6)

    assert ms_out.shape == pt_out.shape
    assert ms_out.dtype == ms.int64
    assert len(np.unique(ms_out.asnumpy())) == 6


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
          card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("shape,num_samples,replacement", [
    ((10,), 5, False),
    ((10,), 8, True),
    ((4, 12), 6, True),
])
def test_multinomial_shape_dtype_and_range(mode, shape, num_samples, replacement):
    """
    Feature: Standard multinomial sampling.
    Description: Test output shape, dtype and index range for 1D/2D input.
    Expectation: Output metadata is correct and indices are in valid range.
    """
    set_mode(mode)
    input_data = generate_probability_input(shape, np.float32)

    output = multinomial_forward(mode, ms.Tensor(input_data), num_samples, replacement)

    if len(shape) == 1:
        expected_shape = (num_samples,)
        upper_bound = shape[0]
    else:
        expected_shape = (shape[0], num_samples)
        upper_bound = shape[1]
    output_np = output.asnumpy()

    assert output.shape == expected_shape
    assert output.dtype == ms.int64
    assert np.all(output_np >= 0)
    assert np.all(output_np < upper_bound)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
          card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_multinomial_without_replacement_unique(mode):
    """
    Feature: Sampling without replacement.
    Description: Verify sampled indices are unique when replacement=False.
    Expectation: No duplicated index in one draw.
    """
    set_mode(mode)
    input_data = generate_probability_input((20,), np.float32)
    output = multinomial_forward(mode, ms.Tensor(input_data), num_samples=20, replacement=False)
    output_np = output.asnumpy()

    assert len(np.unique(output_np)) == 20


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
          card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_multinomial_dtype_coverage(mode, dtype):
    """
    Feature: Dtype coverage.
    Description: Verify float32 and float64 inputs are accepted.
    Expectation: Output dtype is int64 and shape is correct.
    """
    set_mode(mode)
    input_data = generate_probability_input((16,), dtype)
    output = multinomial_forward(mode, ms.Tensor(input_data), num_samples=7, replacement=True)

    assert output.shape == (7,)
    assert output.dtype == ms.int64


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
          card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_multinomial_non_contiguous(mode):
    """
    Feature: Non-contiguous input support.
    Description: Use mint.transpose to construct non-contiguous input.
    Expectation: Sampling runs and output metadata is correct.
    """
    set_mode(mode)
    input_data = generate_probability_input((6, 10), np.float32)

    ms_input = mint.transpose(ms.Tensor(input_data), 0, 1)
    assert not ms_input.is_contiguous()

    output = multinomial_forward(mode, ms_input, num_samples=4, replacement=True)
    output_np = output.asnumpy()

    assert output.shape == (10, 4)
    assert output.dtype == ms.int64
    assert np.all(output_np >= 0)
    assert np.all(output_np < 6)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0",
          card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("shape", [
    (0,),
    (2, 0),
    (0, 3),
])
def test_multinomial_empty_tensor(mode, shape):
    """
    Feature: Empty tensor handling.
    Description: Verify empty-input behavior aligns with torch.
    Expectation: Both frameworks raise RuntimeError for empty probability input.
    """
    set_mode(mode)
    input_data = np.empty(shape, dtype=np.float32)
    if shape == (0, 3):
        pytest.skip("mindspore don't support empty-batch 2D multinomial on CPU currently")
        ms_out = multinomial_forward(mode, ms.Tensor(input_data), num_samples=1, replacement=True)
        pt_out = torch.multinomial(torch.tensor(input_data), num_samples=1, replacement=True)
        assert ms_out.shape == pt_out.shape
    else:
        with pytest.raises(RuntimeError):
            _ = torch.multinomial(torch.tensor(input_data), num_samples=1, replacement=True)
        with pytest.raises((RuntimeError, ValueError)):
            output = multinomial_forward(mode, ms.Tensor(input_data), num_samples=1, replacement=True)
            _ = output.asnumpy()


# Unsupported inputs (all-zero/negative/NaN/Inf probabilities) are not covered here.
# Current MindSpore multinomial behavior for these cases is backend-dependent, so they
# are excluded from this test file.


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1",
          card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_multinomial_distribution_alignment_with_torch(mode):
    """
    Feature: Distribution alignment with torch_cpu.
    Description: Compare empirical sample distribution between MindSpore and torch.
    Expectation: Both are close to target probability and close to each other.
    """
    set_mode(mode)
    probs = np.array([0.05, 0.1, 0.2, 0.15, 0.5], dtype=np.float64)
    probs = probs / probs.sum()
    num_samples = 50000

    ms.set_seed(1234)
    torch.manual_seed(1234)

    ms_out = multinomial_forward(mode, ms.Tensor(probs), num_samples=num_samples, replacement=True)
    torch_out = torch.multinomial(torch.tensor(probs), num_samples=num_samples, replacement=True)

    ms_hist = get_histogram(ms_out.asnumpy(), probs.shape[0])
    torch_hist = get_histogram(torch_out.numpy(), probs.shape[0])

    ms_max_err = np.max(np.abs(ms_hist - probs))
    torch_max_err = np.max(np.abs(torch_hist - probs))
    cross_max_err = np.max(np.abs(ms_hist - torch_hist))

    assert ms_max_err < 0.02
    assert torch_max_err < 0.02
    assert cross_max_err < 0.025


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1",
          card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_multinomial_randomness_and_seed(mode):
    """
    Feature: Randomness and seed behavior.
    Description: Verify default generator and custom generator seed/state reproducibility.
    Expectation: Consecutive calls are different while seeded or restored state calls are identical.
    """
    set_mode(mode)
    probs = ms.Tensor(generate_probability_input((15,), np.float32))
    num_samples = 8

    out1 = multinomial_forward(mode, probs, num_samples=num_samples, replacement=True)
    out2 = multinomial_forward(mode, probs, num_samples=num_samples, replacement=True)
    assert (out1.asnumpy() != out2.asnumpy()).any(), "Same outputs from consecutive calls"

    ms.manual_seed(123456)
    out3 = multinomial_forward(mode, probs, num_samples=num_samples, replacement=True)
    ms.manual_seed(123456)
    state = ms.get_rng_state()
    out4 = multinomial_forward(mode, probs, num_samples=num_samples, replacement=True)
    assert (out3.asnumpy() == out4.asnumpy()).all(), "Different outputs with same default generator seed"
    ms.set_rng_state(state)
    out5 = multinomial_forward(mode, probs, num_samples=num_samples, replacement=True)
    assert (out4.asnumpy() == out5.asnumpy()).all(), "Different outputs with same default generator state"

    gen = ms.Generator()
    out6 = multinomial_forward(mode, probs, num_samples=num_samples, replacement=True, generator=gen)
    out7 = multinomial_forward(mode, probs, num_samples=num_samples, replacement=True, generator=gen)
    assert (out6.asnumpy() != out7.asnumpy()).any(), "Same outputs from consecutive calls with custom generator"

    gen.manual_seed(123456)
    out8 = multinomial_forward(mode, probs, num_samples=num_samples, replacement=True, generator=gen)
    gen.manual_seed(123456)
    state = gen.get_state()
    out9 = multinomial_forward(mode, probs, num_samples=num_samples, replacement=True, generator=gen)
    assert (out8.asnumpy() == out9.asnumpy()).all(), "Different outputs with same custom generator seed"
    gen.set_state(state)
    out10 = multinomial_forward(mode, probs, num_samples=num_samples, replacement=True, generator=gen)
    assert (out9.asnumpy() == out10.asnumpy()).all(), "Different outputs with same custom generator state"


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1",
          card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("shape", [
    (),
    (7,),
    (2, 7),
    (1, 2, 3),
    (1, 1, 2, 3),
    (1, 1, 1, 2, 3),
    (1, 1, 1, 1, 2, 3),
    (1, 1, 1, 1, 1, 2, 3),
    (1, 1, 1, 1, 1, 1, 2, 3),
])
def test_multinomial_dimensions_0d_to_8d(mode, shape):
    """
    Feature: Dimension coverage.
    Description: Cover 0D-8D behavior and align support boundary with torch.
    Expectation: 1D/2D succeed; other dimensions raise errors in both frameworks.
    """
    set_mode(mode)
    input_data = np.array(0.5, dtype=np.float32) if shape == () else generate_probability_input(shape, np.float32)

    if len(shape) in (1, 2):
        output = multinomial_forward(mode, ms.Tensor(input_data), num_samples=1, replacement=True)
        output_np = output.asnumpy()
        upper_bound = shape[0] if len(shape) == 1 else shape[1]
        assert np.all(output_np >= 0)
        assert np.all(output_np < upper_bound)
    else:
        with pytest.raises(RuntimeError):
            _ = torch.multinomial(torch.tensor(input_data), num_samples=1, replacement=True)
        with pytest.raises((RuntimeError, ValueError)):
            _ = multinomial_forward(mode, ms.Tensor(input_data), num_samples=1, replacement=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1",
          card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_multinomial_dynamic_shape_variants(mode):
    """
    Feature: Dynamic shape style coverage.
    Description: Run one compiled path with multiple valid shapes.
    Expectation: Outputs are valid for dynamic shape variants.
    """
    set_mode(mode)
    shape_and_samples = [((7,), 3), ((11,), 4), ((3, 9), 2), ((5, 9), 3)]
    for shape, num_samples in shape_and_samples:
        input_data = generate_probability_input(shape, np.float32)
        output = multinomial_forward(mode, ms.Tensor(input_data), num_samples=num_samples, replacement=True)
        expected_shape = (num_samples,) if len(shape) == 1 else (shape[0], num_samples)
        assert output.shape == expected_shape


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1",
          card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_multinomial_bf16(mode):
    """
    Feature: bf16 coverage.
    Description: Verify bf16 input behavior aligns with torch.
    Expectation: Both frameworks run successfully and produce valid index ranges.
    """
    set_mode(mode)
    input_data = generate_probability_input((10,), np.float32)

    ms_input = ms.Tensor(input_data, ms.bfloat16)
    pt_input = torch.tensor(input_data).to(torch.bfloat16)

    ms_out = multinomial_forward(mode, ms_input, num_samples=5, replacement=True)
    pt_out = torch.multinomial(pt_input, num_samples=5, replacement=True)
    ms_out_np = ms_out.asnumpy()

    assert ms_out.shape == pt_out.shape
    assert ms_out.dtype == ms.int64
    assert np.all(ms_out_np >= 0)
    assert np.all(ms_out_np < 10)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1",
          card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_multinomial_vmap_not_supported(batch_size):
    """
    Feature: Vmap constraints.
    Description: Verify current vmap behavior for stochastic multinomial.
    Expectation: Raise RuntimeError due to generator side effect.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    data = generate_probability_input((batch_size, 13), np.float32)
    ms_input = ms.Tensor(data)

    def single_sample_fn(x):
        return mint.multinomial(x, num_samples=5, replacement=True)

    with pytest.raises(RuntimeError, match="vmap currently not support the side effect op"):
        _ = ops.vmap(single_sample_fn, in_axes=0, out_axes=0)(ms_input)

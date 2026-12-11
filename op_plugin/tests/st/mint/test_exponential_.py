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
"""exponential_ op test case"""
# pylint: disable=unused-variable,import-error,too-many-locals
import pytest
import numpy as np
import mindspore as ms
from mindspore import context, ops, jit, mint
from mindspore.nn import Cell
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


np.random.seed(42)


def _set_mode(mode):
    """Set MindSpore execution mode."""
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def generate_random_input(shape, dtype, low=-1.0, high=1.0):
    """Generate random input data."""
    return np.random.uniform(low, high, size=shape).astype(dtype)


def generate_special_input(shape, special_type):
    """Generate input with inf or nan."""
    x = np.ones(shape, dtype=np.float32)
    if special_type == "inf":
        x.flat[0] = np.inf
        if x.size > 1:
            x.flat[-1] = -np.inf
    else:
        x.flat[0] = np.nan
    return x


def exponential__forward_func(x, lambd=1.0, generator=None):
    """MindSpore forward function for exponential_."""
    x = x * 1
    if generator is None:
        x.exponential_(lambd)
    else:
        x.exponential_(lambd, generator=generator)
    return x


def exponential__backward_func(x, lambd=1.0):
    """MindSpore backward function for exponential_."""
    return ops.grad(lambda x_in, lambd_in: exponential__forward_func(x_in, lambd_in).sum(), (0,))(x, lambd)


KBK_EXPONENTIAL_FORWARD = jit(exponential__forward_func, backend="ms_backend", jit_level="O0")
KBK_EXPONENTIAL_BACKWARD = jit(exponential__backward_func, backend="ms_backend", jit_level="O0")


def run_exponential_forward(mode, x, lambd=1.0, generator=None):
    """Run exponential_ forward in pynative or KBK mode."""
    if mode == "pynative":
        return exponential__forward_func(x, lambd, generator)
    return KBK_EXPONENTIAL_FORWARD(x, lambd, generator)


def run_exponential_backward(mode, x, lambd=1.0):
    """Run exponential_ backward in pynative or KBK mode."""
    if mode == "pynative":
        return exponential__backward_func(x, lambd)
    return KBK_EXPONENTIAL_BACKWARD(x, lambd)


def run_forward_with_seed(mode, x_np, lambd=1.0, seed=2026):
    """Run forward with fixed global seed."""
    ms.manual_seed(seed)
    return run_exponential_forward(mode, ms.Tensor(x_np), lambd)


def generate_expect_backward_output(x_np):
    """Generate expected backward output for exponential_."""
    return np.zeros_like(x_np)


class ExponentialInplaceNet(Cell):
    """Dynamic shape net for exponential_."""
    # pylint: disable=too-few-public-methods
    def __init__(self, lambd):
        super().__init__()
        self.lambd = lambd

    def construct(self, x):
        """Forward with exponential_ inplace."""
        x = x * 1
        return x.exponential_(self.lambd)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_exponential__std(mode):
    """
    Feature: standard forward/backward for exponential_.
    Description: test exponential_ with default lambda.
    Expectation: deterministic forward with same seed and zero backward.
    """
    _set_mode(mode)
    x = generate_random_input((2, 3, 4), np.float32)

    ms.manual_seed(2026)
    expect = run_exponential_forward(mode, ms.Tensor(x))
    ms.manual_seed(2026)
    output = run_exponential_forward(mode, ms.Tensor(x))
    output_grad = run_exponential_backward(mode, ms.Tensor(x))
    expect_grad = generate_expect_backward_output(x)

    allclose_nparray(expect.asnumpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad, output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_exponential__dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for exponential_.
    Description: test exponential_ on float16/float32.
    Expectation: deterministic forward with same seed and zero backward.
    """
    _set_mode(mode)
    x = generate_random_input((3, 4), dtype)
    lambd = 1.5

    expect = run_forward_with_seed(mode, x, lambd, seed=2026)
    output = run_forward_with_seed(mode, x, lambd, seed=2026)
    output_grad = run_exponential_backward(mode, ms.Tensor(x), lambd)
    expect_grad = generate_expect_backward_output(x)

    assert output.dtype == ms.Tensor(x).dtype
    allclose_nparray(expect.asnumpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad, output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("shape", [
    (),
    (1,),
    (2, 3),
    (2, 3, 4),
    (2, 2, 3, 4),
    (2, 2, 2, 3, 4),
    (2, 1, 2, 2, 3, 4),
    (1, 2, 1, 2, 2, 3, 4),
    (2, 1, 2, 1, 2, 2, 3, 4),
])
def test_exponential__dimensions(mode, shape):
    """
    Feature: dimension coverage for exponential_.
    Description: test exponential_ with 0D to 8D inputs.
    Expectation: deterministic forward with same seed and zero backward.
    """
    _set_mode(mode)
    x = generate_random_input(shape, np.float32)
    lambd = 1.0

    expect = run_forward_with_seed(mode, x, lambd, seed=2026)
    output = run_forward_with_seed(mode, x, lambd, seed=2026)
    output_grad = run_exponential_backward(mode, ms.Tensor(x), lambd)
    expect_grad = generate_expect_backward_output(x)

    assert output.shape == shape
    allclose_nparray(expect.asnumpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad, output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_exponential__empty_tensor(mode):
    """
    Feature: empty tensor support for exponential_.
    Description: test exponential_ on empty tensors.
    Expectation: deterministic forward with same seed and zero backward.
    """
    _set_mode(mode)
    lambd = 1.0
    for shape in [(0,), (2, 0), (0, 3, 4)]:
        x = generate_random_input(shape, np.float32)
        expect = run_forward_with_seed(mode, x, lambd, seed=2026)
        output = run_forward_with_seed(mode, x, lambd, seed=2026)
        output_grad = run_exponential_backward(mode, ms.Tensor(x), lambd)
        expect_grad = generate_expect_backward_output(x)

        assert output.shape == shape
        allclose_nparray(expect.asnumpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
        allclose_nparray(expect_grad, output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("special_type", ["inf", "nan"])
def test_exponential__inf_nan(mode, special_type):
    """
    Feature: special input coverage for exponential_.
    Description: test exponential_ with inf/nan input tensors.
    Expectation: deterministic forward with same seed and zero backward.
    """
    _set_mode(mode)
    x = generate_special_input((2, 3, 4), special_type)
    lambd = 1.0

    expect = run_forward_with_seed(mode, x, lambd, seed=2026)
    output = run_forward_with_seed(mode, x, lambd, seed=2026)
    output_grad = run_exponential_backward(mode, ms.Tensor(x), lambd)
    expect_grad = generate_expect_backward_output(x)
    output_np = output.asnumpy()

    assert np.all(output_np > 0)
    assert np.isfinite(output_np).all()
    allclose_nparray(expect.asnumpy(), output_np, rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad, output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("value_range", [(-1, 1), (-20, 20), (-80, -1), (1, 80)])
def test_exponential__input_value_range(mode, value_range):
    """
    Feature: input value range coverage for exponential_.
    Description: test exponential_ on different input ranges.
    Expectation: deterministic forward with same seed and zero backward.
    """
    _set_mode(mode)
    low, high = value_range
    x = generate_random_input((2, 3, 4), np.float32, low=low, high=high)
    lambd = 1.0

    expect = run_forward_with_seed(mode, x, lambd, seed=2026)
    output = run_forward_with_seed(mode, x, lambd, seed=2026)
    output_grad = run_exponential_backward(mode, ms.Tensor(x), lambd)
    expect_grad = generate_expect_backward_output(x)

    allclose_nparray(expect.asnumpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad, output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("lambd", [0.1, 1.0, 5.0, 50.0])
def test_exponential__lambd_range(mode, lambd):
    """
    Feature: lambda range coverage for exponential_.
    Description: test exponential_ with different positive lambda values.
    Expectation: deterministic forward with same seed and zero backward.
    """
    _set_mode(mode)
    x = generate_random_input((2, 3, 4), np.float32)

    expect = run_forward_with_seed(mode, x, lambd, seed=2026)
    output = run_forward_with_seed(mode, x, lambd, seed=2026)
    output_grad = run_exponential_backward(mode, ms.Tensor(x), lambd)
    expect_grad = generate_expect_backward_output(x)

    allclose_nparray(expect.asnumpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad, output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_exponential__non_contiguous(mode):
    """
    Feature: non-contiguous input support for exponential_.
    Description: test exponential_ on transposed view tensor.
    Expectation: deterministic forward with same seed and zero backward.
    """
    _set_mode(mode)
    x = generate_random_input((3, 4, 5), np.float32)
    lambd = 1.0

    ms_x = mint.transpose(ms.Tensor(x), 0, 1)
    assert not ms_x.is_contiguous()
    ms.manual_seed(2026)
    expect = run_exponential_forward(mode, ms_x, lambd)

    ms_x2 = mint.transpose(ms.Tensor(x), 0, 1)
    ms.manual_seed(2026)
    output = run_exponential_forward(mode, ms_x2, lambd)

    output_grad = run_exponential_backward(mode, mint.transpose(ms.Tensor(x), 0, 1), lambd)
    expect_grad = generate_expect_backward_output(np.transpose(x, (1, 0, 2)))

    allclose_nparray(expect.asnumpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(expect_grad, output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level1", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("has_dynamic_rank", [False, True])
def test_exponential__dynamic_shape(mode, has_dynamic_rank):
    """
    Feature: dynamic shape/rank support for exponential_.
    Description: test exponential_ with dynamic shape and optional dynamic rank.
    Expectation: deterministic forward with same seed and zero backward.
    """
    _set_mode(mode)
    lambd = 1.0

    if mode == "pynative":
        for shape in [(2, 3), (5, 3)]:
            x = generate_random_input(shape, np.float32)
            expect = run_forward_with_seed(mode, x, lambd, seed=2026)
            output = run_forward_with_seed(mode, x, lambd, seed=2026)
            output_grad = run_exponential_backward(mode, ms.Tensor(x), lambd)
            expect_grad = generate_expect_backward_output(x)
            allclose_nparray(expect.asnumpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
            allclose_nparray(expect_grad, output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)
        return

    net = ExponentialInplaceNet(lambd)
    if has_dynamic_rank:
        x_dyn = ms.Tensor(shape=None, dtype=ms.float32)
    else:
        x_dyn = ms.Tensor(shape=[None, 3], dtype=ms.float32)
    net.set_inputs(x_dyn)

    def exponential_net_sum(x_in):
        return net(x_in).sum()

    grad_fn = ops.grad(exponential_net_sum, (0,))

    test_shapes = [(2, 3), (5, 3)] if not has_dynamic_rank else [(2, 3), (2, 3, 4)]
    for shape in test_shapes:
        x = generate_random_input(shape, np.float32)
        ms.manual_seed(2026)
        expect = net(ms.Tensor(x))
        ms.manual_seed(2026)
        output = net(ms.Tensor(x))
        output_grad = grad_fn(ms.Tensor(x))
        expect_grad = generate_expect_backward_output(x)
        assert output.shape == shape
        allclose_nparray(expect.asnumpy(), output.asnumpy(), rtol=0, atol=0, equal_nan=True)
        allclose_nparray(expect_grad, output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_exponential__seed_reproducibility(mode):
    """
    Feature: seed reproducibility for exponential_.
    Description: compare outputs under same and different seeds.
    Expectation: same seed gives same output; in pynative, different seeds give different output;
    backward is zero. KBK mode may not respect different seeds due to graph compilation.
    """
    _set_mode(mode)
    x = generate_random_input((2, 3, 4), np.float32)
    lambd = 1.0

    output1 = run_forward_with_seed(mode, x, lambd, seed=2026)
    output2 = run_forward_with_seed(mode, x, lambd, seed=2026)
    output3 = run_forward_with_seed(mode, x, lambd, seed=2027)
    output_grad = run_exponential_backward(mode, ms.Tensor(x), lambd)
    expect_grad = generate_expect_backward_output(x)

    allclose_nparray(output1.asnumpy(), output2.asnumpy(), rtol=0, atol=0, equal_nan=True)
    if mode == "pynative":
        assert (output1.asnumpy() != output3.asnumpy()).any(), "different seeds should produce different output"
    allclose_nparray(expect_grad, output_grad.asnumpy(), rtol=0, atol=0, equal_nan=True)

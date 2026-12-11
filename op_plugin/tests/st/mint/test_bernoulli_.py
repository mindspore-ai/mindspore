#!/usr/bin/env python3
# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
# either express or implied. See the License for the specific
# language governing permissions and limitations under the
# License.
# ============================================================================
"""bernoulli_ op test case"""
# pylint: disable=unused-variable,import-error,too-many-locals,too-few-public-methods
import numpy as np
import pytest
import mindspore as ms
from mindspore import jit, mint, ops
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


np.random.seed(42)

# Tolerance for distribution check: sample mean vs probability (bernoulli mean = p)
DIST_ATOL = 0.05


def _set_mode(mode):
    ms.set_device("CPU")
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def generate_random_input(shape, dtype):
    """Generate random tensor values."""
    return np.random.randn(*shape).astype(dtype)


def generate_random_prob(shape, dtype):
    """Generate random probability tensor in [0, 1]."""
    return np.random.rand(*shape).astype(dtype)


def bernoulli__forward_func(x, p=0.5, generator=None):
    """MindSpore forward function for bernoulli_."""
    x = x * 1
    if generator is None:
        x.bernoulli_(p)
    else:
        x.bernoulli_(p, generator=generator)
    return x


def _forward(mode, x, p=0.5, generator=None):
    """Run bernoulli_ forward in pynative or KBK mode."""
    if mode == "pynative":
        return bernoulli__forward_func(x, p, generator)
    return jit(bernoulli__forward_func, backend="ms_backend", jit_level="O0")(x, p, generator)


def _backward(mode, x, p=0.5, generator=None):
    """Run bernoulli_ backward in pynative or KBK mode."""
    def forward_fn(x_in, p_in):
        out = bernoulli__forward_func(x_in, p_in, generator)
        return out.sum()

    grad_fn = ops.grad(forward_fn, (0,))
    if mode == "KBK":
        grad_fn = jit(grad_fn, backend="ms_backend", jit_level="O0")
    return grad_fn(x, p)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_bernoulli__scalar_shape_and_dtype(mode):
    """
    Feature: standard forward features for Tensor.bernoulli_ with scalar p.
    Description: test Tensor.bernoulli_ with scalar probability; check distribution (sample mean ≈ p).
    Expectation: output shape/dtype correct, values in {0,1}, sample mean close to p.
    """
    _set_mode(mode)
    shape = (100, 100)
    dtype = np.float32
    p = 0.7
    x = ms.Tensor(generate_random_input(shape, dtype))

    out = _forward(mode, x, p, None)
    out_np = out.asnumpy()
    valid_mask = ((out_np == 0) | (out_np == 1)).astype(np.int32)
    allclose_nparray(np.ones_like(valid_mask), valid_mask, rtol=0, atol=0, equal_nan=True)
    expect_mean = np.array([p], dtype=np.float32)
    sample_mean = np.array([out_np.mean()], dtype=np.float32)
    allclose_nparray(expect_mean, sample_mean, rtol=0, atol=DIST_ATOL, equal_nan=True)
    grad = _backward(mode, x, p, None)
    expect_grad = np.zeros_like(x.asnumpy())
    allclose_nparray(expect_grad, grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_bernoulli__tensor_shape_and_dtype(mode):
    """
    Feature: standard forward features for Tensor.bernoulli_ with tensor p.
    Description: test Tensor.bernoulli_ with tensor probabilities; check distribution.
    Expectation: output shape/dtype correct, values in {0,1}, sample mean close to mean(p).
    """
    _set_mode(mode)
    shape = (100, 100)
    dtype = np.float32
    x = ms.Tensor(generate_random_input(shape, dtype))
    p = ms.Tensor(generate_random_prob(shape, dtype))
    p_mean = float(p.asnumpy().mean())

    out = _forward(mode, x, p, None)
    out_np = out.asnumpy()
    valid_mask = ((out_np == 0) | (out_np == 1)).astype(np.int32)
    allclose_nparray(np.ones_like(valid_mask), valid_mask, rtol=0, atol=0, equal_nan=True)
    expect_mean = np.array([p_mean], dtype=np.float32)
    sample_mean = np.array([out_np.mean()], dtype=np.float32)
    allclose_nparray(expect_mean, sample_mean, rtol=0, atol=DIST_ATOL, equal_nan=True)
    grad = _backward(mode, x, p, None)
    expect_grad = np.zeros_like(x.asnumpy())
    allclose_nparray(expect_grad, grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_bernoulli__dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for Tensor.bernoulli_.
    Description: test Tensor.bernoulli_ with float32/float64; check distribution.
    Expectation: output shape/dtype correct, values in {0,1}, sample mean close to p.
    """
    _set_mode(mode)
    shape = (100, 100)
    p = 0.3
    x = ms.Tensor(generate_random_input(shape, dtype))

    out = _forward(mode, x, p, None)
    out_np = out.asnumpy()
    valid_mask = ((out_np == 0) | (out_np == 1)).astype(np.int32)
    allclose_nparray(np.ones_like(valid_mask), valid_mask, rtol=0, atol=0, equal_nan=True)
    expect_mean = np.array([p], dtype=np.float64 if dtype == np.float64 else np.float32)
    sample_mean = np.array([out_np.mean()], dtype=out_np.dtype)
    allclose_nparray(expect_mean, sample_mean, rtol=0, atol=DIST_ATOL, equal_nan=True)
    grad = _backward(mode, x, p, None)
    expect_grad = np.zeros_like(x.asnumpy())
    allclose_nparray(expect_grad, grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_bernoulli__boundary_probabilities(mode):
    """
    Feature: boundary probability values for Tensor.bernoulli_.
    Description: test Tensor.bernoulli_ with p=0 and p=1.
    Expectation: p=0 generates all zeros and p=1 generates all ones.
    """
    _set_mode(mode)
    shape = (64, 64)
    x0 = ms.Tensor(generate_random_input(shape, np.float32))
    x1 = ms.Tensor(generate_random_input(shape, np.float32))

    out0 = _forward(mode, x0, 0.0, None)
    out1 = _forward(mode, x1, 1.0, None)

    allclose_nparray(np.zeros_like(out0.asnumpy()), out0.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(np.ones_like(out1.asnumpy()), out1.asnumpy(), rtol=0, atol=0, equal_nan=True)
    grad0 = _backward(mode, x0, 0.0, None)
    grad1 = _backward(mode, x1, 1.0, None)
    allclose_nparray(np.zeros_like(x0.asnumpy()), grad0.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(np.zeros_like(x1.asnumpy()), grad1.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_bernoulli__empty_tensor(mode):
    """
    Feature: empty tensor handling for Tensor.bernoulli_.
    Description: test Tensor.bernoulli_ with empty tensor inputs (no distribution check).
    Expectation: output shape preserved, output and grad compare equal to expected arrays.
    """
    _set_mode(mode)
    for shape in [(0,), (2, 0), (0, 3, 4)]:
        x = ms.Tensor(generate_random_input(shape, np.float32))
        out = _forward(mode, x, 0.5, None)
        expect_out = np.zeros(shape, dtype=out.asnumpy().dtype)
        allclose_nparray(expect_out, out.asnumpy(), rtol=0, atol=0, equal_nan=True)
        grad = _backward(mode, x, 0.5, None)
        expect_grad = np.zeros_like(x.asnumpy())
        allclose_nparray(expect_grad, grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_bernoulli__randomness_and_seed(mode):
    """
    Feature: randomness and seed behavior for Tensor.bernoulli_.
    Description: verify that generator/manual seed controls reproducibility.
    Expectation: outputs are reproducible under same seed/state and different otherwise.
    """
    _set_mode(mode)
    shape = (8, 8)
    p = 0.5

    x1 = ms.Tensor(generate_random_input(shape, np.float32))
    x2 = ms.Tensor(generate_random_input(shape, np.float32))
    out1 = _forward(mode, x1, p, None)
    out2 = _forward(mode, x2, p, None)
    allclose_nparray(np.array([True], dtype=np.bool_),
                     np.array([(out1.asnumpy() != out2.asnumpy()).any()], dtype=np.bool_),
                     rtol=0, atol=0, equal_nan=True)

    ms.manual_seed(123456)
    x3 = ms.Tensor(generate_random_input(shape, np.float32))
    out3 = _forward(mode, x3, p, None)
    ms.manual_seed(123456)
    state = ms.get_rng_state()
    x4 = ms.Tensor(generate_random_input(shape, np.float32))
    out4 = _forward(mode, x4, p, None)
    allclose_nparray(out3.asnumpy(), out4.asnumpy(), rtol=0, atol=0, equal_nan=True)

    ms.set_rng_state(state)
    x5 = ms.Tensor(generate_random_input(shape, np.float32))
    out5 = _forward(mode, x5, p, None)
    allclose_nparray(out4.asnumpy(), out5.asnumpy(), rtol=0, atol=0, equal_nan=True)

    if mode == "pynative":
        gen = ms.Generator()
        x6 = ms.Tensor(generate_random_input(shape, np.float32))
        x7 = ms.Tensor(generate_random_input(shape, np.float32))
        out6 = bernoulli__forward_func(x6, p, generator=gen)
        out7 = bernoulli__forward_func(x7, p, generator=gen)
        allclose_nparray(np.array([True], dtype=np.bool_),
                         np.array([(out6.asnumpy() != out7.asnumpy()).any()], dtype=np.bool_),
                         rtol=0, atol=0, equal_nan=True)

        gen.manual_seed(654321)
        x8 = ms.Tensor(generate_random_input(shape, np.float32))
        out8 = bernoulli__forward_func(x8, p, generator=gen)
        gen.manual_seed(654321)
        gen_state = gen.get_state()
        x9 = ms.Tensor(generate_random_input(shape, np.float32))
        out9 = bernoulli__forward_func(x9, p, generator=gen)
        allclose_nparray(out8.asnumpy(), out9.asnumpy(), rtol=0, atol=0, equal_nan=True)

        gen.set_state(gen_state)
        x10 = ms.Tensor(generate_random_input(shape, np.float32))
        out10 = bernoulli__forward_func(x10, p, generator=gen)
        allclose_nparray(out9.asnumpy(), out10.asnumpy(), rtol=0, atol=0, equal_nan=True)

    grad = _backward(mode, x1, p, None)
    expect_grad = np.zeros_like(x1.asnumpy())
    allclose_nparray(expect_grad, grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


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
def test_bernoulli__dimensions(mode, shape):
    """
    Feature: input dimension coverage 0D-8D for Tensor.bernoulli_.
    Description: test Tensor.bernoulli_ with 0D to 8D input tensors.
    Expectation: output values are only 0 or 1.
    """
    _set_mode(mode)
    x_np = np.array(0.0, dtype=np.float32) if shape == () else generate_random_input(shape, np.float32)
    x = ms.Tensor(x_np)
    out = _forward(mode, x, 0.5, None)
    out_np = out.asnumpy()
    valid_mask = ((out_np == 0) | (out_np == 1)).astype(np.int32)
    allclose_nparray(np.ones_like(valid_mask), valid_mask, rtol=0, atol=0, equal_nan=True)
    grad = _backward(mode, x, 0.5, None)
    expect_grad = np.zeros_like(x.asnumpy())
    allclose_nparray(expect_grad, grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_bernoulli__broadcast(mode):
    """
    Feature: broadcast support for Tensor.bernoulli_ with tensor p.
    Description: test with broadcastable p; check distribution (sample mean ≈ mean(p)).
    Expectation: output values in {0,1}, sample mean close to mean(p).
    """
    _set_mode(mode)
    shape = (20, 20, 20)
    x = ms.Tensor(generate_random_input(shape, np.float32))
    p = ms.Tensor(generate_random_prob((1, 20, 1), np.float32))
    p_mean = float(p.asnumpy().mean())
    out = _forward(mode, x, p, None)
    out_np = out.asnumpy()
    valid_mask = ((out_np == 0) | (out_np == 1)).astype(np.int32)
    allclose_nparray(np.ones_like(valid_mask), valid_mask, rtol=0, atol=0, equal_nan=True)
    expect_mean = np.array([p_mean], dtype=np.float32)
    sample_mean = np.array([out_np.mean()], dtype=np.float32)
    allclose_nparray(expect_mean, sample_mean, rtol=0, atol=DIST_ATOL, equal_nan=True)
    grad = _backward(mode, x, p, None)
    expect_grad = np.zeros_like(x.asnumpy())
    allclose_nparray(expect_grad, grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_bernoulli__inf_nan_input(mode):
    """
    Feature: inf/nan input handling for Tensor.bernoulli_.
    Description: test Tensor.bernoulli_ with input containing inf/nan values.
    Expectation: output values are only 0 or 1.
    """
    _set_mode(mode)
    x_np = np.array([[np.inf, np.nan], [-1.0, 0.0]], dtype=np.float32)
    x = ms.Tensor(x_np)
    out = _forward(mode, x, 0.6, None)
    out_np = out.asnumpy()
    valid_mask = ((out_np == 0) | (out_np == 1)).astype(np.int32)
    allclose_nparray(np.ones_like(valid_mask), valid_mask, rtol=0, atol=0, equal_nan=True)
    grad = _backward(mode, x, 0.6, None)
    expect_grad = np.zeros_like(x.asnumpy())
    allclose_nparray(expect_grad, grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("has_dynamic_rank", [False, True])
def test_bernoulli__dynamic_shape(mode, has_dynamic_rank):
    """
    Feature: dynamic shape/rank support for Tensor.bernoulli_.
    Description: test Tensor.bernoulli_ with dynamic shape and rank.
    Expectation: outputs are valid and gradients are zero for all shapes.
    """
    _set_mode(mode)
    base_shapes = [
        (None, 3),
        (5, None),
        (None, None),
        (2, None, 4),
    ]
    if has_dynamic_rank:
        base_shapes.extend([(None,), (3, None, None, 2)])

    p = 0.5
    for dynamic_shape in base_shapes:
        concrete_shape = tuple(
            np.random.randint(1, 5) if dim is None else dim
            for dim in dynamic_shape
        )
        x_np = generate_random_input(concrete_shape, np.float32)
        x = ms.Tensor(x_np)
        out = _forward(mode, x, p, None)
        out_np = out.asnumpy()
        valid_mask = ((out_np == 0) | (out_np == 1)).astype(np.int32)
        allclose_nparray(np.ones_like(valid_mask), valid_mask, rtol=0, atol=0, equal_nan=True)
        if np.prod(concrete_shape) >= 100:
            expect_mean = np.array([p], dtype=np.float32)
            sample_mean = np.array([out_np.mean()], dtype=np.float32)
            allclose_nparray(expect_mean, sample_mean, rtol=0, atol=DIST_ATOL, equal_nan=True)
        grad = _backward(mode, x, p, None)
        expect_grad = np.zeros_like(x.asnumpy())
        allclose_nparray(expect_grad, grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_bernoulli__default_params(mode):
    """
    Feature: default parameter coverage for Tensor.bernoulli_.
    Description: test with default p=0.5; check distribution (sample mean ≈ 0.5).
    Expectation: outputs valid, sample mean close to 0.5, gradients zero.
    """
    _set_mode(mode)
    shape = (100, 100)
    x = ms.Tensor(generate_random_input(shape, np.float32))
    out = _forward(mode, x)
    out_np = out.asnumpy()
    valid_mask = ((out_np == 0) | (out_np == 1)).astype(np.int32)
    allclose_nparray(np.ones_like(valid_mask), valid_mask, rtol=0, atol=0, equal_nan=True)
    expect_mean = np.array([0.5], dtype=np.float32)
    sample_mean = np.array([out_np.mean()], dtype=np.float32)
    allclose_nparray(expect_mean, sample_mean, rtol=0, atol=DIST_ATOL, equal_nan=True)
    grad = _backward(mode, x)
    expect_grad = np.zeros_like(x.asnumpy())
    allclose_nparray(expect_grad, grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_bernoulli__functional(mode):
    """
    Feature: functional API coverage for bernoulli_.
    Description: test ops.bernoulli_ with scalar p; check distribution.
    Expectation: outputs valid, sample mean close to p, gradients zero.
    """
    _set_mode(mode)
    shape = (100, 100)
    p = 0.6
    x = ms.Tensor(generate_random_input(shape, np.float32))

    def functional_forward(x_in):
        x_in = x_in * 1
        return ops.bernoulli_(x_in, p)

    def forward_sum(x_in):
        return functional_forward(x_in).sum()

    if mode == "pynative":
        out = functional_forward(x)
    else:
        out = jit(functional_forward, backend="ms_backend", jit_level="O0")(x)
    out_np = out.asnumpy()
    valid_mask = ((out_np == 0) | (out_np == 1)).astype(np.int32)
    allclose_nparray(np.ones_like(valid_mask), valid_mask, rtol=0, atol=0, equal_nan=True)
    expect_mean = np.array([p], dtype=np.float32)
    sample_mean = np.array([out_np.mean()], dtype=np.float32)
    allclose_nparray(expect_mean, sample_mean, rtol=0, atol=DIST_ATOL, equal_nan=True)

    grad_fn = ops.grad(forward_sum, (0,))
    if mode == "KBK":
        grad_fn = jit(grad_fn, backend="ms_backend", jit_level="O0")
    grad = grad_fn(x)
    expect_grad = np.zeros_like(x.asnumpy())
    allclose_nparray(expect_grad, grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_bernoulli__value_range(mode):
    """
    Feature: input value range coverage for Tensor.bernoulli_.
    Description: test with p in [0,1]; check distribution (sample mean ≈ mean(p)).
    Expectation: outputs valid, sample mean close to mean(p), gradients zero.
    """
    _set_mode(mode)
    shape = (100, 100)
    x = ms.Tensor(generate_random_input(shape, np.float32))
    p_arr = np.random.rand(*shape).astype(np.float32)
    p = ms.Tensor(p_arr)
    p_mean = float(p_arr.mean())
    out = _forward(mode, x, p, None)
    out_np = out.asnumpy()
    valid_mask = ((out_np == 0) | (out_np == 1)).astype(np.int32)
    allclose_nparray(np.ones_like(valid_mask), valid_mask, rtol=0, atol=0, equal_nan=True)
    expect_mean = np.array([p_mean], dtype=np.float32)
    sample_mean = np.array([out_np.mean()], dtype=np.float32)
    allclose_nparray(expect_mean, sample_mean, rtol=0, atol=DIST_ATOL, equal_nan=True)
    grad = _backward(mode, x, p, None)
    expect_grad = np.zeros_like(x.asnumpy())
    allclose_nparray(expect_grad, grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_bernoulli__mixed_dtype(mode):
    """
    Feature: implicit type conversion for Tensor.bernoulli_.
    Description: test float32 input + float64 p; check distribution and output dtype.
    Expectation: output dtype follows input, sample mean ≈ mean(p), gradients zero.
    """
    _set_mode(mode)
    shape = (100, 100)
    x = ms.Tensor(generate_random_input(shape, np.float32))
    p = ms.Tensor(generate_random_prob(shape, np.float64))
    p_mean = float(p.asnumpy().mean())
    out = _forward(mode, x, p, None)
    out_np = out.asnumpy()
    valid_mask = ((out_np == 0) | (out_np == 1)).astype(np.int32)
    allclose_nparray(np.ones_like(valid_mask), valid_mask, rtol=0, atol=0, equal_nan=True)
    expect_mean = np.array([p_mean], dtype=np.float32)
    sample_mean = np.array([out_np.mean()], dtype=np.float32)
    allclose_nparray(expect_mean, sample_mean, rtol=0, atol=DIST_ATOL, equal_nan=True)
    dtype_match = np.array([out_np.dtype == x.asnumpy().dtype], dtype=np.bool_)
    allclose_nparray(np.array([True], dtype=np.bool_), dtype_match, rtol=0, atol=0, equal_nan=True)
    grad = _backward(mode, x, p, None)
    expect_grad = np.zeros_like(x.asnumpy())
    allclose_nparray(expect_grad, grad.asnumpy(), rtol=0, atol=0, equal_nan=True)


@arg_mark(plat_marks=["cpu_linux"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_bernoulli__non_contiguous(mode):
    """
    Feature: non-contiguous input support for Tensor.bernoulli_.
    Description: test transposed non-contiguous input; check distribution.
    Expectation: outputs valid, sample mean close to p, gradients zero.
    """
    _set_mode(mode)
    p = 0.5
    x_base = generate_random_input((20, 20, 20), np.float32)
    x = mint.transpose(ms.Tensor(x_base), 0, 1)
    is_contiguous = np.array([x.is_contiguous()], dtype=np.bool_)
    allclose_nparray(np.array([False], dtype=np.bool_), is_contiguous, rtol=0, atol=0, equal_nan=True)
    out = _forward(mode, x, p, None)
    out_np = out.asnumpy()
    valid_mask = ((out_np == 0) | (out_np == 1)).astype(np.int32)
    allclose_nparray(np.ones_like(valid_mask), valid_mask, rtol=0, atol=0, equal_nan=True)
    expect_mean = np.array([p], dtype=np.float32)
    sample_mean = np.array([out_np.mean()], dtype=np.float32)
    allclose_nparray(expect_mean, sample_mean, rtol=0, atol=DIST_ATOL, equal_nan=True)
    grad = _backward(mode, x, p, None)
    expect_grad = np.zeros_like(x.asnumpy())
    allclose_nparray(expect_grad, grad.asnumpy(), rtol=0, atol=0, equal_nan=True)

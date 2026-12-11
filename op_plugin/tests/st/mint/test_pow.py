"""pow op (Tensor-Tensor / Tensor-Scalar) generalized test case"""
# pylint: disable=unused-variable
# pylint: disable=W0622

import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import ops, mint, vmap, jit, context
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray, needs_backward


np.random.seed(42)

CPU_LEVEL0_ESSENTIAL = arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)

CPU_LEVEL1_ESSENTIAL = arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)


def set_ms_mode(mode):
    """Set MindSpore execution mode."""
    if mode == "pynative":
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def generate_positive_input(shape, dtype):
    """Generate positive base input to avoid NaN for fractional exponent."""
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(0, 6, shape).astype(dtype)
    x = np.random.uniform(0.1, 2.0, shape).astype(dtype)
    return x


def generate_exponent_input(shape, dtype):
    """Generate exponent input."""
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(0, 5, shape).astype(dtype)
    exp = np.random.uniform(0.1, 3.0, shape).astype(dtype)
    return exp


def generate_special_input(shape, dtype, special_type):
    """Generate special input data."""
    if special_type == "inf":
        x = np.ones(shape, dtype=dtype)
        x.flat[0] = np.inf
        x.flat[-1] = -np.inf
        return x
    if special_type == "nan":
        x = np.ones(shape, dtype=dtype)
        x.flat[0] = np.nan
        return x
    if special_type == "zero":
        return np.zeros(shape, dtype=dtype)
    if special_type == "large":
        return np.random.uniform(1e6, 1e9, shape).astype(dtype)
    if special_type == "small":
        return np.random.uniform(-1e-9, 1e-9, shape).astype(dtype)
    return generate_positive_input(shape, dtype)


def generate_ones_grad(shape, dtype):
    """Generate gradient input with all ones."""
    return np.ones(shape).astype(dtype)


def torch_pow_backward_input(x, exponent, grad):
    """Compute PyTorch gradient w.r.t. input."""
    if x.is_leaf:
        x.requires_grad_(True)
        out = torch.pow(x, exponent)
        out.backward(grad)
        return x.grad

    x_leaf = x.detach().clone().requires_grad_(True)
    out = torch.pow(x_leaf, exponent)
    out.backward(grad)
    return x_leaf.grad


def pow_forward_tensor_func(x, exponent):
    """MindSpore forward function wrapper (Tensor-Tensor)."""
    return mint.pow(x, exponent)


def pow_forward_scalar_func(x, exponent):
    """MindSpore forward function wrapper (Tensor-Scalar)."""
    return mint.pow(x, exponent)


def pow_backward_tensor_func(x, exponent):
    """MindSpore backward function wrapper (grad w.r.t. input)."""
    return ops.grad(pow_forward_tensor_func, (0,))(x, exponent)


def pow_backward_scalar_func(x, exponent):
    """MindSpore backward function wrapper (grad w.r.t. input)."""
    return ops.grad(pow_forward_scalar_func, (0,))(x, exponent)


KBK_POW_FORWARD_TENSOR = jit(
    pow_forward_tensor_func, backend="ms_backend", jit_level="O0"
)
KBK_POW_BACKWARD_TENSOR = jit(
    pow_backward_tensor_func, backend="ms_backend", jit_level="O0"
)
KBK_POW_FORWARD_SCALAR = jit(
    pow_forward_scalar_func, backend="ms_backend", jit_level="O0"
)
KBK_POW_BACKWARD_SCALAR = jit(
    pow_backward_scalar_func, backend="ms_backend", jit_level="O0"
)


def pow_forward_tensor(mode, x, exponent):
    """Pow forward wrapper (Tensor-Tensor)."""
    if mode == "pynative":
        return pow_forward_tensor_func(x, exponent)
    return KBK_POW_FORWARD_TENSOR(x, exponent)


def pow_backward_tensor(mode, x, exponent):
    """Pow backward wrapper (Tensor-Tensor)."""
    if mode == "pynative":
        return pow_backward_tensor_func(x, exponent)
    return KBK_POW_BACKWARD_TENSOR(x, exponent)


def pow_forward_scalar(mode, x, exponent):
    """Pow forward wrapper (Tensor-Scalar)."""
    if mode == "pynative":
        return pow_forward_scalar_func(x, exponent)
    return KBK_POW_FORWARD_SCALAR(x, exponent)


def pow_backward_scalar(mode, x, exponent):
    """Pow backward wrapper (Tensor-Scalar)."""
    if mode == "pynative":
        return pow_backward_scalar_func(x, exponent)
    return KBK_POW_BACKWARD_SCALAR(x, exponent)


@CPU_LEVEL0_ESSENTIAL
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_pow_std_tensor_tensor(mode):
    """
    Feature: standard forward and backward features.
    Description: test pow Tensor-Tensor in Pynative and KBK modes.
    Expectation: results match PyTorch implementation.
    """
    set_ms_mode(mode)
    dtype = np.float32
    x_np = generate_positive_input((2, 3, 4), dtype)
    exp_np = generate_exponent_input((2, 3, 4), dtype)
    pt_x = torch.tensor(x_np, dtype=torch.float32)
    pt_exp = torch.tensor(exp_np, dtype=torch.float32)
    expect = torch.pow(pt_x, pt_exp)
    grad_np = generate_ones_grad(expect.shape, dtype)
    expect_grad = torch_pow_backward_input(pt_x, pt_exp, torch.tensor(grad_np))

    output = pow_forward_tensor(mode, ms.Tensor(x_np), ms.Tensor(exp_np))
    output_grad = pow_backward_tensor(mode, ms.Tensor(x_np), ms.Tensor(exp_np))
    allclose_nparray(
        expect.detach().numpy(),
        output.asnumpy(),
        equal_nan=True,
    )
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True,
    )


@CPU_LEVEL1_ESSENTIAL
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "dtype",
    [np.float16, np.float32, np.float64, np.int32, np.int64],
)
def test_pow_dtype_coverage(mode, dtype):
    """
    Feature: dtype coverage for pow operator.
    Description: test pow with various dtypes supported by MindSpore.
    Expectation: results match PyTorch implementation.
    """
    set_ms_mode(mode)
    x_np = generate_positive_input((3, 3), dtype)
    exp_np = generate_exponent_input((3, 3), dtype)

    torch_dtype_map = {
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
    }
    pt_x = torch.tensor(
        x_np,
        dtype=torch_dtype_map.get(dtype, torch.float32),
    )
    pt_exp = torch.tensor(
        exp_np,
        dtype=torch_dtype_map.get(dtype, torch.float32),
    )
    expect = torch.pow(pt_x, pt_exp)

    ms_x = ms.Tensor(x_np)
    ms_exp = ms.Tensor(exp_np)
    output = pow_forward_tensor(mode, ms_x, ms_exp)

    allclose_nparray(
        expect.detach().numpy(),
        output.asnumpy(),
        equal_nan=True,
    )

    if (
        (not needs_backward(dtype))
        or dtype == np.float16
        or np.issubdtype(dtype, np.integer)
    ):
        return
    grad_np = generate_ones_grad(expect.shape, expect.detach().numpy().dtype)
    expect_grad = torch_pow_backward_input(pt_x, pt_exp, torch.tensor(grad_np))
    output_grad = pow_backward_tensor(mode, ms_x, ms_exp)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True,
    )


@CPU_LEVEL0_ESSENTIAL
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "shape",
    [
        (),
        (1,),
        (2, 3),
        (2, 3, 4),
        (2, 2, 3, 4),
        (2, 2, 2, 3, 4),
        (2, 1, 2, 2, 3, 4),
        (1, 2, 1, 2, 2, 3, 4),
        (2, 1, 2, 1, 2, 2, 3, 4),
    ],
)
def test_pow_dimensions(mode, shape):
    """
    Feature: dimension coverage for pow operator.
    Description: test pow with 0D to 8D inputs.
    Expectation: results match PyTorch implementation.
    """
    set_ms_mode(mode)
    dtype = np.float32
    x_np = generate_positive_input(shape, dtype)
    exp_np = generate_exponent_input(shape, dtype)
    pt_x = torch.tensor(x_np, dtype=torch.float32)
    pt_exp = torch.tensor(exp_np, dtype=torch.float32)
    expect = torch.pow(pt_x, pt_exp)
    grad_np = generate_ones_grad(expect.shape, dtype)
    expect_grad = torch_pow_backward_input(pt_x, pt_exp, torch.tensor(grad_np))

    ms_x = ms.Tensor(x_np, dtype=ms.float32)
    ms_exp = ms.Tensor(exp_np, dtype=ms.float32)
    output = pow_forward_tensor(mode, ms_x, ms_exp)
    output_grad = pow_backward_tensor(mode, ms_x, ms_exp)
    allclose_nparray(
        expect.detach().numpy(),
        output.asnumpy(),
        equal_nan=True,
    )
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True,
    )


@CPU_LEVEL0_ESSENTIAL
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_pow_broadcast_forward(mode):
    """
    Feature: broadcast support for pow.
    Description: test pow with broadcast shapes.
    Expectation: results match PyTorch implementation.
    """
    set_ms_mode(mode)
    x_np = generate_positive_input((2, 3, 1), np.float32)
    exp_np = generate_exponent_input((1, 3, 4), np.float32)
    expect = torch.pow(torch.from_numpy(x_np), torch.from_numpy(exp_np))
    output = pow_forward_tensor(mode, ms.Tensor(x_np), ms.Tensor(exp_np))
    allclose_nparray(
        expect.detach().numpy(),
        output.asnumpy(),
        equal_nan=True,
    )


@CPU_LEVEL0_ESSENTIAL
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "special_type",
    ["inf", "nan", "zero", "large", "small"],
)
def test_pow_special_values_scalar_exponent(mode, special_type):
    """
    Feature: special value handling for pow operator.
    Description: test pow Tensor-Scalar with special values in base tensor.
    Expectation: results match PyTorch implementation.
    """
    set_ms_mode(mode)
    dtype = np.float32
    exponent = 3
    x_np = generate_special_input((2, 3, 4), dtype, special_type)
    pt_x = torch.tensor(x_np, dtype=torch.float32)
    expect = torch.pow(pt_x, exponent)

    output = pow_forward_scalar(mode, ms.Tensor(x_np), exponent)
    allclose_nparray(
        expect.detach().numpy(),
        output.asnumpy(),
        rtol=1e-6,
        atol=1e-6,
        equal_nan=True,
    )

    grad_np = generate_ones_grad(expect.shape, dtype)
    expect_grad = torch_pow_backward_input(
        pt_x,
        exponent,
        torch.tensor(grad_np),
    )
    output_grad = pow_backward_scalar(mode, ms.Tensor(x_np), exponent)
    ms_grad_np = output_grad.asnumpy()
    expect_grad_np = expect_grad.detach().numpy().astype(
        ms_grad_np.dtype,
        copy=False,
    )
    allclose_nparray(
        expect_grad_np,
        ms_grad_np,
        rtol=1e-6,
        atol=1e-6,
        equal_nan=True,
    )


@CPU_LEVEL0_ESSENTIAL
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_pow_empty_tensor(mode):
    """
    Feature: empty tensor support for pow operator.
    Description: test pow with empty tensor input.
    Expectation: results match PyTorch implementation.
    """
    set_ms_mode(mode)
    x_np = generate_positive_input((0, 3, 4), np.float32)
    exp_np = generate_exponent_input((0, 3, 4), np.float32)
    expect = torch.pow(torch.from_numpy(x_np), torch.from_numpy(exp_np))
    output = pow_forward_tensor(mode, ms.Tensor(x_np), ms.Tensor(exp_np))
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@CPU_LEVEL0_ESSENTIAL
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_pow_non_contiguous_scalar_exponent(mode):
    """
    Feature: non-contiguous input support for pow operator.
    Description: test pow Tensor-Scalar with non-contiguous tensor input.
    Expectation: results match PyTorch implementation.
    """
    set_ms_mode(mode)
    dtype = np.float32
    exponent = 3
    x = generate_positive_input((6, 6), dtype)
    x_non_contiguous = np.transpose(x, (1, 0))[:, ::2]
    assert not x_non_contiguous.flags.contiguous, "Input is still contiguous"

    pt_x = torch.tensor(x_non_contiguous, dtype=torch.float32)
    expect = torch.pow(pt_x, exponent)
    output = pow_forward_scalar(mode, ms.Tensor(x_non_contiguous), exponent)
    allclose_nparray(
        expect.detach().numpy(),
        output.asnumpy(),
        rtol=1e-6,
        atol=1e-6,
        equal_nan=True,
    )

    grad_np = generate_ones_grad(expect.shape, dtype)
    expect_grad = torch_pow_backward_input(
        pt_x,
        exponent,
        torch.tensor(grad_np),
    )
    output_grad = pow_backward_scalar(
        mode,
        ms.Tensor(x_non_contiguous),
        exponent,
    )
    ms_grad_np = output_grad.asnumpy()
    expect_grad_np = expect_grad.detach().numpy().astype(
        ms_grad_np.dtype,
        copy=False,
    )
    allclose_nparray(
        expect_grad_np,
        ms_grad_np,
        rtol=1e-6,
        atol=1e-6,
        equal_nan=True,
    )


@CPU_LEVEL1_ESSENTIAL
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_pow_vmap_scalar_exponent(mode, batch_size):
    """
    Feature: vmap support for pow operator.
    Description: test pow Tensor-Scalar with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    set_ms_mode(mode)
    exponent = 3
    x_np = generate_positive_input((batch_size, 2, 3, 4), np.float32)
    pt_x = torch.tensor(x_np, dtype=torch.float32)
    expect = torch.pow(pt_x, exponent)

    def pow_vmap_func(x):
        return mint.pow(x, exponent)

    vmap_pow = vmap(pow_vmap_func, in_axes=0)
    if mode == "KBK":
        vmap_pow = jit(vmap_pow, backend="ms_backend", jit_level="O0")
    output = vmap_pow(ms.Tensor(x_np))
    allclose_nparray(
        expect.detach().numpy(),
        output.asnumpy(),
        rtol=1e-6,
        atol=1e-6,
        equal_nan=True,
    )


@CPU_LEVEL0_ESSENTIAL
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_pow_empty_tensor_backward(mode):
    """
    Feature: empty tensor backward support for pow operator.
    Description: test pow Tensor-Tensor backward with empty tensor input.
    Expectation: gradients match PyTorch implementation.
    """
    set_ms_mode(mode)
    dtype = np.float32
    x_np = generate_positive_input((0, 3, 4), dtype)
    exp_np = generate_exponent_input((0, 3, 4), dtype)

    pt_x = torch.tensor(x_np, dtype=torch.float32)
    pt_exp = torch.tensor(exp_np, dtype=torch.float32)
    expect = torch.pow(pt_x, pt_exp)
    grad_np = generate_ones_grad(expect.shape, dtype)
    expect_grad = torch_pow_backward_input(pt_x, pt_exp, torch.tensor(grad_np))

    ms_x = ms.Tensor(x_np, dtype=ms.float32)
    ms_exp = ms.Tensor(exp_np, dtype=ms.float32)
    output = pow_forward_tensor(mode, ms_x, ms_exp)
    output_grad = pow_backward_tensor(mode, ms_x, ms_exp)

    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True,
    )


@CPU_LEVEL0_ESSENTIAL
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_pow_tensor_tensor_non_contiguous(mode):
    """
    Feature: non-contiguous input support for pow operator.
    Description: test pow Tensor-Tensor with non-contiguous tensor inputs.
    Expectation: results match PyTorch implementation.
    """
    set_ms_mode(mode)
    dtype = np.float32
    x = generate_positive_input((6, 6), dtype)
    exponent = generate_exponent_input((6, 6), dtype)
    x_non_contig = np.transpose(x, (1, 0))[:, ::2]
    exp_non_contig = np.transpose(exponent, (1, 0))[:, ::2]
    assert not x_non_contig.flags.contiguous, "Input is still contiguous"
    assert not exp_non_contig.flags.contiguous, "Exponent is still contiguous"

    pt_x = torch.tensor(x_non_contig, dtype=torch.float32)
    pt_exp = torch.tensor(exp_non_contig, dtype=torch.float32)
    expect = torch.pow(pt_x, pt_exp)
    grad_np = generate_ones_grad(expect.shape, dtype)
    expect_grad = torch_pow_backward_input(pt_x, pt_exp, torch.tensor(grad_np))

    ms_x = ms.Tensor(x_non_contig, dtype=ms.float32)
    ms_exp = ms.Tensor(exp_non_contig, dtype=ms.float32)
    output = pow_forward_tensor(mode, ms_x, ms_exp)
    output_grad = pow_backward_tensor(mode, ms_x, ms_exp)

    allclose_nparray(
        expect.detach().numpy(),
        output.asnumpy(),
        equal_nan=True,
    )
    allclose_nparray(
        expect_grad.detach().numpy(),
        output_grad.asnumpy(),
        equal_nan=True,
    )


@CPU_LEVEL1_ESSENTIAL
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("batch_size", [8, 16, 32, 64, 128])
def test_pow_tensor_tensor_vmap(mode, batch_size):
    """
    Feature: vmap support for pow operator.
    Description: test pow Tensor-Tensor with vmap for batch processing.
    Expectation: results match PyTorch implementation.
    """
    set_ms_mode(mode)
    dtype = np.float32
    x_np = generate_positive_input((batch_size, 2, 3, 4), dtype)
    exp_np = generate_exponent_input((batch_size, 2, 3, 4), dtype)

    pt_x = torch.tensor(x_np, dtype=torch.float32)
    pt_exp = torch.tensor(exp_np, dtype=torch.float32)
    expect = torch.pow(pt_x, pt_exp)

    def pow_vmap_func(x, exponent):
        return mint.pow(x, exponent)

    vmap_pow = vmap(pow_vmap_func, in_axes=(0, 0))
    if mode == "KBK":
        vmap_pow = jit(vmap_pow, backend="ms_backend", jit_level="O0")
    output = vmap_pow(ms.Tensor(x_np), ms.Tensor(exp_np))
    allclose_nparray(
        expect.detach().numpy(),
        output.asnumpy(),
        equal_nan=True,
    )

    def vmap_pow_sum(x, exponent):
        return vmap_pow(x, exponent).sum()

    grad_ms = ops.grad(vmap_pow_sum, (0,))(ms.Tensor(x_np), ms.Tensor(exp_np))
    expect_grad = torch_pow_backward_input(
        pt_x,
        pt_exp,
        torch.ones_like(expect),
    )
    allclose_nparray(
        expect_grad.detach().numpy(),
        grad_ms.asnumpy(),
        equal_nan=True,
    )

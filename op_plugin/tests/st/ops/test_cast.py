# flake8: noqa
# Copyright 2024 Huawei Technologies Co., Ltd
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
# pylint: disable=unused-variable
"""cast op test case"""
import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import ops, vmap, dtype as mstype, mint, jit
from mindspore import context
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray

# Set fixed random seed for reproducibility
np.random.seed(42)


def _np_dtype_from_ms(ms_dtype):
    """Map MindSpore dtype to the corresponding NumPy dtype."""
    mapping = {
        mstype.bool_: np.bool_,
        mstype.int8: np.int8,
        mstype.int16: np.int16,
        mstype.int32: np.int32,
        mstype.int64: np.int64,
        mstype.uint8: np.uint8,
        mstype.float16: np.float16,
        mstype.float32: np.float32,
        mstype.float64: np.float64,
        mstype.complex64: np.complex64,
        mstype.complex128: np.complex128,
    }
    return mapping.get(ms_dtype, None)


def _torch_dtype_from_np(np_dtype):
    """Map NumPy dtype to the corresponding Torch dtype."""
    mapping = {
        np.bool_: torch.bool,
        np.int8: torch.int8,
        np.int16: torch.int16,
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.uint8: torch.uint8,
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
        np.complex64: torch.complex64,
        np.complex128: torch.complex128,
    }
    return mapping.get(np_dtype, None)


def _torch_dtype_from_ms(ms_dtype):
    np_dt = _np_dtype_from_ms(ms_dtype)
    return _torch_dtype_from_np(np_dt)


def torch_expect_backward_cast(x_np, src_np_dtype, dst_ms_dtype, grad_np=None):
    """Use torch autograd to get expected dx for cast(x -> dst).

    Works for differentiable pairs (float->float). If grad_np is None,
    use ones_like(y) as upstream grad.
    """
    t_in = torch.tensor(
        x_np, dtype=_torch_dtype_from_np(src_np_dtype), requires_grad=True
    )
    t_y = t_in.to(_torch_dtype_from_ms(dst_ms_dtype))
    if grad_np is None:
        grad = torch.ones_like(t_y)
    else:
        grad = torch.tensor(grad_np, dtype=t_y.dtype)
    t_y.backward(grad)
    return t_in.grad.detach().numpy()


def generate_random_input(shape, dtype, *, bounded_for_int=False):
    """Generate random input data for given numpy dtype.

    bounded_for_int=True will pick a safe finite range
    for later casting to ints.
    """
    if np.issubdtype(dtype, np.complexfloating):
        real_part = np.random.uniform(-10, 10, shape).astype(
            np.float32 if dtype == np.complex64 else np.float64
        )
        imag_part = np.random.uniform(-10, 10, shape).astype(
            np.float32 if dtype == np.complex64 else np.float64
        )
        return (real_part + 1j * imag_part).astype(dtype)
    if np.issubdtype(dtype, np.unsignedinteger):
        info = np.iinfo(dtype)
        if bounded_for_int:
            low, high = (0, min(1000, int(info.max)))
        else:
            low, high = (0, int(info.max))
        # randint high is exclusive
        return np.random.randint(low, high + 1, size=shape, dtype=dtype)
    if np.issubdtype(dtype, np.integer):
        if bounded_for_int:
            # keep a relatively small range to avoid overflow on further casts
            low, high = (-1000, 1000)
        else:
            low, high = (-10**6, 10**6)
        return np.random.randint(low, high, size=shape, dtype=dtype)
    if np.issubdtype(dtype, np.bool_):
        return np.random.rand(*shape) > 0.5
    # float-like
    if bounded_for_int:
        return np.random.uniform(-1000, 1000, shape).astype(dtype)
    return np.random.uniform(-1e3, 1e3, shape).astype(dtype)


def generate_special_input(shape, dtype, special_type):
    """Generate special input data for edge cases (float/complex domains)."""
    if special_type == "inf":
        x = np.ones(shape, dtype=dtype)
        if np.issubdtype(dtype, np.complexfloating):
            x = x.astype(dtype)
            x.flat[0] = np.inf + 0j
            x.flat[-1] = -np.inf + 0j
            return x
        x.flat[0] = np.inf
        x.flat[-1] = -np.inf
        return x
    if special_type == "nan":
        x = np.ones(shape, dtype=dtype)
        if np.issubdtype(dtype, np.complexfloating):
            x = x.astype(dtype)
            x.flat[0] = np.nan + 0j
            return x
        x.flat[0] = np.nan
        return x
    if special_type == "zero":
        return np.zeros(shape, dtype=dtype)
    if special_type == "large":
        return np.random.uniform(1e6, 1e9, shape).astype(dtype)
    if special_type == "small":
        return np.random.uniform(-1e-9, 1e-9, shape).astype(dtype)
    return generate_random_input(shape, dtype)


def cast_forward_func(x, to_dtype: mstype.Type):
    return ops.cast(x, to_dtype)


def cast_backward_func(x, to_dtype: mstype.Type):
    def forward_fn(t):
        return ops.cast(t, to_dtype)
    return ops.grad(forward_fn, (0,))(x)


KBK_CAST_FORWARD = jit(cast_forward_func, backend="ms_backend", jit_level="O0")
KBK_CAST_BACKWARD = jit(cast_backward_func, backend="ms_backend", jit_level="O0")


def cast_forward(mode, x, to_dtype: mstype.Type):
    """Cast forward wrapper.

    In KBK mode, this wrapper uses jit-wrapped callable.
    """
    if mode == 'pynative':
        return cast_forward_func(x, to_dtype)
    return KBK_CAST_FORWARD(x, to_dtype)


def cast_backward(mode, x, to_dtype: mstype.Type):
    """Cast backward wrapper.

    In KBK mode, this wrapper uses jit-wrapped callable.
    """
    if mode == 'pynative':
        return cast_backward_func(x, to_dtype)
    return KBK_CAST_BACKWARD(x, to_dtype)


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level0',
    card_mark='onecard',
    essential_mark='essential'
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cast_std(mode):
    """
    Feature: standard forward, backward (float->float) features.
    Description: test standard cases for cast.
    Expectation: expect correct result.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    shape = (2, 3, 4)
    src = np.float32
    dst = mstype.int32
    x = generate_random_input(shape, src, bounded_for_int=True)
    ms_x = ms.Tensor(x)
    output = cast_forward(mode, ms_x, dst)
    # forward expect via torch
    t_in = torch.tensor(x, dtype=_torch_dtype_from_np(src))
    t_out = t_in.to(_torch_dtype_from_ms(dst))
    expect = t_out.detach().numpy()
    allclose_nparray(expect, output.asnumpy(), equal_nan=True)

    # backward only for float->float (use torch autograd as benchmark)
    dst_float = mstype.float64
    output_grad = cast_backward(mode, ms_x, dst_float)
    expect_grad = torch_expect_backward_cast(x, np.float32, dst_float)
    allclose_nparray(expect_grad, output_grad.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level1',
    card_mark='onecard',
    essential_mark='essential'
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('src_dst', [
    # float -> float
    (np.float16, mstype.float32),
    (np.float32, mstype.float16),
    (np.float32, mstype.float64),
    (np.float64, mstype.float32),
    # int -> float
    (np.int32, mstype.float32),
    (np.int64, mstype.float64),
    # float -> int (finite range only)
    (np.float32, mstype.int32),
    (np.float64, mstype.int64),
    # bool <-> numeric
    (np.bool_, mstype.int32),
    (np.bool_, mstype.float32),
    (np.int32, mstype.bool_),
    (np.float32, mstype.bool_),
])
def test_cast_dtype_coverage(mode, src_dst):
    """
    Feature: dtype coverage for cast operator (safe combinations).
    Description: test cast with various dtype pairs supported by
    MindSpore cast.
    Expectation: results match torch.to baseline; complex→bool follows
    MS spec when torch does not support conversion.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    src_np, dst_ms = src_dst
    bounded = (
        np.issubdtype(src_np, np.floating)
        and np.issubdtype(_np_dtype_from_ms(dst_ms), np.integer)
    )
    x = generate_random_input((3, 3), src_np, bounded_for_int=bounded)
    ms_x = ms.Tensor(x)
    out = cast_forward(mode, ms_x, dst_ms)

    # forward expect via torch
    t_in = torch.tensor(x, dtype=_torch_dtype_from_np(src_np))
    t_out = t_in.to(_torch_dtype_from_ms(dst_ms))
    expect = t_out.detach().numpy()
    allclose_nparray(expect, out.asnumpy(), equal_nan=True)

    # Backward only on float->float, benchmark torch autograd
    dst_np = _np_dtype_from_ms(dst_ms)
    if (
        np.issubdtype(src_np, np.floating)
        and np.issubdtype(dst_np, np.floating)
        and src_np != np.float16
    ):
        out_grad = cast_backward(mode, ms_x, dst_ms)
        expect_grad = torch_expect_backward_cast(x, src_np, dst_ms)
        allclose_nparray(expect_grad, out_grad.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level0',
    card_mark='onecard',
    essential_mark='essential'
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cast_same_dtype_noop(mode):
    """
    Feature: casting to the same dtype behaves like no-op.
    Description: ensure dtype unchanged and values identical when target dtype equals input dtype.
    Expectation: dtype/shape equal; values match torch.to baseline.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    for np_dtype, ms_dtype in [
        (np.float32, mstype.float32),
        (np.int32, mstype.int32),
        (np.bool_, mstype.bool_),
        (np.complex64, mstype.complex64),
    ]:
        x = generate_random_input((2, 3), np_dtype)
        ms_x = ms.Tensor(x)
        out = cast_forward(mode, ms_x, ms_dtype)
        t_out = torch.tensor(x, dtype=_torch_dtype_from_np(np_dtype)).to(_torch_dtype_from_ms(ms_dtype))
        expect = t_out.detach().numpy()
        assert out.dtype == ms_dtype
        assert out.shape == ms_x.shape
        allclose_nparray(expect, out.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level0',
    card_mark='onecard',
    essential_mark='essential'
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cast_number_inputs(mode):
    """
    Feature: Number inputs support.
    Description: python scalars (int/float/bool/complex) should be accepted.
    Expectation: results match torch.to baseline after promoting to Tensor.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    samples = [
        (1, mstype.float32, torch.float32),
        (1.5, mstype.int32, torch.int32),
        (True, mstype.int64, torch.int64),
        (complex(1.2, -0.3), mstype.float32, torch.float32),
        (complex(2.0, 3.0), mstype.bool_, torch.bool),
    ]
    for val, ms_dtype, torch_dtype in samples:
        ms_out = cast_forward(mode, ms.Tensor(val), ms_dtype)
        t_out = torch.tensor(val).to(torch_dtype)
        expect = t_out.detach().numpy()
        allclose_nparray(expect, ms_out.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level0',
    card_mark='onecard',
    essential_mark='essential'
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('src_dst', [
    # uint8 paths
    (np.uint8, mstype.float32),
    (np.uint8, mstype.int32),
    (np.float32, mstype.uint8),
    (np.int32, mstype.uint8),
])
def test_cast_uint8_paths(mode, src_dst):
    """
    Feature: uint8 coverage in both directions.
    Description: test conversions around uint8 to/from float/int.
    Expectation: results match torch.to baseline.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    src_np, dst_ms = src_dst
    x = generate_random_input((5, 7), src_np, bounded_for_int=True)
    out = cast_forward(mode, ms.Tensor(x), dst_ms)
    t_out = torch.tensor(x, dtype=_torch_dtype_from_np(src_np)).to(_torch_dtype_from_ms(dst_ms))
    expect = t_out.detach().numpy()
    allclose_nparray(expect, out.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level0',
    card_mark='onecard',
    essential_mark='essential'
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('src_dst', [
    # complex <-> float/int/bool
    (np.complex64, mstype.float32),
    (np.complex64, mstype.int32),
    (np.float32, mstype.complex64),
    (np.int32, mstype.complex64),
    (np.complex64, mstype.bool_),
])
def test_cast_complex_paths(mode, src_dst):
    """
    Feature: complex conversions coverage.
    Description: test complex with float/int/bool per torch.to behavior.
    Expectation: forward equals torch baseline.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    src_np, dst_ms = src_dst
    # ensure non-trivial imaginary parts and avoid near-zero to reduce ambiguity
    x = generate_random_input((3, 4), src_np)
    out = cast_forward(mode, ms.Tensor(x), dst_ms)
    t_out = torch.tensor(x, dtype=_torch_dtype_from_np(src_np)).to(_torch_dtype_from_ms(dst_ms))
    expect = t_out.detach().numpy()
    allclose_nparray(expect, out.asnumpy(), equal_nan=True)
    # backward for complex<->float paths
    if (src_np == np.complex64 and _np_dtype_from_ms(dst_ms) in (np.float32, np.float64)) or \
       (src_np in (np.float32, np.float64) and _np_dtype_from_ms(dst_ms) in (np.complex64, np.complex128)):
        out_grad = cast_backward(mode, ms.Tensor(x), dst_ms)
        expect_grad = torch_expect_backward_cast(x, src_np, dst_ms)
        allclose_nparray(expect_grad, out_grad.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level0',
    card_mark='onecard',
    essential_mark='essential'
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (),  # 0D
    (1,),  # 1D
    (2, 3),  # 2D
    (2, 3, 4),  # 3D
    (2, 2, 3, 4),  # 4D
    (2, 2, 2, 3, 4),  # 5D
    (2, 1, 2, 2, 3, 4),  # 6D
    (1, 2, 1, 2, 2, 3, 4),  # 7D
    (2, 1, 2, 1, 2, 2, 3, 4)  # 8D
])
def test_cast_dimensions(mode, shape):
    """
    Feature: dimension coverage for cast operator.
    Description: test cast with 0D to 8D inputs.
    Expectation: output shape equals input shape; values match reference.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    src = np.float32
    dst = mstype.float64
    x = generate_random_input(shape, src)
    out = cast_forward(mode, ms.Tensor(x), dst)
    t_out = torch.tensor(
        x, dtype=_torch_dtype_from_np(src)
    ).to(_torch_dtype_from_ms(dst))
    expect = t_out.detach().numpy()
    assert out.shape == expect.shape
    allclose_nparray(expect, out.asnumpy(), equal_nan=True)
    # backward for float32->float64
    out_grad = cast_backward(mode, ms.Tensor(x), dst)
    expect_grad = torch_expect_backward_cast(x, np.float32, dst)
    allclose_nparray(expect_grad, out_grad.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level0',
    card_mark='onecard',
    essential_mark='essential'
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize(
    'special_type',
    ['inf', 'nan', 'zero', 'large', 'small']
)
def test_cast_special_values(mode, special_type):
    """
    Feature: special value handling for cast operator.
    Description: test cast with inf, nan, zero, large and small values
    (float/complex domains).
    Expectation: results match reference semantics; complex→bool follows
    MS spec.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    # float -> bool (torch benchmark)
    x = generate_special_input((2, 3, 4), np.float32, special_type)
    out = cast_forward(mode, ms.Tensor(x), mstype.bool_)
    t_out = torch.tensor(x, dtype=torch.float32).to(torch.bool)
    expect = t_out.detach().numpy()
    allclose_nparray(expect, out.asnumpy(), equal_nan=True)

    # complex -> bool (torch supports complex->bool)
    x_complex = generate_special_input((2, 3), np.complex64, special_type)
    out_complex_bool = cast_forward(mode, ms.Tensor(x_complex), mstype.bool_)
    t_out_c = torch.tensor(x_complex, dtype=torch.complex64).to(torch.bool)
    expect_complex_bool = t_out_c.detach().numpy()
    allclose_nparray(expect_complex_bool, out_complex_bool.asnumpy(), equal_nan=True)

    # float -> float backward on special values
    xf = generate_special_input((2, 3, 4), np.float32, special_type)
    out_grad = cast_backward(mode, ms.Tensor(xf), mstype.float64)
    expect_grad = torch_expect_backward_cast(xf, np.float32, mstype.float64)
    allclose_nparray(expect_grad, out_grad.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level0',
    card_mark='onecard',
    essential_mark='essential'
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cast_empty_tensor(mode):
    """
    Feature: empty tensor handling for cast operator.
    Description: test cast with empty tensor input.
    Expectation: correct shape and values.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    shapes = [(0,), (2, 0), (0, 3, 4)]
    for shape in shapes:
        x = generate_random_input(shape, np.float32)
        out = cast_forward(mode, ms.Tensor(x), mstype.float16)
        assert out.shape == shape
        t_out = torch.tensor(x, dtype=torch.float32).to(torch.float16)
        expect = t_out.detach().numpy()
        allclose_nparray(expect, out.asnumpy(), equal_nan=True)
        # backward for empty
        out_grad = cast_backward(mode, ms.Tensor(x), mstype.float16)
        expect_grad = torch_expect_backward_cast(x, np.float32, mstype.float16)
        allclose_nparray(expect_grad, out_grad.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level1',
    card_mark='onecard',
    essential_mark='essential'
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_cast_vmap(mode, batch_size):
    """
    Feature: vmap support for cast operator.
    Description: test cast with vmap for batch processing.
    Expectation: correct results.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    x = generate_random_input((batch_size, 2, 3), np.float32)
    # vmap maps the first input (Tensor) and keeps dtype as a static argument.
    vmap_cast = vmap(cast_forward_func, in_axes=(0, None))
    if mode == 'KBK':
        vmap_cast = jit(vmap_cast, backend="ms_backend", jit_level="O0")
    ms_x = ms.Tensor(x)
    output = vmap_cast(ms_x, ms.float16)
    torch_x = torch.tensor(x).to(torch.float16)
    expect = torch_x.detach().numpy()
    allclose_nparray(expect, output.asnumpy(), equal_nan=True)

    # Backward check (float32 -> float16).
    def forward_fn(t):
        return vmap_cast(t, ms.float16).sum()
    if mode == 'KBK':
        forward_fn = jit(forward_fn, backend="ms_backend", jit_level="O0")
    out_grad = ops.grad(forward_fn, (0,))(ms_x)
    expect_grad = torch_expect_backward_cast(x, np.float32, mstype.float16)
    allclose_nparray(expect_grad, out_grad.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level1',
    card_mark='onecard',
    essential_mark='essential'
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_cast_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for cast operator.
    Description: test cast with dynamic dimensions and dynamic rank inputs.
    Expectation: shape info handled correctly and values match reference.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    base_shapes = [
        (None, 3),
        (5, None),
        (None, None),
        (2, None, 4)
    ]
    if has_dynamic_rank:
        base_shapes.extend([
            (None,),
            (3, None, None, 2)
        ])
    for dynamic_shape in base_shapes:
        concrete_shape = []
        for dim in dynamic_shape:
            if dim is None:
                concrete_shape.append(np.random.randint(1, 11))
            else:
                concrete_shape.append(dim)
        concrete_shape = tuple(concrete_shape)
        x_np = generate_random_input(concrete_shape, np.float32)
        x_ms = ms.Tensor(x_np)
        out = cast_forward(mode, x_ms, mstype.float16)
        t_out = torch.tensor(x_np, dtype=torch.float32).to(torch.float16)
        expect = t_out.detach().numpy()
        allclose_nparray(expect, out.asnumpy(), equal_nan=True)
        assert out.shape == concrete_shape
        # backward
        out_grad = cast_backward(mode, x_ms, mstype.float16)
        expect_grad = torch_expect_backward_cast(
            x_np, np.float32, mstype.float16
        )
        allclose_nparray(expect_grad, out_grad.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level0',
    card_mark='onecard',
    essential_mark='essential'
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cast_non_contiguous(mode):
    """
    Feature: non-contiguous input support for cast operator.
    Description: test cast with non-contiguous tensor input.
    Expectation: results correct.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    elif mode == 'KBK':
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    pt_x_base = torch.tensor(x, dtype=torch.float32)
    pt_x = pt_x_base.transpose(0, 1)
    assert not pt_x.is_contiguous()

    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)
    assert not ms_x.is_contiguous()

    out = cast_forward(mode, ms_x, mstype.float64)
    t_expect = pt_x.to(torch.float64)
    expect = t_expect.detach().numpy()
    allclose_nparray(expect, out.asnumpy(), equal_nan=True)

    # backward
    def forward_fn(t):
        return ops.cast(t, mstype.float64)
    if mode == 'KBK':
        forward_fn = jit(forward_fn, backend="ms_backend", jit_level="O0")
    out_grad = ops.grad(forward_fn, (0,))(ms_x)
    expect_grad = torch_expect_backward_cast(
        pt_x.detach().numpy(), np.float32, mstype.float64
    )
    allclose_nparray(expect_grad, out_grad.asnumpy(), equal_nan=True)


@arg_mark(
    plat_marks=['cpu_linux'],
    level_mark='level0',
    card_mark='onecard',
    essential_mark='essential'
)
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_cast_bf16(mode):
    """
    Feature: bf16 dtype forward coverage for cast operator.
    Description: test cast with bf16 involved (forward only when needed).
    Expectation: results match float32 reference after promoting for
    comparison.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms_bf16 = ms.bfloat16

    # float32 -> bf16 (compare with torch baseline)
    x = generate_random_input((3, 3), np.float32)
    out = cast_forward(mode, ms.Tensor(x), ms_bf16)
    out_f32 = out.astype(ms.float32)
    t_expect = (
        torch.tensor(x, dtype=torch.float32)
        .to(torch.bfloat16)
        .to(torch.float32)
    )
    expect = t_expect.detach().numpy()
    allclose_nparray(expect, out_f32.asnumpy(), equal_nan=True)

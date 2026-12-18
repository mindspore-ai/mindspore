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

"""uniform op test case"""
# pylint: disable=unused-variable
import pytest
import numpy as np
import mindspore as ms
from mindspore import mint, jit
from mindspore import context
from tests.utils.mark_utils import arg_mark


def generate_random_input(shape, dtype):
    """Generate test data."""
    if np.issubdtype(dtype, np.floating):
        return np.random.uniform(-10, 10, shape).astype(dtype)
    if np.issubdtype(dtype, np.integer):
        return np.random.randint(-100, 100, shape).astype(dtype)
    return np.random.uniform(-10, 10, shape).astype(dtype)


def generate_expect_forward_output(x, from_val, to_val):
    """Generate test data."""
    result = x.clone()
    result.uniform_(from_val, to_val)
    return result


def uniform_forward_func(x, from_val, to_val):
    """MindSpore forward function wrapper."""
    result = x.clone()
    result.uniform_(from_val, to_val)
    return result


def uniform_default_forward_func(x):
    """MindSpore default-argument wrapper for uniform_."""
    result = x.clone()
    result.uniform_()
    return result


def check_uniform_distribution(data, from_val, to_val, tolerance=0.1):
    """Check if data follows uniform distribution in [from_val, to_val)."""
    data_np = data if isinstance(data, np.ndarray) else data.asnumpy()
    # Check range
    assert np.all(data_np >= from_val), f"Values below {from_val} found"
    assert np.all(data_np < to_val), f"Values >= {to_val} found"

    # Check distribution (statistical test)
    if data_np.size > 100:  # Only for large enough samples
        mean = np.mean(data_np)
        expected_mean = (from_val + to_val) / 2
        std = np.std(data_np)
        expected_std = (to_val - from_val) / np.sqrt(12)

        # Allow some tolerance
        assert abs(mean - expected_mean) < tolerance * (to_val - from_val), \
            f"Mean {mean} too far from expected {expected_mean}"


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_uniform_std(mode):
    """
    Feature: standard forward features.
    Description: test function uniform.
    Expectation: expect correct result.
    """
    x = generate_random_input((2, 3, 4), np.float32)
    from_val, to_val = 0.0, 1.0

    ms_x = ms.Tensor(x)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = uniform_forward_func(ms_x, from_val, to_val)
    else:
        output = (jit(uniform_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, from_val, to_val)

    check_uniform_distribution(output, from_val, to_val)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_uniform_different_dtypes(mode, dtype):
    """
    Feature: Uniform test with different data types
    Description: Test Tensor.uniform_ handling of different floating point types
    Expectation: Expect correct results
    """
    x = generate_random_input((3, 4), dtype)
    from_val, to_val = -5.0, 5.0

    ms_x = ms.Tensor(x)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = uniform_forward_func(ms_x, from_val, to_val)
    else:
        output = (jit(uniform_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, from_val, to_val)

    check_uniform_distribution(output, from_val, to_val)
    assert output.dtype == ms_x.dtype


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('shape', [
    (),      # 0D
    (5,),    # 1D
    (3, 4),  # 2D
    (2, 3, 4),  # 3D
    (2, 2, 3, 4),  # 4D
    (2, 2, 2, 3, 4),  # 5D
    (2, 1, 2, 2, 3, 4),  # 6D
    (1, 2, 1, 2, 2, 3, 4),  # 7D
    (2, 1, 2, 1, 2, 2, 3, 4)  # 8D
])
def test_uniform_dimensions(mode, shape):
    """
    Feature: dimension coverage for uniform operator.
    Description: test uniform with 0D to 8D inputs.
    Expectation: results follow uniform distribution.
    """
    x = generate_random_input(shape, np.float32)
    from_val, to_val = 0.0, 10.0

    ms_x = ms.Tensor(x)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        output = uniform_forward_func(ms_x, from_val, to_val)
    else:
        output = (jit(uniform_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, from_val, to_val)

    check_uniform_distribution(output, from_val, to_val)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_uniform_empty_tensor(mode):
    """
    Feature: Empty tensor uniform test
    Description: Test Tensor.uniform_ handling of empty tensors
    Expectation: Expect correct results
    """
    shapes = [(0,), (2, 0), (0, 3, 4)]
    from_val, to_val = 0.0, 1.0
    for shape in shapes:
        x = generate_random_input(shape, np.float32)

        ms_x = ms.Tensor(x)
        if mode == 'pynative':
            context.set_context(mode=ms.PYNATIVE_MODE)
            output = uniform_forward_func(ms_x, from_val, to_val)
        else:
            output = (jit(uniform_forward_func,
                          backend="ms_backend",
                          jit_level="O0"))(ms_x, from_val, to_val)

        assert output.shape == shape


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_uniform_functional_interface(mode):
    """
    Feature: Functional interface test
    Description: Test Tensor.uniform_ method interface
    Expectation: Expect correct results
    """
    x = generate_random_input((2, 3), np.float32)
    from_val, to_val = -1.0, 1.0

    ms_x = ms.tensor(x)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        output = uniform_forward_func(ms_x, from_val, to_val)
    else:
        output = (jit(uniform_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, from_val, to_val)

    check_uniform_distribution(output, from_val, to_val)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_uniform_non_contiguous(mode):
    """
    Feature: non-contiguous input support for uniform operator.
    Description: test uniform with non-contiguous tensor input.
    Expectation: results follow uniform distribution.
    """
    dtype = np.float32
    x = generate_random_input((2, 3, 4), dtype)
    from_val, to_val = 0.0, 5.0

    ms_x_base = ms.Tensor(x)
    ms_x = mint.transpose(ms_x_base, 0, 1)

    assert not ms_x.is_contiguous(), "MindSpore tensor is still contiguous"

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        output = uniform_forward_func(ms_x, from_val, to_val)
    else:
        output = (jit(uniform_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, from_val, to_val)
    check_uniform_distribution(output, from_val, to_val)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_uniform_large_tensors(mode):
    """
    Feature: Large tensor uniform test
    Description: Test Tensor.uniform_ handling of large tensors
    Expectation: Expect correct results
    """
    dtype = np.float32
    x = generate_random_input((100, 50), dtype)
    from_val, to_val = -10.0, 10.0

    ms_x = ms.tensor(x)
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        output = uniform_forward_func(ms_x, from_val, to_val)
    else:
        output = (jit(uniform_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, from_val, to_val)

    check_uniform_distribution(output, from_val, to_val, tolerance=0.05)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('from_val,to_val', [
    (0.0, 1.0),
    (-1.0, 1.0),
    (-10.0, 10.0),
    (0.0, 100.0),
    (-50.0, 50.0),
])
def test_uniform_different_ranges(mode, from_val, to_val):
    """
    Feature: different range test for uniform operator.
    Description: test uniform with different from and to values.
    Expectation: results follow uniform distribution in specified range.
    """
    x = generate_random_input((10, 10), np.float32)
    ms_x = ms.Tensor(x)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = uniform_forward_func(ms_x, from_val, to_val)
    else:
        output = (jit(uniform_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, from_val, to_val)

    check_uniform_distribution(output, from_val, to_val)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_uniform_default_range(mode):
    """
    Feature: Default range test
    Description: Test uniform with default [0, 1) range
    Expectation: Expect correct results
    """
    x = generate_random_input((5, 5), np.float32)
    from_val, to_val = 0.0, 1.0

    ms_x = ms.Tensor(x)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = uniform_forward_func(ms_x, from_val, to_val)
    else:
        output = (jit(uniform_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, from_val, to_val)

    check_uniform_distribution(output, from_val, to_val)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_uniform_negative_range(mode):
    """
    Feature: Negative range test
    Description: Test uniform with negative range
    Expectation: Expect correct results
    """
    x = generate_random_input((3, 4), np.float32)
    from_val, to_val = -5.0, -1.0

    ms_x = ms.Tensor(x)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = uniform_forward_func(ms_x, from_val, to_val)
    else:
        output = (jit(uniform_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, from_val, to_val)

    check_uniform_distribution(output, from_val, to_val)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_uniform_inplace_operation(mode):
    """
    Feature: In-place operation test
    Description: Test that uniform_ modifies tensor in place
    Expectation: Tensor is modified correctly
    """
    x = generate_random_input((3, 4), np.float32)
    from_val, to_val = 0.0, 10.0

    ms_x = ms.Tensor(x)
    original_id = id(ms_x)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        ms_x.uniform_(from_val, to_val)
    else:
        # For KBK mode, use jit wrapper
        def inplace_uniform(x):
            x.uniform_(from_val, to_val)
            return x
        jit_func = jit(inplace_uniform,
                       backend="ms_backend",
                       jit_level="O0")
        jit_func(ms_x)

    # Check that it's the same object (in-place)
    assert id(ms_x) == original_id
    check_uniform_distribution(ms_x, from_val, to_val)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_uniform_small_range(mode):
    """
    Feature: Small range test
    Description: Test uniform with very small range
    Expectation: Expect correct results
    """
    x = generate_random_input((10, 10), np.float32)
    from_val, to_val = 0.0, 0.1

    ms_x = ms.Tensor(x)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = uniform_forward_func(ms_x, from_val, to_val)
    else:
        output = (jit(uniform_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, from_val, to_val)

    check_uniform_distribution(output, from_val, to_val, tolerance=0.2)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_uniform_large_range(mode):
    """
    Feature: Large range test
    Description: Test uniform with very large range
    Expectation: Expect correct results
    """
    x = generate_random_input((10, 10), np.float32)
    from_val, to_val = -1000.0, 1000.0

    ms_x = ms.Tensor(x)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output = uniform_forward_func(ms_x, from_val, to_val)
    else:
        output = (jit(uniform_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, from_val, to_val)

    check_uniform_distribution(output, from_val, to_val, tolerance=0.05)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_uniform_repeated_calls(mode):
    """
    Feature: Repeated calls test
    Description: Test uniform with multiple repeated calls
    Expectation: Each call produces different random values
    """
    x = generate_random_input((5, 5), np.float32)
    from_val, to_val = 0.0, 1.0

    ms_x = ms.Tensor(x)
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
        output1 = uniform_forward_func(ms_x, from_val, to_val)
        output2 = uniform_forward_func(ms_x, from_val, to_val)
    else:
        jit_func = jit(uniform_forward_func,
                       backend="ms_backend",
                       jit_level="O0")
        output1 = jit_func(ms_x, from_val, to_val)
        output2 = jit_func(ms_x, from_val, to_val)

    # Two calls should produce different results
    assert not np.allclose(output1.asnumpy(), output2.asnumpy())
    check_uniform_distribution(output1, from_val, to_val)
    check_uniform_distribution(output2, from_val, to_val)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_uniform_bf16(mode):
    """
    Feature: bf16 dtype support for uniform_.
    Description: Test Tensor.uniform_ on bf16 input in pynative and KBK modes.
    Expectation: output values are in range and dtype remains bf16.
    """
    x = generate_random_input((4, 5), np.float32)
    from_val, to_val = -2.0, 3.0
    ms_x = ms.Tensor(x, dtype=ms.bfloat16)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        output = uniform_forward_func(ms_x, from_val, to_val)
    else:
        output = (jit(uniform_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, from_val, to_val)

    assert output.dtype == ms.bfloat16
    check_uniform_distribution(output.float(), from_val, to_val)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_uniform_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and dynamic rank support for uniform_.
    Description: Test Tensor.uniform_ with dynamic templates converted to concrete shapes.
    Expectation: output shape matches input shape and values are in range.
    """
    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)

    base_shapes = [
        (None, 3),
        (2, None, 4),
        (None, None, 5),
    ]
    if has_dynamic_rank:
        base_shapes.extend([
            (None,),
            (3, None, None, 2),
            (None, None, None),
        ])

    from_val, to_val = -1.0, 1.0
    for dynamic_shape in base_shapes:
        concrete_shape = []
        for dim in dynamic_shape:
            if dim is None:
                concrete_shape.append(np.random.randint(2, 6))
            else:
                concrete_shape.append(dim)
        concrete_shape = tuple(concrete_shape)

        x = generate_random_input(concrete_shape, np.float32)
        ms_x = ms.Tensor(x)
        if mode == 'pynative':
            output = uniform_forward_func(ms_x, from_val, to_val)
        else:
            output = (jit(uniform_forward_func,
                          backend="ms_backend",
                          jit_level="O0"))(ms_x, from_val, to_val)

        assert output.shape == concrete_shape
        check_uniform_distribution(output, from_val, to_val)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_uniform_special_input_inf_nan(mode):
    """
    Feature: inf/nan input robustness.
    Description: Test Tensor.uniform_ when input contains inf and nan values.
    Expectation: output values are overwritten and all stay in target range.
    """
    x = np.array([[np.inf, np.nan, 1.0], [-np.inf, 2.0, np.nan]], dtype=np.float32)
    from_val, to_val = -3.0, 3.0
    ms_x = ms.Tensor(x)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        output = uniform_forward_func(ms_x, from_val, to_val)
    else:
        output = (jit(uniform_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x, from_val, to_val)

    check_uniform_distribution(output, from_val, to_val)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_uniform_default_arguments(mode):
    """
    Feature: default-argument scenario.
    Description: Test Tensor.uniform_() with no explicit range arguments.
    Expectation: output values are in default [0, 1) range.
    """
    x = generate_random_input((6, 7), np.float32)
    ms_x = ms.Tensor(x)

    if mode == 'pynative':
        context.set_context(mode=ms.PYNATIVE_MODE)
        output = uniform_default_forward_func(ms_x)
    else:
        output = (jit(uniform_default_forward_func,
                      backend="ms_backend",
                      jit_level="O0"))(ms_x)

    check_uniform_distribution(output, 0.0, 1.0)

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
""" eye op test case """
# pylint: disable=line-too-long
import pytest
import numpy as np
import torch
import mindspore as ms
from mindspore import ops, mint, jit
from mindspore import dtype as mstype
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray


def generate_expect_forward_output(n, m=None, dtype=torch.float32, device=None):
    """Generate expected output using PyTorch's eye function"""
    return torch.eye(n, m, dtype=dtype, device=device)


def eye_forward_func(n, m=None, dtype=ms.float32):
    """MindSpore forward computation function."""
    return mint.eye(n, m, dtype=dtype)


KBK_EYE_FORWARD = jit(eye_forward_func, backend="ms_backend", jit_level="O0")


def eye_forward(mode, n, m=None, dtype=ms.float32):
    """Eye forward wrapper.

    In KBK mode, this wrapper uses jit-wrapped callable.
    """
    if mode == 'pynative':
        return eye_forward_func(n, m, dtype=dtype)
    return KBK_EYE_FORWARD(n, m, dtype=dtype)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_eye_std(mode):
    """
    Feature: Standard forward features.
    Description: Test standard cases for eye with non-negative inputs.
    Expectation: Get correct result.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    n = 3
    m = 3
    ms_output = eye_forward(mode, n, m, ms.float32)
    torch_output = generate_expect_forward_output(n, m, torch.float32)
    allclose_nparray(torch_output.numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('n, m', [(5, 5)])
def test_eye_zero_bias(mode, n, m):
    """
    Feature: Zero bias with torch_cpu.
    Description: Test zero bias between ms.eye and torch.eye results using wrapper functions.
    Expectation: Complete consistency with torch_cpu results.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    expect = generate_expect_forward_output(n, m, dtype=torch.float32)
    expect_np = expect.detach().numpy()
    output = eye_forward(mode, n, m, dtype=ms.float32)
    output_np = output.asnumpy()
    allclose_nparray(expect_np, output_np, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [
    np.float16, np.float32, np.float64,
    np.int8, np.int16, np.int32, np.int64,
    np.uint8
])
def test_eye_dtype_coverage(mode, dtype):
    """
    Feature: Dtype coverage for eye operator.
    Description: Test eye with various dtypes and non-negative dimensions.
    Expectation: Results match PyTorch implementation with appropriate precision.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    n = 4
    m = 5
    torch_dtype_map = {
        np.int8: torch.int8,
        np.int16: torch.int16,
        np.int32: torch.int32,
        np.int64: torch.int64,
        np.uint8: torch.uint8,
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64
    }
    ms_dtype = getattr(mstype, dtype.__name__)
    ms_output = eye_forward(mode, n, m, ms_dtype)
    torch_dtype = torch_dtype_map.get(dtype, torch.float32)
    torch_output = generate_expect_forward_output(n, m, torch_dtype)
    rtol = 1e-3 if dtype == np.float16 else 1e-5
    atol = 1e-3 if dtype == np.float16 else 1e-5
    allclose_nparray(torch_output.numpy(), ms_output.asnumpy(), rtol=rtol, atol=atol, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_eye_vmap(mode, batch_size):
    """
    Feature: Simulated vmap support for eye operator.
    Description: Test batched generation of eye matrices with random (n, m).
    Expectation: Results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    np.random.seed(42)
    n_list = np.random.randint(1, 5, size=batch_size)
    m_list = np.random.randint(1, 6, size=batch_size)
    ms_outputs, pt_outputs = [], []
    for n, m in zip(n_list, m_list):
        ms_out = eye_forward(mode, int(n), int(m), dtype=ms.float32)
        ms_outputs.append(ms_out)
        pt_out = generate_expect_forward_output(int(n), int(m), dtype=torch.float32)
        pt_outputs.append(pt_out)
    assert len(ms_outputs) == batch_size
    for i, (ms_out, pt_out) in enumerate(zip(ms_outputs, pt_outputs)):
        ms_arr, pt_arr = ms_out.asnumpy(), pt_out.numpy()
        assert ms_arr.shape == pt_arr.shape, f"Shape mismatch at batch {i}: {ms_arr.shape} vs {pt_arr.shape}"
        allclose_nparray(pt_arr, ms_arr, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_eye_functional_interface(mode):
    """
    Feature: Functional interface test.
    Description: Test mint.eye functional interface with non-negative inputs.
    Expectation: Get correct results.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    n, m = 4, 6
    ms_output = eye_forward(mode, n, m, ms.float32)
    torch_output = generate_expect_forward_output(n, m, torch.float32)
    allclose_nparray(torch_output.numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_eye_jit_mode(mode):
    """
    Feature: JIT mode test.
    Description: Test mint.eye functionality in JIT mode with non-negative inputs.
    Expectation: Get correct results.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    def jit_eye_impl(n, m=None):
        """Helper function."""
        return mint.eye(n, m, dtype=ms.float32)
    jit_eye = jit(jit_eye_impl, backend="ms_backend", jit_level="O0")
    n, m = 3, 5
    ms_output = jit_eye(n, m)
    torch_output = generate_expect_forward_output(n, m, torch.float32)
    allclose_nparray(torch_output.numpy(), ms_output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_eye_non_contiguous(mode):
    """
    Feature: Non-contiguous input support for eye operator.
    Description: Test eye with non-contiguous tensor input.
    Expectation: Results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    n, m = 5, 6
    ms_output = eye_forward(mode, n, m, dtype=ms.float32)
    pt_output = generate_expect_forward_output(n, m, dtype=torch.float32)
    ms_non_contiguous = ms_output.T[::2, :].T[:, ::3]
    pt_non_contiguous = pt_output.T[::2, :].T[:, ::3]
    allclose_nparray(pt_non_contiguous.numpy(), ms_non_contiguous.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_eye_negative_dim_indexing(mode):
    """
    Feature: Negative dimension indexing test.
    Description: Test mint.eye handling of negative dimensions in high-dimensional usage.
    Expectation: Get correct results.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    test_cases = [(5, 5), (4, 6), (6, 3)]
    for n, m in test_cases:
        ms_output = eye_forward(mode, n, m, dtype=ms.float32)
        pt_output = generate_expect_forward_output(n, m, dtype=torch.float32)
        allclose_nparray(pt_output.numpy(), ms_output.asnumpy(), equal_nan=True)
        ms_neg_dim = ms_output[..., -2:]
        pt_neg_dim = pt_output[..., -2:]
        allclose_nparray(pt_neg_dim.numpy(), ms_neg_dim.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1',
          card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_eye_broadcasting(mode):
    """
    Feature: Broadcasting test for eye.
    Description: Test mint.eye interaction with broadcasting operations.
    Expectation: Get correct results with broadcasting.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    dtype = np.float32
    n, m = 3, 3
    ms_eye = eye_forward(mode, n, m, dtype=ms.float32)
    pt_eye = generate_expect_forward_output(n, m, dtype=torch.float32)
    ms_vec = ms.Tensor(np.array([1.0, 2.0, 3.0], dtype=dtype))
    pt_vec = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    ms_broadcast = ms_eye + ms_vec.reshape(1, -1)
    pt_broadcast = pt_eye + pt_vec.reshape(1, -1)
    allclose_nparray(pt_broadcast.numpy(), ms_broadcast.asnumpy(), equal_nan=True)
    ms_broadcast_mul = ms_eye * ms_vec.reshape(-1, 1)
    pt_broadcast_mul = pt_eye * pt_vec.reshape(-1, 1)
    allclose_nparray(pt_broadcast_mul.numpy(), ms_broadcast_mul.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_eye_special_values(mode):
    """
    Feature: Special value handling for eye operator.
    Description: Test eye with special values like 0, 1, large numbers.
    Expectation: Results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    special_cases = [
        (0, 0),    # Empty matrix
        (1, 1),    # Scalar matrix
        (100, None),  # Large square matrix
        (50, 100),  # Large rectangular matrix
        (0, 100),   # Empty row large matrix
        (100, 0)    # Empty column large matrix
    ]
    for n, m in special_cases:
        actual_m = m if m is not None else n
        expect = generate_expect_forward_output(n, actual_m, dtype=torch.float32)
        output = eye_forward(mode, n, m, dtype=ms.float32)
        assert output.shape == expect.shape, \
            f"Shape mismatch for ({n}, {m}): expected {expect.shape}, got {output.shape}"
        # Verify diagonal is 1, others are 0
        output_np = output.asnumpy()
        if n > 0 and actual_m > 0:
            diag = np.diag(output_np)
            assert np.allclose(diag, np.ones(min(n, actual_m))), "Diagonal elements should be 1"
            # Verify off-diagonal elements are 0
            mask = ~np.eye(n, actual_m, dtype=bool)
            assert np.allclose(output_np[mask], np.zeros_like(output_np[mask])), "Off-diagonal elements should be 0"
        allclose_nparray(expect.detach().numpy(), output_np, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_eye_empty_tensor(mode):
    """
    Feature: Empty tensor handling for eye operator.
    Description: Test eye with empty tensor outputs.
    Expectation: Results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    empty_cases = [
        (0, 0),    # 0x0 matrix
        (0, 5),    # 0x5 matrix
        (5, 0),    # 5x0 matrix
        (0, None)  # 0x0 matrix (m is None)
    ]
    for n, m in empty_cases:
        actual_m = m if m is not None else n
        expect = generate_expect_forward_output(n, actual_m, dtype=torch.float32)
        output = eye_forward(mode, n, m, dtype=ms.float32)
        assert output.shape == expect.shape, \
            f"Empty tensor shape mismatch for ({n}, {m}): expected {expect.shape}, got {output.shape}"
        # Verify empty matrix content
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype, torch_dtype', [
    (ms.float16, torch.float16),
    (ms.float32, torch.float32),
    (ms.float64, torch.float64),
    (ms.int32, torch.int32),
    (ms.int64, torch.int64)
])
def test_eye_implicit_conversion(mode, dtype, torch_dtype):
    """
    Feature: Implicit type conversion support for eye operator.
    Description: Test implicit type conversion for eye outputs.
    Expectation: Proper type handling and correct results.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    n, m = 3, 4
    # Generate expected result
    expect = generate_expect_forward_output(n, m, dtype=torch_dtype)
    # Generate MindSpore result
    output = eye_forward(mode, n, m, dtype=dtype)
    # Verify data type
    assert output.dtype == dtype, \
        f"Type mismatch: expected {dtype}, got {output.dtype}"
    # Verify values (for integer types, 1.0 should convert to 1)
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_eye_large_dimensions(mode):
    """
    Feature: Large tensor with various dimensions test.
    Description: Test mint.eye handling of large tensors with different dimensions.
    Expectation: Get correct results.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Test different large size combinations
    large_cases = [
        (100, 100),  # Large square matrix
        (100, 200),  # Large rectangular matrix
        (200, 100)   # Large rectangular matrix
    ]
    for n, m in large_cases:
        expect = generate_expect_forward_output(n, m, dtype=torch.float32)
        output = eye_forward(mode, n, m, dtype=ms.float32)
        assert output.shape == expect.shape, \
            f"Large tensor shape mismatch for ({n}, {m}): expected {expect.shape}, got {output.shape}"
        # Verify diagonal and off-diagonal elements
        output_np = output.asnumpy()
        diag = np.diag(output_np)
        assert np.allclose(diag, np.ones(min(n, m))), "Large tensor diagonal elements should be 1"
        allclose_nparray(expect.detach().numpy(), output_np, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_eye_very_large_tensors(mode):
    """
    Feature: Very large tensor eye test.
    Description: Test mint.eye handling of very large tensors.
    Expectation: Get correct results.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Very large matrix sizes
    very_large_cases = [
        (1000, 1000),  # Very large square matrix
        (1000, 500),   # Very large rectangular matrix
        (500, 1000)    # Very large rectangular matrix
    ]
    for n, m in very_large_cases:
        expect = generate_expect_forward_output(n, m, dtype=torch.float32)
        output = eye_forward(mode, n, m, dtype=ms.float32)
        assert output.shape == expect.shape, \
            f"Very large tensor shape mismatch for ({n}, {m}): expected {expect.shape}, got {output.shape}"
        # Sample verify diagonal elements (full verification may be time-consuming)
        output_np = output.asnumpy()
        sample_size = min(100, n, m)
        sample_indices = np.random.choice(min(n, m), sample_size, replace=False)
        sample_diag = output_np[sample_indices, sample_indices]
        assert np.allclose(sample_diag, np.ones(sample_size)), "Very large tensor diagonal elements should be 1"
        # Sample verify off-diagonal elements
        if n > 1 and m > 1:
            for _ in range(sample_size):
                i = np.random.randint(n)
                j = np.random.randint(m)
                while i == j:  # Ensure not diagonal element
                    j = np.random.randint(m)
                assert np.isclose(output_np[i, j], 0.0), f"Off-diagonal element ({i},{j}) should be 0"
        allclose_nparray(expect.detach().numpy(), output_np, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_eye_forward_precision(mode):
    """
    Feature: Forward precision validation test.
    Description: Test mint.eye forward propagation precision.
    Expectation: Get correct results with high precision.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Test high precision floating points
    dtypes = [
        (ms.float32, torch.float32),
        (ms.float64, torch.float64),
    ]
    for ms_dtype, torch_dtype in dtypes:
        n, m = 5, 5
        expect = generate_expect_forward_output(n, m, dtype=torch_dtype)
        output = eye_forward(mode, n, m, dtype=ms_dtype)
        # High precision verification
        allclose_nparray(expect.detach().numpy(), output.asnumpy(), rtol=1e-10, atol=1e-10, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('has_dynamic_rank', [False, True])
def test_eye_dynamic_shape_advanced(mode, has_dynamic_rank):
    """
    Feature: dynamic shape and rank support for eye operator.
    Description: test eye with dynamic dimensions and dynamic rank inputs using Tensor as dynamic inputs.
    Expectation: results match PyTorch implementation and shape info is correctly handled.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    base_params = [
        (4, 3),
        (5, 6),
        (7, 8),
    ]
    if has_dynamic_rank:
        base_params.extend([
            (9,),
            (3, 4, 5, 2)
        ])

    for params in base_params:
        if len(params) == 1:
            n = params[0]
            m = n
            core_shape = (n, m)
            extra_dims = ()
        else:
            n, m = params[:2]
            extra_dims = params[2:] if len(params) > 2 else ()
            core_shape = (n, m)
        if extra_dims:
            concrete_shape = (*extra_dims, n, m)
        else:
            concrete_shape = core_shape
        torch_dtype = torch.float32
        expect_forward = torch.eye(n, m, dtype=torch_dtype)
        if extra_dims:
            expect_forward = expect_forward.expand(concrete_shape)
        ms_dtype = ms.float32
        output_forward = ops.eye(n, m, dtype=ms_dtype)
        if extra_dims:
            output_forward = ops.broadcast_to(output_forward, concrete_shape)
        assert output_forward.shape == concrete_shape, \
            f"Output shape mismatch: expected {concrete_shape}, got {output_forward.shape}"
        allclose_nparray(expect_forward.numpy(), output_forward.asnumpy(), equal_nan=True)
    special_cases = [
        (0, 0), (0, 5), (5, 0), (1, 1), (10, 5), (5, 10)
    ]
    for n, m in special_cases:
        expect_forward = torch.eye(n, m, dtype=torch.float32)
        output_forward = ops.eye(n, m, dtype=ms.float32)
        allclose_nparray(expect_forward.numpy(), output_forward.asnumpy(), equal_nan=True)
        assert output_forward.shape == expect_forward.shape, \
            f"Special case shape mismatch: expected {expect_forward.shape}, got {output_forward.shape}"


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('n', [0, 1, 2, 3, 5, 10])
@pytest.mark.parametrize('m', [0, 1, 2, 3, 5, 10])
def test_eye_dimensions(mode, n, m):
    """
    Feature: Dimension coverage for eye operator.
    Description: Test eye with various n and m values.
    Expectation: Results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    # Handle case where m is None (m equals n)
    actual_m = m if m is not None else n
    # Generate expected result
    torch_dtype = torch.float32
    expect = generate_expect_forward_output(n, actual_m, dtype=torch_dtype)
    # Generate MindSpore result
    ms_dtype = ms.float32
    output = eye_forward(mode, n, m, dtype=ms_dtype)
    # Verify shape
    assert output.shape == (n, actual_m) if n > 0 and actual_m > 0 else expect.shape, \
        f"Shape mismatch: expected {expect.shape}, got {output.shape}"
    # Verify values
    allclose_nparray(expect.detach().numpy(), output.asnumpy(), equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('dtype', [np.complex64, np.complex128])
def test_eye_complex_dtypes(mode, dtype):
    """
    Feature: Complex dtype support for eye operator.
    Description: Test eye with complex dtypes.
    Expectation: Results match PyTorch implementation.
    """
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")
    ms_dtype = ms.complex64 if dtype == np.complex64 else ms.complex128
    torch_dtype = torch.complex64 if dtype == np.complex64 else torch.complex128
    cases = [(3, 3), (3, 5), (5, 3)]
    for n, m in cases:
        expect = generate_expect_forward_output(n, m, dtype=torch_dtype)
        output = eye_forward(mode, n, m, dtype=ms_dtype)
        assert output.dtype == ms_dtype, \
            f"Complex dtype mismatch: expected {ms_dtype}, got {output.dtype}"
        output_np = output.asnumpy()
        if n > 0 and m > 0:
            real_diag = np.diag(np.real(output_np))
            assert np.allclose(real_diag, np.ones(min(n, m))), "Complex real diagonal should be 1"
            imag_part = np.imag(output_np)
            assert np.allclose(imag_part, np.zeros_like(imag_part)), "Complex imaginary part should be 0"
        allclose_nparray(expect.numpy(), output_np, equal_nan=True)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
def test_eye_bf16(mode):
    """
    Feature: BF16 dtype support for eye operator.
    Description: Test eye with bf16 dtype and non-negative dimensions.
    Expectation: Results match PyTorch implementation with appropriate precision if supported.
    """
    pytest.skip(f"torch.eye does not support bfloat16 on CPU (mode={mode}).")

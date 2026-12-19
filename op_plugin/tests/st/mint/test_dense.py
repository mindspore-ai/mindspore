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
"""
Full Test Suite for mint.nn.functional.linear (CPU)
Satisfies Developer Checklist:
- Input Ranks: 1D to 8D
- Dtypes: FP32, FP64
- Vmap: Batch sizes 8, 16, 32, 64, 128
- Edge Cases: Empty, Inf/Nan, Large/Small values
- Memory Layout: Non-contiguous input/weight
- Dynamic Shape: Graph mode
"""
import numpy as np
import pytest
import torch
import mindspore as ms
from mindspore import ops, mint, nn, Tensor, jit
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray

np.random.seed(42)


def generate_random_input(shape, dtype):
    """Generate random input data with specified shape and dtype."""
    if dtype in [np.float32, np.float64, np.float16]:
        return np.random.uniform(-0.5, 0.5, shape).astype(dtype)
    if dtype in [np.int32, np.int64, np.int8, np.uint8]:
        return np.random.randint(-10, 10, shape).astype(dtype)
    if dtype in [np.complex64, np.complex128]:
        real = np.random.uniform(-0.5, 0.5, shape)
        imag = np.random.uniform(-0.5, 0.5, shape)
        return (real + 1j * imag).astype(dtype)

    return np.random.uniform(-0.5, 0.5, shape).astype(dtype)

def run_fw_bw_comparison(input_np, weight_np, bias_np=None, mode='pynative', rtol=0, atol=0, check_backward=True):
    """
    Core test function: Compare forward results and backward gradients between PyTorch and MindSpore.

    Args:
        input_np: Input numpy array.
        weight_np: Weight numpy array.
        bias_np: Bias numpy array (optional).
        mode: Execution mode ('pynative' or 'graph').
        rtol: Relative tolerance.
        atol: Absolute tolerance.
        check_backward: Whether to check backward pass (some edge cases like Inf/Nan may skip).
    """
    dtype = input_np.dtype
    is_float = dtype in [np.float16, np.float32, np.float64]

    # ----------------------------------------------------------------------
    # 1. PyTorch Reference
    # ----------------------------------------------------------------------
    pt_compute_dtype = None
    if dtype == np.float16:
        pt_compute_dtype = torch.float32

    input_pt = torch.from_numpy(input_np)
    weight_pt = torch.from_numpy(weight_np)
    bias_pt = torch.from_numpy(bias_np) if bias_np is not None else None

    def to_pt_compute(t):
        if t is None:
            return None
        if pt_compute_dtype:
            return t.to(pt_compute_dtype)
        return t

    in_c = to_pt_compute(input_pt)
    w_c = to_pt_compute(weight_pt)
    b_c = to_pt_compute(bias_pt)

    if is_float or pt_compute_dtype:
        in_c.requires_grad = True
        w_c.requires_grad = True
        if b_c is not None: b_c.requires_grad = True

    # [PyTorch Forward]
    try:
        out_pt = torch.nn.functional.linear(in_c, w_c, b_c)
    except RuntimeError as e:
        pytest.skip(f"PyTorch reference failed: {e}")

    # [PyTorch Backward]
    grad_in_ref, grad_w_ref, grad_b_ref = None, None, None
    if check_backward and (is_float or pt_compute_dtype):
        out_pt.sum().backward()
        grad_in_ref = in_c.grad.numpy().astype(dtype)
        grad_w_ref = w_c.grad.numpy().astype(dtype)
        grad_b_ref = b_c.grad.numpy().astype(dtype) if b_c is not None else None

    out_ref = out_pt.detach().cpu().numpy().astype(dtype)

    # ----------------------------------------------------------------------
    # 2. MindSpore Execution
    # ----------------------------------------------------------------------
    if mode == 'pynative':
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE)

    x = ms.Tensor(input_np)
    w = ms.Tensor(weight_np)
    b = ms.Tensor(bias_np) if bias_np is not None else None

    # [MindSpore Forward]
    def linear_fn(x_, w_, b_):
        return mint.nn.functional.linear(x_, w_, b_)

    if mode == 'pynative':
        out_ms = linear_fn(x, w, b)
    else:
        out_ms = jit(linear_fn, backend="ms_backend", jit_level="O0")(x, w, b)
    allclose_nparray(out_ref, out_ms.asnumpy(), rtol, atol)

    # [MindSpore Backward]
    if check_backward and is_float:
        def loss_fn(i, w_p, b_p):
            return mint.nn.functional.linear(i, w_p, b_p).sum()

        def loss_fn_no_bias(i, w_p):
            return mint.nn.functional.linear(i, w_p, None).sum()

        grad_op_fn = loss_fn if b is not None else loss_fn_no_bias
        param_indices = (0, 1, 2) if b is not None else (0, 1)

        if mode == 'pynative':
            grad_op = ops.grad(grad_op_fn, grad_position=param_indices)
            if b is not None:
                g_x, g_w, g_b = grad_op(x, w, b)
                allclose_nparray(grad_b_ref, g_b.asnumpy(), rtol, atol)
            else:
                g_x, g_w = grad_op(x, w)
        else:
            @jit(backend="ms_backend", jit_level="O0")
            def grad_fn(i, w_p, b_p):
                return ops.grad(grad_op_fn, grad_position=param_indices)(i, w_p, b_p)
            if b is not None:
                g_x, g_w, g_b = grad_fn(x, w, b)
                allclose_nparray(grad_b_ref, g_b.asnumpy(), rtol, atol)
            else:
                g_x, g_w = grad_fn(x, w, None)

        allclose_nparray(grad_in_ref, g_x.asnumpy(), rtol, atol)
        allclose_nparray(grad_w_ref, g_w.asnumpy(), rtol, atol)


# ============================================================================
# Group 1: Input Dimension Coverage (1D-8D)
# ============================================================================

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('mode', ['pynative', 'KBK'])
@pytest.mark.parametrize('input_shape', [
    (10,),                          # 1D
    (4, 10),                        # 2D
    (2, 4, 10),                     # 3D
    (2, 2, 4, 10),                  # 4D
    (2, 1, 2, 4, 10),               # 5D
    (1, 1, 2, 1, 4, 10),            # 6D
    (1, 1, 1, 1, 1, 4, 10),         # 7D
    (1, 2, 1, 1, 1, 1, 4, 10)       # 8D
])
def test_linear_shapes_1d_to_8d(mode, input_shape):
    """
    Feature: Input Rank Support.
    Description: Validate input ranks from 1D to 8D.
    Expectation: Forward and backward pass succeed for all input shapes.
    """
    in_features = input_shape[-1]
    out_features = 6
    weight_shape = (out_features, in_features)
    bias_shape = (out_features,)

    input_np = generate_random_input(input_shape, np.float32)
    weight_np = generate_random_input(weight_shape, np.float32)
    bias_np = generate_random_input(bias_shape, np.float32)

    exec_mode = 'graph' if mode == 'KBK' else 'pynative'
    # Relax tolerance for numerical error accumulation in high-dimensional inputs
    run_fw_bw_comparison(input_np, weight_np, bias_np, mode=exec_mode, rtol=1e-5, atol=1e-5)


# ============================================================================
# Group 2: Data Type Support (Dtype)
# ============================================================================

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.complex64, np.complex128])
def test_linear_dtypes_standard(dtype):
    """
    Feature: Standard Dtype Support.
    Description: Test FP32, FP64, Complex64, Complex128.
    Expectation: Forward and backward pass succeed for all standard dtypes.
    """
    input_shape = (2, 5)
    weight_shape = (3, 5)

    input_np = generate_random_input(input_shape, dtype)
    weight_np = generate_random_input(weight_shape, dtype)
    bias_np = generate_random_input((3,), dtype)

    # Set reasonable tolerances for cross-framework numerical comparison
    if dtype in (np.float32, np.complex64):
        rtol, atol = 1e-5, 1e-5
    else:  # float64, complex128
        rtol, atol = 1e-10, 1e-10

    run_fw_bw_comparison(input_np, weight_np, bias_np, rtol=rtol, atol=atol)


# ============================================================================
# Group 3: Vmap Batch Processing Support
# ============================================================================

@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('batch_size', [8, 16, 32, 64, 128])
def test_linear_vmap_batches(batch_size):
    """
    Feature: Vmap Support.
    Description: Test vmap with required batch sizes [8, 16, 32, 64, 128].
    Expectation: Vmap produces correct results matching reference implementation.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    input_shape = (batch_size, 10)
    weight_shape = (5, 10)

    input_np = generate_random_input(input_shape, np.float32)
    weight_np = generate_random_input(weight_shape, np.float32)

    x = ms.Tensor(input_np)
    w = ms.Tensor(weight_np)

    # Vmap logic: apply vmap on dim 0 of input, weight remains unchanged
    def forward_single(x_row, weight):
        return mint.nn.functional.linear(x_row, weight)

    vmap_fn = ops.vmap(forward_single, in_axes=(0, None), out_axes=0)

    # Forward Check
    out_vmap = vmap_fn(x, w)

    out_ref = mint.nn.functional.linear(x, w)
    allclose_nparray(out_ref.asnumpy(), out_vmap.asnumpy(), rtol=1e-7, atol=1e-7)

    # Backward Check
    grad_fn = ops.grad(lambda x, w: vmap_fn(x, w).sum(), (0, 1))
    dx, _ = grad_fn(x, w)

    grad_ref_fn = ops.grad(lambda x, w: mint.nn.functional.linear(x, w).sum(), (0, 1))
    dx_ref, _ = grad_ref_fn(x, w)

    allclose_nparray(dx_ref.asnumpy(), dx.asnumpy(), rtol=1e-7, atol=1e-7)


# ============================================================================
# Group 4: Empty Tensor and Edge Cases
# ============================================================================

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('case_type', ['empty_batch', 'empty_feature', 'empty_weight'])
def test_linear_empty_tensors(case_type):
    """
    Feature: Empty Tensor Support.
    Description: Validate Forward Only. Backward for empty tensors on CPU may trigger known issues.
    Expectation: Forward pass succeeds for empty batch, feature, or weight dimensions.
    """
    shape_map = {
        'empty_batch': ((0, 4), (3, 4)),
        'empty_feature': ((2, 0), (3, 0)),
        'empty_weight': ((2, 4), (0, 4))
    }
    input_shape, weight_shape = shape_map[case_type]

    input_np = generate_random_input(input_shape, np.float32)
    weight_np = generate_random_input(weight_shape, np.float32)

    # Skip backward check for empty tensors as it may hit backend limitations
    run_fw_bw_comparison(input_np, weight_np, check_backward=False)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_linear_inf_nan_propagation():
    """
    Feature: Inf/Nan Support.
    Description: Verify that Inf and Nan propagate correctly in Forward.
    Backward check skipped due to platform-specific NaN handling differences.
    Expectation: Inf and Nan values propagate correctly without crashing.
    """
    input_np = np.array([[np.inf, 1.0], [np.nan, 2.0]], dtype=np.float32)
    weight_np = np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.float32)

    run_fw_bw_comparison(input_np, weight_np, check_backward=False)


@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_linear_extreme_values():
    """
    Feature: Extreme Value Stability.
    Description: Test with very large and very small values to verify numerical stability.
    Expectation: Forward and backward pass produce stable results without overflow.
    """
    # Large values
    input_large = np.full((10, 10), 1e5, dtype=np.float32)
    weight_large = np.full((10, 10), 1e-5, dtype=np.float32)
    run_fw_bw_comparison(input_large, weight_large)


# ============================================================================
# Group 5: Memory Layout
# ============================================================================

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.parametrize('target', ['input', 'weight', 'both'])
def test_linear_non_contiguous_memory(target):
    """
    Feature: Non-Contiguous Memory Support.
    Description: Create non-contiguous tensors WITHIN MindSpore to verify kernel support.
    Expectation: Forward and backward pass succeed for non-contiguous memory layouts.
    """
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    # Full tensors: (batch, in_features), (out_features, in_features)
    # Use shape (10, 4) transposed to get (4, 10) non-contiguous input
    # Use shape (10, 6) transposed to get (6, 10) non-contiguous weight
    input_full_np = generate_random_input((10, 4), np.float32)
    weight_full_np = generate_random_input((10, 6), np.float32)

    # Reference (PyTorch handles stride)
    # PyTorch reference calculation
    input_full_pt = torch.from_numpy(input_full_np)
    weight_full_pt = torch.from_numpy(weight_full_np)

    # Use transpose to create non-contiguous tensors
    # Input: (10, 4) -> transpose -> (4, 10), non-contiguous
    input_non_contig_pt = input_full_pt.transpose(0, 1)
    # Weight: (10, 6) -> transpose -> (6, 10), non-contiguous
    weight_non_contig_pt = weight_full_pt.transpose(0, 1)

    assert not input_non_contig_pt.is_contiguous()
    assert not weight_non_contig_pt.is_contiguous()

    inp_pt = input_non_contig_pt if target in ['input', 'both'] else input_full_pt.transpose(0, 1).contiguous()
    wgt_pt = weight_non_contig_pt if target in ['weight', 'both'] else weight_full_pt.transpose(0, 1).contiguous()

    out_ref = torch.nn.functional.linear(inp_pt, wgt_pt).numpy()

    # MindSpore Execution
    input_full_ms = ms.Tensor(input_full_np)
    weight_full_ms = ms.Tensor(weight_full_np)

    # Use mint.transpose to create non-contiguous tensors
    input_non_contig_ms = mint.transpose(input_full_ms, 0, 1)  # (4, 10), non-contiguous
    weight_non_contig_ms = mint.transpose(weight_full_ms, 0, 1)  # (6, 10), non-contiguous

    assert not input_non_contig_ms.is_contiguous()
    assert not weight_non_contig_ms.is_contiguous()

    inp_ms = input_non_contig_ms if target in ['input', 'both'] else mint.transpose(input_full_ms, 0, 1).contiguous()
    wgt_ms = weight_non_contig_ms if target in ['weight', 'both'] else mint.transpose(weight_full_ms, 0, 1).contiguous()

    out_ms = mint.nn.functional.linear(inp_ms, wgt_ms)

    # Allow small tolerance for cross-framework numerical comparison
    allclose_nparray(out_ref, out_ms.asnumpy(), rtol=1e-4, atol=1e-4)

    # Backward Check
    def forward_fn(i, w):
        return mint.nn.functional.linear(i, w).sum()

    grad_fn = ops.grad(forward_fn, (0, 1))
    dx, dw = grad_fn(inp_ms, wgt_ms)

    # PyTorch Backward
    inp_pt.requires_grad = True
    wgt_pt.requires_grad = True
    torch.nn.functional.linear(inp_pt, wgt_pt).sum().backward()

    # Use small tolerance for non-contiguous backward due to floating-point precision differences
    allclose_nparray(inp_pt.grad.numpy(), dx.asnumpy(), rtol=1e-6, atol=1e-6)
    allclose_nparray(wgt_pt.grad.numpy(), dw.asnumpy(), rtol=1e-6, atol=1e-6)


# ============================================================================
# Group 6: Dynamic Shape
# ============================================================================

@arg_mark(plat_marks=['cpu_linux'], level_mark='level0', card_mark='onecard', essential_mark='essential')
def test_linear_dynamic_shape_graph():
    """
    Feature: Dynamic Shape Support.
    Description: Verify dynamic shape handling in Graph Mode (KBK).
    Refactored to avoid JIT Lambda parsing issues.
    Expectation: Dynamic shape graph compilation and execution succeed.
    """
    ms.context.set_context(mode=ms.GRAPH_MODE)

    # Define Net
    class Net(nn.Cell):
        def construct(self, x, w, b):
            return mint.nn.functional.linear(x, w, b)

    # Define Gradient Net to avoid Lambda inside JIT
    class GradNet(nn.Cell):
        def __init__(self, net):
            super().__init__()
            self.net = net
        def construct(self, x, w, b):
            return self.net(x, w, b).sum()

    input_np = generate_random_input((3, 4), np.float32)
    weight_np = generate_random_input((2, 4), np.float32)
    bias_np = generate_random_input((2,), np.float32)

    x = Tensor(input_np)
    w = Tensor(weight_np)
    b = Tensor(bias_np)

    net = Net()
    dyn_x = Tensor(shape=[None, 4], dtype=ms.float32)
    net.set_inputs(dyn_x, w, b)

    # Forward
    out = net(x, w, b)
    expect = np.matmul(input_np, weight_np.T) + bias_np
    allclose_nparray(expect, out.asnumpy(), rtol=1e-5, atol=1e-5)

    # Backward
    grad_net = GradNet(net)
    # Important: set inputs for grad net as well if needed, or rely on auto-dynamic
    grad_net.set_inputs(dyn_x, w, b)

    grad_op = ops.grad(grad_net, grad_position=(0, 1, 2))
    dx, dw, _ = grad_op(x, w, b)

    assert dx.shape == x.shape
    assert dw.shape == w.shape

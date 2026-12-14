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
"""Ascend NPU custom operators."""
from mindspore._c_expression import pyboost_detach as _detach
from mindspore.ops.auto_generate.gen_ops_prim import NpuRmsNorm as _NpuRmsNorm
from mindspore.ops.auto_generate.gen_ops_prim import NpuSwiglu as _NpuSwiglu
from mindspore.ops.auto_generate.gen_ops_prim import NpuSwigluBackward as _NpuSwigluBackward

__all__ = ['npu_rms_norm', 'npu_swiglu']

_npu_rms_norm = _NpuRmsNorm()
_npu_swiglu = _NpuSwiglu()
_npu_swiglu_backward = _NpuSwigluBackward()


def npu_rms_norm(input, gamma, epsilon=1e-6):  # pylint: disable=redefined-builtin
    r"""
    Applies root mean square normalization over the trailing dimensions of `input`.

    .. math::
        y = \frac{input}{\sqrt{\operatorname{mean}(input^2) + \epsilon}} \gamma

    The reduction covers the last ``gamma.ndim`` dimensions. The reciprocal root mean
    square is returned as an auxiliary tensor for backward computation.

    Note:
        Only Ascend PyNative execution is supported. The first-order gradients of `input`
        and `gamma` are supported; higher-order gradients are not supported. The auxiliary
        output `rstd` is not differentiable. Float64 inputs are not supported.
        The original double-precision `epsilon` is used only when its absolute value is greater
        than the double machine epsilon (approximately ``2.22e-16``) and its absolute difference
        from the float32 value is less than ``1e-6``. Otherwise, the float32 value is used.

    Args:
        input (Tensor): Input tensor of dtype float16, bfloat16 or float32.
        gamma (Tensor): Scale tensor whose shape matches the trailing dimensions of `input`.
            Its dtype must be the same as `input` or float32.
        epsilon (float, optional): A non-negative value added to the mean square for numerical
            stability. Default: ``1e-6``.

    Returns:
        tuple[Tensor, Tensor], a tuple containing:

        - **y** (Tensor) - The normalized tensor with the same shape and dtype as `input`.
        - **rstd** (Tensor) - The reciprocal root mean square, with dtype float32. Its shape
          is the shape of `input` with the last ``gamma.ndim`` dimensions replaced by 1.

    Raises:
        TypeError: If `input` or `gamma` is not a Tensor, or has an unsupported dtype.
        TypeError: If `gamma` has neither the dtype of `input` nor float32.
        ValueError: If the shape of `gamma` does not match the trailing dimensions of `input`.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> import numpy as np
        >>> from mindspore import Tensor, mint
        >>> ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")
        >>> input = Tensor(np.ones((2, 4)), ms.float32)
        >>> gamma = Tensor(np.ones((4,)), ms.float32)
        >>> y, rstd = mint.npu.npu_rms_norm(input, gamma)
        >>> print(y.shape, y.dtype)
        (2, 4) Float32
        >>> print(rstd.shape, rstd.dtype)
        (2, 1) Float32
    """
    y, rstd = _npu_rms_norm(input, gamma, epsilon)
    # PTA marks the saved statistics non-differentiable; detaching preserves its storage.
    return y, _detach(rstd)


def npu_swiglu(input, dim=-1):
    r"""
    Applies the SwiGLU activation by splitting `input` into two equal parts along `dim`.

    If the two parts are :math:`A` and :math:`B`, the output is
    :math:`A \operatorname{sigmoid}(A) B`.

    .. versionadded:: 3.0

    Note:
        Supports Ascend A2 and Ascend 950 training products in PyNative mode.
        First-order differentiation with respect to `input` is supported. Higher-order
        differentiation is not supported. Empty and non-contiguous inputs are unsupported.

    Args:
        input (Tensor): Input of dtype float16, bfloat16 or float32, with rank from 1 to 8.
            Its size along `dim` must be divisible by 2.
        dim (int, optional): Dimension along which to split `input`. Must be in
            :math:`[-input.ndim, input.ndim - 1]`. Default: ``-1``.

    Returns:
        Tensor, with the same dtype and rank as `input`. The size along `dim` is halved.

    Raises:
        TypeError: If `input` is not a Tensor, its dtype is unsupported, or `dim` is not an int.
        ValueError: If the input rank or `dim` is out of range, or the selected dimension is odd.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> import numpy as np
        >>> from mindspore import Tensor, mint
        >>> ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")
        >>> x = Tensor(np.ones((2, 8)), ms.float32)
        >>> output = mint.npu.npu_swiglu(x)
        >>> print(output.shape, output.dtype)
        (2, 4) Float32
    """
    return _npu_swiglu(input, dim)




def npu_swiglu_backward(grad_output, input, dim=-1):
    r"""Internal first-order gradient helper for :func:`mindspore.mint.npu.npu_swiglu`."""
    return _npu_swiglu_backward(grad_output, input, dim)

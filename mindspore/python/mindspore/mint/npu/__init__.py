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

__all__ = ['npu_rms_norm']

_npu_rms_norm = _NpuRmsNorm()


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

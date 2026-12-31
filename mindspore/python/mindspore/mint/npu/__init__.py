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
import inspect

from mindspore import Tensor
from mindspore import dtype as mstype
from mindspore._c_expression import pyboost_detach as _detach
from mindspore.ops.auto_generate.gen_ops_prim import NpuFusionAttention as _NpuFusionAttention
from mindspore.ops.auto_generate.gen_ops_prim import NpuFusionAttentionGrad as _NpuFusionAttentionGrad
from mindspore.ops.auto_generate.gen_ops_prim import NpuRmsNorm as _NpuRmsNorm
from mindspore.ops.auto_generate.gen_ops_prim import NpuSwiglu as _NpuSwiglu
from mindspore.ops.auto_generate.gen_ops_prim import NpuSwigluBackward as _NpuSwigluBackward
from mindspore.ops.auto_generate.gen_ops_prim import NpuGatherBackward as _NpuGatherBackward
from mindspore.ops.auto_generate.gen_ops_prim import NpuMoeTokenUnpermute as _NpuMoeTokenUnpermute
from mindspore.ops.auto_generate.gen_ops_prim import NpuMoeTokenUnpermuteGrad as _NpuMoeTokenUnpermuteGrad
from mindspore.ops.auto_generate.gen_ops_prim import NpuRotaryMul as _NpuRotaryMul
from mindspore.ops.auto_generate.gen_ops_prim import NpuRotaryMulBackward as _NpuRotaryMulBackward
from mindspore.ops.auto_generate.gen_ops_prim import NpuMoeTokenPermute as _NpuMoeTokenPermute
from mindspore.ops.auto_generate.gen_ops_prim import NpuMoeTokenPermuteGrad as _NpuMoeTokenPermuteGrad
from mindspore.ops.auto_generate.gen_ops_prim import NpuSparseFlashAttention as _NpuSparseFlashAttention
from mindspore.ops.auto_generate.gen_ops_prim import NpuSparseLightningIndexerGradKlLoss as _NpuSparseLightningIndexerGradKlLoss
from mindspore.ops.functional_overload import npu_grouped_matmul as _npu_grouped_matmul

__all__ = [
    'npu_rms_norm', 'npu_fusion_attention', 'npu_fusion_attention_grad', 'npu_swiglu', 'npu_moe_token_unpermute',
    'npu_grouped_matmul', 'npu_rotary_mul',
    'npu_moe_token_permute', 'npu_sparse_flash_attention',
    'npu_sparse_lightning_indexer_grad_kl_loss'
]

_npu_rms_norm = _NpuRmsNorm()
_npu_fusion_attention = _NpuFusionAttention()
_npu_fusion_attention_grad = _NpuFusionAttentionGrad()
_npu_swiglu = _NpuSwiglu()
_npu_swiglu_backward = _NpuSwigluBackward()
_npu_gather_backward = _NpuGatherBackward()
_npu_moe_token_unpermute = _NpuMoeTokenUnpermute()
_npu_moe_token_unpermute_grad = _NpuMoeTokenUnpermuteGrad()
_npu_rotary_mul = _NpuRotaryMul()
_npu_rotary_mul_backward = _NpuRotaryMulBackward()
_npu_moe_token_permute = _NpuMoeTokenPermute()
_npu_moe_token_permute_grad = _NpuMoeTokenPermuteGrad()
_npu_sparse_flash_attention = _NpuSparseFlashAttention()
_npu_sparse_lightning_indexer_grad_kl_loss = _NpuSparseLightningIndexerGradKlLoss()

# The default Philox generator is advanced by ten before a dropout mask is generated, both here and in torch_npu
# (`philox_engine_inputs(10)`), so that both frameworks consume the same amount of random state per call.
_FUSION_ATTENTION_GENERATOR_STEP = 10


def _advance_default_generator_for_dropout():
    """Advances the default Philox generator and returns the (seed, offset) pair for the dropout mask."""
    # Mirror torch_npu, which advances the default generator before generating the dropout mask, so that both
    # frameworks consume the same amount of random state per call.
    # pylint: disable=import-outside-toplevel,protected-access
    from mindspore.common.generator import default_generator
    seed_tensor, offset_tensor = default_generator._step(Tensor(_FUSION_ATTENTION_GENERATOR_STEP, mstype.int64))
    return int(seed_tensor.asnumpy()), int(offset_tensor.asnumpy())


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


def npu_swiglu(input, dim=-1):  # pylint: disable=redefined-builtin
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




def npu_swiglu_backward(grad_output, input, dim=-1):  # pylint: disable=redefined-builtin
    r"""Internal first-order gradient helper for :func:`mindspore.mint.npu.npu_swiglu`."""
    return _npu_swiglu_backward(grad_output, input, dim)


def npu_fusion_attention(query, key, value, head_num, input_layout, pse=None, padding_mask=None, atten_mask=None,
                         scale=1.0, keep_prob=1.0, pre_tockens=2147483647, next_tockens=2147483647, inner_precise=0,
                         prefix=None, actual_seq_qlen=None, actual_seq_kvlen=None, sparse_mode=0,
                         gen_mask_parallel=True, sync=False, softmax_layout="", sink=None, dropout_mask=None,
                         seed=0, offset=0):
    r"""
    Applies the fused multi-head attention used by large language models on Ascend devices.

    The operator combines the query/key/value projection scaling, the optional attention mask, the optional dropout
    application and the softmax normalization into a single kernel, and returns the auxiliary statistics needed by
    the backward pass together with the dropout random state.

    Note:
        Only Ascend PyNative execution is supported. The first-order gradients of `query`, `key`, `value`, `pse` and
        `sink` are supported; higher-order gradients are not supported. Only `attention_out` is differentiable and
        Float64 inputs are not supported.
        On Ascend 950 chips `sink` is ignored and the backward `pse` gradient is an uncomputed buffer, matching
        torch_npu. `gen_mask_parallel` and `sync` are torch_npu compatibility flags and do not change the behavior.

    Args:
        query (Tensor): Query tensor of shape :math:`(B, S_0, H)`/ :math:`(S_0, B, H)` for 3-D inputs and
            :math:`(B, N, S_0, D)`/ :math:`(B, S_0, N, D)` for 4-D inputs. Supported dtypes are float16, bfloat16
            and float32.
        key (Tensor): Key tensor with the same dtype as `query`. Its shape follows `input_layout`.
        value (Tensor): Value tensor with the same dtype as `query`. Its shape follows `input_layout`.
        head_num (int): Number of attention heads. Must be greater than 0.
        input_layout (str): `query`/`key`/`value` layout, case-insensitive: ``BSH``/``SBH``/``BNSD``/``BSND``/``TND``.
        pse (Tensor, optional): Positional encoding added to the raw attention scores before scaling. The supported
            shapes are :math:`(B, N, S_0, S_1)` and :math:`(1, N, S_0, S_1)`. Default: ``None``.
        padding_mask (Tensor, optional): Padding mask with dtype bool or uint8. Default: ``None``.
        atten_mask (Tensor, optional): Attention mask with dtype bool or uint8. Default: ``None``.
        scale (float, optional): Scaling factor applied to the attention scores. Default: ``1.0``.
        keep_prob (float, optional): Dropout keep probability in :math:`(0, 1]`; ``1.0`` disables it. Default: ``1.0``.
        pre_tockens (int, optional): Number of tokens to the left of the current token. Default: ``2147483647``.
        next_tockens (int, optional): Number of tokens to the right of the current token. Default: ``2147483647``.
        inner_precise (int, optional): Precision mode of the internal computation. Default: ``0``.
        prefix (list[int], optional): Prefix sequence lengths used by the prefix sparse mode. Default: ``None``.
        actual_seq_qlen (list[int], optional): Cumulative `query` sequence lengths for ``TND``. Default: ``None``.
        actual_seq_kvlen (list[int], optional): Cumulative `key`/`value` seq lengths for ``TND``. Default: ``None``.
        sparse_mode (int, optional): Sparse mode of the attention mask. Default: ``0``.
        gen_mask_parallel (bool, optional): Reserved flag for torch_npu signature compatibility. Default: ``True``.
        sync (bool, optional): Reserved flag for torch_npu signature compatibility. Default: ``False``.
        softmax_layout (str, optional): Softmax stats layout: ``""`` or ``"TND"`` (needs ``TND`` input). Default:
            ``""``.
        sink (Tensor, optional): Attention sink of shape :math:`(N,)` for the streaming softmax. Default: ``None``.
        dropout_mask (Tensor, optional): Dropout mask replacing generation from `seed`/`offset`. Default: ``None``.
        seed (int, optional): Seed for the dropout mask, honoured only with `dropout_mask`. Default: ``0``.
        offset (int, optional): Offset for the dropout mask, honoured only with `dropout_mask`. Default: ``0``.

    Returns:
        tuple, a tuple containing:
        - **attention_out** (Tensor) - The attention output, with the same dtype as `query`. Its shape is
          :math:`(B, S_0, H)`/ :math:`(S_0, B, H)`, :math:`(B, N, S_0, D)`/ :math:`(B, S_0, N, D)` or
          :math:`(T, N, D)` for the ``BSH``/``SBH``, ``BNSD``/``BSND`` and ``TND`` layouts respectively.
        - **softmax_max** (Tensor) - The row-wise maximum of the attention scores, with dtype float32.
        - **softmax_sum** (Tensor) - The row-wise sum of the exponentiated attention scores, with dtype float32.
        - **softmax_out** (Tensor) - An empty auxiliary tensor with the same dtype as `query`.
        - **seed** (int) - The seed used to generate the dropout mask.
        - **offset** (int) - The offset used to generate the dropout mask.
        - **numels** (int) - The number of elements of the dropout mask, always computed from the shapes, also when
          `dropout_mask` is provided (torch_npu leaves it uninitialized in that case).

    Raises:
        TypeError: If `query`, `key` or `value` is not a Tensor.
        ValueError: If the dtype of `query`, `key` or `value` is not float16, float32 or bfloat16, the dtype of
            `atten_mask` is neither bool nor uint8, or the rank of `query`, `key` or `value` is neither 3 nor 4
            (or not 4 for the ``BNSD``/``BSND`` layouts).
        ValueError: If `head_num` is not greater than 0, or `keep_prob` is not in :math:`(0, 1]`.
        ValueError: If `input_layout` is not one of ``BSH``, ``SBH``, ``BNSD``, ``BSND`` and ``TND``, or
            `softmax_layout` is neither ``""`` nor ``"TND"``, or ``"TND"`` while `input_layout` is not ``"TND"``.
        ValueError: If `sparse_mode` is out of range for the given `input_layout`, or `actual_seq_qlen` or
            `actual_seq_kvlen` is ``None`` while `input_layout` is ``"TND"``.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> import numpy as np
        >>> from mindspore import Tensor, mint
        >>> ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")
        >>> query = key = value = Tensor(np.ones((2, 2, 8, 8)), ms.float16)
        >>> attention_out, softmax_max, softmax_sum, softmax_out, seed, offset, numels = \
        ...     mint.npu.npu_fusion_attention(query, key, value, 2, "BNSD", scale=0.125)
        >>> print(attention_out.shape, attention_out.dtype)
        (2, 2, 8, 8) Float16
    """
    if dropout_mask is None and 0.0 < keep_prob < 1.0:
        seed, offset = _advance_default_generator_for_dropout()

    outputs = _npu_fusion_attention(query, key, value, head_num, input_layout, pse, padding_mask, atten_mask,
                                    float(scale), float(keep_prob), pre_tockens, next_tockens, inner_precise, prefix,
                                    actual_seq_qlen, actual_seq_kvlen, sparse_mode, gen_mask_parallel, sync,
                                    softmax_layout if softmax_layout else None, sink, dropout_mask, seed, offset)
    attention_out, softmax_max, softmax_sum, softmax_out, out_seed, out_offset, numels = outputs
    # PTA marks the auxiliary outputs non-differentiable, detaching them preserves their storage.
    return (attention_out, _detach(softmax_max), _detach(softmax_sum), _detach(softmax_out), int(out_seed.asnumpy()),
            int(out_offset.asnumpy()), int(numels.asnumpy()))


def npu_fusion_attention_grad(query, key, value, dy, head_num, input_layout, *, pse=None, padding_mask=None,
                             atten_mask=None, softmax_max=None, softmax_sum=None, softmax_in=None, attention_in=None,
                             scale_value=1.0, keep_prob=1.0, pre_tockens=2147483647, next_tockens=2147483647,
                             inner_precise=0, seed=0, offset=0, numels=0, prefix=None, actual_seq_qlen=None,
                             actual_seq_kvlen=None, sparse_mode=0, gen_mask_parallel=True, sync=False,
                             softmax_layout="", sink=None):
    r"""
    Computes the gradients of :func:`mindspore.mint.npu.npu_fusion_attention` for Ascend devices.

    This is the explicit first-order gradient entry corresponding to ``torch_npu.npu_fusion_attention_grad``;
    it consumes the forward attention auxiliary outputs and returns gradients for `query`, `key`, `value`, `pse`
    and `sink`.
    Note:
        Only Ascend PyNative and first-order gradients are supported. `dpse` is ``None`` when `pse` is ``None``;
        `dsink` is a zero-length float32 tensor when `sink` is ``None``. `keep_prob` below 1 needs the forward
        `seed`, `offset` and `numels`. On Ascend 950 the pse gradient is an uncomputed buffer.
    Args:
        query (Tensor): Query tensor of rank 3 or 4, with dtype float16, bfloat16 or float32.
        key (Tensor): Key tensor with the same dtype as `query`; its shape follows `input_layout`.
        value (Tensor): Value tensor with the same dtype as `query`; its shape follows `input_layout`.
        dy (Tensor): Gradient of the attention output, with the same shape as `query`.
        head_num (int): Number of attention heads. Must be greater than 0.
        input_layout (str): Layout of `query`/`key`/`value`: ``BSH``, ``SBH``, ``BNSD``, ``BSND`` or ``TND``
            (case-insensitive).
        pse (Tensor, optional): Position encoding gradient input, shape :math:`(B, N, S_0, S_1)` or
            :math:`(1, N, S_0, S_1)`. Default: ``None``.
        padding_mask (Tensor, optional): Padding mask, dtype bool or uint8. Default: ``None``.
        atten_mask (Tensor, optional): Attention mask, dtype bool or uint8. Default: ``None``.
        softmax_max (Tensor, optional): Row-wise maximum returned by the forward attention operator.
            Default: ``None``.
        softmax_sum (Tensor, optional): Row-wise sum of exponentials returned by the forward attention operator.
            Default: ``None``.
        softmax_in (Tensor, optional): Optional softmax statistics. Default: ``None``.
        attention_in (Tensor, optional): Attention output returned by the forward attention operator.
            Default: ``None``.
        scale_value (float, optional): Scaling factor applied to the attention scores. Default: ``1.0``.
        keep_prob (float, optional): Dropout keep probability in :math:`(0, 1]`. Default: ``1.0``.
        pre_tockens (int, optional): Number of tokens to the left of the current token.
            Default: ``2147483647``.
        next_tockens (int, optional): Number of tokens to the right of the current token.
            Default: ``2147483647``.
        inner_precise (int, optional): Precision mode of the internal computation. Default: ``0``.
        seed (int, optional): Dropout seed returned by the forward call. Default: ``0``.
        offset (int, optional): Dropout offset returned by the forward call. Default: ``0``.
        numels (int, optional): Number of dropout mask elements returned by the forward call. Default: ``0``.
        prefix (list[int], optional): Prefix sequence lengths used by the prefix sparse mode. Default: ``None``.
        actual_seq_qlen (list[int], optional): Cumulative `query` sequence lengths for ``TND`` layout.
            Default: ``None``.
        actual_seq_kvlen (list[int], optional): Cumulative `key`/`value` sequence lengths for ``TND`` layout.
            Default: ``None``.
        sparse_mode (int, optional): Sparse mode of the attention mask. Default: ``0``.
        gen_mask_parallel (bool, optional): Reserved flag compatible with the torch_npu signature.
            Default: ``True``.
        sync (bool, optional): Reserved flag compatible with the torch_npu signature. Default: ``False``.
        softmax_layout (str, optional): Layout of the softmax statistics, ``""`` or ``"TND"``. Default: ``""``.
        sink (Tensor, optional): Attention sink tensor of shape :math:`(N,)`. Default: ``None``.

    Returns:
        tuple, a tuple containing:

        - **dquery** (Tensor) - Gradient with the same shape and dtype as `query`.
        - **dkey** (Tensor) - Gradient with the same shape and dtype as `key`.
        - **dvalue** (Tensor) - Gradient with the same shape and dtype as `value`.
        - **dpse** (Tensor) - Gradient with the same shape and dtype as `pse`, or ``None`` when `pse` is
          ``None``.
        - **dsink** (Tensor) - Gradient for `sink` (zero-length float32 tensor when `sink` is ``None``).
    Supported Platforms:
        ``Ascend``
    Examples:
        >>> import numpy as np
        >>> import mindspore as ms
        >>> from mindspore import Tensor, mint
        >>> ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")
        >>> query = Tensor(np.ones((1, 2, 8, 8)), ms.float16)
        >>> key = Tensor(np.ones((1, 2, 8, 8)), ms.float16)
        >>> value = Tensor(np.ones((1, 2, 8, 8)), ms.float16)
        >>> dy = Tensor(np.ones((1, 2, 8, 8)), ms.float16)
        >>> attention_out, softmax_max, softmax_sum, _, _, _, _ = \\
        ...     mint.npu.npu_fusion_attention(query, key, value, 2, "BNSD", scale=0.125)
        >>> dq, dk, dv, dpse, dsink = mint.npu.npu_fusion_attention_grad(
        ...     query, key, value, dy, 2, "BNSD", softmax_max=softmax_max, softmax_sum=softmax_sum,
        ...     attention_in=attention_out, scale_value=0.125)
        >>> print(dq.shape, dq.dtype)
        (1, 2, 8, 8) Float16
    """
    seed_tensor = Tensor(seed, dtype=mstype.int64)
    offset_tensor = Tensor(offset, dtype=mstype.int64)
    numels_tensor = Tensor(numels, dtype=mstype.int64)
    outputs = _npu_fusion_attention_grad(
        query, key, value, dy, head_num, input_layout, pse, padding_mask, atten_mask, softmax_max, softmax_sum,
        softmax_in, attention_in, float(scale_value), float(keep_prob), pre_tockens, next_tockens, inner_precise,
        seed_tensor, offset_tensor, numels_tensor, prefix, actual_seq_qlen, actual_seq_kvlen, sparse_mode,
        gen_mask_parallel, sync, softmax_layout if softmax_layout else None, sink)
    dquery, dkey, dvalue, dpse, dsink = outputs
    if pse is None:
        dpse = None
    return dquery, dkey, dvalue, dpse, dsink


def npu_gather_backward(grad, self_size, dim, index, sparse_grad):
    r"""
    Computes the gradient of ``torch_npu.npu_gather`` on Ascend NPU.

    The dense output is first created with zero values using `self_size` and then
    updated by scatter-adding `grad` along `dim` according to `index`.

    Note:
        Only Ascend PyNative execution is supported. ``sparse_grad=True`` (sparse COO
        output) is not supported by the current implementation and is rejected explicitly.

    Args:
        grad (Tensor): Gradient of the gathered output.
        self_size (Union[tuple[int], list[int]]): Shape of the original gathered input.
        dim (int): Gather dimension.
        index (Tensor): Gather index.
        sparse_grad (bool): Whether to return a sparse COO tensor. Only ``False`` is supported.

    Returns:
        Tensor, the gradient with shape ``self_size`` and the same dtype as `grad`.

    Raises:
        ValueError: If ``sparse_grad`` is ``True``.

    Supported Platforms:
        ``Ascend``
    """
    if sparse_grad:
        raise ValueError("For npu_gather_backward, sparse_grad=True is not supported.")
    return _npu_gather_backward(grad, tuple(self_size), dim, index, sparse_grad)


def npu_moe_token_unpermute(permuted_tokens, sorted_indices, probs=None, padded_mode=False, restore_shape=None):
    r"""
    Unpermutes MoE token representations according to `sorted_indices`, optionally
    weighting and summing them with `probs`.

    When `probs` is provided, let :math:`topK` be ``probs.shape[1]`` and
    :math:`tokens` be ``sorted_indices.shape[0] // topK``:

    .. math::

        O_i = \sum_{j=0}^{topK - 1} P_{i, j} \cdot T_{S_{i \cdot topK + j}}

    When `probs` is ``None``, :math:`topK = 1` and :math:`O_i = T_{S_i}`, where
    :math:`T` denotes `permuted_tokens`, :math:`S` denotes `sorted_indices`, and
    :math:`P` denotes `probs`.

    .. versionadded:: 3.0

    Note:
        - Supports Atlas A2 and Ascend 950 products in PyNative mode.
        - Supports first-order differentiation with respect to `permuted_tokens` and
          `probs`. Higher-order differentiation is not supported.
        - Currently only ``padded_mode=False`` is supported. On Atlas A2 products,
          ``topK`` must be less than or equal to 512.

    Args:
        permuted_tokens (Tensor): Permuted input tokens of shape
            :math:`(tokens\_num \times topK\_num, hidden\_size)`. Supported dtypes:
            float16, bfloat16, float32. Non-contiguous tensors are supported.
        sorted_indices (Tensor): 1-D tensor of shape :math:`(tokens\_num \times topK\_num)`
            specifying source positions in `permuted_tokens`. Supported dtype: int32.
            Values are in :math:`[0, tokens\_num \times topK\_num - 1]` without duplicates.
            Non-contiguous tensors are supported.
        probs (Tensor, optional): Routing probability weights of shape
            :math:`(tokens\_num, topK\_num)`. Supported dtypes: float16, bfloat16,
            float32. May differ in floating-point precision from `permuted_tokens`.
            When ``None``, :math:`topK\_num` is treated as 1. Default: ``None``.
        padded_mode (bool, optional): Whether padded mode is enabled. Currently only
            ``False`` is supported. Default: ``False``.
        restore_shape (Union[tuple[int], list[int]], optional): Target output shape used
            when `padded_mode` is ``True``. Default: ``None``.

    Returns:
        Tensor, unpermuted tokens of shape :math:`(tokens\_num, hidden\_size)` with the
        same dtype as `permuted_tokens`.

    Raises:
        TypeError: If `permuted_tokens` or `sorted_indices` is not a Tensor, or `probs`
            is neither ``None`` nor a Tensor.
        TypeError: If `permuted_tokens` or `probs` is not float16, bfloat16 or float32,
            or `sorted_indices` is not int32.
        TypeError: If `padded_mode` is not a bool, or `restore_shape` is neither ``None``
            nor a tuple/list of ints.
        ValueError: If `permuted_tokens` is not 2-D, `sorted_indices` is not 1-D, or
            `probs` (when provided) is not 2-D.
        ValueError: If the second dimension of `probs` is less than or equal to 0, or
            `padded_mode` is ``True``.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> import numpy as np
        >>> from mindspore import Tensor, mint
        >>> ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")
        >>> permuted_tokens = Tensor(
        ...     np.array([[1, 1], [2, 2], [3, 3], [4, 4], [1, 1], [2, 2], [3, 3], [4, 4]], np.float16)
        ... )
        >>> sorted_indices = Tensor(np.array([0, 4, 5, 1, 2, 6, 7, 3], np.int32))
        >>> probs = Tensor(np.ones((4, 2), np.float16) / 2)
        >>> out = mint.npu.npu_moe_token_unpermute(permuted_tokens, sorted_indices, probs=probs)
        >>> print(out)
        [[1. 1.]
         [2. 2.]
         [3. 3.]
         [4. 4.]]
    """
    return _npu_moe_token_unpermute(permuted_tokens, sorted_indices, probs, padded_mode, restore_shape)


def npu_moe_token_unpermute_grad(
    permuted_tokens, grad_unpermuted_tokens, sorted_indices, probs=None, padded_mode=False, restore_shape=None
):
    r"""
    Computes the first-order gradients of :func:`mindspore.mint.npu.npu_moe_token_unpermute`
    with respect to `permuted_tokens` and `probs`.

    .. versionadded:: 3.0

    Note:
        - Supports Atlas A2 and Ascend 950 products in PyNative mode.
        - Higher-order differentiation is not supported.
        - Currently only ``padded_mode=False`` is supported.

    Args:
        permuted_tokens (Tensor): Forward input tokens of shape
            :math:`(tokens\_num \times topK\_num, hidden\_size)`. Supported dtypes:
            float16, bfloat16, float32.
        grad_unpermuted_tokens (Tensor): Upstream gradient of the unpermuted output of
            shape :math:`(tokens\_num, hidden\_size)`. Supported dtypes: float16,
            bfloat16, float32.
        sorted_indices (Tensor): 1-D int32 tensor of shape
            :math:`(tokens\_num \times topK\_num)` from the forward pass.
        probs (Tensor, optional): Forward routing probabilities of shape
            :math:`(tokens\_num, topK\_num)`. Supported dtypes: float16, bfloat16,
            float32. Default: ``None``.
        padded_mode (bool, optional): Whether padded mode is enabled. Currently only
            ``False`` is supported. Default: ``False``.
        restore_shape (Union[tuple[int], list[int]], optional): Target output shape used
            when `padded_mode` is ``True``. Default: ``None``.

    Returns:
        tuple (Tensor), a tuple of two tensors ``(grad_permuted_tokens, grad_probs)``.

        - **grad_permuted_tokens** (Tensor) - Gradient with respect to `permuted_tokens`,
          with the same shape and dtype as `permuted_tokens`.
        - **grad_probs** (Tensor) - Gradient with respect to `probs` with the same shape
          and dtype as `probs` when `probs` is provided; otherwise a 0-D placeholder
          tensor with the same dtype as `grad_unpermuted_tokens`.

    Raises:
        TypeError: If `permuted_tokens`, `grad_unpermuted_tokens` or `sorted_indices` is
            not a Tensor, or `probs` is neither ``None`` nor a Tensor.
        TypeError: If `permuted_tokens`, `grad_unpermuted_tokens` or `probs` is not
            float16, bfloat16 or float32, or `sorted_indices` is not int32.
        TypeError: If `padded_mode` is not a bool, or `restore_shape` is neither ``None``
            nor a tuple/list of ints.
        ValueError: If `permuted_tokens` or `grad_unpermuted_tokens` is not 2-D,
            `sorted_indices` is not 1-D, or `probs` (when provided) is not 2-D.
        ValueError: If `padded_mode` is ``True``.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> import numpy as np
        >>> from mindspore import Tensor, mint
        >>> ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")
        >>> permuted_tokens = Tensor(np.array([[1, 2], [3, 4], [5, 6], [7, 8]], np.float16))
        >>> grad_out = Tensor(np.ones((2, 2), np.float16))
        >>> sorted_indices = Tensor(np.array([0, 2, 1, 3], np.int32))
        >>> probs = Tensor(np.array([[0.25, 0.75], [0.5, 0.5]], np.float32))
        >>> d_tokens, d_probs = mint.npu.npu_moe_token_unpermute_grad(
        ...     permuted_tokens, grad_out, sorted_indices, probs=probs
        ... )
        >>> print(d_tokens.shape, d_probs.shape)
        (4, 2) (2, 2)
    """
    return _npu_moe_token_unpermute_grad(
        permuted_tokens, grad_unpermuted_tokens, sorted_indices, probs, padded_mode, restore_shape
    )


def npu_grouped_matmul(*args, **kwargs):
    return list(_npu_grouped_matmul(*args, **kwargs))


def _grouped_matmul_signature():
    """Expose the public grouped-matmul signature while keeping *args overload forwarding."""
    keyword_defaults = (
        ('bias', None), ('scale', None), ('offset', None), ('antiquant_scale', None),
        ('antiquant_offset', None), ('per_token_scale', None), ('group_list', None),
        ('activation_input', None), ('activation_quant_scale', None), ('activation_quant_offset', None),
        ('split_item', 0), ('group_type', None), ('group_list_type', 0), ('act_type', 0),
        ('tuning_config', None), ('output_dtype', None), ('x_dtype', None), ('weight_dtype', None),
        ('scale_dtype', None), ('per_token_scale_dtype', None),
    )
    parameters = [
        inspect.Parameter('x', inspect.Parameter.POSITIONAL_OR_KEYWORD),
        inspect.Parameter('weight', inspect.Parameter.POSITIONAL_OR_KEYWORD),
    ]
    parameters += [inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=default)
                   for name, default in keyword_defaults]
    return inspect.Signature(parameters)


npu_grouped_matmul.__doc__ = _npu_grouped_matmul.__doc__
npu_grouped_matmul.__signature__ = _grouped_matmul_signature()


def npu_rotary_mul(input, r1, r2, rotary_mode='half', rotate=None):
    r"""
    Applies rotary position embedding (RoPE) to the input tensor.

    The computation is ``output = input * r1 + rotate(input) * r2``, where `r1` and
    `r2` are the cosine and sine rotation coefficients. The rotation pattern is
    selected by `rotary_mode`.

    .. versionadded:: 3.0

    Note:
        Supports Ascend A2 and Ascend 950 training products in PyNative mode.
        Ascend 950 additionally supports the ``quarter`` and ``interleave-half``
        rotary modes. The `rotate` parameter is supported only on Ascend A2/A3 and
        cannot be used together with backward propagation. Higher-order
        differentiation is not supported.

    Args:
        input (Tensor): Input tensor of dtype float16, bfloat16 or float32. The shape
            must be 3-D or 4-D.
        r1 (Tensor): Cosine rotation coefficient with the same dtype family as
            `input`. The shape must be 3-D or 4-D and broadcastable to `input`.
        r2 (Tensor): Sine rotation coefficient with the same dtype family as `input`.
            The shape must be 3-D or 4-D and broadcastable to `input`.
        rotary_mode (str, optional): Rotation mode. Valid values are ``"half"``,
            ``"interleave"``, and, on Ascend 950, ``"quarter"`` and
            ``"interleave-half"``. Default: ``"half"``.
        rotate (Tensor, optional): Optional 2-D equivalent transformation matrix used
            to apply the positional transformation to `input`. Supported only on
            Ascend A2/A3. Default: ``None``.

    Returns:
        Tensor, with the same shape and dtype as `input`.

    Raises:
        TypeError: If `input`, `r1` or `r2` is not a Tensor or has an unsupported
            dtype.
        TypeError: If `rotary_mode` is not a string or `rotate` is not a Tensor or
            ``None``.
        ValueError: If `input`, `r1` or `r2` is not 3-D or 4-D.
        ValueError: If `rotary_mode` is not a supported value for the current
            product.
        ValueError: If `rotate` is provided on Ascend 950 or is not 2-D.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> import numpy as np
        >>> from mindspore import Tensor, mint
        >>> ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")
        >>> x = Tensor(np.random.rand(2, 2, 5, 128).astype(np.float32))
        >>> r1 = Tensor(np.random.rand(1, 2, 1, 128).astype(np.float32))
        >>> r2 = Tensor(np.random.rand(1, 2, 1, 128).astype(np.float32))
        >>> y = mint.npu.npu_rotary_mul(x, r1, r2)
        >>> print(y.shape)
        (2, 2, 5, 128)
    """
    return _npu_rotary_mul(input, r1, r2, rotary_mode, rotate)


def npu_rotary_mul_backward(grad, input, r1, r2, rotary_mode='half'):
    r"""
    Computes the first-order gradients of :func:`mindspore.mint.npu.npu_rotary_mul`.

    .. versionadded:: 3.0

    Note:
        Supports Ascend A2 and Ascend 950 training products in PyNative mode.
        Only first-order differentiation is supported. This interface does not
        accept the `rotate` parameter and cannot be used for the forward call that
        passed `rotate`.

    Args:
        grad (Tensor): Gradient of the forward output, with dtype float16, bfloat16
            or float32 and shape 3-D or 4-D.
        input (Tensor): Forward input of dtype float16, bfloat16 or float32 and shape
            3-D or 4-D.
        r1 (Tensor): Forward cosine rotation coefficient of dtype float16, bfloat16
            or float32 and shape 3-D or 4-D.
        r2 (Tensor): Forward sine rotation coefficient of dtype float16, bfloat16 or
            float32 and shape 3-D or 4-D.
        rotary_mode (str, optional): Forward rotation mode. Valid values are
            ``"half"``, ``"interleave"``, and, on Ascend 950, ``"quarter"`` and
            ``"interleave-half"``. Default: ``"half"``.

    Returns:
        tuple (Tensor), a tuple of three tensors ``(dx, dcos, dsin)``.

        - **dx** (Tensor) - Gradient of `input`, with the same shape as `input`
          and the same dtype as `input`.
        - **dcos** (Tensor) - Gradient of `r1`, with the same shape as `r1` and
          the same dtype as `input`.
        - **dsin** (Tensor) - Gradient of `r2`, with the same shape as `r2` and
          the same dtype as `input`.

    Raises:
        TypeError: If any input is not a Tensor or has an unsupported dtype.
        TypeError: If `rotary_mode` is not a string.
        ValueError: If any tensor input is not 3-D or 4-D.
        ValueError: If `rotary_mode` is not a supported value for the current
            product.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> import numpy as np
        >>> from mindspore import Tensor, mint
        >>> ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")
        >>> grad = Tensor(np.random.rand(2, 2, 5, 128).astype(np.float32))
        >>> x = Tensor(np.random.rand(2, 2, 5, 128).astype(np.float32))
        >>> r1 = Tensor(np.random.rand(1, 2, 1, 128).astype(np.float32))
        >>> r2 = Tensor(np.random.rand(1, 2, 1, 128).astype(np.float32))
        >>> dx, dcos, dsin = mint.npu.npu_rotary_mul_backward(grad, x, r1, r2)
        >>> print(dx.shape, dcos.shape, dsin.shape)
        (2, 2, 5, 128) (1, 2, 1, 128) (1, 2, 1, 128)
    """
    return _npu_rotary_mul_backward(grad, input, r1, r2, rotary_mode)


def npu_moe_token_permute(tokens, indices, num_out_tokens=None, padded_mode=False):
    r"""
    Permutes the input tokens according to the expert indices and returns the
    permutation used to restore the original order.

    When `padded_mode` is ``False``, `indices` has shape :math:`(num\_tokens,)` or
    :math:`(num\_tokens, topk)`. The flattened indices are sorted stably by expert
    id, and each token is repeated for every selected expert. The returned
    `sorted_indices` is the inverse permutation: for the :math:`i`-th token slot,
    ``sorted_indices[i]`` is its position in the permuted tensor.

    .. versionadded:: 3.0

    Note:
        Supports Ascend A2 and Ascend 950 training products in PyNative mode.
        The first-order gradient with respect to `tokens` is supported. Higher-order
        differentiation is not supported. `padded_mode=True` is not supported.

    Args:
        tokens (Tensor): Input tokens of dtype float16, bfloat16 or float32. Ascend 950
            also supports int8; other Ascend products reject int8. The shape is
            :math:`(num\_tokens, hidden\_size)`.
        indices (Tensor): Expert indices of dtype int32 or int64. The shape is
            :math:`(num\_tokens,)` or :math:`(num\_tokens, topk)`. When it is 1-D,
            `topk` is treated as 1.
        num_out_tokens (int, optional): Number of permuted tokens to keep. ``None`` or
            ``0`` keeps all :math:`num\_tokens \times topk` tokens, a positive value
            keeps at most that many tokens, and a negative value keeps
            :math:`num\_tokens \times topk + num\_out\_tokens` tokens. Default: ``None``.
        padded_mode (bool, optional): Whether `indices` is padding-mode data. Only
            ``False`` is supported. Default: ``False``.

    Returns:
        tuple (Tensor), a tuple of two tensors.

        - **permuted_tokens** (Tensor) - The permuted tokens with the same dtype as
          `tokens` and shape :math:`(actual\_num\_out\_tokens, hidden\_size)`.
        - **sorted_indices** (Tensor) - The int32 indices that map each flattened
          original token slot to its position in the permuted output.

    Raises:
        TypeError: If `tokens` or `indices` is not a Tensor.
        TypeError: If `tokens` has an unsupported dtype, or int8 tokens are used on a
            product other than Ascend 950.
        TypeError: If `indices` dtype is not int32 or int64.
        TypeError: If `num_out_tokens` is not an integer or `padded_mode` is not a bool.
        ValueError: If `tokens` is not 2-D or `indices` is not 1-D or 2-D.
        ValueError: If `padded_mode` is ``True``.
        ValueError: If `num_out_tokens` produces a negative output size.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> import numpy as np
        >>> from mindspore import Tensor, mint
        >>> ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")
        >>> tokens = Tensor(np.array([[1, 1], [2, 2], [3, 3], [4, 4]], np.float16))
        >>> indices = Tensor(np.array([0, 1, 1, 0], np.int32))
        >>> permuted, sorted_indices = mint.npu.npu_moe_token_permute(tokens, indices)
        >>> print(permuted.shape, sorted_indices.shape)
        (4, 2) (4,)
    """
    return _npu_moe_token_permute(tokens, indices, num_out_tokens, padded_mode)


def npu_moe_token_permute_grad(tokens, grad_permuted_tokens, indices, sorted_indices, padded_mode=False):
    r"""
    Computes the first-order gradient of :func:`mindspore.mint.npu.npu_moe_token_permute`
    with respect to `tokens`.

    The gradient of each permuted slot is scattered back to the token row that produced
    it. Slots whose permuted position is outside `grad_permuted_tokens` are ignored,
    which supports the `num_out_tokens` truncation of the forward result.

    .. versionadded:: 3.0

    Note:
        Supports Ascend A2 and Ascend 950 training products in PyNative mode.
        Higher-order differentiation is not supported. `padded_mode=True` is not
        supported.

    Args:
        tokens (Tensor): Original forward input of dtype float16, bfloat16 or float32
            and shape :math:`(num\_tokens, hidden\_size)`.
        grad_permuted_tokens (Tensor): Gradient of the forward permuted tokens with the
            same dtype as `tokens` and shape
            :math:`(actual\_num\_out\_tokens, hidden\_size)`.
        indices (Tensor): Original forward expert indices of dtype int32 or int64 and
            shape :math:`(num\_tokens,)` or :math:`(num\_tokens, topk)`.
        sorted_indices (Tensor): The int32 indices returned by the forward call.
        padded_mode (bool, optional): Whether `indices` is padding-mode data. Only
            ``False`` is supported. Default: ``False``.

    Returns:
        Tensor, the gradient with respect to `tokens`, with the same shape and dtype
        as `tokens`.

    Raises:
        TypeError: If `tokens`, `grad_permuted_tokens`, `indices` or `sorted_indices`
            is not a Tensor or has an unsupported dtype.
        TypeError: If `grad_permuted_tokens` dtype differs from `tokens` dtype.
        TypeError: If `padded_mode` is not a bool.
        ValueError: If `tokens` or `grad_permuted_tokens` is not 2-D.
        ValueError: If `indices` is not 1-D or 2-D, or `sorted_indices` is not 1-D.
        ValueError: If `padded_mode` is ``True``.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> import numpy as np
        >>> from mindspore import Tensor, mint
        >>> ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")
        >>> tokens = Tensor(np.array([[1, 1], [2, 2], [3, 3], [4, 4]], np.float16))
        >>> indices = Tensor(np.array([0, 1, 1, 0], np.int32))
        >>> permuted, sorted_indices = mint.npu.npu_moe_token_permute(tokens, indices)
        >>> grad = mint.npu.npu_moe_token_permute_grad(tokens, permuted, indices, sorted_indices)
        >>> print(grad.shape, grad.dtype)
        (4, 2) Float16
    """
    return _npu_moe_token_permute_grad(tokens, grad_permuted_tokens, indices, sorted_indices, padded_mode)


def npu_sparse_flash_attention(query, key, value, sparse_indices, scale_value, *, block_table=None,
                               actual_seq_lengths_query=None, actual_seq_lengths_kv=None, query_rope=None,
                               key_rope=None, sparse_block_size=1, layout_query="BSND", layout_kv="BSND",
                               sparse_mode=3, pre_tokens=9223372036854775807, next_tokens=9223372036854775807,
                               attention_mode=0, return_softmax_lse=False, sinks=None):
    r"""
    Computes sparse flash attention on Ascend NPU.

    Note:
        ``value`` may be ``None`` and ``sinks`` may be provided, matching the upstream
        ``torch_npu.npu_sparse_flash_attention`` interface. When ``sinks`` is provided the
        ACLNN V2 path is used.

    Args:
        query (Tensor): Query tensor.
        key (Tensor): Key tensor.
        value (Tensor, optional): Value tensor. Default: ``None``.
        sparse_indices (Tensor): Sparse block indices.
        scale_value (float): Scale factor.

    Keyword Args:
        block_table (Tensor, optional): Paged KV block table. Default: ``None``.
        actual_seq_lengths_query (Tensor, optional): Query sequence lengths. Default: ``None``.
        actual_seq_lengths_kv (Tensor, optional): Key/value sequence lengths. Default: ``None``.
        query_rope (Tensor, optional): Query rope part. Default: ``None``.
        key_rope (Tensor, optional): Key rope part. Default: ``None``.
        sparse_block_size (int, optional): Sparse block size. Default: ``1``.
        layout_query (str, optional): Query layout. Default: ``"BSND"``.
        layout_kv (str, optional): Key/value layout. Default: ``"BSND"``.
        sparse_mode (int, optional): Sparse mode. Default: ``3``.
        pre_tokens (int, optional): Previous token count. Default: ``9223372036854775807``.
        next_tokens (int, optional): Next token count. Default: ``9223372036854775807``.
        attention_mode (int, optional): Attention mode. Default: ``0``.
        return_softmax_lse (bool, optional): Whether to return softmax LSE. Default: ``False``.
        sinks (Tensor, optional): Attention sink values. Default: ``None``. ``sinks`` is supported for the
            forward pass only; requesting gradients with ``sinks`` is rejected because sinks do not
            contribute to gradients (aligned with the upstream PTA derivative limitation).

    Returns:
        tuple[Tensor, Tensor, Tensor], attention output, softmax max and softmax sum.

    Supported Platforms:
        ``Ascend``
    """
    if value is None:
        value = query[0:0].reshape((0,))
    layout_query = layout_query.upper()
    layout_kv = layout_kv.upper()
    return _npu_sparse_flash_attention(query, key, value, sparse_indices, scale_value, block_table,
                                       actual_seq_lengths_query, actual_seq_lengths_kv, query_rope, key_rope,
                                       sparse_block_size, layout_query, layout_kv, sparse_mode, pre_tokens,
                                       next_tokens, attention_mode, return_softmax_lse, sinks)


def npu_sparse_lightning_indexer_grad_kl_loss(
        query, key, query_index, key_index, weights, sparse_indices, softmax_max,
        softmax_sum, scale_value, *, query_rope=None, key_rope=None,
        actual_seq_qlen=None, actual_seq_klen=None, layout='BSND', sparse_mode=3,
        pre_tokens=9223372036854775807, next_tokens=9223372036854775807, sinks=None):
    r"""
    Computes sparse Lightning Indexer gradients and the fused KL divergence loss.

    .. versionadded:: 3.0

    Note:
        Supports Ascend PyNative mode on A2/A5; `sinks` requires Ascend 950.
        Directly computes gradients; differentiating its outputs is unsupported.
        On Ascend 950 + CANN 9.3.0-beta.1 both rotary inputs are required and
        `softmax_max` must be float32; these are recorded backend differences.
        Scalar conversion uses the framework double helper with its finite fallback.

    Args:
        query (Tensor): Main attention queries, float16/bfloat16, shape
            :math:`(B,S_1,N_1,512)` (BSND) or :math:`(T_1,N_1,512)` (TND).
        key (Tensor): Main attention keys, same dtype as `query`, shape
            :math:`(B,S_2,1,512)` or :math:`(T_2,1,512)`.
        query_index (Tensor): Indexer queries, same dtype as `query`, shape
            :math:`(B,S_1,N_i,128)` or :math:`(T_1,N_i,128)`.
        key_index (Tensor): Indexer keys, same dtype as `query`, shape
            :math:`(B,S_2,1,128)` or :math:`(T_2,1,128)`.
        weights (Tensor): Indexer head weights, same dtype as `query` or float32,
            shape :math:`(B,S_1,N_i)` or :math:`(T_1,N_i)`.
        sparse_indices (Tensor): Selected key positions, int32, shape
            :math:`(B,S_1,1,K)` or :math:`(T_1,1,K)`; unused positions are -1.
        softmax_max (Tensor): Main attention softmax maxima, float16/bfloat16/float32,
            shape :math:`(B,1,S_1,N_1)` or :math:`(1,T_1,N_1)`.
        softmax_sum (Tensor): Main attention softmax sums, float32, same shape as
            `softmax_max`, consistent with inputs and selected context.
        scale_value (float): Scale applied to main attention query/key scores.

    Keyword Args:
        query_rope (Tensor, optional): Rotary query components, shape
            :math:`(B,S_1,N_1,64)` or :math:`(T_1,N_1,64)`. Default: ``None``.
        key_rope (Tensor, optional): Rotary key components, shape
            :math:`(B,S_2,1,64)` or :math:`(T_2,1,64)`. Default: ``None``.
        actual_seq_qlen (Union[tuple[int], list[int]], optional): Cumulative query
            lengths, required for TND. Default: ``None``.
        actual_seq_klen (Union[tuple[int], list[int]], optional): Cumulative key
            lengths, required for TND. Default: ``None``.
        layout (str, optional): ``'BSND'`` or ``'TND'``; ``None`` selects ``'BSND'``.
        sparse_mode (int, optional): Sparse attention mode; only 3 is supported.
        pre_tokens (int, optional): Preceding tokens in the attention window.
        next_tokens (int, optional): Following tokens in the attention window.
        sinks (Tensor, optional): Float32 attention sink values of shape :math:`(N_1,)`;
            supported only on Ascend 950. Default: ``None``.

    Returns:
        tuple[Tensor], ``(d_query_index, d_key_index, d_weights, loss)``; first
        three match their corresponding input shape/dtype, `loss` is float32 `(1,)`.

    Raises:
        TypeError: If an input type or tensor dtype is unsupported.
        ValueError: If `query`, `key`, or a supplied rotary input has invalid rank,
            or `sinks` is not one-dimensional.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> import numpy as np
        >>> from mindspore import Tensor, mint
        >>> ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")
        >>> q = Tensor(np.zeros((1, 1, 32, 512)), ms.float16)
        >>> k = Tensor(np.zeros((1, 1, 1, 512)), ms.float16)
        >>> qi = Tensor(np.zeros((1, 1, 8, 128)), ms.float16)
        >>> ki = Tensor(np.zeros((1, 1, 1, 128)), ms.float16)
        >>> w = Tensor(np.ones((1, 1, 8)), ms.float32)
        >>> indices = np.full((1, 1, 1, 1024), -1, np.int32)
        >>> indices[..., 0] = 0
        >>> maxima = Tensor(np.zeros((1, 1, 1, 32)), ms.float32)
        >>> sums = Tensor(np.ones((1, 1, 1, 32)), ms.float32)
        >>> qr = Tensor(np.zeros((1, 1, 32, 64)), ms.float16)
        >>> kr = Tensor(np.zeros((1, 1, 1, 64)), ms.float16)
        >>> outputs = mint.npu.npu_sparse_lightning_indexer_grad_kl_loss(
        ...     q, k, qi, ki, w, Tensor(indices), maxima, sums, 512 ** -0.5,
        ...     query_rope=qr, key_rope=kr)
        >>> print([out.shape for out in outputs])
        [(1, 1, 8, 128), (1, 1, 1, 128), (1, 1, 8), (1,)]
    """
    return _npu_sparse_lightning_indexer_grad_kl_loss(
        query, key, query_index, key_index, weights, sparse_indices, softmax_max,
        softmax_sum, scale_value, query_rope, key_rope, actual_seq_qlen,
        actual_seq_klen, layout, sparse_mode, pre_tokens, next_tokens, sinks)

"""nn functional"""

# Torch-compatible signatures intentionally reuse names such as ``pad``.
# pylint: disable=redefined-outer-name,redefined-builtin
import math
import numbers
import warnings
from typing import Optional, Tuple, List
import msadapter
import mindspore
from mindspore import ops, Tensor, mint
from mindspore.ops._primitive_cache import _get_cache_prim
from mindspore.ops.function import nn_func
from mindspore.ops.function.random_func import _get_seed, _set_prim_op_user_data
from mindspore.ops.operations import nn_ops

from ..configs import DEVICE_TARGET, on_orange_pi, use_pyboost, HAS_OP_PLUGIN

def conv_transpose2d(input, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1):
    return mint.nn.functional.conv_transpose2d(input, weight, bias=bias, stride=stride, padding=padding,
                                               output_padding=output_padding, groups=groups, dilation=dilation)

def gelu(input, *, approximate='none'):
    if use_pyboost():
        return mindspore.mint.nn.functional.gelu(input, approximate=approximate)
    return ops.gelu(input, approximate)

def relu(input, inplace=False):
    if use_pyboost():
        output = mint.nn.functional.relu(input)
    else:
        output = ops.relu(input)
    if inplace:
        input.copy_(output)
    return output

def tanh(input):
    if use_pyboost():
        return mindspore.mint.nn.functional.tanh(input)
    return ops.tanh(input)

def sigmoid(input):
    if use_pyboost() and not on_orange_pi():
        return mindspore.mint.nn.functional.sigmoid(input)
    return ops.sigmoid(input)

def silu(input, inplace=False):
    """Apply the SiLU activation function."""
    if DEVICE_TARGET == 'CPU' or on_orange_pi():
        output = input * sigmoid(input)
    elif use_pyboost():
        output = mint.nn.functional.silu(input)
    else:
        output = ops.silu(input)

    if inplace:
        input.copy_(output)
    return output


def cosine_embedding_loss(input1, input2, target, margin=0, size_average=None, reduce=None, reduction='mean'):
    return ops.cosine_embedding_loss(input1, input2, target, margin=margin, reduction=reduction)


def max_pool3d(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False):
    if input.dtype == mindspore.dtype.bfloat16:
        input = input.to(mindspore.float32)
        return ops.max_pool3d(input, kernel_size, stride=stride, padding=padding, dilation=dilation,
                              ceil_mode=ceil_mode,
                              return_indices=return_indices).to(mindspore.bfloat16)
    return ops.max_pool3d(input, kernel_size, stride=stride, padding=padding, dilation=dilation, ceil_mode=ceil_mode,
                          return_indices=return_indices)


def hardshrink(input, lambd=0.5):
    if use_pyboost():
        return mint.nn.functional.hardshrink(input, lambd=lambd)
    return ops.hardshrink(input, lambd=lambd)


def softshrink(input, lambd=0.5):
    if use_pyboost():
        return mindspore.mint.nn.functional.softshrink(input, lambd)
    return ops.softshrink(input, lambd)

def mish(input):
    return ops.mish(input)

def relu6(input):
    return ops.relu6(input)

def elu(input, alpha=1.0):
    if use_pyboost():
        return mindspore.mint.nn.functional.elu(input, alpha)
    return ops.elu(input, alpha)

def glu(input, dim=-1):
    return ops.glu(input, dim)

def softplus(input, beta=1, threshold=20):
    if use_pyboost():
        return mindspore.mint.nn.functional.softplus(input, beta, threshold)
    return ops.softplus(input, beta, threshold)

def logsigmoid(input):
    if use_pyboost():
        return mindspore.mint.nn.functional.logsigmoid(input)
    return ops.logsigmoid(input)

def leaky_relu(input, alpha=0.2, inplace=False):
    if use_pyboost():
        output = mint.nn.functional.leaky_relu(input, alpha)
    else:
        output = ops.leaky_relu(input, alpha)
    if inplace:
        input.copy_(output)
    return output

def prelu(input, weight):
    return ops.prelu(input, weight)

def celu(input, alpha=1., inplace=False):
    return ops.celu(input, alpha)

def selu(input, inplace=False):
    if use_pyboost():
        output = mint.nn.functional.selu(input)
    else:
        output = ops.selu(input)
    if inplace:
        input.copy_(output)
    return output

def hardsigmoid(input, inplace=False):
    return ops.hardsigmoid(input)

def hardswish(input: Tensor, inplace: bool = False) -> Tensor:
    return ops.hardswish(input)


def adaptive_avg_pool1d(input, output_size):
    if use_pyboost():
        return mint.nn.functional.adaptive_avg_pool1d(input, output_size)
    return ops.adaptive_avg_pool1d(input, output_size)


def avg_pool1d(input, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True):
    return mindspore.mint.nn.functional.avg_pool1d(input, kernel_size, stride, padding, ceil_mode, count_include_pad)

def avg_pool2d(input, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True,
               divisor_override=None):
    """
    Perform 2D average pooling on the input array.

    Parameters:
    - input_array (numpy array): The input array to be pooled, shape (N, C, H, W).
    - pool_size (tuple): The size of the pooling window (pool_height, pool_width).
    - stride (tuple): The stride of the pooling window (stride_height, stride_width).
    - padding (int or tuple): The amount of zero-padding to add to all sides of the input array.
    - ceil_mode (bool): If True, use ceil instead of floor to compute the output length.
    - count_include_pad (bool): If True, include padding in the average calculation.

    Returns:
    - numpy array: The result of the average pooling operation.
    """
    if use_pyboost():
        return mindspore.ops.function.nn_func.avg_pool2d_ext(
            input, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override)
    if stride is None:
        stride = 1
    if divisor_override is None:
        divisor_override = 0
    return ops.avg_pool2d(input, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override)

def dropout(input, p=0.5, training=True, inplace=False):
    if not training or p == 0:
        return input
    if use_pyboost() and not on_orange_pi():
        output = mint.nn.functional.dropout(input, p, training)
    else:
        output = ops.dropout(input, p, training)
    if inplace:
        input.copy_(output)
    return output

def dropout2d(input, p=0.5, training=False, inplace=False):
    if use_pyboost():
        output = mint.nn.functional.dropout2d(input, p, training)
    else:
        output = ops.dropout2d(input, p, training)
    if inplace:
        input.copy_(output)
    return output

def drop_and_mask(keep_prob, seed=None):
    seed0, seed1 = _get_seed(seed, "dropout")
    dropout_op = ops.Dropout(keep_prob=keep_prob, Seed0=seed0, Seed1=seed1)
    dropout_op = _set_prim_op_user_data(dropout_op, "random_cache", False)
    out, mask = dropout_op(input)
    return out, mask

dense_ = ops.Dense()
def linear(input, weight, bias=None):
    """Apply a linear transformation with optional bias."""
    if use_pyboost():
        return mindspore.mint.nn.functional.linear(input, weight, bias)
    return dense_(input, weight, bias)

def binary_cross_entropy_with_logits(input, target, weight=None, reduction='mean', pos_weight=None):
    if input.shape != target.shape:
        target = target.unsqueeze(1).expand_as(input).to(input.dtype)
    if use_pyboost():
        return mindspore.mint.nn.functional.binary_cross_entropy_with_logits(
            input, target, weight, reduction, pos_weight)
    return ops.binary_cross_entropy_with_logits(input, target.astype(input.dtype), weight, pos_weight, reduction)

def gumbel_softmax(logits: Tensor, tau: float = 1, hard: bool = False, eps: float = 1e-10, dim: int = -1) -> Tensor:
    """Sample from a Gumbel-softmax distribution."""
    if eps != 1e-10:
        warnings.warn("`eps` parameter is deprecated and has no effect.")

    uniform_samples = _get_cache_prim(ops.UniformReal)()(logits.shape)
    gumbels = -ops.log(-ops.log(uniform_samples + eps) + eps) # ~Gumbel(0, 1)
    gumbels = (logits + gumbels) / tau  # ~Gumbel(logits,tau)
    y_soft = softmax(gumbels, dim)

    if hard:
        # Straight through.
        index = y_soft.argmax(dim)
        y_hard = one_hot(index, logits.shape[dim])
        ret = ops.stop_gradient(y_hard - y_soft) + y_soft
    else:
        # Reparametrization trick.
        ret = y_soft
    return ret

def log_softmax(input, dim=None, dtype=None):
    if use_pyboost():
        return mindspore.mint.nn.functional.log_softmax(input, dim=dim, dtype=dtype)
    if dim is None:
        dim = -1
    out = ops.log_softmax(input, dim)
    if dtype is not None:
        out = out.to(dtype)
    return out

def embedding(input, weight, padding_idx=None, max_norm=None, norm_type=2.0, scale_grad_by_freq=False):
    if use_pyboost():
        return mindspore.mint.nn.functional.embedding(
            input, weight, padding_idx, max_norm, norm_type, scale_grad_by_freq)
    return ops.gather(weight, input, 0)

def rms_norm(input, normalized_shape, weight=None, eps=None):
    """Apply RMS normalization."""
    if isinstance(normalized_shape, int):
        normalized_shape = (normalized_shape,)
    else:
        normalized_shape = tuple(normalized_shape)

    if len(normalized_shape) == 0:
        raise RuntimeError("normalized_shape must contain at least one dimension")
    if input.ndim < len(normalized_shape):
        raise RuntimeError(
            f"Expected input with at least {len(normalized_shape)} dims, but got {input.ndim}"
        )

    input_shape_suffix = tuple(input.shape[-len(normalized_shape):])
    if input_shape_suffix != normalized_shape:
        raise RuntimeError(
            f"Given normalized_shape={normalized_shape}, expected input with shape "
            f"[*{normalized_shape}], but got input of shape {tuple(input.shape)}"
        )

    if eps is None:
        eps = msadapter.finfo(input.dtype).eps

    if weight is None:
        weight = ops.ones(normalized_shape, input.dtype)

    output = ops.rms_norm(input, weight, eps)
    if isinstance(output, (tuple, list)):
        output = output[0]
    return output

def fast_gelu(x):
    return ops.fast_gelu(x)

def swiglu(x, dim=-1):
    return ops.swiglu(x, dim)

def apply_rotary_pos_emb(query, key, cos, sin, position_ids, cos_format=0):
    return mindspore.ops.auto_generate.gen_ops_def.apply_rotary_pos_emb_(
        query, key, cos, sin, position_ids, cos_format
    )

def pad(input, pad, mode='constant', value=0.0):
    if isinstance(pad, tuple):
        pad = tuple(p if isinstance(p, int) else p.item() for p in pad)
    if use_pyboost():
        return mindspore.mint.nn.functional.pad(input, pad, mode, value)
    if mode in ['reflect', 'circular']:
        return ops.pad(input, pad, mode)
    return ops.pad(input, pad, mode, value)

def nll_loss(input, target, weight=None, ignore_index=-100, reduction='mean', label_smoothing=0.0):
    if use_pyboost():
        return mindspore.mint.nn.functional.nll_loss(input, target, weight, ignore_index, reduction)
    return _inner_nll_loss(input, target, weight, ignore_index, reduction, label_smoothing)

def cross_entropy(input, target, weight=None, ignore_index=-100, reduction='mean', label_smoothing=0.0):
    if input.dtype == mindspore.float16:
        input = input.to(mindspore.float32)
    class_dim = 0 if input.ndim == 1 else 1
    if target.dtype in [mindspore.float32, mindspore.float16, mindspore.bfloat16]:
        return _cross_entropy(input, target, class_dim, weight, reduction, label_smoothing)
    return nll_loss(log_softmax(input, class_dim), target, weight, ignore_index, reduction, label_smoothing)

def _cross_entropy(inputs, target, target_dim, weight=None, reduction='mean', label_smoothing=0.0):
    """cross entropy inner function"""
    class_dim = 0 if inputs.ndim == 1 else 1
    n_classes = inputs.shape[class_dim]
    inputs = log_softmax(inputs, class_dim)
    if label_smoothing > 0.0:
        target = target * (1 - label_smoothing) + label_smoothing / n_classes

    if weight is None:
        weight = ops.ones_like(inputs)
    elif inputs.ndim != 1:
        broadcast_shape = [1 for _ in range(inputs.ndim)]
        broadcast_shape[1] = weight.shape[0]
        weight = weight.reshape(broadcast_shape)

    if reduction == 'mean':
        return -(inputs * target * weight).sum() / (inputs.size / n_classes)
    if reduction == 'sum':
        return -(inputs * target * weight).sum()
    return -(inputs * target * weight).sum(class_dim)

def _inner_nll_loss(inputs, target, weight=None, ignore_index=-100, reduction='mean', label_smoothing=0.0):
    """Compute the inner negative log-likelihood loss."""
    ndim = inputs.ndim
    if ndim == 2:
        ret = _nll_loss(inputs, target, -1, weight, ignore_index, reduction, label_smoothing)
    elif ndim == 4:
        ret = _nll_loss(inputs, target, 1, weight, ignore_index, reduction, label_smoothing)
    elif ndim == 1:
        ret = _nll_loss(inputs, target, 0, weight, ignore_index, reduction, label_smoothing)
    else:
        n = inputs.shape[0]
        c = inputs.shape[1]
        out_size = (n,) + inputs.shape[2:]
        inputs = inputs.view((n, c, 1, -1))
        target = target.view((n, 1, -1))
        if reduction != 'none':
            ret = _nll_loss(inputs, target, 1, weight, ignore_index, reduction, label_smoothing)
        else:
            ret = _nll_loss(inputs, target, 1, weight, ignore_index, label_smoothing=label_smoothing)
            ret = ret.view(out_size)
    return ret

def _nll_loss(inputs, target, target_dim=-1, weight=None, ignore_index=None, reduction='none', label_smoothing=0.0):
    """nll loss inner function"""
    if target.ndim == inputs.ndim - 1:
        target = target.expand_dims(target_dim)
    if ignore_index is not None:
        non_pad_mask = ops.equal(target, ignore_index)
        target = target.masked_fill(non_pad_mask, ops.cast(0, target.dtype))
    else:
        non_pad_mask = target
    if weight is not None:
        loss_weights = ops.gather(weight, target, 0)
        orig_shape = inputs.shape
        if inputs.ndim != 2:
            inputs = inputs.view(orig_shape[:2] + (-1,))
            weight = weight.view(weight.shape + (1,))
        weighted_inputs = inputs * weight
        weighted_inputs = weighted_inputs.view(orig_shape)
        loss = ops.neg(ops.gather_d(weighted_inputs, target_dim, target))
        smooth_loss = ops.neg(weighted_inputs.sum(axis=target_dim, keepdims=True))
    else:
        loss = ops.neg(ops.gather_d(inputs, target_dim, target))
        smooth_loss = ops.neg(inputs.sum(axis=target_dim, keepdims=True))
        loss_weights = ops.ones_like(loss)

    if ignore_index is not None:
        loss = loss.masked_fill(non_pad_mask, ops.cast(0, loss.dtype))
        loss_weights = loss_weights.masked_fill(non_pad_mask, ops.cast(0, loss_weights.dtype))
        smooth_loss = smooth_loss.masked_fill(non_pad_mask, ops.cast(0, smooth_loss.dtype))

    loss = loss.squeeze(target_dim)
    smooth_loss = smooth_loss.squeeze(target_dim)

    if reduction == 'sum':
        loss = loss.sum()
        smooth_loss = smooth_loss.sum()
    if reduction == 'mean':
        loss = loss.sum() / loss_weights.sum()
        smooth_loss = smooth_loss.sum() / loss_weights.sum()

    eps_i = label_smoothing / inputs.shape[target_dim]
    if label_smoothing != 0:
        loss = (1. - label_smoothing) * loss + eps_i * smooth_loss

    return loss

def mse_loss(input, target, reduction='mean'):
    if use_pyboost():
        return mindspore.mint.nn.functional.mse_loss(input, target, reduction)
    return ops.mse_loss(input, target, reduction)

def l1_loss(input, target, reduction='mean'):
    if use_pyboost():
        return mindspore.mint.nn.functional.nll_loss(input, target, reduction)
    return ops.l1_loss(input, target, reduction)

def smooth_l1_loss(input, target, beta=1.0, reduction='none'):
    if use_pyboost():
        # pylint: disable=arguments-out-of-order
        return mindspore.mint.nn.functional.smooth_l1_loss(input, target, beta, reduction)
    input = input.to(mindspore.float32)
    target = target.to(mindspore.float32)
    return ops.smooth_l1_loss(input, target, beta, reduction)

def kl_div(logits, labels, reduction='mean', log_target=False):
    if log_target:
        labels = ops.log(labels)
    return ops.kl_div(logits, labels, reduction)

def manual_softmax(x, dim=-1):
    exp_x = ops.exp(x - ops.max(x, axis=dim, keepdims=True)[0])
    return exp_x / ops.sum(exp_x, dim=dim, keepdim=True)

def softmax(input, dim=-1, *, dtype=None):
    """Apply the softmax function along a dimension."""
    if use_pyboost():
        return mindspore.mint.nn.functional.softmax(input, dim, dtype=dtype)
    if dtype is not None:
        input = input.to(dtype)
    if dim is None:
        dim = -1
    if on_orange_pi():
        return manual_softmax(input, dim)
    softmax_ = _get_cache_prim(ops.Softmax)(dim)
    return softmax_(input)

def layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-5):
    """Apply layer normalization."""
    if weight is None:
        weight = ops.ones(normalized_shape, dtype=input.dtype)
    if bias is None:
        bias = ops.zeros(normalized_shape, dtype=input.dtype)
    if use_pyboost():
        return mindspore.mint.nn.functional.layer_norm(input, normalized_shape, weight, bias, eps)
    if weight is not None:
        begin_axis = input.ndim - weight.ndim
    else:
        begin_axis = -1
    _layer_norm = _get_cache_prim(ops.LayerNorm)(begin_axis, begin_axis, epsilon=eps)
    return _layer_norm(input, weight, bias)[0]

def interpolate(input, size=None, scale_factor=None, mode='nearest', align_corners=None,
                recompute_scale_factor=None, antialias=False):
    if use_pyboost():
        return mindspore.mint.nn.functional.interpolate(
            input, size, scale_factor, mode, align_corners, recompute_scale_factor)
    if input.dtype == mindspore.dtype.uint8 and input.device == 'cpu':
        input = input.to(mindspore.float32)
    return ops.interpolate(input, size, scale_factor, mode, align_corners, recompute_scale_factor)

def normalize(input, p=2.0, dim=1, eps=1e-6):
    r"""
    Normalize a tensor along a specified dimension.

    Args:
        input (Tensor): The input tensor to be normalized.
        p (float, optional): The power parameter for the normalization. Default is 2.0.
        dim (int, optional): The dimension along which to normalize the tensor. Default is 1.

    Returns:
        None

    Raises:
        TypeError: If the input is not a tensor.
        ValueError: If the specified dimension is out of range or if the power parameter is not a positive number.

    This function normalizes the input tensor along the specified dimension using the power parameter 'p'.
    The normalization is performed by dividing each element of the tensor by the Lp norm of the tensor
    along the specified dimension.
    The Lp norm is defined as the p-th root of the sum of the absolute values raised to the power of 'p'.
    The resulting tensor will have the same shape as the input tensor.
    """
    return input / ops.norm(input, ord=p, dim=dim, keepdim=True)

def batch_norm(input, running_mean, running_var, weight=None, bias=None, training=False, momentum=0.1, eps=1e-05):
    """Apply batch normalization."""

    if running_mean is None:
        running_mean = ops.ones(input.shape[1])
    if running_var is None:
        running_var = ops.zeros(input.shape[1])
    if weight is None:
        weight = ops.ones(input.shape[1])
    if bias is None:
        bias = ops.zeros(input.shape[1])

    if use_pyboost():
        return mindspore.mint.nn.functional.batch_norm(
            input,
            running_mean,
            running_var,
            weight,
            bias,
            training,
            momentum,
            eps
        )
    return ops.batch_norm(
        input,
        running_mean,
        running_var,
        weight,
        bias,
        training,
        momentum,
        eps
    )

def conv2d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    if use_pyboost():
        return mint.nn.functional.conv2d(input, weight, bias=bias, stride=stride, padding=padding, dilation=dilation,
                                         groups=groups)
    pad_mode = 'pad'
    if not isinstance(padding, (int, tuple)):
        pad_mode = padding

    return ops.conv2d(input, weight, bias=bias, stride=stride, pad_mode=pad_mode, padding=padding,
                      dilation=dilation, groups=groups)

def conv3d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    if use_pyboost():
        return mindspore.mint.nn.functional.conv3d(input, weight, bias, stride, padding, dilation, groups)
    raise ValueError(
        "Requires mindspore >= 2.3.0 by default, or set into pyboost mode by calling "
        "msadapter.config.set_byboost(True).")

def max_pool2d(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False):
    if use_pyboost():
        return mindspore.mint.nn.functional.max_pool2d(
            input, kernel_size, stride, padding, dilation, ceil_mode=ceil_mode,
            return_indices=return_indices)
    return ops.max_pool2d(input, kernel_size, stride, padding, dilation, ceil_mode=ceil_mode,
                          return_indices=return_indices)

def max_pool1d(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False):
    """Apply 1D max pooling."""
    if stride is None:
        stride = kernel_size

    kernel_size = (1, kernel_size)
    stride = (1, stride)
    padding = (0, padding)
    dilation = (1, dilation)

    input_2d = input.unsqueeze(2)

    if return_indices:
        output_2d, indices_2d = max_pool2d(input_2d, kernel_size, stride, padding, dilation, ceil_mode, return_indices)
        output_1d = output_2d.squeeze(2)
        indices_1d = indices_2d.squeeze(2)
        return output_1d, indices_1d
    output_2d = max_pool2d(input_2d, kernel_size, stride, padding, dilation, ceil_mode)
    output_1d = output_2d.squeeze(2)
    return output_1d

def group_norm(input, num_groups, weight=None, bias=None, eps=1e-5):
    """Apply group normalization."""
    if use_pyboost():
        return mindspore.mint.nn.functional.group_norm(input, num_groups, weight, bias, eps)

    input_shape = input.shape
    N = input_shape[0]
    C = input_shape[1]
    input_reshaped = input.view(1, N * num_groups, -1 if N!=0 else 1)
    outputs = batch_norm(input_reshaped, None, None, None, None, True, 0., eps)
    out = outputs.view(input_shape)
    affine_param_shape = [1] * input.ndim
    affine_param_shape[1] = C
    affine_param_shape = tuple(affine_param_shape)
    if weight is not None and bias is not None:
        out = bias.view(affine_param_shape).addcmul(out, weight.view(affine_param_shape), 1)
    elif weight is not None:
        out = out.mul(weight.view(affine_param_shape))
    elif bias is not None:
        out = out.add(bias.view(affine_param_shape))
    return out

def _in_projection(
    q,
    k,
    v,
    w_q,
    w_k,
    w_v,
    b_q=None,
    b_k=None,
    b_v=None,
):
    r"""
    Performs the in-projection step of the attention operation. This is simply
    a triple of linear projections, with shape constraints on the weights which
    ensure embedding dimension uniformity in the projected outputs.
    Output is a triple containing projection tensors for query, key and value.
    Args:
        q, k, v: query, key and value tensors to be projected.
        w_q, w_k, w_v: weights for q, k and v, respectively.
        b_q, b_k, b_v: optional biases for q, k and v, respectively.
    Shape:
        Inputs:
        - q: :math:`(Qdims..., Eq)` where Eq is the query embedding dimension and Qdims are any
            number of leading dimensions.
        - k: :math:`(Kdims..., Ek)` where Ek is the key embedding dimension and Kdims are any
            number of leading dimensions.
        - v: :math:`(Vdims..., Ev)` where Ev is the value embedding dimension and Vdims are any
            number of leading dimensions.
        - w_q: :math:`(Eq, Eq)`
        - w_k: :math:`(Eq, Ek)`
        - w_v: :math:`(Eq, Ev)`
        - b_q: :math:`(Eq)`
        - b_k: :math:`(Eq)`
        - b_v: :math:`(Eq)`
        Output: in output triple :math:`(q', k', v')`,
         - q': :math:`[Qdims..., Eq]`
         - k': :math:`[Kdims..., Eq]`
         - v': :math:`[Vdims..., Eq]`
    """
    Eq, Ek, Ev = q.shape[-1], k.shape[-1], v.shape[-1]
    assert w_q.shape == (
        Eq, Eq), f"expecting query weights shape of {(Eq, Eq)}, but got {w_q.shape}"
    assert w_k.shape == (
        Eq, Ek), f"expecting key weights shape of {(Eq, Ek)}, but got {w_k.shape}"
    assert w_v.shape == (
        Eq, Ev), f"expecting value weights shape of {(Eq, Ev)}, but got {w_v.shape}"
    assert b_q is None or b_q.shape == (
        Eq,), f"expecting query bias shape of {(Eq,)}, but got {b_q.shape}"
    assert b_k is None or b_k.shape == (
        Eq,), f"expecting key bias shape of {(Eq,)}, but got {b_k.shape}"
    assert b_v is None or b_v.shape == (
        Eq,), f"expecting value bias shape of {(Eq,)}, but got {b_v.shape}"
    return linear(q, w_q, b_q), linear(k, w_k, b_k), linear(v, w_v, b_v)

def _in_projection_packed(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    w: Tensor,
    b: Optional[Tensor] = None,
) -> List[Tensor]:
    r"""
    Performs the in-projection step of the attention operation, using packed weights.
    Output is a triple containing projection tensors for query, key and value.

    Args:
        q, k, v: query, key and value tensors to be projected. For self-attention,
            these are typically the same tensor; for encoder-decoder attention,
            k and v are typically the same tensor. (We take advantage of these
            identities for performance if they are present.) Regardless, q, k and v
            must share a common embedding dimension; otherwise their shapes may vary.
        w: projection weights for q, k and v, packed into a single tensor. Weights
            are packed along dimension 0, in q, k, v order.
        b: optional projection biases for q, k and v, packed into a single tensor
            in q, k, v order.

    Shape:
        Inputs:
        - q: :math:`(..., E)` where E is the embedding dimension
        - k: :math:`(..., E)` where E is the embedding dimension
        - v: :math:`(..., E)` where E is the embedding dimension
        - w: :math:`(E * 3, E)` where E is the embedding dimension
        - b: :math:`E * 3` where E is the embedding dimension

        Output:
        - in output list :math:`[q', k', v']`, each output tensor will have the
            same shape as the corresponding input tensor.
    """
    E = q.shape[-1]
    if k is v:
        if q is k:
            # self-attention
            # proj = linear(q, w, b)
            # # reshape to 3, E and not E, 3 is deliberate for better memory coalescing
            # # and keeping same order as chunk()
            # proj = proj.unflatten(-1, (3, E)).unsqueeze(0).swapaxes(0, -2).squeeze(-2)
            # return proj[0], proj[1], proj[2]
            return linear(q, w, b).chunk(3, axis=-1)
        # encoder-decoder attention
        w_q, w_kv = w.split([E, E * 2])
        if b is None:
            b_q = b_kv = None
        else:
            b_q, b_kv = b.split([E, E * 2])
        # q_proj = linear(q, w_q, b_q)
        # kv_proj = linear(k, w_kv, b_kv)
        # # reshape to 2, E and not E, 2 is deliberate for better memory coalescing
        # # and keeping same order as chunk()
        # kv_proj = kv_proj.unflatten(-1, (2, E)).unsqueeze(0).swapaxes(0, -2).squeeze(-2)
        # return (q_proj, kv_proj[0], kv_proj[1])
        return (linear(q, w_q, b_q),) + linear(k, w_kv, b_kv).chunk(2, axis=-1)
    w_q, w_k, w_v = w.chunk(3)
    if b is None:
        b_q = b_k = b_v = None
    else:
        b_q, b_k, b_v = b.chunk(3)
    return linear(q, w_q, b_q), linear(k, w_k, b_k), linear(v, w_v, b_v)

def repeat_kv(hidden_states, n_rep: int):
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states.unsqueeze(2).expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)

def _can_use_npu_fusion_attention(query, key, value, attn_mask, dropout_p, is_causal, query_length, key_length):
    """Check whether SDPA arguments fit the NPU fusion operator contract."""
    is_npu = query.device.type in ('npu', 'Ascend')
    is_bnsd = query.ndim == key.ndim == value.ndim == 4
    has_supported_dtype = query.dtype in (mindspore.float16, mindspore.bfloat16, mindspore.float32)
    has_supported_mask = attn_mask is None
    if attn_mask is not None and attn_mask.dtype == mindspore.dtype.bool and is_bnsd:
        batch_size, head_num = query.shape[:2]
        mask_shape = tuple(attn_mask.shape)
        has_supported_mask = (mask_shape == (query_length, key_length) or
                              (len(mask_shape) == 4 and
                               mask_shape[0] in (1, batch_size) and
                               mask_shape[1] in (1, head_num) and
                               mask_shape[2:] == (query_length, key_length)))
    has_supported_causal_shape = not is_causal or query_length == key_length
    has_supported_dropout = dropout_p < 1.0
    is_pynative = mindspore.get_context('mode') == mindspore.PYNATIVE_MODE
    return (is_npu and is_bnsd and has_supported_dtype and has_supported_mask and has_supported_causal_shape
            and has_supported_dropout and is_pynative)

def scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0,
                                 is_causal=False, scale=None, enable_gqa=False):
    """Apply scaled dot-product attention."""
    L, S = query.size(-2), key.size(-2)
    scale_factor = 1 / math.sqrt(query.size(-1)) if scale is None else scale

    if enable_gqa:
        key = repeat_kv(key, query.size(-3) // key.size(-3)).contiguous()
        value = repeat_kv(value, query.size(-3) // value.size(-3)).contiguous()

    # Ascend fusion supports the common BNSD contract, including Ascend 950/A5.
    # Keep other valid SDPA forms on the composite path below to preserve their semantics.
    if _can_use_npu_fusion_attention(query, key, value, attn_mask, dropout_p, is_causal, L, S):
        if attn_mask is not None:
            attn_mask = ~attn_mask

        sparse_mode = 0

        if is_causal:
            assert attn_mask is None
            attn_mask = msadapter.ones(2048, 2048, dtype=mindspore.dtype.bool, device=query.device).triu(diagonal=1)
            sparse_mode = 3

        head_num = query.shape[1]
        # Use the MindSpore primitive matching torch_npu.npu_fusion_attention.
        # Core dispatch maps NpuFusionAttention to HyperParallel's distributed op.
        attention_outputs = mint.npu.npu_fusion_attention(
            query, key, value, head_num=head_num, input_layout='BNSD',
            atten_mask=attn_mask, scale=scale_factor, keep_prob=1 - dropout_p,
            sparse_mode=sparse_mode)
        return attention_outputs[0]

    attn_bias_shape = (L, S) if attn_mask is None else attn_mask.shape
    attn_bias = msadapter.zeros(attn_bias_shape, dtype=query.dtype, device=query.device)

    if is_causal:
        assert attn_mask is None
        temp_mask = msadapter.ones(L, S, dtype=mindspore.dtype.bool, device=query.device).tril(diagonal=0)
        attn_bias = attn_bias.masked_fill(temp_mask.logical_not(), -math.inf)
        attn_bias.to(query.dtype)

    if attn_mask is not None:
        # return output
        if attn_mask.dtype == mindspore.dtype.bool:
            if attn_mask.ndim == 3:
                attn_mask = attn_mask.squeeze(0)
            attn_bias = attn_bias.masked_fill(attn_mask.logical_not(), -math.inf)
        else:
            attn_bias = attn_mask + attn_bias

    attn_weight = query @ key.transpose(-2, -1) * scale_factor
    attn_weight += attn_bias
    # Replacing an all-masked row with finite minimum values makes softmax
    # return a uniform distribution. Softmax over all -inf values is NaN, so
    # feed a finite row to softmax and zero the resulting weights afterwards.
    fully_masked_rows = ops.all(ops.isinf(attn_weight) & (attn_weight < 0), axis=-1, keep_dims=True)
    safe_attn_weight = ops.where(fully_masked_rows, ops.zeros_like(attn_weight), attn_weight)
    attn_weight = softmax(safe_attn_weight, dim=-1).to(query.dtype)
    attn_weight = ops.where(fully_masked_rows, ops.zeros_like(attn_weight), attn_weight)
    if dropout_p == 1.0:
        attn_weight = ops.zeros_like(attn_weight)
    else:
        attn_weight = dropout(attn_weight, dropout_p, training=True)
    return attn_weight @ value

def _mha_shape_check(query, key, value, key_padding_mask, attn_mask, num_heads):
    """Validate multi-head attention input shapes."""
    # Verifies the expected shape for `query, `key`, `value`, `key_padding_mask` and `attn_mask`
    # and returns if the input is batched or not.
    # Raises an error if `query` is not 2-D (unbatched) or 3-D (batched) tensor.

    # Shape check.
    if query.ndim == 3:
        # Batched Inputs
        is_batched = True
        assert key.ndim == 3 and value.ndim == 3, \
            ("For batched (3-D) `query`, expected `key` and `value` to be 3-D"
             f" but found {key.ndim}-D and {value.ndim}-D tensors respectively")
        if key_padding_mask is not None:
            assert key_padding_mask.ndim == 2, \
                ("For batched (3-D) `query`, expected `key_padding_mask` to be `None` or 2-D"
                 f" but found {key_padding_mask.ndim}-D tensor instead")
        if attn_mask is not None:
            assert attn_mask.ndim in (2, 3), \
                ("For batched (3-D) `query`, expected `attn_mask` to be `None`, 2-D or 3-D"
                 f" but found {attn_mask.ndim}-D tensor instead")
    elif query.ndim == 2:
        # Unbatched Inputs
        is_batched = False
        assert key.ndim == 2 and value.ndim == 2, \
            ("For unbatched (2-D) `query`, expected `key` and `value` to be 2-D"
             f" but found {key.ndim}-D and {value.ndim}-D tensors respectively")

        if key_padding_mask is not None:
            assert key_padding_mask.ndim == 1, \
                ("For unbatched (2-D) `query`, expected `key_padding_mask` to be `None` or 1-D"
                 f" but found {key_padding_mask.ndim}-D tensor instead")

        if attn_mask is not None:
            assert attn_mask.ndim in (2, 3), \
                ("For unbatched (2-D) `query`, expected `attn_mask` to be `None`, 2-D or 3-D"
                 f" but found {attn_mask.ndim}-D tensor instead")
            if attn_mask.ndim == 3:
                expected_shape = (num_heads, query.shape[0], key.shape[0])
                assert attn_mask.shape == expected_shape, \
                    (f"Expected `attn_mask` shape to be {expected_shape} but got {attn_mask.shape}")
    else:
        raise AssertionError(
            f"query should be unbatched 2D or batched 3D tensor but received {query.ndim}-D query tensor")

    return is_batched

def multi_head_attention_forward(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    embed_dim_to_check: int,
    num_heads: int,
    in_proj_weight: Optional[Tensor],
    in_proj_bias: Optional[Tensor],
    bias_k: Optional[Tensor],
    bias_v: Optional[Tensor],
    add_zero_attn: bool,
    dropout_p: float,
    out_proj_weight: Tensor,
    out_proj_bias: Optional[Tensor],
    training: bool = True,
    key_padding_mask: Optional[Tensor] = None,
    need_weights: bool = True,
    attn_mask: Optional[Tensor] = None,
    use_separate_proj_weight: bool = False,
    q_proj_weight: Optional[Tensor] = None,
    k_proj_weight: Optional[Tensor] = None,
    v_proj_weight: Optional[Tensor] = None,
    static_k: Optional[Tensor] = None,
    static_v: Optional[Tensor] = None,
    average_attn_weights: bool = True,
    is_causal: bool = False,
) -> Tuple[Tensor, Optional[Tensor]]:
    r"""
    Args:
        query, key, value: map a query and a set of key-value pairs to an output.
            See "Attention Is All You Need" for more details.
        embed_dim_to_check: total dimension of the model.
        num_heads: parallel attention heads.
        in_proj_weight, in_proj_bias: input projection weight and bias.
        bias_k, bias_v: bias of the key and value sequences to be added at dim=0.
        add_zero_attn: add a new batch of zeros to the key and
                       value sequences at dim=1.
        dropout_p: probability of an element to be zeroed.
        out_proj_weight, out_proj_bias: the output projection weight and bias.
        training: apply dropout if is ``True``.
        key_padding_mask: if provided, specified padding elements in the key will
            be ignored by the attention. This is an binary mask. When the value is True,
            the corresponding value on the attention layer will be filled with -inf.
        need_weights: output attn_output_weights.
            Default: `True`
            Note: `needs_weight` defaults to `True`, but should be set to `False`
            For best performance when attention weights are not needed.
            *Setting needs_weights to `True`
            leads to a significant performance degradation.*
        attn_mask: 2D or 3D mask that prevents attention to certain positions. A 2D mask will be broadcasted for all
            the batches while a 3D mask allows to specify a different mask for the entries of each batch.
        is_causal: If specified, applies a causal mask as attention mask, and ignores
            attn_mask for computing scaled dot product attention.
            Default: ``False``.
            .. warning::
                is_causal is provides a hint that the attn_mask is the
                causal mask.Providing incorrect hints can result in
                incorrect execution, including forward and backward
                compatibility.
        use_separate_proj_weight: the function accept the proj. weights for query, key,
            and value in different forms. If false, in_proj_weight will be used, which is
            a combination of q_proj_weight, k_proj_weight, v_proj_weight.
        q_proj_weight, k_proj_weight, v_proj_weight, in_proj_bias: input projection weight and bias.
        static_k, static_v: static key and value used for attention operators.
        average_attn_weights: If true, indicates that the returned ``attn_weights`` should be averaged across heads.
            Otherwise, ``attn_weights`` are provided separately per head. Note that this flag only has an effect
            when ``need_weights=True.``. Default: True


    Shape:
        Inputs:
        - query: :math:`(L, E)` or :math:`(L, N, E)` where L is the target sequence length, N is the batch size, E is
          the embedding dimension.
        - key: :math:`(S, E)` or :math:`(S, N, E)`, where S is the source sequence length, N is the batch size, E is
          the embedding dimension.
        - value: :math:`(S, E)` or :math:`(S, N, E)` where S is the source sequence length, N is the batch size, E is
          the embedding dimension.
        - key_padding_mask: :math:`(S)` or :math:`(N, S)` where N is the batch size, S is the source sequence length.
          If a FloatTensor is provided, it will be directly added to the value.
          If a BoolTensor is provided, the positions with the
          value of ``True`` will be ignored while the position with the value of ``False`` will be unchanged.
        - attn_mask: 2D mask :math:`(L, S)` where L is the target sequence length, S is the source sequence length.
          3D mask :math:`(N*num_heads, L, S)` where N is the batch size, L is the target sequence length,
          S is the source sequence length. attn_mask ensures that position i is allowed to attend the unmasked
          positions. If a BoolTensor is provided, positions with ``True``
          are not allowed to attend while ``False`` values will be unchanged. If a FloatTensor
          is provided, it will be added to the attention weight.
        - static_k: :math:`(N*num_heads, S, E/num_heads)`, where S is the source sequence length,
          N is the batch size, E is the embedding dimension. E/num_heads is the head dimension.
        - static_v: :math:`(N*num_heads, S, E/num_heads)`, where S is the source sequence length,
          N is the batch size, E is the embedding dimension. E/num_heads is the head dimension.

        Outputs:
        - attn_output: :math:`(L, E)` or :math:`(L, N, E)` where L is the target sequence length, N is the batch size,
          E is the embedding dimension.
        - attn_output_weights: Only returned when ``need_weights=True``. If ``average_attn_weights=True``, returns
          attention weights averaged across heads of shape :math:`(L, S)` when input is unbatched or
          :math:`(N, L, S)`, where :math:`N` is the batch size, :math:`L` is the target sequence length, and
          :math:`S` is the source sequence length. If ``average_attn_weights=False``, returns attention weights per
          head of shape :math:`(num_heads, L, S)` when input is unbatched or :math:`(N, num_heads, L, S)`.
    """
    is_batched = _mha_shape_check(query, key, value, key_padding_mask, attn_mask, num_heads)

    # For unbatched input, we unsqueeze at the expected batch-dim to pretend that the input
    # is batched, run the computation and before returning squeeze the
    # batch dimension so that the output doesn't carry this temporary batch dimension.
    if not is_batched:
        # unsqueeze if the input is unbatched
        query = query.unsqueeze(1)
        key = key.unsqueeze(1)
        value = value.unsqueeze(1)
        if key_padding_mask is not None:
            key_padding_mask = key_padding_mask.unsqueeze(0)

    # set up shape vars
    tgt_len, bsz, embed_dim = query.shape
    src_len, _, _ = key.shape

    key_padding_mask = _canonical_mask(
        mask=key_padding_mask,
        mask_name="key_padding_mask",
        other_type=_none_or_dtype(attn_mask),
        other_name="attn_mask",
        target_type=query.dtype
    )

    if is_causal and attn_mask is None:
        raise RuntimeError(
            "Need attn_mask if specifying the is_causal hint. "
            "You may use the Transformer module method "
            "`generate_square_subsequent_mask` to create this mask."
        )

    if is_causal and key_padding_mask is None and not need_weights:
        # when we have a kpm or need weights, we need attn_mask
        # Otherwise, we use the is_causal hint go as is_causal
        # indicator to SDPA.
        attn_mask = None
    else:
        attn_mask = _canonical_mask(
            mask=attn_mask,
            mask_name="attn_mask",
            other_type=None,
            other_name="",
            target_type=query.dtype,
            check_other=False,
        )

        if key_padding_mask is not None:
            # We have the attn_mask, and use that to merge kpm into it.
            # Turn off use of is_causal hint, as the merged mask is no
            # longer causal.
            is_causal = False

    assert embed_dim == embed_dim_to_check, \
        f"was expecting embedding dimension of {embed_dim_to_check}, but got {embed_dim}"
    if isinstance(embed_dim, mindspore.Tensor):
        # embed_dim can be a tensor when JIT tracing
        head_dim = embed_dim.div(num_heads, rounding_mode='trunc')
    else:
        head_dim = embed_dim // num_heads
    assert head_dim * num_heads == embed_dim, f"embed_dim {embed_dim} not divisible by num_heads {num_heads}"
    if use_separate_proj_weight:
        # allow MHA to have different embedding dimensions when separate projection weights are used
        assert key.shape[:2] == value.shape[:2], \
            f"key's sequence and batch dims {key.shape[:2]} do not match value's {value.shape[:2]}"
    else:
        assert key.shape == value.shape, f"key shape {key.shape} does not match value shape {value.shape}"

    #
    # compute in-projection
    #
    if not use_separate_proj_weight:
        assert in_proj_weight is not None, "use_separate_proj_weight is False but in_proj_weight is None"
        q, k, v = _in_projection_packed(query, key, value, in_proj_weight, in_proj_bias)
    else:
        assert q_proj_weight is not None, "use_separate_proj_weight is True but q_proj_weight is None"
        assert k_proj_weight is not None, "use_separate_proj_weight is True but k_proj_weight is None"
        assert v_proj_weight is not None, "use_separate_proj_weight is True but v_proj_weight is None"
        if in_proj_bias is None:
            b_q = b_k = b_v = None
        else:
            b_q, b_k, b_v = in_proj_bias.chunk(3)
        q, k, v = _in_projection(query, key, value, q_proj_weight, k_proj_weight, v_proj_weight, b_q, b_k, b_v)

    # prep attention mask

    if attn_mask is not None:
        # ensure attn_mask's dim is 3
        if attn_mask.ndim == 2:
            correct_2d_size = (tgt_len, src_len)
            if attn_mask.shape != correct_2d_size:
                raise RuntimeError(
                    f"The shape of the 2D attn_mask is {attn_mask.shape}, but should be {correct_2d_size}.")
            attn_mask = attn_mask.unsqueeze(0)
        elif attn_mask.ndim == 3:
            correct_3d_size = (bsz * num_heads, tgt_len, src_len)
            if attn_mask.shape != correct_3d_size:
                raise RuntimeError(
                    f"The shape of the 3D attn_mask is {attn_mask.shape}, but should be {correct_3d_size}.")
        else:
            raise RuntimeError(f"attn_mask's dimension {attn_mask.ndim} is not supported")

    # add bias along batch dimension (currently second)
    if bias_k is not None and bias_v is not None:
        assert static_k is None, "bias cannot be added to static key."
        assert static_v is None, "bias cannot be added to static value."
        k = ops.cat([k, bias_k.repeat(1, bsz, 1)])
        v = ops.cat([v, bias_v.repeat(1, bsz, 1)])
        if attn_mask is not None:
            attn_mask = pad(attn_mask, (0, 1))
        if key_padding_mask is not None:
            key_padding_mask = pad(key_padding_mask, (0, 1))
    else:
        assert bias_k is None
        assert bias_v is None

    #
    # reshape q, k, v for multihead attention and make em batch first
    #
    q = q.view(tgt_len, bsz * num_heads, head_dim).swapaxes(0, 1)
    if static_k is None:
        k = k.view(k.shape[0], bsz * num_heads, head_dim).swapaxes(0, 1)
    else:
        # TODO finish disentangling control flow so we don't do in-projections when statics are passed
        assert static_k.shape[0] == bsz * num_heads, \
            f"expecting static_k.shape[0] of {bsz * num_heads}, but got {static_k.shape[0]}"
        assert static_k.shape[2] == head_dim, \
            f"expecting static_k.shape[2] of {head_dim}, but got {static_k.shape[2]}"
        k = static_k
    if static_v is None:
        v = v.view(v.shape[0], bsz * num_heads, head_dim).swapaxes(0, 1)
    else:
        # TODO finish disentangling control flow so we don't do in-projections when statics are passed
        assert static_v.shape[0] == bsz * num_heads, \
            f"expecting static_v.shape[0] of {bsz * num_heads}, but got {static_v.shape[0]}"
        assert static_v.shape[2] == head_dim, \
            f"expecting static_v.shape[2] of {head_dim}, but got {static_v.shape[2]}"
        v = static_v

    # add zero attention along batch dimension (now first)
    if add_zero_attn:
        zero_attn_shape = (bsz * num_heads, 1, head_dim)
        k = ops.cat([k, ops.zeros(zero_attn_shape, dtype=k.dtype)], axis=1)
        v = ops.cat([v, ops.zeros(zero_attn_shape, dtype=v.dtype)], axis=1)
        if attn_mask is not None:
            attn_mask = pad(attn_mask, (0, 1))
        if key_padding_mask is not None:
            key_padding_mask = pad(key_padding_mask, (0, 1))

    # update source sequence length after adjustments
    src_len = k.shape[1]

    # merge key padding and attention masks
    if key_padding_mask is not None:
        assert key_padding_mask.shape == (bsz, src_len), \
            f"expecting key_padding_mask shape of {(bsz, src_len)}, but got {key_padding_mask.shape}"
        key_padding_mask = key_padding_mask.view(bsz, 1, 1, src_len).   \
            broadcast_to((-1, num_heads, -1, -1)).reshape(bsz * num_heads, 1, src_len)
        if attn_mask is None:
            attn_mask = key_padding_mask
        else:
            attn_mask = attn_mask + key_padding_mask

    # adjust dropout probability
    if not training:
        dropout_p = 0.0

    #
    # (deep breath) calculate attention and out projection
    #

    if need_weights:
        _, _, E = q.shape
        q_scaled = q / math.sqrt(E)

        assert not (is_causal and attn_mask is None), "FIXME: is_causal not implemented for need_weights"

        if attn_mask is not None:
            attn_output_weights = ops.baddbmm(attn_mask, q_scaled, k.swapaxes(-2, -1))
        else:
            attn_output_weights = ops.bmm(q_scaled, k.swapaxes(-2, -1))
        attn_output_weights = softmax(attn_output_weights, dim=-1)
        if dropout_p > 0.0:
            attn_output_weights = dropout(attn_output_weights, p=dropout_p)

        attn_output = ops.bmm(attn_output_weights, v)

        attn_output = attn_output.swapaxes(0, 1).view(tgt_len * bsz, embed_dim)
        attn_output = linear(attn_output, out_proj_weight, out_proj_bias)
        attn_output = attn_output.view(tgt_len, bsz, attn_output.shape[1])

        # optionally average attention weights over heads
        attn_output_weights = attn_output_weights.view(bsz, num_heads, tgt_len, src_len)
        if average_attn_weights:
            attn_output_weights = attn_output_weights.mean(dim=1)

        if not is_batched:
            # squeeze the output if input was unbatched
            attn_output = attn_output.squeeze(1)
            attn_output_weights = attn_output_weights.squeeze(0)
        return attn_output, attn_output_weights
    # attn_mask can be either (L,S) or (N*num_heads, L, S)
    # if attn_mask's shape is (1, L, S) we need to unsqueeze to (1, 1, L, S)
    # in order to match the input for SDPA of (N, num_heads, L, S)
    if attn_mask is not None:
        if attn_mask.shape[0] == 1 and attn_mask.ndim == 3:
            attn_mask = attn_mask.unsqueeze(0)
        else:
            attn_mask = attn_mask.view(bsz, num_heads, -1, src_len)

    q = q.view(bsz, num_heads, tgt_len, head_dim)
    k = k.view(bsz, num_heads, src_len, head_dim)
    v = v.view(bsz, num_heads, src_len, head_dim)

    attn_output = scaled_dot_product_attention(q, k, v, attn_mask, dropout_p, is_causal)
    attn_output = attn_output.permute(2, 0, 1, 3).view(bsz * tgt_len, embed_dim)

    attn_output = linear(attn_output, out_proj_weight, out_proj_bias)
    attn_output = attn_output.view(tgt_len, bsz, attn_output.shape[1])
    if not is_batched:
        # squeeze the output if input was unbatched
        attn_output = attn_output.squeeze(1)
    return attn_output, None

def _canonical_mask(
        mask: Optional[mindspore.Tensor],
        mask_name: str,
        other_type: Optional[int],
        other_name: str,
        target_type: int,
        check_other: bool = True,
) -> Optional[mindspore.Tensor]:
    """Canonicalize an attention mask tensor."""
    if mask is not None:
        _mask_dtype = mask.dtype
        _mask_is_float = ops.is_floating_point(mask)
        if _mask_dtype != mindspore.bool_ and not _mask_is_float:
            raise AssertionError(
                f"only bool and floating types of {mask_name} are supported")
        if check_other and other_type is not None:
            if _mask_dtype != other_type:
                warnings.warn(
                    f"Support for mismatched {mask_name} and {other_name} "
                    "is deprecated. Use same type for both instead."
                )
        if not _mask_is_float:
            zero_tensor = ops.zeros_like(mask, dtype=target_type)
            mask = ops.where(mask, mindspore.Tensor(float("-inf"), target_type), zero_tensor)
            # mask = (
            #     ops.zeros_like(mask, dtype=target_type)
            #     .masked_fill_(mask, float("-inf"))
            # )
    return mask

def _none_or_dtype(input: Optional[mindspore.Tensor]) -> Optional[int]:
    if input is None:
        return None
    if isinstance(input, mindspore.Tensor):
        return input.dtype
    raise RuntimeError("input to _none_or_dtype() must be None or mindspore.Tensor")

def unfold(input, kernel_size, dilation=1, padding=0, stride=1):
    """Extract sliding local blocks from an input tensor."""
    unbatched = input.ndim == 3
    if unbatched:
        input = input.expand_dims(0)
    if (HAS_OP_PLUGIN or (mindspore.get_context('device_target') != 'CPU' and
            (use_pyboost() or mindspore.get_context('mode') == mindspore.PYNATIVE_MODE))):
        # Im2ColExt has no native CPU kernel in the target package.
        output = mindspore.mint.nn.functional.unfold(input, kernel_size, dilation, padding, stride)
    else:
        output = ops.unfold(input, kernel_size, dilation, padding, stride)
    return output.squeeze(0) if unbatched else output

def fold(input, output_size, kernel_size, dilation=1, padding=0, stride=1):
    if use_pyboost():
        return mindspore.mint.nn.functional.fold(input, output_size, kernel_size, dilation, padding, stride)
    return ops.fold(input, output_size, kernel_size, dilation, padding, stride)

def _conv1d_param(value, name):
    """Normalize a one-element convolution parameter like PyTorch."""
    if isinstance(value, (tuple, list)):
        if len(value) != 1:
            raise RuntimeError(
                f"expected {name} to be a single integer value or a list of 1 values to match the "
                f"convolution dimensions, but got {name}={list(value)}")
        value = value[0]
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"conv1d(): argument '{name}' must be int or tuple of ints, "
                        f"not {type(value).__name__}")
    return int(value)


def _conv1d_padding(padding):
    """Normalize the conv1d padding argument without validating string values yet."""
    if isinstance(padding, str):
        return padding
    return _conv1d_param(padding, "padding")


def _conv1d_shape_str(shape):
    """Format a tensor shape with PyTorch-like spacing."""
    return "[" + ", ".join(str(item) for item in shape) + "]"


def _conv1d_dtype_name(dtype):
    """Return a PyTorch-style dtype label for conv1d errors."""
    names = {
        mindspore.float32: "Float",
        mindspore.float16: "c10::Half",
        mindspore.bfloat16: "c10::BFloat16",
        mindspore.float64: "Double",
        mindspore.int64: "Long",
        mindspore.int32: "Int",
        mindspore.int16: "Short",
        mindspore.int8: "Char",
        mindspore.uint8: "Byte",
        mindspore.bool_: "Bool",
        mindspore.complex64: "ComplexFloat",
        mindspore.complex128: "ComplexDouble",
    }
    return names.get(dtype, str(dtype))


def _conv1d_same_device(lhs, rhs):
    """Compare adapter devices without treating an omitted index as a mismatch."""
    ldev, rdev = lhs.device, rhs.device
    if ldev.type != rdev.type:
        return False
    return ldev.index is None or rdev.index is None or ldev.index == rdev.index


def _conv1d_validate(input, weight, bias, stride, padding, dilation, groups):
    """Validate conv1d arguments in PyTorch order before backend dispatch."""
    if not isinstance(input, mindspore.Tensor):
        raise TypeError(f"conv1d(): argument 'input' must be Tensor, not {type(input).__name__}")
    if not isinstance(weight, mindspore.Tensor):
        raise TypeError(f"conv1d(): argument 'weight' must be Tensor, not {type(weight).__name__}")
    if bias is not None and not isinstance(bias, mindspore.Tensor):
        raise TypeError(f"conv1d(): argument 'bias' must be Tensor, not {type(bias).__name__}")
    if bias is not None and bias.dtype != input.dtype:
        raise RuntimeError(
            f"Input type ({_conv1d_dtype_name(input.dtype)}) and bias type "
            f"({_conv1d_dtype_name(bias.dtype)}) should be the same")
    if input.ndim not in (2, 3):
        raise RuntimeError(
            f"Expected 2D (unbatched) or 3D (batched) input to conv1d, "
            f"but got input of size: {_conv1d_shape_str(input.shape)}")
    if weight.ndim < 3:
        raise RuntimeError("weight should have at least three dimensions")
    if weight.ndim != 3:
        batched_shape = [1] + list(input.shape) if input.ndim == 2 else list(input.shape)
        raise RuntimeError(
            f"Expected {weight.ndim}-dimensional input for {weight.ndim}-dimensional weight "
            f"{_conv1d_shape_str(weight.shape)}, but got {input.ndim}-dimensional input of size "
            f"{_conv1d_shape_str(batched_shape)} instead")
    if isinstance(groups, bool) or not isinstance(groups, numbers.Integral):
        raise TypeError(f"conv1d(): argument 'groups' must be int, not {type(groups).__name__}")
    if groups <= 0:
        raise RuntimeError("non-positive groups is not supported")
    if weight.shape[0] < groups:
        raise RuntimeError(
            f"Given groups={groups}, expected weight to be at least {groups} at dimension 0, "
            f"but got weight of size {_conv1d_shape_str(weight.shape)} instead")
    if weight.shape[0] % groups != 0:
        raise RuntimeError(
            f"Given groups={groups}, expected weight to be divisible by {groups} at dimension 0, "
            f"but got weight of size [{_conv1d_shape_str(weight.shape)}] instead")
    input_channels = input.shape[0] if input.ndim == 2 else input.shape[1]
    if input_channels != weight.shape[1] * groups:
        raise RuntimeError(
            f"Given groups={groups}, weight of size {_conv1d_shape_str(weight.shape)}, expected input"
            f"{_conv1d_shape_str(input.shape)} to have {weight.shape[1] * groups} channels, but got "
            f"{input_channels} channels instead")
    if input.dtype != weight.dtype:
        raise RuntimeError(
            f"expected scalar type {_conv1d_dtype_name(input.dtype)} but found "
            f"{_conv1d_dtype_name(weight.dtype)}")
    if not _conv1d_same_device(input, weight):
        raise RuntimeError(f"Input type ({input.dtype}, {input.device}) and weight type "
                           f"({weight.dtype}, {weight.device}) should be the same")
    if bias is not None:
        if not _conv1d_same_device(input, bias):
            raise RuntimeError(f"Input type ({input.device}) and bias type ({bias.device}) should be the same")
        if bias.ndim != 1 or bias.numel() != weight.shape[0]:
            raise RuntimeError(
                f"Given weight of size {_conv1d_shape_str(weight.shape)}, expected bias to be 1-dimensional with "
                f"{weight.shape[0]} elements, but got bias of size {_conv1d_shape_str(bias.shape)} instead")
    if isinstance(padding, str):
        if padding not in ("same", "valid"):
            raise RuntimeError(f"Invalid padding string: '{padding}'")
        if padding == "same" and stride != 1:
            raise RuntimeError("padding='same' is not supported for strided convolutions")
    elif padding < 0:
        raise RuntimeError("negative padding is not supported")
    if stride <= 0:
        raise RuntimeError("non-positive stride is not supported")
    if dilation <= 0:
        raise RuntimeError(f"dilation should be greater than zero, but got [1, {dilation}]")
    if not isinstance(padding, str) or padding == "valid":
        pad_value = padding if isinstance(padding, int) else 0
        input_length = input.shape[-1]
        kernel_size = dilation * (weight.shape[-1] - 1) + 1
        padded_length = input_length + 2 * pad_value
        if padded_length < kernel_size:
            raise RuntimeError(
                f"Calculated padded input size per channel: ({padded_length}). "
                f"Kernel size: ({kernel_size}). Kernel size can't be greater than actual input size")


def _conv1d_via_conv2d(input, weight, bias, stride, padding, dilation, groups):
    """Run 1-D convolution through mint Conv2D (CPU plugin/LibTorch path)."""
    unbatched = input.ndim == 2
    x4 = (input.unsqueeze(0) if unbatched else input).unsqueeze(2)
    if padding == "same":
        pad2d = "same"
    elif padding == "valid":
        pad2d = 0
    else:
        pad2d = (0, padding)
    out = mint.nn.functional.conv2d(
        x4, weight.unsqueeze(2), bias=bias, stride=(1, stride),
        padding=pad2d, dilation=(1, dilation), groups=groups)
    out = out.squeeze(2)
    return out.squeeze(0) if unbatched else out


def _conv1d_legacy(input, weight, bias, stride, padding, dilation, groups):
    """Run 1-D convolution through MindSpore's existing nn_func Conv2D fallback."""
    unbatched = input.ndim == 2
    x = input.unsqueeze(0) if unbatched else input
    if isinstance(padding, str):
        out = nn_func.conv1d(x, weight, bias, stride=stride, pad_mode=padding,
                             padding=0, dilation=dilation, groups=groups)
    else:
        out = nn_func.conv1d(x, weight, bias, stride=stride, pad_mode="pad",
                             padding=padding, dilation=dilation, groups=groups)
    return out.squeeze(0) if unbatched else out


def _conv1d_dispatch(input, weight, bias, stride, padding, dilation, groups):
    """Dispatch validated real-valued conv1d inputs to the best available backend."""
    if input.device.type in ("cpu", "meta") and HAS_OP_PLUGIN:
        return _conv1d_via_conv2d(input, weight, bias, stride, padding, dilation, groups)
    if use_pyboost() and input.device.type != "cpu":
        return mindspore.mint.nn.functional.conv1d(input, weight, bias, stride, padding, dilation, groups)
    return _conv1d_legacy(input, weight, bias, stride, padding, dilation, groups)


def _conv1d_complex(input, weight, bias, stride, padding, dilation, groups):
    """Decompose complex conv1d into real-valued convolutions like PyTorch."""
    input_real, input_imag = input.real, input.imag
    weight_real, weight_imag = weight.real, weight.imag
    bias_real = bias_imag = None
    if bias is not None:
        bias_real, bias_imag = bias.real, bias.imag

    def _conv(x, w, b):
        return _conv1d_dispatch(x, w, b, stride, padding, dilation, groups)

    real_a = _conv(input_real, weight_real, bias_real)
    real_b = _conv(input_imag, weight_imag, None)
    sum_bias = bias_real + bias_imag if bias is not None else None
    sum_conv = _conv(input_real + input_imag, weight_real + weight_imag, sum_bias)
    return msadapter.complex(real_a - real_b, sum_conv - real_a - real_b)


def conv1d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    """Apply a 1-D convolution with PyTorch-compatible validation and backend routing."""
    stride = _conv1d_param(stride, "stride")
    padding = _conv1d_padding(padding)
    dilation = _conv1d_param(dilation, "dilation")
    _conv1d_validate(input, weight, bias, stride, padding, dilation, groups)
    if input.dtype in (mindspore.complex64, mindspore.complex128):
        return _conv1d_complex(input, weight, bias, stride, padding, dilation, groups)
    return _conv1d_dispatch(input, weight, bias, stride, padding, dilation, groups)


def ctc_loss(log_probs, targets, input_lengths, target_lengths, blank=0, reduction='mean', zero_infinity=False):
    """Compute the connectionist temporal classification loss."""
    ctc_loss_op = _get_cache_prim(nn_ops.CTCLossV2)(blank=blank, reduction="none", zero_infinity=zero_infinity)
    loss, _ = ctc_loss_op(log_probs, targets, input_lengths, target_lengths)
    if zero_infinity:
        loss = ops.where(ops.isinf(loss), 0., loss)
    if reduction == 'sum':
        loss = loss.sum()
    if reduction == 'mean':
        input_type = loss.dtype
        target_length_t = target_lengths.clip(1., None)
        loss = loss.astype("float32")
        loss = loss / target_length_t
        loss = loss.mean()
        loss = loss.astype(input_type)
    return loss

def one_hot(tensor, num_classes=-1):
    if use_pyboost():
        return mindspore.mint.nn.functional.one_hot(tensor, num_classes)
    return ops.one_hot(tensor, num_classes)

def pixel_shuffle(input, upscale_factor):
    return ops.pixel_shuffle(input, upscale_factor)

def pixel_unshuffle(input, downscale_factor):
    return ops.pixel_shuffle(input, downscale_factor)

def getWH(input):
    """Get [W, H] tensor from input"""
    H, W = input.size()[-2:]
    return msadapter.tensor([[W, H]], dtype=msadapter.float32, device=input.device)

def center_of(input):
    """return [(W-1)/2, (H-1)/2] tensor of input img"""
    if input.dim() == 4:
        H, W = input.size()[-2:]
        shape = [[W, H]]
    else:
        D, H, W = input.size()[-3:]
        shape = [[W, H, D]]
    return msadapter.tensor(shape, dtype=msadapter.float32, device=input.device).sub_(1).div_(2)

def u(s, a: float = -0.75):
    s2, s3 = s**2, s**3
    l1 = (a+2)*s3 - (a+3)*s2 + 1
    l2 = a*s3 - (5*a)*s2 + (8*a)*s - 4*a
    return l1.where(s <= 1, l2)

def bicubic_grid_sample(input, grid, padding_mode: str = 'zeros', align_corners: bool = False):
    """bicubic_grid_sample"""
    kernel_size = 4
    if not align_corners:
        grid = grid * getWH(input) / getWH(input).sub_(1)
    center = center_of(input)
    abs_loc = ((grid + 1) * center).unsqueeze(-1)

    locs = abs_loc.floor() + msadapter.tensor([-1, 0, 1, 2], device=grid.device)

    loc_w, loc_h = locs.detach().flatten(0, 2).unbind(dim=-2)
    loc_w = loc_w.reshape(-1, 1, kernel_size).expand(-1, kernel_size, -1)
    loc_h = loc_h.reshape(-1, kernel_size, 1).expand(-1, -1, kernel_size)
    loc_grid = msadapter.stack([loc_w, loc_h], dim=-1)
    loc_grid = loc_grid.view(grid.size(0), -1, 1, 2)/center - 1

    selected = grid_sample(input, loc_grid.detach(), mode='nearest',
                             padding_mode=padding_mode, align_corners=True)
    patch = selected.view(input.size()[:2]+grid.size()[1:3]+(kernel_size,)*2)

    mat_r, mat_l = u(msadapter.abs(abs_loc - locs.detach())).unbind(dim=-2)
    output = msadapter.einsum('bhwl,bchwlr,bhwr->bchw', mat_l, patch, mat_r)
    return output

def grid_sample(input, grid, mode='bilinear', padding_mode='zeros', align_corners=False):
    """Sample an input tensor at a grid of coordinates."""
    if mode == 'bicubic':
        if input.ndim != 4:
            raise ValueError(
                f"Bicubic interpolation requires 4D input (N, C, H, W), "
                f"but got {input.ndim}D input with shape {input.shape}"
            )
        return bicubic_grid_sample(input, grid, padding_mode, align_corners)
    if use_pyboost():
        return mindspore.mint.nn.functional.grid_sample(input, grid, mode, padding_mode, align_corners)
    return ops.grid_sample(input, grid, mode, padding_mode, align_corners)

def cosine_similarity(x1, x2, dim=1, eps=1e-8):
    if DEVICE_TARGET == 'Ascend':
        zero_norm_mask = ((x1.sum(dim) == 0).int() & (x2.sum(dim) == 0).int()).bool()
    else:
        zero_norm_mask = (x1.sum(dim) == 0) & (x2.sum(dim) == 0)

    cosine_sim = ops.cosine_similarity(x1, x2, dim, eps)
    return ops.select(zero_norm_mask, ops.ones_like(cosine_sim), cosine_sim)

# def pairwise_distance():
#     return ops.pairwise_distance

def rotary_position_embedding(x, cos, sin, mode=0):
    return ops.rotary_position_embedding(x, cos, sin, mode)

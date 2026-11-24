# Copyright 2023-2026 Huawei Technologies Co., Ltd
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
"""Defines parameter operators with functional form."""

from __future__ import absolute_import
import numpy as np
import mindspore

from mindspore._c_expression import _rand_instance
from mindspore._c_expression import _randn_instance
from mindspore._c_expression import _randint_instance
from mindspore._c_expression import _randint_like_instance
from mindspore._c_expression import _normal_instance
from mindspore import context
from mindspore.ops import operations as P
from mindspore.ops import functional as F
from mindspore.ops.primitive import constexpr, _primexpr
from mindspore.ops.composite.multitype_ops import _constexpr_utils as const_utils
from mindspore.common import dtype as mstype
from mindspore.common._decorator import deprecated
from mindspore.common.seed import _get_graph_seed
from mindspore.common.tensor import Tensor
from mindspore.graph.api import _function_forbid_reuse
from mindspore.ops.auto_generate import randperm
from mindspore.ops.auto_generate import UniformExt, NormalTensorTensor, \
    NormalTensorFloat, NormalFloatTensor, NormalFloatFloat, RandExt, RandLikeExt, \
    Randn, RandnLike, RandInt, RandIntLike, RandpermExt, InplaceRandom, InplaceNormal, MultinomialExt
from mindspore.ops.auto_generate.gen_ops_prim import inplace_exponential_op
from mindspore._c_expression import _uniform__instance
from mindspore._c_expression import _randperm_instance
from mindspore.ops._utils.utils import create_meta_tensor, is_meta_creation

inplace_normal_ = InplaceNormal()
normal_tensor_tensor_op = NormalTensorTensor()
normal_tensor_float_op = NormalTensorFloat()
normal_float_tensor_op = NormalFloatTensor()
normal_float_float_op = NormalFloatFloat()
cast_ = P.Cast()
log_ = P.Log()
real_div_ = P.RealDiv()
reshape_ = P.Reshape()
shape_ = P.Shape()
top_k_ = P.TopK()
randperm_ext_ = RandpermExt()
uniform_ext_ = UniformExt()
rand_ext_ = RandExt()
rand_like_ext_ = RandLikeExt()
multinomial_ext_ = MultinomialExt()
randn_ = Randn()
randn_like_ = RandnLike()
randint_ = RandInt()
randint_like_ = RandIntLike()
inplace_random_ = InplaceRandom()


@constexpr
def _set_prim_op_user_data(prim, key, value):
    prim.add_prim_attr(key, value)
    return prim


@constexpr(reuse_result=False)
def _get_seed(op_seed, kernel_name):
    """Get the graph-level seed."""
    return _get_graph_seed(op_seed, kernel_name)


@_function_forbid_reuse
def standard_laplace(shape, seed=None):
    r"""
    Generates random numbers according to the Laplace random number distribution (mean=0, lambda=1).

    .. math::
        \text{f}(x) = \frac{1}{2}\exp(-|x|)

    .. warning::
        - The Ascend backend does not support the reproducibility of random numbers, so
          the `seed` parameter has no effect.
        - The probability module containing ``mindspore.nn.probability.distribution.Laplace`` has been removed
          in this version. The previous guidance to replace this function with a distribution object and migrate
          to ``Laplace`` no longer applies. This function retains its current function form and parameters for
          standard Laplace sampling; it does not provide all the functionality of the former ``Laplace`` class.

    Args:
        shape (Union[tuple, Tensor]): The shape of returned tensor.
        seed (int, optional): Random number seed. Default ``None`` .

    Returns:
        Tensor

    Raises:
        ValueError: If shape is a tuple containing non-positive items.
        ValueError: If shape is a Tensor, and the rank of the Tensor is not equal to 1.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import mindspore
        >>> shape = (4, 4)
        >>> output = mindspore.ops.standard_laplace(shape, seed=5)
        >>> print(f'output shape is {output.shape}')
        output shape is (4, 4)
    """
    seed1, seed2 = _get_seed(seed, "standard_laplace")
    standard_laplace_op = P.StandardLaplace(seed=seed1, seed2=seed2)
    standard_laplace_op = _set_prim_op_user_data(
        standard_laplace_op, "random_cache", False)
    return standard_laplace_op(shape)


@_function_forbid_reuse
def random_categorical(logits, num_sample, seed=0, dtype=mstype.int64):
    r"""
    Generates random samples from a given categorical distribution tensor.

    .. warning::
        - The Ascend backend does not support the reproducibility of random numbers, so
          the `seed` parameter has no effect.
        - This interface is deprecated and will be removed after version 2.9.0.

    Args:
        logits (Tensor): The input tensor. 2-D Tensor with shape :math:`(batch\_size, num\_classes)`.
        num_sample (int): Number of sample to be drawn. Only constant values are allowed.
        seed (int): Random seed. Only constant values are allowed. Default: ``0`` .
        dtype (mindspore.dtype): The type of output. Its value must be one of mindspore.int16,
            mindspore.int32 and mindspore.int64. Default: ``mstype.int64`` .

    Returns:
        Tensor. The output Tensor with shape :math:`(batch\_size, num\_samples)`.

    Raises:
        TypeError: If `dtype` is not one of the following: mindspore.int16, mindspore.int32, mindspore.int64.
        TypeError: If `logits` is not a Tensor.
        TypeError: If neither `num_sample` nor `seed` is an int.

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> from mindspore import ops
        >>> from mindspore import Tensor
        >>> import mindspore.common.dtype as mstype
        >>> import numpy as np
        >>> logits = Tensor(np.random.random((10, 5)).astype(np.float32), mstype.float32)
        >>> net = ops.random_categorical(logits, 8)
        >>> result = net.shape
        >>> print(result)
        (10, 8)
    """
    random_categorical_ = P.RandomCategorical(dtype)
    random_categorical_ = _set_prim_op_user_data(
        random_categorical_, "random_cache", False)
    return random_categorical_(logits, num_sample, seed)


@_function_forbid_reuse
def uniform_ext(tensor, a, b, generator=None):
    """
    Generates random numbers in the half-open interval [a, b).

    Args:
        tensor (Tensor): The origin input tensor.
        a (number): The lower bound of the interval.
        b (number): The upper bound of the interval.
        generator (Generator, optional): The random seed. Default: None.

    Raises:
        TypeError: If `a` is larger than `b`.

    Returns:
        Tensor, with the same shape as tensor.

    Examples:
        >>> import mindspore
        >>> from mindspore import ops
        >>> x = ops.ones((4, 2))
        >>> generator = mindspore.Generator()
        >>> generator.manual_seed(100)
        >>> result = ops.function.random_func.uniform_ext(x, 1., 2., generator)
        >>> print(result.shape)
        (4, 2)
    """
    if generator is not None and not isinstance(generator, mindspore.Generator):
        raise TypeError("For 'uniform_ext', 'generator' must be a mindspore.Generator or None.")
    rng = None if generator is None else generator._handle  # pylint: disable=protected-access
    return uniform_ext_(tensor, a, b, rng)


@_function_forbid_reuse
def uniform_(*args, generator=None, **kwargs):
    r"""
    uniform_(input, from=0, to=1, *, generator=None) -> Tensor

    Update the `input` tensor in place by generating random numbers sampled from uniform distribution in the half-open
    interval :math:`[from, to)`.

    .. math::
        P(x)= \frac{1}{to - from}

    .. warning::
        This is an experimental API that is subject to change or deletion.

    Args:
        input (Tensor): The origin input tensor.
        from (Union[number.Number, Tensor], optional): The lower bound of the uniform distribution, it can be a scalar
            value or a tensor of any dimension with a single element. Default: ``0``.
        to (Union[number.Number, Tensor], optional): The upper bound of the uniform distribution, it can be a scalar
            value or a tensor of any dimension with a single element. Default: ``1``.

    Keyword Args:
        generator (:class:`mindspore.Generator`, optional): a pseudorandom number generator.
            Default: ``None``, uses the default pseudorandom number generator.

    .. note::
        ``from`` is a Python keyword. To pass the lower bound by name, use dictionary expansion,
        for example ``input.uniform_(**{"from": -1., "to": 2.})``. The spelling ``from_`` is not accepted.

    Returns:
        Tensor, with the same shape and dtype as `input` tensor.

    Raises:
        TypeError: If `input` is not a Tensor.
        TypeError: If dtype of `input` is not one of: bool, int8, int16, int32, int64, uint8, float16, float32, float64,
            bfloat16.
        TypeError: If `from` or `to` is neither a number nor a Tensor.
        TypeError: If dtype of `from` or `to` is not one of: bool, int8, int16, int32, int64, uint8, float32, float64.
        ValueError: If `from` or `to` is Tensor but contains multiple elements.
        RuntimeError: If `from` is larger than `to`.

    Examples:
        >>> import mindspore
        >>> from mindspore import ops
        >>> x = ops.ones((4, 2))
        >>> generator = mindspore.Generator()
        >>> generator.manual_seed(100)
        >>> result = ops.function.random_func.uniform_(x, 1., 2., generator=generator)
        >>> print(result.shape)
        (4, 2)
    """
    if generator is not None and not isinstance(generator, mindspore.Generator):
        raise TypeError("For 'uniform_', 'generator' must be a mindspore.Generator or None.")
    return _uniform__instance(*args, generator=generator, **kwargs)


@_function_forbid_reuse
def uniform(shape, minval, maxval, seed=None, dtype=mstype.float32):
    """
    Generates random numbers according to the Uniform random number distribution.

    .. warning::
        After version 2.9.0, this sampling interface will be changed to a distribution object form.
        Please use the corresponding distribution class interface.

    Note:
        The number in tensor minval should be strictly less than maxval at any position after broadcasting.

    Args:
        shape (Union[tuple, Tensor]): The shape of the returned tensor.
        minval (Tensor): Defines the minimum possible generated value.
        maxval (Tensor): Defines the maximum possible generated value.
        seed (int): Random number seed. Default ``None`` .
        dtype (mindspore.dtype): Type of the returned tensor.

    Returns:
        Tensor

    Supported Platforms:
        ``GPU`` ``CPU``

    Examples:
        >>> import mindspore
        >>> # For discrete uniform distribution, only one number is allowed for both minval and maxval:
        >>> shape = (4, 2)
        >>> minval = mindspore.tensor(1, mindspore.int32)
        >>> maxval = mindspore.tensor(2, mindspore.int32)
        >>> output = mindspore.ops.uniform(shape, minval, maxval, seed=5, dtype=mindspore.int32)
        >>>
        >>> # For continuous uniform distribution, minval and maxval can be multi-dimensional:
        >>> shape = (3, 1, 2)
        >>> minval = mindspore.tensor([[3, 4], [5, 6]], mindspore.float32)
        >>> maxval = mindspore.tensor([8.0, 10.0], mindspore.float32)
        >>> output = mindspore.ops.uniform(shape, minval, maxval, seed=5)
        >>> result = output.shape
        >>> print(result)
        (3, 2, 2)
    """
    if not isinstance(minval, Tensor) or not isinstance(maxval, Tensor):
        raise TypeError(
            "For functional operator[uniform], the input[minval] and input[maxval] must be a Tensor.")

    minval_dtype = F.dtype(minval)
    maxval_dtype = F.dtype(maxval)
    const_utils.check_type_valid(
        dtype, [mstype.int32, mstype.float32], 'uniform')
    const_utils.check_tensors_dtype_same(minval_dtype, dtype, "uniform")
    const_utils.check_tensors_dtype_same(maxval_dtype, dtype, "uniform")
    seed1, seed2 = _get_seed(seed, "uniform")
    if const_utils.is_same_type(dtype, mstype.int32):
        random_uniform = P.UniformInt(seed1, seed2)
        random_uniform = _set_prim_op_user_data(
            random_uniform, "random_cache", False)
        value = random_uniform(shape, minval, maxval)
    else:
        uniform_real = P.UniformReal(seed1, seed2)
        uniform_real = _set_prim_op_user_data(
            uniform_real, "random_cache", False)
        uniform_real = uniform_real(shape)
        value = uniform_real * (maxval - minval) + minval
    return value


@_function_forbid_reuse
def exponential_(input, lambd=1, *, generator=None):
    r"""
    exponential
    """
    if generator is not None and not isinstance(generator, mindspore.Generator):
        raise TypeError("For 'exponential_', 'generator' must be a mindspore.Generator or None.")
    rng = None if generator is None else generator._handle  # pylint: disable=protected-access
    return inplace_exponential_op(input, lambd, rng)


@constexpr
def is_cpu_backend():
    """Check if the CPU is used"""
    return context.get_context('device_target') == 'CPU'


@_function_forbid_reuse
def normal_(input, mean=0, std=1, *, generator=None):
    r"""
    Update the `input` tensor in place by generating random numbers sampled from the normal
    distribution which constructed by the parameters `mean` and `std`.

    .. warning::
        This is an experimental API that is subject to change or deletion.

    Args:
        input (Tensor): The origin input tensor.
        mean (Union[bool, int, float], optional): the mean of normal distribution.
            Default: ``0``.
        std (Union[bool, int, float], optional): the std of normal distribution.
            Default: ``1``.

    Keyword Args:
        generator (:class:`mindspore.Generator`, optional): a pseudorandom number generator.
            Default: ``None``, uses the default pseudorandom number generator.

    Returns:
        A tensor that is filled with random numbers that follow a normal distribution and
        that has the same type and shape as the `self` tensor.

    Raises:
        TypeError: If the dtype of `mean` or `std` is not one of: bool, int, float.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore
        >>> import numpy as np
        >>> x = mindspore.Tensor(np.array([[1, 2], [3, 4]]), dtype=mindspore.float32)
        >>> output = x.normal_()
        >>> print(output)
        [[0.2788825 1.3305743]
         [1.244194 1.16303174]]
    """
    if generator is not None and not isinstance(generator, mindspore.Generator):
        raise TypeError("For 'normal_', 'generator' must be a mindspore.Generator or None.")
    rng = None if generator is None else generator._handle  # pylint: disable=protected-access
    return inplace_normal_(input, mean, std, rng)


def normal_ext(*args, generator=None, **kwargs):
    r"""
    normal(mean, std, *, generator=None) -> Tensor

    Draws random numbers from a normal distribution. Tensor means and standard deviations
    select the corresponding Tensor overload. When `size` is supplied, both `mean` and `std`
    must be scalars; zero-dimensional scalar Tensors can also be converted to scalars.

    Args:
        mean (Union[Tensor, float]): Mean of the distribution. It is required in every overload.
        std (Union[Tensor, float], optional): Non-negative standard deviation. Only the Tensor-mean,
            scalar-std overload permits omission, using ``1.0``.
        size (Union[tuple[int], list[int]]): Output shape. Required for the scalar-mean, scalar-std
            overload and not accepted by the Tensor overloads.

    Keyword Args:
        generator (:class:`mindspore.Generator`, optional): Pseudorandom number generator.
            Default: ``None``, using the execution device's default Generator.
        dtype (:class:`mindspore.dtype`, optional): Output dtype of the scalar factory overload.
            Supports ``float16``, ``float32`` and ``float64``. Default: ``None``, selecting
            ``mindspore.float32``. Not accepted by the Tensor overloads. The scalar factory's
            ``bfloat16`` support depends on ACLNN and is unavailable on Ascend 910B with CANN 9.0.
        device (str, optional): Output device of the scalar factory overload. Supports ``"Ascend"``,
            ``"npu"`` and ``"meta"``. Default: ``None``, using the current device.
        pin_memory (Union[bool, None], optional): Allocation option of the scalar factory overload.
            Ascend outputs use unpinned device storage, following the PTA NPU allocation path.
            Default: ``False``. ``None`` uses the same behavior as ``False``.

    Returns:
        Tensor. Tensor overloads derive the shape and dtype from their Tensor inputs;
        the scalar factory overload uses `size` and `dtype`.

    Raises:
        TypeError: If the arguments do not match an overload, or `generator` is neither a
            Generator nor ``None``.
        RuntimeError: If the scalar factory requests the unsupported CPU device.
        RuntimeError: If a standard deviation is negative.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> generator = ms.Generator(device="Ascend:0").manual_seed(42)
        >>> output = ms.mint.normal(mean=0., std=1., size=(2, 3),
        ...                         generator=generator, dtype=ms.float16, device="Ascend")
        >>> print(output.shape)
        (2, 3)
    """
    if generator is not None and not isinstance(generator, mindspore.Generator):
        raise TypeError("For 'normal_ext', 'generator' must be a mindspore.Generator or None.")
    return _normal_instance(*args, generator=generator, **kwargs)


@_function_forbid_reuse
def normal(shape, mean, stddev, seed=None):
    """
    Return a random tensor that conforms to the normal (Gaussian) distribution.

    .. warning::
        - Non-backward-compatible change after version 2.9.0: this interface will switch to the
          `mean` , `std` and `size` calling style, and `shape` will no longer be accepted.
        - The Ascend backend does not support the reproducibility of random numbers, so
          the `seed` parameter has no effect.

    Args:
        shape (tuple): The shape of returned tensor.
        mean (Union[Tensor, int, float]): The mean of the normal distribution for the returned tensor.
        stddev (Union[Tensor, int, float]): The standard deviation of the normal distribution for the returned tensor.
        seed (int, optional): Random seed. Default: ``None`` , which is equivalent to 0.

    Returns:
        Tensor

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import mindspore
        >>> shape = (3, 1, 2)
        >>> mean = mindspore.tensor([[3, 4], [5, 6]], mindspore.float32)
        >>> stddev = mindspore.tensor(1.0, mindspore.float32)
        >>> output = mindspore.ops.normal(shape, mean, stddev, seed=5)
        >>> result = output.shape
        >>> print(result)
        (3, 2, 2)
        >>> shape = (3, 1, 3)
        >>> mean = mindspore.tensor([[3, 4, 3], [3, 5, 6]], mindspore.float32)
        >>> stddev = mindspore.tensor(1.0, mindspore.float32)
        >>> output = mindspore.ops.normal(shape, mean, stddev, seed=5)
        >>> result = output.shape
        >>> print(result)
        (3, 2, 3)
        >>> shape = (3, 1, 3)
        >>> mean = mindspore.tensor([[1, 2, 3], [3, 4, 3], [3, 5, 6]], mindspore.float32)
        >>> stddev = mindspore.tensor(1.0, mindspore.float32)
        >>> output = mindspore.ops.normal(shape, mean, stddev, seed=5)
        >>> result = output.shape
        >>> print(result)
        (3, 3, 3)
    """
    _check_param("normal", "mean", mean)
    _check_param("normal", "stddev", stddev)
    if not isinstance(mean, Tensor):
        mean = Tensor(mean)
    if not isinstance(stddev, Tensor):
        stddev = Tensor(stddev)
    seed1, seed2 = _get_seed(seed, "normal")
    stdnormal = P.StandardNormal(seed1, seed2)
    stdnormal = _set_prim_op_user_data(stdnormal, "random_cache", False)
    _check_shape(shape)
    random_normal = stdnormal(shape)
    value = random_normal * stddev + mean
    return value


@_function_forbid_reuse
def laplace(shape, mean, lambda_param, seed=None):
    r"""
    Generates random numbers according to the Laplace random number distribution.

    Support broadcasting.

    .. math::
        \text{f}(x;μ,λ) = \frac{1}{2λ}\exp(-\frac{|x-μ|}{λ}),

    where :math:`μ` is the mean, representing `mean`, and :math:`λ` is the scale,
    representing `lambda_param`.

    .. warning::
        - The Ascend backend does not support the reproducibility of random numbers, so
          the `seed` parameter has no effect.
        - Starting after version 2.9.0, this API will undergo an incompatible change:
          this sampling interface will be changed to a distribution object form.
          Please use the corresponding distribution class instead.

    Args:
        shape (tuple): The shape specified.
        mean (Tensor): The mean of distribution.
        lambda_param (Tensor): Controls the variance of distribution. The
          variance of Laplace distribution is equal to twice the square of `lambda_param` .
        seed (int, optional): Random seed. Default ``None`` represents 0.

    Returns:
        Tensor

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import mindspore
        >>> shape = (2, 3)
        >>> mean = mindspore.tensor(1.0, mindspore.float32)
        >>> lambda_param = mindspore.tensor(1.0, mindspore.float32)
        >>> output = mindspore.ops.laplace(shape, mean, lambda_param, seed=5)
        >>> print(output.shape)
        (2, 3)
    """
    mean_dtype = F.dtype(mean)
    lambda_param_dtype = F.dtype(lambda_param)
    const_utils.check_tensors_dtype_same(mean_dtype, mstype.float32, "laplace")
    const_utils.check_tensors_dtype_same(
        lambda_param_dtype, mstype.float32, "laplace")
    seed1, seed2 = _get_seed(seed, "laplace")
    stdlaplace = P.StandardLaplace(seed1, seed2)
    stdlaplace = _set_prim_op_user_data(stdlaplace, "random_cache", False)
    _check_shape(shape)
    rnd = stdlaplace(shape)
    value = rnd * lambda_param + mean
    return value


@deprecated("2.10.0", None, False, "ops.")
@_function_forbid_reuse
def gamma(shape, alpha, beta, seed=None):
    r"""
    `mindspore.ops.gamma` is deprecated from version 2.10.0
    and will be removed in a future version.

    Generates random numbers according to the Gamma random number distribution.

    Support broadcasting.

    .. warning::
        - The Ascend backend does not support the reproducibility of random numbers, so
          the `seed` parameter has no effect.
        - Starting after version 2.9.0, this API will undergo an incompatible change:
          this sampling interface will be changed to a distribution object form.
          Please use the corresponding distribution class instead.

    Args:
        shape (tuple): The shape specified.
        alpha (Tensor): The shape parameter.
        beta (Tensor): The inverse scale parameter.
        seed (int, optional): The random seed, Default ``None`` .

    Returns:
        Tensor

    Supported Platforms:
        Deprecated

    Examples:
        >>> import mindspore
        >>> # case 1: alpha_shape is (2, 2)
        >>> shape = (3, 1, 2)
        >>> alpha = mindspore.tensor([[3, 4], [5, 6]], mindspore.float32)
        >>> beta = mindspore.tensor([1.0], mindspore.float32)
        >>> output = mindspore.ops.gamma(shape, alpha, beta, seed=5)
        >>> result = output.shape
        >>> print(result)
        (3, 2, 2)
        >>> # case 2: alpha_shape is (2, 3), so shape is (3, 1, 3)
        >>> shape = (3, 1, 3)
        >>> alpha = mindspore.tensor([[1, 3, 4], [2, 5, 6]], mindspore.float32)
        >>> beta = mindspore.tensor([1.0], mindspore.float32)
        >>> output = mindspore.ops.gamma(shape, alpha, beta, seed=5)
        >>> result = output.shape
        >>> print(result)
        (3, 2, 3)
        >>> # case 3: beta_shape is (1, 2), the output is different.
        >>> shape = (3, 1, 2)
        >>> alpha = mindspore.tensor([[3, 4], [5, 6]], mindspore.float32)
        >>> beta = mindspore.tensor([1.0, 2], mindspore.float32)
        >>> output = mindspore.ops.gamma(shape, alpha, beta, seed=5)
        >>> print(output)
        [[[ 2.2132034  5.8855834]
          [ 3.8825176  8.6066265]]
         [[ 3.3981476  7.5805717]
          [ 3.7190282 19.941492 ]]
         [[ 2.9512358  2.5969937]
          [ 3.786061   5.160872 ]]]
        >>> # case 4: beta_shape is (2, 1), the output is different.
        >>> shape = (3, 1, 2)
        >>> alpha = mindspore.tensor([[3, 4], [5, 6]], mindspore.float32)
        >>> beta = mindspore.tensor([[1.0], [2.0]], mindspore.float32)
        >>> output = mindspore.ops.gamma(shape, alpha, beta, seed=5)
        >>> print(output)
        [[[ 5.6085486  7.8280783]
         [ 15.97684  16.116285]]
        [[ 1.8347423  1.713663]
         [ 3.2434065 15.667398]]
        [[ 4.2922077  7.3365674]
         [ 5.3876944  13.159832 ]]]
    """
    seed1, seed2 = _get_seed(seed, "gamma")
    gamma_v = P.Gamma(seed1, seed2)
    gamma_v = _set_prim_op_user_data(gamma_v, "random_cache", False)
    value = gamma_v(shape, alpha, beta)
    return value


@_primexpr
def _generate_shapes(shape):
    """Generate shapes for randn and rand."""
    if not shape:
        size = (1,)
    elif len(shape) == 1:
        if isinstance(shape[0], int):
            size = shape
        elif isinstance(shape[0], list):
            size = tuple(shape[0])
        elif isinstance(shape[0], tuple):
            size = shape[0]
        else:
            raise TypeError(f"If the length of the argument 'shape' is 1, the type of the argument 'shape' must be "
                            f"one of ['int', 'list', 'tuple'], but got {shape[0]}.")
    else:
        for value in shape:
            if not isinstance(value, int):
                raise TypeError(f"If the length of the argument 'shape' is > 1, the type of the argument 'shape' must "
                                f"all be int, but got {value}.")
        size = shape
    return size


@_function_forbid_reuse
def rand(*size, dtype=None, seed=None):
    r"""
    Return a new tensor that is filled with numbers from the uniform distribution over an interval :math:`[0, 1)`
    based on the given `size` and `dtype`.

    .. warning::
        - Non-backward-compatible change after version 2.9.0: parameter `seed` will be removed, parameter
          `generator` will be added, and the `*size` form will be adjusted to `size`.
        - The Ascend backend does not support the reproducibility of random numbers, so
          the `seed` parameter has no effect.

    Args:
        size (Union[int, tuple(int), list(int)]): The shape of the output tensor.

    Keyword Args:
        dtype (:class:`mindspore.dtype`, optional): The data type returned. Default ``None`` .
        seed (int, optional): Random seed, must be greater than or equal to 0. Default ``None`` .

    Returns:
        Tensor

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import mindspore
        >>> print(mindspore.ops.rand((2,3)))
        [[4.1702199e-01 9.9718481e-01 7.2032452e-01]
         [9.3255734e-01 1.1438108e-04 1.2812445e-01]]
    """
    if dtype is None:
        dtype = mstype.float32
    elif dtype not in mstype.float_type:
        raise ValueError(
            f"For 'rand', the 'dtype' must be a float type, but got {dtype}.")
    shape = _generate_shapes(size)
    seed1, seed2 = _get_seed(seed, 'rand')
    rand_op = P.UniformReal(seed1, seed2)
    rand_op = _set_prim_op_user_data(rand_op, "random_cache", False)
    output = rand_op(shape)
    return cast_(output, dtype)


@deprecated("2.10.0", "mindspore.mint.rand_like", False, "ops.")
@_function_forbid_reuse
def rand_like(input, seed=None, *, dtype=None):
    r"""
    Return a tensor with the same shape as `input` that is filled with random numbers from a uniform distribution
    on the interval :math:`[0, 1)`.

    .. warning::
        - Non-backward-compatible change after version 2.9.0: `seed` will be removed and random numbers will be
          controlled by `generator`.
        - The Ascend backend does not support the reproducibility of random numbers, so
          the `seed` parameter has no effect.

    Args:
        input (Tensor): The input tensor.
        seed (int, optional): Random seed, must be greater than or equal to 0. Default ``None`` .

    Keyword Args:
        dtype (:class:`mindspore.dtype`, optional): The data type returned.
            Default ``None`` .

    Returns:
        Tensor

    Supported Platforms:
        Deprecated

    Examples:
        >>> import mindspore
        >>> a = mindspore.tensor([[2, 3, 4], [1, 2, 3]])
        >>> print(mindspore.ops.rand_like(a, dtype=mindspore.float32))
        [[4.1702199e-01 9.9718481e-01 7.2032452e-01]
         [9.3255734e-01 1.1438108e-04 1.2812445e-01]]
    """
    if not isinstance(input, Tensor):
        raise TypeError(
            f"For 'rand_like', the 'input' must be a Tensor, but got {type(input)}")
    if dtype is None:
        dtype = input.dtype
    if dtype not in mstype.float_type:
        raise ValueError(
            f"For 'rand_like', the 'dtype' must be a float type, but got {dtype}.")
    shape = input.shape
    seed1, seed2 = _get_seed(seed, 'rand_like')
    rand_op = P.UniformReal(seed1, seed2)
    rand_op = _set_prim_op_user_data(rand_op, "random_cache", False)
    output = rand_op(shape)
    return cast_(output, dtype)


@_function_forbid_reuse
def rand_ext(*args, generator=None, **kwargs):
    r"""
    rand(*size, generator=None, dtype=None, device=None, pin_memory=False) -> Tensor

    Returns a new tensor filled with numbers from the uniform distribution over an interval :math:`[0, 1)`
    based on the given shape and dtype.

    Args:
        size (Union[int, tuple(int), list(int)]): Shape of the new tensor, e.g. :math:`(2, 3)` or :math:`2`.
            A tuple or list can also be passed as ``size=``.

    Keyword Args:
        generator (:class:`mindspore.Generator`, optional): A pseudorandom number generator.
            Default: ``None``, uses the default pseudorandom number generator.
        dtype (:class:`mindspore.dtype`, optional): Designated tensor dtype. If ``None``,
            `mindspore.float32` will be applied. Default: ``None`` .
        device (str, optional): The specified device of the output tensor. Only ``"Ascend"``, ``"npu"`` and ``"meta"``
            are supported. If `device = None`, the value set by :func:`mindspore.set_device` will be used.
            Default: ``None`` .

        pin_memory (Union[bool, None], optional): Whether to allocate pinned host memory. Only CPU tensors
            can be pinned; ``True`` with an Ascend output raises RuntimeError.
            Default: ``False``. ``None`` uses the same behavior as ``False``.

    Returns:
        Tensor, with the designated shape and dtype, filled with random numbers from the uniform distribution on
        the interval :math:`[0, 1)`.

    Raises:
        ValueError: If `size` contains negative numbers.
        ValueError: If `device` is ``"GPU"`` .
        RuntimeError: If `device` is ``"CPU"`` .

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> from mindspore import ops
        >>> print(ops.function.random_func.rand_ext(2, 3).shape)
        (2, 3)
    """
    if generator is not None and not isinstance(generator, mindspore.Generator):
        raise TypeError("For 'rand_ext', 'generator' must be a mindspore.Generator or None.")
    return _rand_instance(*args, generator=generator, **kwargs)


@_function_forbid_reuse
def rand_like_ext(input, *, generator=None, dtype=None, device=None):
    r"""
    Returns a new tensor filled with numbers from the uniform distribution over an interval :math:`[0, 1)`
    based on the given dtype and shape of the input tensor.

    Args:
        input (Tensor): Input Tensor to specify the output shape and its default dtype.

    Keyword Args:
        generator (:class:`mindspore.Generator`, optional): A pseudorandom number generator.
            Default: ``None``, uses the execution device's default generator.
        dtype (:class:`mindspore.dtype`, optional): Designated tensor dtype. It must be float type. If ``None``,
            the same dtype of `input` will be applied. Default: ``None`` .
        device (str, optional): The specified device of the output tensor. ``"Ascend"``, ``"npu"`` and ``"meta"``
            are supported. If `device = None`, the device of `input` will be used. Default: ``None`` .

    Returns:
        Tensor, with the designated shape and dtype, filled with random numbers from the uniform distribution on
        the interval :math:`[0, 1)`.

    Raises:
        TypeError: If `generator` is neither a Generator nor ``None``.
        RuntimeError: If `input` device is ``"CPU"``, and `device` is ``None`` .
        RuntimeError: If `device` is ``"CPU"`` .
        ValueError: If `device` is ``"GPU"`` .

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> from mindspore import Tensor, ops
        >>> a = Tensor([[2, 3, 4], [1, 2, 3]]).to('Ascend')
        >>> generator = ms.Generator(device="Ascend:0").manual_seed(42)
        >>> print(ms.mint.rand_like(a, generator=generator, dtype=ms.float32).shape)
        (2, 3)
    """
    if generator is not None and not isinstance(generator, mindspore.Generator):
        raise TypeError("For 'mint.rand_like', 'generator' must be a mindspore.Generator or None.")
    rng = None if generator is None else generator._handle  # pylint: disable=protected-access
    return rand_like_ext_(input, rng, dtype, device)


@_function_forbid_reuse
def randn_ext(*args, generator=None, **kwargs):
    r"""
    randn(*size, generator=None, dtype=None, device=None, pin_memory=False) -> Tensor

    Returns a new tensor filled with numbers from the standard normal distribution
    based on the given shape and dtype.

    Args:
        size (Union[int, tuple(int), list(int)]): Shape of the new tensor, e.g. :math:`(2, 3)` or :math:`2`.
            A tuple or list can also be passed as ``size=``.

    Keyword Args:
        generator (:class:`mindspore.Generator`, optional): A pseudorandom number generator.
            Default: ``None``, uses the default pseudorandom number generator.
        dtype (:class:`mindspore.dtype`, optional): Designated tensor dtype. If ``None``,
            `mindspore.float32` will be applied. Default: ``None`` .
        device (str, optional): The specified device of the output tensor. ``"Ascend"``, ``"npu"`` and ``"meta"`` are
            supported. If `device = None`, the value set by :func:`mindspore.set_device` will be used. Default ``None``.

        pin_memory (Union[bool, None], optional): Whether to allocate pinned host memory. Only CPU tensors
            can be pinned; ``True`` with an Ascend output raises RuntimeError.
            Default: ``False``. ``None`` uses the same behavior as ``False``.

    Returns:
        Tensor, filled with numbers from the standard normal distribution
        based on the given shape and dtype.

    Raises:
        ValueError: If `size` contains negative numbers.
        ValueError: If `device` is ``"GPU"`` .
        RuntimeError: If `device` is ``"CPU"`` .

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> from mindspore import ops
        >>> print(ops.function.random_func.randn_ext(2, 3).shape)
        (2, 3)
    """
    if generator is not None and not isinstance(generator, mindspore.Generator):
        raise TypeError("For 'randn_ext', 'generator' must be a mindspore.Generator or None.")
    return _randn_instance(*args, generator=generator, **kwargs)


@_function_forbid_reuse
def randn_like_ext(input, *, generator=None, dtype=None, device=None):
    r"""
    Returns a new tensor filled with numbers from the standard normal distribution
    based on the given dtype and shape of the input tensor.

    .. warning::
        This is an experimental API that is subject to change or deletion.

    Args:
        input (Tensor): Input Tensor to specify the output shape and its default dtype.

    Keyword Args:
        generator (:class:`mindspore.Generator`, optional): A pseudorandom number generator.
            Default: ``None``, uses the execution device's default generator.
        dtype (:class:`mindspore.dtype`, optional): Designated Tensor dtype, it must be float type. If ``None``,
            the same dtype of `input` will be applied. Default: ``None`` .
        device (str, optional): The specified device of the output tensor. ``"Ascend"``, ``"npu"`` and ``"meta"`` are
            supported. If `device = None`, the device of `input` will be used. Default ``None``.

    Returns:
        Tensor, filled with numbers from the standard normal distribution
        based on the given shape and dtype.

    Raises:
        TypeError: If `generator` is neither a Generator nor ``None``.
        RuntimeError: If `input` device is ``"CPU"``, and `device` is ``None`` .
        RuntimeError: If `device` is ``"CPU"``.
        ValueError: If `device` is ``"GPU"``.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> from mindspore import Tensor, ops
        >>> a = Tensor([[2, 3, 4], [1, 2, 3]])
        >>> generator = ms.Generator(device="Ascend:0").manual_seed(42)
        >>> print(ms.mint.randn_like(a, generator=generator, dtype=ms.float32).shape)
        (2, 3)
    """
    if generator is not None and not isinstance(generator, mindspore.Generator):
        raise TypeError("For 'mint.randn_like', 'generator' must be a mindspore.Generator or None.")
    rng = None if generator is None else generator._handle  # pylint: disable=protected-access
    return randn_like_(input, rng, dtype, device)


@_function_forbid_reuse
def randint_ext(*args, generator=None, **kwargs):
    r"""
    randint(low=0, high, size, *, generator=None, dtype=None, device=None) -> Tensor

    Returns a new tensor filled with integer numbers from the uniform distribution over an interval :math:`[low, high)`
    based on the given shape and dtype.

    Args:
        low (int, optional): The lower bound of the generated random number. Default: ``0``.
        high (int): The upper bound of the generated random number.
        size (Union[tuple(int), list(int)]): Shape of the new tensor, e.g., :math:`(2, 3)`.

    Keyword Args:
        generator (:class:`mindspore.Generator`, optional): A pseudorandom number generator.
            Default: ``None``, uses the default pseudorandom number generator.
        dtype (:class:`mindspore.dtype`, optional): Designated tensor dtype. If ``None``,
            `mindspore.int64` will be applied. Default: ``None`` .
        device (str, optional): The specified device of the output tensor. Only ``"Ascend"``, ``"npu"`` and ``"meta"``
            are supported. If `device = None`, the value set by :func:`mindspore.set_device` will be used.
            Default: ``None`` .

    Returns:
        Tensor, with the designated shape and dtype, filled with random numbers from the uniform distribution on
        the interval :math:`[low, high)`.

    Raises:
        TypeError: If `size` is not a tuple.
        TypeError: If `low` or `high` is not an integer.
        RuntimeError: If `device` is ``"CPU"`` .
        ValueError: If `device` is ``"GPU"`` .

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> from mindspore import ops
        >>> print(ops.function.random_func.randint_ext(0, 5, (2, 3)).shape)
        (2, 3)
    """
    if generator is not None and not isinstance(generator, mindspore.Generator):
        raise TypeError("For 'randint_ext', 'generator' must be a mindspore.Generator or None.")
    return _randint_instance(*args, generator=generator, **kwargs)


@_function_forbid_reuse
def randint_like_ext(*args, generator=None, **kwargs):
    r"""
    randint_like(input, low=0, high, *, generator=None, dtype=None, device=None) -> Tensor

    Returns a new tensor filled with integer numbers from the uniform distribution over an interval :math:`[low, high)`
    based on the given dtype and shape of the input tensor.

    .. warning::
        This is an experimental API that is subject to change or deletion.

    Args:
        input (Tensor): Input Tensor to specify the output shape and its default dtype.
        low (int, optional): The lower bound of the generated random number. Default: ``0``.
        high (int): The upper bound of the generated random number

    Keyword Args:
        generator (:class:`mindspore.Generator`, optional): A pseudorandom number generator.
            Default: ``None``, uses the execution device's default generator.
        dtype (:class:`mindspore.dtype`, optional): Designated tensor dtype. If ``None``,
            the same dtype of `input` will be applied. Default: ``None`` .
        device (str, optional): The specified device of the output tensor. ``"Ascend"``, ``"npu"`` and ``"meta"`` are
            supported. If `device = None`, the device of `input` will be used. Default: ``None`` .

    Returns:
        Tensor, with the designated shape and dtype, filled with random numbers from the uniform distribution on
        the interval :math:`[low, high)`.

    Raises:
        TypeError: If `generator` is neither a Generator nor ``None``.
        TypeError: If `low` or `high` is not an integer.
        RuntimeError: If `input` device is ``"CPU"``, and `device` is ``None`` .
        RuntimeError: If `device` is ``"CPU"`` .
        ValueError: If `device` is ``"GPU"`` .

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> from mindspore import Tensor, ops
        >>> a = Tensor([[2, 3, 4], [1, 2, 3]]).to('Ascend')
        >>> low = 0
        >>> high = 5
        >>> generator = ms.Generator(device="Ascend:0").manual_seed(42)
        >>> print(ms.mint.randint_like(a, low, high, generator=generator, dtype=ms.int32).shape)
        (2, 3)
    """
    if generator is not None and not isinstance(generator, mindspore.Generator):
        raise TypeError("For 'randint_like_ext', 'generator' must be a mindspore.Generator or None.")
    return _randint_like_instance(*args, generator=generator, **kwargs)


@_function_forbid_reuse
def random_(input, from_=0, to=None, *, generator=None):
    r"""
    Fill the input tensor with numbers sampled from a discrete uniform distribution
    over an interval :math:`[low, high)`.

    .. warning::
        This is an experimental API that is subject to change or deletion.

    Args:
        input (Tensor): input tensor.
        from_ (int, optional): the lower bound of the generated random number. Default: 0.
        to (int, optional): the upper bound of the generated random number. By default it's the upper limit of
            the input data type. Default: ``None``.

    Keyword Args:
        generator (:class:`mindspore.Generator`, optional): a pseudorandom number generator.
            Default: ``None``, uses the default pseudorandom number generator.

    Returns:
        The input tensor.

    Raises:
        TypeError: If `from_` or `to` is not integer.
        RuntimeError: If `from_` >= `to` or a bound is outside the dtype limits.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore as ms
        >>> from mindspore import Tensor, ops
        >>> a = Tensor([[2, 3, 4], [1, 2, 3]])
        >>> from_ = 0
        >>> to = 5
        >>> print(ops.function.random_func.random_(a, from_, to).shape)
        (2, 3)
    """
    if generator is not None and not isinstance(generator, mindspore.Generator):
        raise TypeError("For 'random_', 'generator' must be a mindspore.Generator or None.")
    rng = None if generator is None else generator._handle  # pylint: disable=protected-access
    return inplace_random_(input, from_, to, rng)


@_function_forbid_reuse
def randn(*size, dtype=None, seed=None):
    r"""
    Return a new tensor with given shape and dtype, filled with random numbers
    from the standard normal distribution.

    .. warning::
        - Non-backward-compatible change after version 2.9.0: parameter `seed` will be removed, parameter
          `generator` will be added, and the `*size` form will be adjusted to `size`.
        - The Ascend backend does not support the reproducibility of random numbers, so
          the `seed` parameter has no effect.

    Args:
        size (Union[int, tuple(int), list(int)]): Shape of the output tensor.

    Keyword Args:
        dtype (:class:`mindspore.dtype`, optional): The data type returned.
            Default ``None`` .
        seed (int, optional): Random seed, must be non-negative. Default ``None`` .

    Returns:
        Tensor

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import mindspore
        >>> print(mindspore.ops.randn((2, 2)))
        [[ 0.30639967 -0.42438635]
         [-0.4287376   1.3054721 ]]
    """
    if dtype is None:
        dtype = mstype.float32
    elif dtype not in mstype.float_type:
        raise ValueError(
            f"For 'randn', the 'dtype' must be a float type, but got {dtype}.")
    shape = _generate_shapes(size)
    seed1, seed2 = _get_seed(seed, 'randn')
    rand_op = P.StandardNormal(seed1, seed2)
    rand_op = _set_prim_op_user_data(rand_op, "random_cache", False)
    output = rand_op(shape)
    return cast_(output, dtype)


@_function_forbid_reuse
def randn_like(input, seed=None, *, dtype=None):
    r"""
    Return a tensor with the same shape as `input`, filled with random numbers from the standard normal
    distribution.

    .. warning::
        - Non-backward-compatible change after version 2.9.0: `seed` will be removed, and `generator` and
          `device` parameters will be added.
        - The Ascend backend does not support the reproducibility of random numbers, so
          the `seed` parameter has no effect.

    Args:
        input (Tensor): The input tensor.
        seed (int, optional): Random seed, must be non-negative. Default ``None`` .

    Keyword Args:
        dtype (:class:`mindspore.dtype`, optional): The data type returned. Default ``None`` .

    Returns:
        Tensor

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import mindspore
        >>> a = mindspore.tensor([[1, 2, 3], [4, 5, 6]])
        >>> print(mindspore.ops.randn_like(a, dtype=mindspore.float32))
        [[ 0.30639967 -0.42438635 -0.20454668]
         [-0.4287376   1.3054721   0.64747655]]
    """
    if not isinstance(input, Tensor):
        raise TypeError(
            f"For 'randn_like', the 'input' must be a Tensor, but got {type(input)}")
    if dtype is None:
        dtype = mstype.float32
    if dtype not in mstype.float_type:
        raise ValueError(
            f"For 'randn_like', the 'dtype' must be a float type, but got {dtype}.")
    shape = input.shape
    seed1, seed2 = _get_seed(seed, 'randn_like')
    rand_op = P.StandardNormal(seed1, seed2)
    rand_op = _set_prim_op_user_data(rand_op, "random_cache", False)
    output = rand_op(shape)
    return cast_(output, dtype)


@deprecated("2.10.0", "mindspore.mint.randint", False, "ops.")
@_function_forbid_reuse
def randint(low, high, size, seed=None, *, dtype=None):
    r"""
    `mindspore.ops.randint` has been deprecated since version 2.10.0 and will be removed in a future release.
    Return a tensor whose elements are random integers in the range of [ `low` , `high` ) .

    .. warning::
        - Non-backward-compatible change after version 2.9.0: the signature will change to
          ``randint(low=0, high, size, *, generator=None, dtype=None)``, and `seed` will be removed.
        - The Ascend backend does not support the reproducibility of random numbers, so
          the `seed` parameter has no effect.

    Args:
        low (int): Start value of interval.
        high (int): End value of interval.
        size (tuple): Shape of the output tensor.
        seed (int, optional): Random seed, must be non-negative. Default ``None`` .

    Keyword Args:
        dtype (:class:`mindspore.dtype`, optional): The data type returned.
            Default ``None`` .

    Returns:
        Tensor

    Supported Platforms:
        Deprecated

    Examples:
        >>> import mindspore
        >>> print(mindspore.ops.randint(1, 10, (2,3)))
        [[4 9 7]
         [9 1 2]]
    """
    if dtype is None:
        dtype = mstype.int64
    elif dtype not in mstype.int_type:
        raise ValueError(
            f"For 'randint', the 'dtype' must be an int type, but got {dtype}.")
    if not isinstance(size, tuple):
        raise ValueError(
            f"For 'randint', the input 'size' must be a tuple, but got {size}.")
    if not isinstance(low, int) or isinstance(low, bool):
        raise TypeError(
            f"For 'randint_like', 'low' must be an int, but got {type(low)}.")
    if not isinstance(high, int) or isinstance(high, bool):
        raise TypeError(
            f"For 'randint_like', 'high' must be an int, but got {type(high)}.")
    seed1, seed2 = _get_seed(seed, 'randint')
    rand_op = P.UniformInt(seed1, seed2)
    rand_op = _set_prim_op_user_data(rand_op, "random_cache", False)
    low_ = Tensor(low, mstype.int32)
    high_ = Tensor(high, mstype.int32)
    output = rand_op(size, low_, high_)
    return cast_(output, dtype)


@deprecated("2.10.0", "mindspore.mint.randint_like", False, "ops.")
@_function_forbid_reuse
def randint_like(input, low, high, seed=None, *, dtype=None):
    r"""
    Returns a tensor with the same shape as `input` whose elements are random integers in the range
    of [ `low` , `high` ) .

    .. warning::
        - Non-backward-compatible change after version 2.9.0: the signature will change to
          ``randint_like(input, low=0, high, *, dtype=None)``, `seed` will be removed, and `low` will become
          optional with a default value of ``0``.
        - The Ascend backend does not support the reproducibility of random numbers, so
          the `seed` parameter has no effect.

    Args:
        input (Tensor): The input tensor.
        low(int): Start value of interval.
        high(int): End value of interval.
        seed (int, optional): Random seed, must be non-negative. Default ``None`` .

    Keyword Args:
        dtype (:class:`mindspore.dtype`, optional): The data type returned.
            Default ``None`` .

    Returns:
        Tensor

    Supported Platforms:
        Deprecated

    Examples:
       >>> import mindspore
       >>> a = mindspore.tensor([[1, 2, 3], [3, 2, 1]])
       >>> print(mindspore.ops.randint_like(a, 1, 10))
       [[4 9 7]
        [9 1 2]]
    """
    if not isinstance(input, Tensor):
        raise TypeError(
            f"For 'randint_like', the 'input' must be a Tensor, but got {type(input)}")
    if dtype is None:
        dtype = input.dtype
    if dtype not in mstype.int_type:
        raise ValueError(
            f"For 'randint_like', the 'dtype' must be an int type, but got {dtype}.")
    if not isinstance(low, int) or isinstance(low, bool):
        raise TypeError(
            f"For 'randint_like', 'low' must be an int, but got {type(low)}.")
    if not isinstance(high, int) or isinstance(high, bool):
        raise TypeError(
            f"For 'randint_like', 'high' must be an int, but got {type(high)}.")
    size = input.shape
    seed1, seed2 = _get_seed(seed, 'randint_like')
    rand_op = P.UniformInt(seed1, seed2)
    rand_op = _set_prim_op_user_data(rand_op, "random_cache", False)
    low_ = Tensor(low, mstype.int32)
    high_ = Tensor(high, mstype.int32)
    size_ = Tensor(size, mstype.int32)
    output = rand_op(size_, low_, high_)
    return cast_(output, dtype)


def randperm_ext(n, *, generator=None, dtype=None, device=None, pin_memory=False):
    r"""
    randperm(n, *, generator=None, dtype=None, device=None, pin_memory=False) -> Tensor

    Generates random permutation of integers from 0 to n-1.

    Args:
        n (Union[Tensor, int]): Size of the permutation. int or Tensor with shape: () or (1,) and
            data type int64. The value of `n` must be greater than or equal to zero. When `n` is 0,
            an empty Tensor is returned.

    Keyword Args:
        generator (:class:`mindspore.Generator`, optional): A pseudorandom number generator.
            Default: ``None``, uses the default pseudorandom number generator.
        dtype (mindspore.dtype, optional): The output dtype. Default: ``None``, selecting ``mindspore.int64``.

        device (str, optional): Output device. Supports ``"Ascend"``, ``"npu"`` and ``"meta"``.
            Default: ``None``, using the current device. CPU execution is not supported.
        pin_memory (Union[bool, None], optional): Allocation option. Ascend outputs use unpinned device
            storage, following the PTA NPU allocation path. Default: ``False``.
            ``None`` uses the same behavior as ``False``.

    Returns:
        Tensor with shape (n,) and type `dtype`.

    Raises:
        TypeError: If `dtype` is not supported.
        ValueError: If `n` is negative.
        ValueError: If `n` is larger than the maximal data of the set dtype.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> from mindspore import ops
        >>> from mindspore import dtype as mstype
        >>> n = 4
        >>> output = ops.randperm_ext(n, dtype=mstype.int64)
        >>> print(output.shape)
        (4,)
    """
    if generator is not None and not isinstance(generator, mindspore.Generator):
        raise TypeError("For 'randperm_ext', 'generator' must be a mindspore.Generator or None.")
    if is_meta_creation("randperm", device):
        n_value = n.item() if isinstance(n, Tensor) else n
        return create_meta_tensor((int(n_value),), dtype if dtype is not None else mstype.int64)
    return _randperm_instance(n, generator=generator, dtype=dtype, device=device, pin_memory=pin_memory)


@_function_forbid_reuse
def poisson(shape, mean, seed=None):
    r"""
    ops.poisson remains deprecated. Its previously recommended random_poisson function
    has been removed; this change introduces no new replacement.
    Generates random numbers according to the Poisson random number distribution.

    .. math::

        \text{P}(i|μ) = \frac{\exp(-μ)μ^{i}}{i!}

    Args:
        shape (tuple): The shape of random tensor to be generated.
          The format is :math:`(N,*)` where :math:`*` means, any number of additional dimensions.
        mean (Tensor): The mean μ distribution parameter. It should be greater than 0 with float32 data type.
        seed (int): Seed is used as entropy source for the random number engines to generate pseudo-random numbers
          and must be non-negative. Default: ``None`` , which will be treated as 0.

    Returns:
        Tensor. The shape should be equal to the broadcasted shape between the input "shape" and shapes of `mean`.
        The dtype is float32.

    Raises:
        TypeError: If `shape` is not a tuple.
        TypeError: If `mean` is not a Tensor whose dtype is not float32.
        TypeError: If `seed` is not an int.

    Supported Platforms:
        deprecated

    Examples:
        >>> from mindspore import Tensor, ops
        >>> import mindspore
        >>> # case 1: It can be broadcast.
        >>> shape = (4, 1)
        >>> mean = Tensor(np.array([5.0, 10.0]), mindspore.float32)
        >>> output = ops.poisson(shape, mean, seed=5)
        >>> result = output.shape
        >>> print(result)
        (4, 2)
        >>> # case 2: It can not be broadcast. It is recommended to use the same shape.
        >>> shape = (2, 2)
        >>> mean = Tensor(np.array([[5.0, 10.0], [5.0, 1.0]]), mindspore.float32)
        >>> output = ops.poisson(shape, mean, seed=5)
        >>> result = output.shape
        >>> print(result)
        (2, 2)
    """
    seed1, seed2 = _get_seed(seed, "poisson")
    random_poisson_op = P.Poisson(seed1, seed2)
    random_poisson_op = _set_prim_op_user_data(
        random_poisson_op, "random_cache", False)
    value = random_poisson_op(shape, mean)
    return value


@_function_forbid_reuse
def multinomial(input, num_samples, replacement=True, seed=None):
    r"""
    Generate a tensor from a multinomial distribution.

    The multinomial distribution is a probability distribution that generalizes the binomial distribution formula to
    multiple states. In the multinomial distribution, each event has a fixed probability, and the sum of these
    probabilities is 1.

    The purpose of this interface is to perform `num_samples` sampling
    on the input `input`, and the output tensor is the index of the input tensor for each sampling.
    The values in `input` represent the probability of selecting the corresponding index for each sampling.

    Here is an extreme example for better understanding. Suppose we have an input probability tensor with
    values `[90 / 100, 10 / 100, 0]`, which means we can sample three indices,
    namely index 0, index 1, and index 2, with probabilities of 90%, 10%, and 0%, respectively. We perform n samplings,
    and the resulting sequence is the calculation result of the multinomial distribution, with a length equal to the
    number of samplings.

    In case 1 of the sample code, we perform two non-replacement samplings (`replacement` is `False`).
    Since the probability of selecting index 0 is 90% for each sampling, the first result is most likely to be index 0.
    Since the probability of selecting index 2 is 0, index 2 cannot appear in the sampling result. Therefore, the
    second result must be index 1, and the resulting sequence is `[0, 1]`.

    In case 2 of the sample code, we perform 10 replacement samplings (`replacement` is `True`).
    As expected, about 90% of the sampling results are index 0.

    In case 3 of the sample code, we extend the input to 2 dimensions, and the sampling results
    in each dimension also match our sampling expectations.

    .. warning::
        - After version 2.9.0, the default value of `replacement` will change from ``True`` to ``False``,
          and `seed` will be replaced by `generator`.
        - The Ascend backend does not support the reproducibility of random numbers, so
          the `seed` parameter has no effect.

    Note:
        The rows of input do not need to sum to one (in which case we use the values as weights),
        but must be non-negative, finite and have a non-zero sum. When using values as weights, it can be understood as
        normalizing the input along the last dimension.

    Args:
        input (Tensor): The input tensor containing probabilities.
        num_samples (int): Number of samples to draw.
        replacement (bool, optional): Whether to draw with replacement or not. Default ``True`` .
        seed (int, optional): Random seed. Default ``None`` .

    Returns:
        Tensor

    Supported Platforms:
        ``Ascend`` ``GPU`` ``CPU``

    Examples:
        >>> import mindspore
        >>> # case 1: The output is random, and the length of the output is the same as num_samples.
        >>> # replacement is False.
        >>> input1 = mindspore.tensor([90 / 100, 10 / 100, 0])
        >>> input2 = mindspore.tensor([90, 10, 0])
        >>> # input1 and input2 have the same meaning.
        >>> mindspore.ops.multinomial(input1, 2, replacement=False)
        Tensor(shape=[2], dtype=Int32, value= [0, 1])
        >>> mindspore.ops.multinomial(input2, 2, replacement=False)
        Tensor(shape=[2], dtype=Int32, value= [1, 0])
        >>>
        >>> # case 2: The output is random, and the length of the output is the same as num_samples.
        >>> # replacement is True.
        >>> mindspore.ops.multinomial(input1, 10)
        Tensor(shape=[10], dtype=Int32, value= [0, 0, 1, 0, 0, 0, 0, 0, 0, 0])
        >>>
        >>> # case 3: The output is random, and the length of the output is the same as num_samples.
        >>> # replacement is True.
        >>> # rank is 2
        >>> input3 = mindspore.tensor([[90, 10, 0], [10, 90, 0]], mindspore.float32)
        >>> output = mindspore.ops.multinomial(input3, 10)
        >>> print(output)
        [[0 0 0 0 0 0 0 0 0 0]
         [1 0 1 1 1 1 1 1 1 1]]
    """
    def _check_valid_dim(dim, name):
        if dim not in (1, 2):
            raise ValueError(
                f"For '{name}', the dimension of inputs must be 1d or 2d, but got {dim}.")

    _check_valid_dim(len(shape_(input)), "multinomial")
    seed1, seed2 = _get_seed(seed, "multinomial")
    if not replacement:
        if shape_(input)[-1] < num_samples:
            const_utils.raise_value_error(f"For 'multinomial', the 'num_samples' must be less than "
                                          f"the last dimension of input without 'replacement', "
                                          f"but got 'num_samples': {num_samples} and "
                                          f"'replacement': {replacement}")
        n_dist = 1
        if len(shape_(input)) > 1:
            n_dist = shape_(input)[-2]
        random_uniform_real = P.UniformReal(seed1, seed2)
        random_cache_op = _set_prim_op_user_data(
            random_uniform_real, "random_cache", False)
        random_uniform = random_cache_op((n_dist * shape_(input)[-1],))
        if n_dist != 1:
            random_uniform = reshape_(
                random_uniform, (n_dist, shape_(input)[-1]))

        vals = real_div_(log_(random_uniform), input + 1e-6)
        _, indices = top_k_(vals, num_samples)
        return indices
    random_nomial = P.Multinomial(seed1, seed2)
    random_nomial = _set_prim_op_user_data(
        random_nomial, "random_cache", False)
    return random_nomial(input, num_samples)


@_function_forbid_reuse
def multinomial_ext(input, num_samples, replacement=False, *, generator=None):
    r"""
    Returns a tensor sampled from the multinomial probability distribution located in the corresponding
    row of the input tensor.

    The multinomial distribution is a probability distribution that generalizes the binomial distribution formula to
    multiple states. In the multinomial distribution, each event has a fixed probability, and the sum of these
    probabilities is 1. The purpose of the :func:`mindspore.mint.multinomial` interface
    is to perform `num_samples` sampling
    on the input `input`, and the output tensor is the index of the input tensor for each sampling.
    The values in `input` represent the probability of selecting the corresponding index for each sampling.

    Here is an extreme example for better understanding. Suppose we have an input probability tensor with
    values `Tensor([90 / 100, 10 / 100, 0], mindspore.float32)`, which means we can sample three indices,
    namely index 0, index 1, and index 2, with probabilities of 90%, 10%, and 0%, respectively. We perform n samplings,
    and the resulting sequence is the calculation result of the multinomial distribution, with a length equal to the
    number of samplings.

    In case 1 of the sample code, we perform two non-replacement samplings (`replacement` is `False`).
    The calculation result is most likely `[0, 1]`, and less likely `[1, 0]`. Since the probability of selecting
    index 0 is 90% for each sampling, the first result is most likely to be index 0. Since the probability of selecting
    index 2 is 0, index 2 cannot appear in the sampling result. Therefore, the second result must be index 1,
    and the resulting sequence is `[0, 1]`.

    In case 2 of the sample code, we perform 10 replacement samplings (`replacement` is `True`).
    As expected, about 90% of the sampling results are index 0.

    In case 3 of the sample code, we extend the input to 2 dimensions, and the sampling results
    in each dimension also match our sampling expectations.

    Note:
        The rows of input do not need to sum to one (in which case we use the values as weights),
        but must be non-negative, finite and have a non-zero sum.
        When using values as weights, it can be understood as normalizing the input along the last dimension.

    .. warning::
        This is an experimental API that is subject to change or deletion.

    Args:
        input (Tensor): The input tensor containing probabilities, must be 1 or 2 dimensions.
        num_samples (int): Number of samples to draw.
        replacement (bool, optional): Whether to draw with replacement or not. Default: ``False`` .

    Keyword Args:
        generator (generator, optional): MindSpore generator. Default: ``None``.

    Returns:
        Tensor, dtype is Int64.
        If `input` is a vector, out is a vector of size `num_samples`.
        If `input` is a matrix with m rows, out is a matrix of shape(m * num_samples).

    Raises:
        TypeError: If `num_samples` is not an int.
        RuntimeError: If :math:`\text{num_samples} <= 0`.
        RuntimeError: If `replacement` is False and :math:`\text{num_samples}` is greater than the shape of
            the last dimension of `input`.
        RuntimeError: If shape of the last dimension of `input` exceeds ``2^24``.

    Supported Platforms:
        ``Ascend``

    Examples:
        >>> import mindspore
        >>> from mindspore import Tensor, ops
        >>> from mindspore import dtype as mstype
        >>> # case 1: The output is random, and the length of the output is the same as num_sample.
        >>> # replacement is False.
        >>> input1 = Tensor([90 / 100, 10 / 100, 0], mindspore.float32)
        >>> input2 = Tensor([90, 10, 0], mindspore.float32)
        >>> # input1 and input2 have the same meaning.
        >>> output1 = ops.multinomial_ext(input1, 2)
        >>> output2 = ops.multinomial_ext(input2, 2)
        >>> print(output1)
        [0 1]
        >>> print(output2)
        [0 1]
        >>> print(len(output1))
        2
        >>> print(len(output2))
        2
        >>> # case 2: The output is random, and the length of the output is the same as num_sample.
        >>> # replacement is True.
        >>> output3 = ops.multinomial_ext(input1, 10, replacement=True)
        >>> print(output3)
        [0 0 1 0 0 0 0 0 0 0]
        >>> print(len(output3))
        10
        >>> # case 3: The output is random, and the length of the output is the same as num_sample.
        >>> # replacement is True.
        >>> # rank is 2
        >>> input4 = Tensor([[90, 10, 0], [10, 90, 0]], mstype.float32)
        >>> output4 = ops.multinomial_ext(input4, 10, replacement=True)
        >>> print(output4)
        [[0 0 0 0 0 0 0 0 1 0]
         [1 1 1 1 1 0 1 1 1 1]]
    """
    if generator is not None and not isinstance(generator, mindspore.Generator):
        raise TypeError("For 'multinomial_ext', 'generator' must be a mindspore.Generator or None.")
    rng = None if generator is None else generator._handle  # pylint: disable=protected-access
    return multinomial_ext_(input, num_samples, replacement, rng)


def _check_shape(input_shape):
    """Check 'shape' value."""
    if not isinstance(input_shape, tuple):
        const_utils.raise_type_error(
            f"Type of 'shape' must be tuple, but got: {type(input_shape)}")
    for item in input_shape:
        if not isinstance(item, int):
            const_utils.raise_type_error(
                f"Elements of 'shape' must be int, but got: {type(item)}")
        if item < 1:
            const_utils.raise_value_error(
                f"Elements of 'shape' must be positive int, but got: {item}")
    return True


def _check_param(op_name, param_name, param_value):
    """Check type of param_value is Tensor, int, or float."""
    if not isinstance(param_value, (Tensor, int, float, np.ndarray)):
        const_utils.raise_type_error("For '{}', the type of '{}' must be Tensor, int, or float, "
                                     "but got: {}".format(op_name, param_name, type(param_value)))
    return True


__all__ = [
    'standard_laplace', 'random_categorical', 'uniform',

    'normal', 'laplace', 'gamma', 'poisson', 'multinomial', 'rand', 'rand_like',
    'randn', 'randn_like',
    'randint', 'randint_like', 'randperm'
]
__all__.sort()

"""random op"""
import msadapter
import numpy as np
import mindspore
from mindspore import ops
from mindspore._c_expression import pyboost_detach
from mindspore.ops._primitive_cache import _get_cache_prim
from ..configs import use_pyboost, DEVICE_TARGET
from .other import cumsum, searchsorted
from .comparison import topk
from .pointwise import div, log
from .._bind import get_default_dtype
from ._inner import call_ms_func, standardize_device


# bernoulli
has_bernoulli = hasattr(mindspore.mint, 'bernoulli')
def bernoulli(input, *, generator=None, out=None):
    if use_pyboost() and has_bernoulli:
        return call_ms_func(mindspore.mint.bernoulli, input, generator=generator, out=out)
    random_numbers = rand(*input.shape, dtype=mindspore.float32)
    samples = random_numbers < 0.5
    samples = samples.int()
    if out is None:
        return samples
    return out.copy_(samples)

# multinomial
has_multinomial = hasattr(mindspore.mint, 'multinomial')
def multinomial(input, num_samples, replacement=False, *, generator=None):
    """custom multinomial"""
    if use_pyboost() and has_multinomial:
        return mindspore.mint.multinomial(input, num_samples, replacement=replacement, generator=generator)
    if replacement:
        # with replacement
        cumulative_probs = cumsum(input, dim=-1)
        uniform_samples = rand(*input.shape[:-1] + (num_samples,))
        if cumulative_probs.dtype == mindspore.float16:
            cumulative_probs = cumulative_probs.astype(mindspore.float32)
        samples = searchsorted(cumulative_probs, uniform_samples, right=True)
    else:
        # without replacement
        n_dist = 1
        if input.ndim > 1:
            n_dist = input.shape[-2]
        random_uniform = rand(*(n_dist * input.shape[-1],))
        if n_dist != 1:
            random_uniform = random_uniform.reshape(n_dist, input.shape[-1])

        vals = div(log(random_uniform), input + 1e-10)
        _, samples = topk(vals, num_samples)

    return samples.astype(mindspore.int64)

# normal
has_normal = hasattr(mindspore.mint, 'normal')
def normal(mean=0.0, std=1.0, size=None, device=None, *, generator=None, out=None):
    """Return a tensor of random numbers sampled from a normal distribution."""
    if device is not None and standardize_device(device) == 'meta':
        # `mint.normal` does not accept a device argument, create the meta shell directly.
        if size is None:
            if isinstance(mean, mindspore.Tensor) and isinstance(std, mindspore.Tensor):
                shape = np.broadcast_shapes(mean.shape, std.shape)
            elif isinstance(mean, mindspore.Tensor):
                shape = mean.shape
            elif isinstance(std, mindspore.Tensor):
                shape = std.shape
            else:
                shape = ()
        else:
            shape = tuple(size) if isinstance(size, (tuple, list)) else (int(size),)
        dtype = get_default_dtype()
        if isinstance(mean, mindspore.Tensor):
            dtype = mean.dtype
        elif isinstance(std, mindspore.Tensor):
            dtype = std.dtype
        return mindspore.Tensor(shape=tuple(int(dim) for dim in shape), dtype=dtype, device='meta')
    if use_pyboost() and has_normal:
        if size is None:
            return call_ms_func(mindspore.mint.normal, mean, std, generator=generator, out=out)
        return call_ms_func(mindspore.mint.normal, mean, std, size, generator=generator, out=out)
    if size is None:
        if isinstance(mean, mindspore.Tensor):
            size = mean.shape
        else:
            size = ()
    return call_ms_func(ops.normal, size, mean, std, out=out)

# poisson


# rand
has_rand = hasattr(mindspore.mint, 'rand')
def rand(*size, generator=None, out=None, dtype=None, layout=msadapter.strided, device=None,
         requires_grad=False, pin_memory=False):
    """Create a tensor filled with random numbers from a uniform distribution."""
    if size[0] == []:
        size = ()
    elif isinstance(size[0], (tuple, list)):
        size = size[0]
    device = standardize_device(device)
    if dtype is None:
        dtype = get_default_dtype()
    if device == 'meta':
        # Explicit meta must not fall back to the legacy real-device op below.
        tensor = call_ms_func(mindspore.mint.rand, *size, generator=generator, device=device,
                              dtype=dtype, out=out)
    elif use_pyboost() and has_rand:
        tensor = call_ms_func(mindspore.mint.rand, *size, generator=generator, device=device,
                              dtype=dtype, out=out)
    else:
        tensor = call_ms_func(ops.rand, *size, dtype=dtype, out=out)
    tensor.requires_grad = requires_grad
    return tensor

# rand_like
has_rand_like = hasattr(mindspore.mint, 'rand_like')
def rand_like(input, *, dtype=None, layout=None, device=None, requires_grad=False,
              memory_format=msadapter.preserve_format):
    """Return a tensor with the same shape as `input`, filled with random numbers from a uniform distribution."""
    if device is None and isinstance(input, mindspore.Tensor) and input.is_meta:
        device = 'meta'
    device = standardize_device(device)
    if device == 'meta':
        tensor = mindspore.mint.rand_like(input, device=device, dtype=dtype)
    elif use_pyboost() and has_rand_like:
        tensor = mindspore.mint.rand_like(input, device=device, dtype=dtype)
    else:
        tensor = ops.rand_like(input, dtype=dtype)
    tensor = pyboost_detach(tensor)
    tensor.requires_grad = requires_grad
    return tensor

# randint
has_randint = hasattr(mindspore.mint, 'randint')
def randint(*args, **kwargs):
    """Create a tensor filled with random integers."""
    device = kwargs.get("device", None)
    device = standardize_device(device)
    kwargs["device"] = device
    requires_grad = kwargs.pop('requires_grad', False)
    if device == 'meta':
        tensor = mindspore.mint.randint(*args, **kwargs)
    elif use_pyboost() and has_randint:
        tensor = mindspore.mint.randint(*args, **kwargs)
    else:
        kwargs.pop('device', None)
        tensor = ops.randint(*args, **kwargs)
    tensor.requires_grad = requires_grad
    return tensor

# randint_like
def randint_like(*args, **kwargs):
    """Create a tensor with the same shape as input filled with random integers."""
    device = kwargs.get("device", None)
    if device is None and args and isinstance(args[0], mindspore.Tensor) and args[0].is_meta:
        device = 'meta'
    device = standardize_device(device)
    kwargs["device"] = device
    requires_grad = kwargs.pop('requires_grad', False)
    if device == 'meta':
        tensor = mindspore.mint.randint_like(*args, **kwargs)
    elif use_pyboost() and has_randint:
        tensor = mindspore.mint.randint_like(*args, **kwargs)
    else:
        kwargs.pop('device', None)
        if len(args) == 2:
            args = (args[0], 0, args[1])
        tensor = ops.randint_like(*args, **kwargs)
    tensor = pyboost_detach(tensor)
    tensor.requires_grad = requires_grad
    return tensor

# randn
has_randn = hasattr(mindspore.mint, 'randn')
def randn(*size, generator=None, out=None, dtype=None, layout=msadapter.strided, device=None,
          requires_grad=False, pin_memory=False):
    """Create a tensor filled with random numbers from a standard normal distribution."""
    device = standardize_device(device)
    if dtype is None:
        dtype = get_default_dtype()
    if device == 'meta':
        tensor = mindspore.mint.randn(*size, generator=generator, device=device, dtype=dtype)
    elif use_pyboost() and has_randn:
        tensor = mindspore.mint.randn(*size, generator=generator, device=device, dtype=dtype)
    else:
        tensor = ops.randn(*size, dtype=dtype)
    tensor.requires_grad = requires_grad
    return tensor

# randn_like
has_randn_like = hasattr(mindspore.mint, 'randn_like')
def randn_like(input, *, dtype=None, layout=None, device=None, requires_grad=False,
               memory_format=msadapter.preserve_format):
    """Return a tensor with the same shape as `input`, filled with random numbers from a
    standard normal distribution."""
    if device is None and isinstance(input, mindspore.Tensor) and input.is_meta:
        device = 'meta'
    device = standardize_device(device)
    if device == 'meta':
        tensor = mindspore.mint.randn_like(input, device=device, dtype=dtype)
    elif use_pyboost() and has_randn_like:
        tensor = mindspore.mint.randn_like(input, device=device, dtype=dtype)
    else:
        tensor = ops.randn_like(input, dtype=dtype)
    tensor = pyboost_detach(tensor)
    tensor.requires_grad = requires_grad
    return tensor

# randperm
has_randperm = hasattr(mindspore.mint, 'randperm')
def randperm(n, *, generator=None, out=None, dtype=msadapter.int64, layout=msadapter.strided,
             device=None, requires_grad=False, pin_memory=False):
    """randperm"""
    device = standardize_device(device)
    if device == 'meta':
        tensor = mindspore.mint.randperm(n, generator=generator, dtype=dtype, device=device)
    elif use_pyboost() and has_randperm:
        tensor = mindspore.mint.randperm(n, generator=generator, dtype=dtype, device=device)
    elif mindspore.get_current_device().device_target == 'CPU':
        seed, offset = 0, 0
        randperm_v2_op = _get_cache_prim(ops.RandpermV2)(seed, offset, dtype)
        tensor = randperm_v2_op(n)
    else:
        randperm_op = _get_cache_prim(ops.Randperm)(max_length=n, dtype=dtype)
        tensor = randperm_op(mindspore.tensor([n]))
    tensor.requires_grad = requires_grad
    return tensor

def gamma(shape, alpha, beta):
    if DEVICE_TARGET != 'Ascend':
        return mindspore.tensor(np.random.gamma(alpha, 1/beta, shape))
    return ops.gamma(shape, alpha, beta)

__all__ = ['bernoulli', 'gamma', 'multinomial', 'normal', 'rand', 'rand_like', 'randint', 'randn',
           'randn_like', 'randperm', 'randint_like']

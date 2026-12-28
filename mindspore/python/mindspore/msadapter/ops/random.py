"""random op"""
import msadapter
from contextlib import nullcontext
import numbers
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
    if use_pyboost() and has_normal and not (device is not None and standardize_device(device) == 'CPU'):
        if size is None:
            return call_ms_func(mindspore.mint.normal, mean, std, generator=generator, out=out)
        return call_ms_func(mindspore.mint.normal, mean, std, size, generator=generator, out=out)
    if size is None:
        if isinstance(mean, mindspore.Tensor):
            size = mean.shape
        else:
            size = ()
    std_device = standardize_device(device) if device is not None else None
    with _randint_device_context(std_device):
        tensor = call_ms_func(ops.normal, size, mean, std, out=out)
    return _randint_move_cpu_if_needed(tensor, std_device)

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
    if _randint_should_use_mint(device):
        tensor = call_ms_func(mindspore.mint.rand, *size, generator=generator, device=device,
                              dtype=dtype, out=out)
    else:
        with _randint_device_context(device):
            tensor = call_ms_func(ops.rand, *size, dtype=dtype, out=out)
        tensor = _randint_move_cpu_if_needed(tensor, device)
    if requires_grad:
        tensor.requires_grad = True
    return tensor

# rand_like
has_rand_like = hasattr(mindspore.mint, 'rand_like')
def rand_like(input, *, dtype=None, layout=None, device=None, requires_grad=False,
              memory_format=msadapter.preserve_format):
    """Return a tensor with the same shape as `input`, filled with random numbers from a uniform distribution."""
    device = standardize_device(device)
    use_mint = _randint_should_use_mint(
        device, isinstance(input, mindspore.Tensor) and input.is_meta)
    if use_mint:
        tensor = mindspore.mint.rand_like(input, device=device, dtype=dtype)
    else:
        with _randint_device_context(device):
            tensor = ops.rand_like(input, dtype=dtype)
        tensor = _randint_move_cpu_if_needed(tensor, device)
    tensor = pyboost_detach(tensor)
    if requires_grad:
        tensor.requires_grad = True
    return tensor

# randint
has_randint = hasattr(mindspore.mint, 'randint')
_UNSET = object()
_FLOAT_COMPLEX_DTYPES = {
    getattr(mindspore, name) for name in
    ('float16', 'float32', 'float64', 'bfloat16', 'complex64', 'complex128')
    if hasattr(mindspore, name)
}
_INT_DTYPES = {
    getattr(mindspore, name) for name in
    ('int8', 'int16', 'int32', 'int64', 'uint8', 'uint16', 'uint32', 'uint64')
    if hasattr(mindspore, name)
}
_RANDINT_GENERATOR_COUNTERS = {}


def _randint_parse_bound(value, name):
    if isinstance(value, mindspore.Tensor):
        if value.numel() != 1 or value.is_floating_point() or value.is_complex():
            raise TypeError(f"randint(): argument '{name}' must be int, not {type(value).__name__}")
        return int(value.item())
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"randint(): argument '{name}' must be int, not {type(value).__name__}")
    return int(value)


def _randint_normalize_size(size):
    if isinstance(size, list):
        size = tuple(size)
    if not isinstance(size, tuple):
        raise TypeError(
            f"randint(): argument 'size' (position 2) must be tuple of ints, not {type(size).__name__}")
    normalized = []
    for dim in size:
        if isinstance(dim, bool) or not isinstance(dim, numbers.Integral):
            raise TypeError(f"randint(): argument 'size' must be tuple of ints, not {dim!r}")
        if dim < 0:
            raise RuntimeError(f"Trying to create tensor with negative dimension {dim}: {list(size)}")
        normalized.append(int(dim))
    return tuple(normalized)


def _randint_validate_bounds(low, high):
    if low >= high:
        raise RuntimeError(
            f"random_ expects 'from' to be less than 'to', but got from={low} >= to={high}")


def _randint_validate_options(dtype, requires_grad, high, call_name):
    if dtype is None:
        dtype = msadapter.int64
    if not isinstance(requires_grad, bool):
        raise TypeError(
            f"{call_name}(): argument 'requires_grad' must be bool, not {type(requires_grad).__name__}")
    if dtype == msadapter.bool_ and high > 1:
        raise RuntimeError("to - 1 is out of bounds for bool")
    if requires_grad and dtype not in _FLOAT_COMPLEX_DTYPES:
        raise RuntimeError("Only Tensors of floating point and complex dtype can require gradients")
    return dtype


def _randint_parse_kwargs(kwargs, call_name):
    generator = kwargs.pop('generator', None)
    out = kwargs.pop('out', None)
    dtype = kwargs.pop('dtype', None)
    layout = kwargs.pop('layout', msadapter.strided)
    device = kwargs.pop('device', None)
    requires_grad = kwargs.pop('requires_grad', False)
    pin_memory = kwargs.pop('pin_memory', False)
    kw_low = kwargs.pop('low', _UNSET)
    kw_high = kwargs.pop('high', _UNSET)
    kw_size = kwargs.pop('size', _UNSET)
    if kwargs:
        key = next(iter(kwargs))
        raise TypeError(f"{call_name}() got an unexpected keyword argument '{key}'")
    return generator, out, dtype, layout, device, requires_grad, pin_memory, kw_low, kw_high, kw_size


def _randint_resolve_args(args, kw_low, kw_high, kw_size):
    if len(args) > 3:
        raise TypeError(f"randint() takes at most 3 positional arguments but {len(args)} were given")
    if len(args) == 3:
        if kw_low is not _UNSET or kw_high is not _UNSET or kw_size is not _UNSET:
            raise TypeError("randint() got multiple values for some bound arguments")
        low, high, size = args
    elif len(args) == 2:
        if kw_size is not _UNSET:
            if kw_low is not _UNSET or kw_high is not _UNSET:
                raise TypeError("randint() got multiple values for some bound arguments")
            low, high = args
            size = kw_size
        else:
            if kw_high is not _UNSET:
                raise TypeError("randint() got multiple values for argument 'high'")
            high, size = args
            low = 0 if kw_low is _UNSET else kw_low
    elif len(args) == 1:
        first = args[0]
        if kw_high is not _UNSET:
            if kw_low is not _UNSET:
                raise TypeError("randint() got multiple values for argument 'low'")
            low, high = first, kw_high
        else:
            low = 0 if kw_low is _UNSET else kw_low
            high = first
        size = kw_size if kw_size is not _UNSET else _UNSET
    else:
        low = 0 if kw_low is _UNSET else kw_low
        high = kw_high
        size = kw_size
    if high is _UNSET:
        raise TypeError("randint() missing required argument: 'high'")
    if size is _UNSET:
        raise TypeError("randint() missing required argument: 'size'")
    return _randint_parse_bound(low, 'low'), _randint_parse_bound(high, 'high'), _randint_normalize_size(size)


def _randint_copy_out(out, tensor, call_name):
    if out is None:
        return tensor
    if not isinstance(out, mindspore.Tensor):
        raise TypeError(f"{call_name}(): argument 'out' must be Tensor, not {type(out).__name__}")
    out.copy_(tensor)
    return out


def _randint_should_use_mint(device, input_meta=False):
    if device == 'CPU':
        return False
    if device in ('meta', 'Ascend'):
        return bool(has_randint)
    if device is None and mindspore.get_current_device().device_target.upper() == 'CPU':
        return False
    return bool(has_randint and (use_pyboost() or input_meta))


def _randint_device_context(device):
    if device == 'CPU':
        return mindspore.DeviceCtx("CPU", 0)
    return nullcontext()


def _randint_with_generator_fallback(generator, low, high, size, dtype):
    """Generate CPU fallback values, honoring a Torch Generator seed deterministically."""
    compute_dtype = dtype if dtype in _INT_DTYPES else msadapter.int64
    if generator is not None:
        state = generator.get_state()
        state_values = tuple(int(v) for v in np.asarray(state.asnumpy()).reshape(-1))
        key = (id(generator), state_values)
        counter = _RANDINT_GENERATOR_COUNTERS.get(key, 0)
        _RANDINT_GENERATOR_COUNTERS[key] = counter + 1
        seed_seq = np.random.SeedSequence([int(generator.initial_seed()), counter])
        numpy_rng = np.random.default_rng(seed_seq)
        values = numpy_rng.integers(low, high, size=size, dtype=np.int64)
        values = np.asarray(values, dtype=np.int64).reshape(size)
        tensor = mindspore.Tensor(values, dtype=compute_dtype)
    else:
        tensor = ops.randint(low, high, size, dtype=compute_dtype)
    if compute_dtype != dtype:
        tensor = tensor.to(dtype=dtype)
    return tensor


def _randint_move_cpu_if_needed(tensor, device):
    if device == 'CPU' and tensor.device.type != 'cpu':
        tensor = tensor.to(device='CPU')
    return tensor


def randint(*args, **kwargs):
    """Create a tensor filled with random integers, matching PyTorch randint overloads."""
    (generator, out, dtype, layout, device, requires_grad, pin_memory,
     kw_low, kw_high, kw_size) = _randint_parse_kwargs(dict(kwargs), "randint")
    del pin_memory
    low, high, size = _randint_resolve_args(args, kw_low, kw_high, kw_size)
    _randint_validate_bounds(low, high)
    dtype = _randint_validate_options(dtype, requires_grad, high, "randint")
    if layout != msadapter.strided:
        raise RuntimeError("randint(): only strided layout is supported")
    device = standardize_device(device)
    if _randint_should_use_mint(device):
        compute_dtype = dtype if dtype in _INT_DTYPES else msadapter.int64
        call_kwargs = {'generator': generator, 'dtype': compute_dtype}
        if device is not None:
            call_kwargs['device'] = device
        tensor = mindspore.mint.randint(low, high, size, **call_kwargs)
        if compute_dtype != dtype:
            tensor = tensor.to(dtype=dtype)
    else:
        with _randint_device_context(device):
            tensor = _randint_with_generator_fallback(generator, low, high, size, dtype)
        tensor = _randint_move_cpu_if_needed(tensor, device)
    if requires_grad:
        tensor.requires_grad = True
    return _randint_copy_out(out, tensor, "randint")


# randint_like
def randint_like(input, *args, **kwargs):
    """Create a tensor with the same shape as input filled with random integers."""
    kwargs = dict(kwargs)
    memory_format = kwargs.pop('memory_format', msadapter.preserve_format)
    (generator, out, dtype, layout, device, requires_grad, pin_memory,
     kw_low, kw_high, kw_size) = _randint_parse_kwargs(kwargs, "randint_like")
    del pin_memory
    if not isinstance(input, mindspore.Tensor):
        raise TypeError(f"randint_like(): argument 'input' must be Tensor, not {type(input).__name__}")
    if kw_size is not _UNSET:
        raise TypeError("randint_like() got an unexpected keyword argument 'size'")
    if len(args) > 2:
        raise TypeError(f"randint_like() takes at most 3 positional arguments but {len(args) + 1} were given")
    if len(args) == 2:
        if kw_low is not _UNSET or kw_high is not _UNSET:
            raise TypeError("randint_like() got multiple values for some bound arguments")
        low, high = args
    elif len(args) == 1:
        first = args[0]
        if kw_high is not _UNSET:
            if kw_low is not _UNSET:
                raise TypeError("randint_like() got multiple values for argument 'low'")
            low, high = first, kw_high
        else:
            low = 0 if kw_low is _UNSET else kw_low
            high = first
    else:
        low = 0 if kw_low is _UNSET else kw_low
        high = kw_high
    if high is _UNSET:
        raise TypeError("randint_like() missing required argument: 'high'")
    low = _randint_parse_bound(low, 'low')
    high = _randint_parse_bound(high, 'high')
    _randint_validate_bounds(low, high)
    if dtype is None:
        dtype = input.dtype
    dtype = _randint_validate_options(dtype, requires_grad, high, "randint_like")
    del layout, memory_format
    device = standardize_device(device)
    input_meta = input.is_meta
    if _randint_should_use_mint(device, input_meta):
        compute_dtype = dtype if dtype in _INT_DTYPES else msadapter.int64
        call_kwargs = {'generator': generator, 'dtype': compute_dtype}
        if device is not None:
            call_kwargs['device'] = device
        tensor = mindspore.mint.randint_like(input, low, high, **call_kwargs)
        if compute_dtype != dtype:
            tensor = tensor.to(dtype=dtype)
    else:
        with _randint_device_context(device):
            tensor = _randint_with_generator_fallback(generator, low, high, tuple(input.shape), dtype)
        tensor = _randint_move_cpu_if_needed(tensor, device)
    tensor = pyboost_detach(tensor)
    if requires_grad:
        tensor.requires_grad = True
    return _randint_copy_out(out, tensor, "randint_like")

# randn
has_randn = hasattr(mindspore.mint, 'randn')
def randn(*size, generator=None, out=None, dtype=None, layout=msadapter.strided, device=None,
          requires_grad=False, pin_memory=False):
    """Create a tensor filled with random numbers from a standard normal distribution."""
    device = standardize_device(device)
    if dtype is None:
        dtype = get_default_dtype()
    if _randint_should_use_mint(device):
        tensor = mindspore.mint.randn(*size, generator=generator, device=device, dtype=dtype)
    else:
        with _randint_device_context(device):
            tensor = ops.randn(*size, dtype=dtype)
        tensor = _randint_move_cpu_if_needed(tensor, device)
    if requires_grad:
        tensor.requires_grad = True
    return tensor

# randn_like
has_randn_like = hasattr(mindspore.mint, 'randn_like')
def randn_like(input, *, dtype=None, layout=None, device=None, requires_grad=False,
               memory_format=msadapter.preserve_format):
    """Return a tensor with the same shape as `input`, filled with random numbers from a
    standard normal distribution."""
    device = standardize_device(device)
    use_mint = _randint_should_use_mint(
        device, isinstance(input, mindspore.Tensor) and input.is_meta)
    if use_mint:
        tensor = mindspore.mint.randn_like(input, device=device, dtype=dtype)
    else:
        with _randint_device_context(device):
            tensor = ops.randn_like(input, dtype=dtype)
        tensor = _randint_move_cpu_if_needed(tensor, device)
    tensor = pyboost_detach(tensor)
    if requires_grad:
        tensor.requires_grad = True
    return tensor

# randperm
has_randperm = hasattr(mindspore.mint, 'randperm')
def randperm(n, *, generator=None, out=None, dtype=msadapter.int64, layout=msadapter.strided,
             device=None, requires_grad=False, pin_memory=False):
    """randperm"""
    device = standardize_device(device)
    if _randint_should_use_mint(device):
        tensor = mindspore.mint.randperm(n, generator=generator, dtype=dtype, device=device)
    elif device == 'CPU' or mindspore.get_current_device().device_target == 'CPU':
        with _randint_device_context('CPU' if device == 'CPU' else None):
            seed, offset = 0, 0
            randperm_v2_op = _get_cache_prim(ops.RandpermV2)(seed, offset, dtype)
            tensor = randperm_v2_op(n)
    else:
        with _randint_device_context(device):
            randperm_op = _get_cache_prim(ops.Randperm)(max_length=n, dtype=dtype)
            tensor = randperm_op(mindspore.tensor([n]))
    if requires_grad:
        tensor.requires_grad = True
    return tensor

def gamma(shape, alpha, beta):
    if DEVICE_TARGET != 'Ascend':
        return mindspore.tensor(np.random.gamma(alpha, 1/beta, shape))
    return ops.gamma(shape, alpha, beta)

__all__ = ['bernoulli', 'gamma', 'multinomial', 'normal', 'rand', 'rand_like', 'randint', 'randn',
           'randn_like', 'randperm', 'randint_like']

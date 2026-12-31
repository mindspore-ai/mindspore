"""pointwise op"""
# Torch-compatible operators intentionally keep PyTorch parameter names.
# pylint: disable=redefined-builtin
import warnings

import msadapter
import mindspore
from mindspore import ops, mint
from mindspore.common._grad_function import _Function
from mindspore.common.type_promotion import can_cast
from ..configs import use_pyboost, use_mint_pynative, HAS_OP_PLUGIN
from ._inner import call_ms_func, _copy_out
from ._promotion import normalize_scalar, npu_scalar, promote_tensors

# abs
has_abs = hasattr(mindspore.mint, 'abs')
def abs(input, *, out=None):
    if use_pyboost() and has_abs:
        return call_ms_func(mindspore.mint.abs, input, out=out)
    return call_ms_func(ops.abs, input, out=out)

# absolute
def absolute(input, *, out=None):
    return abs(input, out=out)

# acos
has_acos = hasattr(mindspore.mint, 'acos')
def acos(input, *, out=None):
    if use_pyboost() and has_acos:
        return call_ms_func(mindspore.mint.acos, input, out=out)
    return call_ms_func(ops.acos, input, out=out)

# arccos
def arrcos(input, out=None):
    return acos(input, out=out)

# acosh
has_acosh = hasattr(mindspore.mint, 'acosh')
def acosh(input, *, out=None):
    if use_pyboost and has_acosh:
        return call_ms_func(mindspore.mint.acosh, input, out=out)
    return call_ms_func(ops.acosh, input, out=out)

# arccosh
has_arccosh = hasattr(mindspore.mint, 'arccosh')
def arccosh(input):
    return acosh(input)

# add
has_add = hasattr(mindspore.mint, 'add')
def add(input, other, *, alpha=1, out=None):
    other = normalize_scalar(other)
    alpha = normalize_scalar(alpha)
    if isinstance(other, mindspore.Tensor):
        input, other = promote_tensors(input, other)
    if (use_pyboost() or use_mint_pynative()) and has_add:
        return call_ms_func(mindspore.mint.add, input, other, alpha=alpha, out=out)
    if alpha != 1:
        other = mul(alpha, other)
    return call_ms_func(ops.add, input, other, out=out)

# addcdiv
has_addcdiv = hasattr(mindspore.mint, 'addcdiv')
def addcdiv(input, tensor1, tensor2, *, value=1, out=None):
    if use_pyboost and has_addcdiv:
        return call_ms_func(mindspore.mint.addcdiv, input, tensor1, tensor2, value=value, out=out)
    return call_ms_func(ops.addcdiv, input, tensor1, tensor2, value=value, out=out)

# addcmul
has_addcmul = hasattr(mindspore.mint, 'addcmul')
def addcmul(input, tensor1, tensor2, *, value=1, out=None):
    if use_pyboost and has_addcmul:
        return call_ms_func(mindspore.mint.addcmul, input, tensor1, tensor2, value=value, out=out)
    return call_ms_func(ops.addcmul, input, tensor1, tensor2, value=value, out=out)

# angle
has_angle = hasattr(mindspore.mint, 'angle')
def angle(input, *, out=None):
    if use_pyboost and has_angle:
        return call_ms_func(mindspore.mint.angle, input, out=out)
    return call_ms_func(ops.angle, input, out=out)

# asin
has_asin = hasattr(mindspore.mint, 'asin')
def asin(input, *, out=None):
    if use_pyboost and has_asin:
        return call_ms_func(mindspore.mint.asin, input, out=out)
    return call_ms_func(ops.asin, input, out=out)

# arcsin
has_arcsin = hasattr(mindspore.mint, 'arcsin')
def arcsin(input, *, out=None):
    return asin(input, out=out)

# asinh
has_asinh = hasattr(mindspore.mint, 'asinh')
def asinh(input, *, out=None):
    if use_pyboost and has_asinh:
        return call_ms_func(mindspore.mint.asinh, input, out=out)
    return call_ms_func(ops.asinh, input, out=out)

# arcsinh
has_arcsinh = hasattr(mindspore.mint, 'arcsinh')
def arcsinh(input, *, out=None):
    return asinh(input, out=out)

# atan
has_atan = hasattr(mindspore.mint, 'atan')
def atan(input, *, out=None):
    if use_pyboost and has_atan:
        return call_ms_func(mindspore.mint.atan, input, out=out)
    return call_ms_func(ops.atan, input, out=out)

# arctan
has_arctan = hasattr(mindspore.mint, 'arctan')
def arctan(input, *, out=None):
    return atan(input, out=out)

# atanh
has_atanh = hasattr(mindspore.mint, 'atanh')
def atanh(input, *, out=None):
    if use_pyboost and has_atanh:
        return call_ms_func(mindspore.mint.atanh, input, out=out)
    return call_ms_func(ops.atanh, input, out=out)

# arctanh
has_arctanh = hasattr(mindspore.mint, 'arctanh')
def arctanh(input, *, out=None):
    return atanh(input, out=out)

# atan2
has_atan2 = hasattr(mindspore.mint, 'atan2')
def atan2(input, other, *, out=None):
    if use_pyboost() and has_atan2:
        return call_ms_func(mindspore.mint.atan2, input, other, out=out)
    return call_ms_func(ops.atan2, input, other, out=out)

# arctan2
has_arctan2 = hasattr(mindspore.mint, 'arctan2')
def arctan2(input, other, out=None):
    return atan2(input, other, out=out)

# bitwise_not

# bitwise_and
has_bitwise_and = hasattr(mindspore.mint, 'bitwise_and')
def bitwise_and(input, other, *, out=None):
    if use_pyboost() and has_bitwise_and:
        return call_ms_func(mindspore.mint.bitwise_and, input, other, out=out)
    return call_ms_func(ops.bitwise_and, input, other, out=out)

# bitwise_or
has_bitwise_or = hasattr(mindspore.mint, 'bitwise_or')
def bitwise_or(input, other, *, out=None):
    if use_pyboost() and has_bitwise_or:
        return call_ms_func(mindspore.mint.bitwise_or, input, other, out=out)
    return call_ms_func(ops.bitwise_or, input, other, out=out)

# bitwise_xor
has_bitwise_xor = hasattr(mindspore.mint, 'bitwise_xor')
def bitwise_xor(input, other, *, out=None):
    if use_pyboost() and has_bitwise_xor:
        return call_ms_func(mindspore.mint.bitwise_xor, input, other, out=out)
    return call_ms_func(ops.bitwise_xor, input, other, out=out)

# bitwise_left_shift
has_bitwise_left_shift = hasattr(mindspore.mint, 'bitwise_left_shift')
def bitwise_left_shift(input, other, *, out=None):
    if use_pyboost and has_bitwise_left_shift:
        return call_ms_func(mindspore.mint.bitwise_left_shift, input, other, out=out)
    return call_ms_func(ops.bitwise_left_shift, input, other, out=out)

# bitwise_right_shift
has_bitwise_right_shift = hasattr(mindspore.mint, 'bitwise_right_shift')
def bitwise_right_shift(input, other, *, out=None):
    if use_pyboost and has_bitwise_right_shift:
        return call_ms_func(mindspore.mint.bitwise_right_shift, input, other, out=out)
    return call_ms_func(ops.bitwise_right_shift, input, other, out=out)

# ceil
has_ceil = hasattr(mindspore.mint, 'ceil')
def ceil(input, *, out=None):
    if use_pyboost() and has_ceil:
        return call_ms_func(mindspore.mint.ceil, input, out=out)
    return call_ms_func(ops.ceil, input, out=out)

# clamp
has_clamp = hasattr(mindspore.mint, 'clamp')
def clamp(input, min=None, max=None, *, out=None):
    if use_pyboost() and has_clamp:
        return call_ms_func(mindspore.mint.clamp, input, min, max, out=out)
    return call_ms_func(ops.clamp, input, min, max, out=out)


def _clamp_broadcast_tensors(input_tensor, bound_tensor):
    """Broadcast clamp operands and raise PyTorch-aligned size-mismatch errors."""
    from .other import broadcast_tensors
    try:
        return broadcast_tensors(input_tensor, bound_tensor)
    except ValueError as exc:
        lhs, rhs = list(input_tensor.shape), list(bound_tensor.shape)
        rank = max(len(lhs), len(rhs))
        padded_lhs = [1] * (rank - len(lhs)) + lhs
        padded_rhs = [1] * (rank - len(rhs)) + rhs
        for axis, (dim_lhs, dim_rhs) in enumerate(zip(padded_lhs, padded_rhs)):
            if dim_lhs != dim_rhs and dim_lhs != 1 and dim_rhs != 1:
                axis_from_end = rank - 1 - axis
                raise RuntimeError(
                    f"The size of tensor a ({dim_lhs}) must match the size of tensor b ({dim_rhs}) "
                    f"at non-singleton dimension {axis_from_end}") from exc
        raise RuntimeError(str(exc)) from exc


def _clamp_prepare_bound(input, bound):
    """Normalize a clamp bound and broadcast Tensor input/bound like PyTorch."""
    if not isinstance(input, mindspore.Tensor):
        raise TypeError(f"clamp_max(): argument 'input' must be Tensor, not {type(input).__name__}")
    if bound is None:
        raise TypeError("clamp_max(): argument 'max' must be Number or Tensor, not None")
    bound = normalize_scalar(bound)
    if isinstance(bound, mindspore.Tensor):
        input, bound = _clamp_broadcast_tensors(input, bound)
    return input, bound


def _clamp_check_out(input, out, name):
    """Validate clamp out argument autograd/type rules like PyTorch."""
    if out is None:
        return
    if not isinstance(out, mindspore.Tensor):
        raise TypeError(f"{name}(): argument 'out' must be Tensor, not {type(out).__name__}")
    if msadapter.is_grad_enabled() and (
            getattr(input, "requires_grad", False) or getattr(out, "requires_grad", False)):
        raise RuntimeError(
            f"{name}(): functions with out=... arguments don't support automatic differentiation, "
            "but one of the arguments requires grad.")


def clamp_max(input, max, *, out=None):
    """Clamp all elements of input above by max, matching ``torch.clamp_max``."""
    _clamp_check_out(input, out, "clamp_max")
    input, bound = _clamp_prepare_bound(input, max)
    result = clamp(input, None, bound)
    if out is not None:
        out.copy_(result)
        return out
    return result


def clamp_min(input, min, *, out=None):
    """Clamp all elements of input below by min, matching ``torch.clamp_min``."""
    _clamp_check_out(input, out, "clamp_min")
    if not isinstance(input, mindspore.Tensor):
        raise TypeError(f"clamp_min(): argument 'input' must be Tensor, not {type(input).__name__}")
    if min is None:
        raise TypeError("clamp_min(): argument 'min' must be Number or Tensor, not None")
    min = normalize_scalar(min)
    if isinstance(min, mindspore.Tensor):
        input, min = _clamp_broadcast_tensors(input, min)
    result = clamp(input, min, None)
    if out is not None:
        out.copy_(result)
        return out
    return result


def _clamp_inplace(input, bound, inplace_name, min_mode=False):
    """Clamp in place with PyTorch dtype/shape/leaf rules and identity."""
    if not isinstance(input, mindspore.Tensor):
        raise TypeError(f"{inplace_name}(): argument 'input' must be Tensor, not {type(input).__name__}")
    if msadapter.is_grad_enabled() and getattr(input, "requires_grad", False):
        base = getattr(input, "_base", None)
        while base is not None:
            if getattr(base, "is_leaf", False) and getattr(base, "requires_grad", False):
                raise RuntimeError(
                    "a view of a leaf Variable that requires grad is being used in an in-place operation.")
            base = getattr(base, "_base", None)
        if getattr(input, "is_leaf", False):
            raise RuntimeError("a leaf Variable that requires grad is being used in an in-place operation.")
    result = clamp_min(input, bound) if min_mode else clamp_max(input, bound)
    if tuple(result.shape) != tuple(input.shape):
        raise RuntimeError(
            f"output with shape {list(input.shape)} doesn't match the broadcast shape {list(result.shape)}")
    if result.dtype != input.dtype:
        raise RuntimeError(
            f"result type {result.dtype} can't be cast to the desired output type {input.dtype}")
    input.copy_(result)
    return input


def clamp_max_(input, max):
    """Clamp input above by max in place and return input."""
    return _clamp_inplace(input, max, "clamp_max_")


def clamp_min_(input, min):
    """Clamp input below by min in place and return input."""
    return _clamp_inplace(input, min, "clamp_min_", min_mode=True)

# clip
has_clip = hasattr(mindspore.mint, 'clip')
def clip(input, min=None, max=None):
    return clamp(input, min, max)

# conj_physical


# copysign


# cos
has_cos = hasattr(mindspore.mint, 'cos')
def cos(input, *, out=None):
    if use_pyboost() and has_cos:
        return call_ms_func(mindspore.mint.cos, input, out=out)
    return call_ms_func(ops.cos, input, out=out)

# cosh
has_cosh = hasattr(mindspore.mint, 'cosh')
def cosh(input, *, out=None):
    if use_pyboost() and has_cosh:
        return call_ms_func(mindspore.mint.cosh, input, out=out)
    return call_ms_func(ops.cosh, input, out=out)

# deg2rad
has_deg2rad = hasattr(mindspore.mint, 'deg2rad')
def deg2rad(input, *, out=None):
    if use_pyboost and has_deg2rad:
        return call_ms_func(mindspore.mint.deg2rad, input, out=out)
    return call_ms_func(ops.deg2rad, input, out=out)

# div
has_div = hasattr(mindspore.mint, 'div')
def div(input, other, *, rounding_mode=None, out=None):
    if (use_mint_pynative() or use_pyboost()) and has_div:
        return call_ms_func(mindspore.mint.div, input, other, rounding_mode=rounding_mode, out=out)
    return call_ms_func(ops.div, input, other, rounding_mode=rounding_mode, out=out)

# divide
has_divide = hasattr(mindspore.mint, 'divide')
def divide(input, other, rounding_mode=None):
    return div(input, other, rounding_mode=rounding_mode)

# digamma
def digamma(input):
    return ops.digamma(input)

# erf
has_erf = hasattr(mindspore.mint, 'erf')
def erf(input, *, out=None):
    if use_pyboost() and has_erf:
        return call_ms_func(mindspore.mint.erf, input, out=out)
    return call_ms_func(ops.erf, input, out=out)

# erfc
has_erfc = hasattr(mindspore.mint, 'erfc')
def erfc(input, *, out=None):
    if use_pyboost() and has_erfc:
        return call_ms_func(mindspore.mint.erfc, input, out=out)
    return call_ms_func(ops.erfc, input, out=out)

# erfinv
has_erfinv = hasattr(mindspore.mint, 'erfinv')
def erfinv(input, *, out=None):
    if use_pyboost() and has_erfinv:
        return call_ms_func(mindspore.mint.erfinv, input, out=out)
    return call_ms_func(ops.erfinv, input, out=out)


# exp
has_exp = hasattr(mindspore.mint, 'exp')
has_inplace_exp = hasattr(mindspore.Tensor, 'exp_')
def exp(input, out=None):
    """Compute the elementwise exponential, optionally writing the result to out."""
    if has_inplace_exp:
        return inplace_exp(input, out)

    if use_pyboost() and has_exp:
        output = mindspore.mint.exp(input)
    else:
        output = ops.exp(input)
    if out is not None:
        return _copy_out(out, output)
    return output

def inplace_exp(input, out=None):
    """Use the in-place exponential when out is the input tensor."""
    if out is None:
        if not isinstance(input, mindspore.Tensor):
            input = mindspore.tensor(input)
        if use_pyboost() and has_exp:
            output = mindspore.mint.exp(input)
        else:
            output = ops.exp(input)
        return output

    if out is input:
        output = out.exp_()
        if output is out:
            return out
        return _copy_out(out, output)
    return _copy_out(out, inplace_exp(input))

# exp2
has_exp2 = hasattr(mindspore.mint, 'exp2')
def exp2(input):
    if use_pyboost() and has_exp2:
        return mindspore.mint.exp2(input)
    return pow(2, input)

# expm1
has_expm1 = hasattr(mindspore.mint, 'expm1')
def expm1(input, *, out=None):
    if use_pyboost() and has_expm1:
        return call_ms_func(mindspore.mint.expm1, input, out=out)
    return call_ms_func(ops.expm1, input, out=out)

# fake_quantize_per_channel_affine


# fake_quantize_per_tensor_affine


# fix


# float_power
has_float_power = hasattr(mindspore.mint, 'float_power')
def float_power(input, exponent):
    if use_pyboost() and has_float_power:
        return mindspore.mint.float_power(input, exponent)
    return ops.float_power(input, exponent)

# floor
has_floor = hasattr(mindspore.mint, 'floor')
def floor(input, *, out=None):
    if use_pyboost() and has_floor:
        return call_ms_func(mindspore.mint.floor, input, out=out)
    return call_ms_func(ops.floor, input, out=out)

# floor_divide
has_floor_divide = hasattr(mindspore.mint, 'floor_divide')


def _copy_floor_divide_out(out, result):
    """Validate and copy a floor-divide result into a Torch out tensor."""
    if not can_cast(result.dtype, out.dtype):
        raise RuntimeError(
            f"result type {result.dtype} can't be cast to the desired output type {out.dtype}")
    if tuple(out.shape) != tuple(result.shape):
        if getattr(out, "requires_grad", False):
            raise RuntimeError("cannot resize variables that require grad")
        if out.numel():
            warnings.warn(
                f"An output with one or more elements was resized since it had shape {list(out.shape)}, "
                f"which does not match the required output shape {list(result.shape)}. This behavior "
                "is deprecated, and in a future PyTorch release outputs will not be resized unless "
                "they have zero elements.", UserWarning, stacklevel=3)
        out.data = out.new_empty(result.shape)
    out.copy_(result)
    return out


def _floor_divide_dtype_label(dtype):
    """Return a PyTorch-style dtype label for floor-divide errors."""
    names = {
        mindspore.bool_: "Bool",
        mindspore.complex64: "ComplexFloat",
        mindspore.complex128: "ComplexDouble",
    }
    for name in ("uint16", "uint32", "uint64"):
        value = getattr(mindspore, name, None)
        if value is not None:
            names[value] = name[0].upper() + name[1:]
    return names.get(dtype, str(dtype))


def _floor_divide_backend_label(input, other):
    """Return the PyTorch backend name used in NotImplementedError text."""
    for value in (input, other):
        if isinstance(value, mindspore.Tensor):
            dev = value.device.type
            if dev == "npu":
                return "npu"
            if dev == "cuda":
                return "cuda"
            if dev == "meta":
                return "meta"
    return "cpu"


def _floor_divide_check_operands(input, other):
    """Reject unsupported dtypes and integer zero divisors like PyTorch."""
    is_complex = (
        isinstance(input, complex) or isinstance(other, complex) or
        (isinstance(input, mindspore.Tensor) and
         input.dtype in (mindspore.complex64, mindspore.complex128)) or
        (isinstance(other, mindspore.Tensor) and
         other.dtype in (mindspore.complex64, mindspore.complex128)))
    if is_complex:
        dtype = mindspore.complex128 if (
            (isinstance(input, mindspore.Tensor) and input.dtype == mindspore.complex128) or
            (isinstance(other, mindspore.Tensor) and other.dtype == mindspore.complex128)) \
            else mindspore.complex64
        raise NotImplementedError(
            f'"div_floor_{_floor_divide_backend_label(input, other)}" not implemented for '
            f"'{_floor_divide_dtype_label(dtype)}'")
    for value in (input, other):
        if isinstance(value, mindspore.Tensor):
            for name in ("uint16", "uint32", "uint64"):
                dtype = getattr(mindspore, name, None)
                if dtype is not None and value.dtype == dtype:
                    raise NotImplementedError(
                        f'"div_floor_{_floor_divide_backend_label(input, other)}" not implemented for '
                        f"'{_floor_divide_dtype_label(dtype)}'")
    def is_bool(value):
        return isinstance(value, bool) or (
            isinstance(value, mindspore.Tensor) and value.dtype == mindspore.bool_)

    if is_bool(input) and is_bool(other):
        raise NotImplementedError(
            f'"div_floor_{_floor_divide_backend_label(input, other)}" not implemented for \'Bool\'')

    def is_floatish(value):
        return isinstance(value, float) or (
            isinstance(value, mindspore.Tensor) and
            (value.is_floating_point() or value.dtype in (mindspore.complex64, mindspore.complex128)))

    if is_floatish(input) or is_floatish(other):
        return
    if not isinstance(other, mindspore.Tensor):
        if isinstance(other, (int, bool)) and other == 0:
            raise RuntimeError("ZeroDivisionError")
        return
    if getattr(other, "device", None) is not None and other.device.type != "meta" \
            and other.numel() > 0:
        if bool((other == 0).any().item()):
            raise RuntimeError("ZeroDivisionError")


def _floor_divide_compute(input, other):
    """Compute floor division with scalar normalization and backend selection."""
    input = normalize_scalar(input)
    other = normalize_scalar(other)
    _floor_divide_check_operands(input, other)
    if isinstance(input, mindspore.Tensor) and isinstance(other, mindspore.Tensor):
        input, other = promote_tensors(input, other)
    elif isinstance(other, mindspore.Tensor) and not isinstance(input, mindspore.Tensor) \
            and other.device.type == "npu":
        # Materialize scalar-first operands on the device to avoid CPU/Ascend
        # mixed-device dispatch in scalar-to-tensor argument conversion.
        input = npu_scalar(input, other)
    meta_input = (isinstance(input, mindspore.Tensor) and input.device.type == "meta") or \
        (isinstance(other, mindspore.Tensor) and other.device.type == "meta")
    if has_floor_divide and (use_pyboost() or (use_mint_pynative() and HAS_OP_PLUGIN) or meta_input):
        return mindspore.mint.floor_divide(input, other)
    return ops.floor_divide(input, other)


def floor_divide(input, other, *, out=None):
    """Divide input by other rounding toward negative infinity, like ``torch.floor_divide``."""
    if out is not None and not isinstance(out, mindspore.Tensor):
        raise TypeError(f"floor_divide(): argument 'out' must be Tensor, not {type(out).__name__}")
    if out is not None and msadapter.is_grad_enabled() and getattr(out, "requires_grad", False):
        raise RuntimeError(
            "aten::floor_divide(): functions with out=... arguments don't support automatic "
            "differentiation, but one of the arguments requires grad.")
    result = _floor_divide_compute(input, other)
    if out is None:
        return result
    return _copy_floor_divide_out(out, result)


def floor_divide_inplace(dest, other):
    """Implement Tensor.__ifloordiv__ / floor_divide_ with Torch in-place rules."""
    if msadapter.is_grad_enabled() and getattr(dest, "requires_grad", False):
        base = getattr(dest, "_base", None)
        while base is not None:
            if getattr(base, "is_leaf", False) and getattr(base, "requires_grad", False):
                raise RuntimeError(
                    "a view of a leaf Variable that requires grad is being used in an in-place operation.")
            base = getattr(base, "_base", None)
        if getattr(dest, "is_leaf", False):
            raise RuntimeError("a leaf Variable that requires grad is being used in an in-place operation.")
    result = _floor_divide_compute(dest, other)
    if not can_cast(result.dtype, dest.dtype):
        raise RuntimeError(
            f"result type {result.dtype} can't be cast to the desired output type {dest.dtype}")
    if tuple(result.shape) != tuple(dest.shape):
        raise RuntimeError(
            f"output with shape {list(dest.shape)} doesn't match the broadcast shape {list(result.shape)}")
    dest.copy_(result)
    return dest

# fmod
has_fmod = hasattr(mindspore.mint, 'fmod')
def fmod(input, other):
    if use_pyboost() and has_fmod:
        return mindspore.mint.fmod(input, other)
    return ops.fmod(input, other)

# frac
has_frac = hasattr(mindspore.mint, 'frac')
def frac(input):
    if use_pyboost() and has_frac:
        return mindspore.mint.frac(input)
    return fmod(input, 1)

# frexp


# imag
has_imag = hasattr(mindspore.mint, 'imag')
def imag(input):
    if has_imag:
        return mindspore.mint.imag(input)
    return ops.imag(input)

# ldexp


# lerp
has_lerp = hasattr(mindspore.mint, 'lerp')
def lerp(input, end, weight):
    if use_pyboost() and has_lerp:
        return mindspore.mint.lerp(input, end, weight)
    return ops.lerp(input, end, weight)

# lgamma
def lgamma(input):
    return ops.lgamma(input)

# log
has_log = hasattr(mindspore.mint, 'log')
def log(input, *, out=None):
    if use_pyboost() and has_log:
        return call_ms_func(mindspore.mint.log, input, out=out)
    return call_ms_func(ops.log, input, out=out)

# log10
def log10(input, *, out=None):
    if use_pyboost():
        return call_ms_func(mint.log10, input, out=out)
    return call_ms_func(ops.log10, input, out=out)

# log1p
has_log1p = hasattr(mindspore.mint, 'log1p')
def log1p(input, *, out=None):
    if use_pyboost() and has_log1p:
        return call_ms_func(mindspore.mint.log1p, input, out=out)
    return call_ms_func(ops.log1p, input, out=out)

# log2
has_log2 = hasattr(mindspore.mint, 'log2')
def log2(input):
    if use_pyboost() and has_log2:
        return mindspore.mint.log2(input)
    return ops.log2(input)

# logaddexp


# logaddexp2


# logical_and
has_logical_and = hasattr(mindspore.mint, 'logical_and')
def logical_and(input, other, *, out=None):
    if use_pyboost() and has_logical_and:
        return call_ms_func(mindspore.mint.logical_and, input, other, out=out)
    return call_ms_func(ops.logical_and, input, other, out=out)

# logical_not
has_logical_not = hasattr(mindspore.mint, 'logical_not')
def logical_not(input, *, out=None):
    if use_pyboost() and has_logical_not:
        return call_ms_func(mindspore.mint.logical_not, input, out=out)
    return call_ms_func(ops.logical_not, input, out=out)

# logical_or
has_logical_or = hasattr(mindspore.mint, 'logical_or')
def logical_or(input, other, *, out=None):
    if use_pyboost() and has_logical_or:
        return call_ms_func(mindspore.mint.logical_or, input, other, out=out)
    return call_ms_func(ops.logical_or, input, other, out=out)

# logical_xor
has_logical_xor = hasattr(mindspore.mint, 'logical_xor')
def logical_xor(input, other, *, out=None):
    if use_pyboost() and has_logical_xor:
        return call_ms_func(mindspore.mint.logical_xor, input, other, out=out)
    return call_ms_func(ops.logical_xor, input, other, out=out)

# logit
has_logit = hasattr(mindspore.mint, 'logit')
def logit(input, eps=None, *, out=None):
    if use_pyboost and has_logit:
        return call_ms_func(mindspore.mint.logit, input, eps=eps, out=out)
    return call_ms_func(ops.logit, input, eps=eps, out=out)

# hypot
has_hypot = hasattr(mindspore.mint, 'hypot')
def hypot(input, other, *, out=None):
    if use_pyboost and has_hypot:
        return call_ms_func(mindspore.mint.hypot, input, other, out=out)
    return call_ms_func(ops.hypot, input, other, out=out)

# i0

# igamma
has_igamma = hasattr(mindspore.mint, 'igamma')
def igamma(input, other, *, out=None):
    if use_pyboost and has_igamma:
        return call_ms_func(mindspore.mint.igamma, input, other, out=out)
    return call_ms_func(ops.igamma, input, other, out=out)

# igammac
has_igammac = hasattr(mindspore.mint, 'igammac')
def igammac(input, other, *, out=None):
    if use_pyboost and has_igammac:
        return call_ms_func(mindspore.mint.igammac, input, other, out=out)
    return call_ms_func(ops.igammac, input, other, out=out)

# mul
has_mul = hasattr(mindspore.mint, 'mul')
def mul(input, other, *, out=None):
    if use_pyboost() and has_mul:
        return call_ms_func(mindspore.mint.mul, input, other, out=out)
    return call_ms_func(ops.mul, input, other, out=out)

# multiply
def multiply(input, other):
    return mul(input, other)

# mvlgamma
has_mvlgamma = hasattr(mindspore.mint, 'mvlgamma')
def mvlgamma(input, p, *, out=None):
    if use_pyboost and has_mvlgamma:
        return call_ms_func(mindspore.mint.mvlgamma, input, p, out=out)
    return call_ms_func(ops.mvlgamma, input, p, out=out)

# nan_to_num
has_nan_to_num = hasattr(mindspore.mint, 'nan_to_num')
def nan_to_num(input, nan=0.0, posinf=None, neginf=None, *, out=None):
    if use_pyboost() and has_nan_to_num:
        return call_ms_func(mindspore.mint.nan_to_num, input, nan, posinf, neginf, out=out)
    return call_ms_func(ops.nan_to_num, input, nan, posinf, neginf, out=out)

# neg
has_neg = hasattr(mindspore.mint, 'neg')
def neg(input, *, out=None):
    if use_pyboost() and has_neg:
        return call_ms_func(mindspore.mint.neg, input, out=out)
    return call_ms_func(ops.neg, input, out=out)

# nan_to_num_
def nan_to_num_(input, nan=0.0, posinf=None, neginf=None, *, out=None):
    return input.copy_(nan_to_num(input, nan, posinf, neginf, out=out))

# negative
has_negative = hasattr(mindspore.mint, 'negative')
def negative(input):
    return neg(input)

# nextafter
def nextafter(input, other):
    return ops.nextafter(input, other)

# polygamma
def polygamma(n, input):
    return ops.polygamma(n, input)

# positive
def positive(input):
    return input

# pow
has_pow = hasattr(mindspore.mint, 'pow')
def pow(input, exponent, *, out=None):
    if use_pyboost() and has_pow:
        return call_ms_func(mindspore.mint.pow, input, exponent, out=out)
    return call_ms_func(ops.pow, input, exponent, out=out)

# quantized_batch_norm


# quantized_max_pool1d


# quantized_max_pool2d


# rad2deg
has_rad2deg = hasattr(mindspore.mint, 'rad2deg')
def rad2deg(input, *, out=None):
    if use_pyboost and has_rad2deg:
        return call_ms_func(mindspore.mint.rad2deg, input, out=out)
    return call_ms_func(ops.rad2deg, input, out=out)

# real
has_real = hasattr(mindspore.mint, 'real')
def real(input, *, out=None):
    if has_real:
        return call_ms_func(mindspore.mint.real, input, out=out)
    return call_ms_func(ops.real, input, out=out)

# reciprocal
has_reciprocal = hasattr(mindspore.mint, 'reciprocal')
def reciprocal(input, *, out=None):
    if use_pyboost() and has_reciprocal:
        return call_ms_func(mindspore.mint.reciprocal, input, out=out)
    return call_ms_func(ops.reciprocal, input, out=out)

# remainder
has_remainder = hasattr(mindspore.mint, 'remainder')
def remainder(input, other, *, out=None):
    if use_pyboost() and has_remainder:
        return call_ms_func(mindspore.mint.remainder, input, other, out=out)
    return call_ms_func(ops.remainder, input, other, out=out)

# round
has_round = hasattr(mindspore.mint, 'round')
def round(input, *, decimals=0):
    if use_pyboost() and has_round:
        return mindspore.mint.round(input, decimals=decimals)
    return ops.round(input, decimals=decimals)

# rsqrt
has_rsqrt = hasattr(mindspore.mint, 'rsqrt')


def _rsqrt(tensor, *, out=None):
    if use_pyboost() and has_rsqrt:
        return call_ms_func(mindspore.mint.rsqrt, tensor, out=out)
    return call_ms_func(ops.rsqrt, tensor, out=out)


# Importing msadapter.autograd here would require msadapter.Size before it is initialized.
# forward(ctx, tensor) saves the output directly; setup_context is for the separate forward(tensor) form.
class _AscendRsqrt(_Function):  # pylint: disable=abstract-method
    """Keep the PyTorch FP32 rounding order before a possible BF16 cast."""

    @staticmethod
    def forward(ctx, tensor):
        result = _rsqrt(tensor)
        ctx.save_for_backward(result)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        (result,) = ctx.saved_tensors
        # Scaling a small FP16 sensitivity before promotion can round it to zero.
        if grad_output.dtype in (mindspore.float16, mindspore.bfloat16):
            grad_output = grad_output.to(result.dtype)
        # Form the cube first. Reassociating these products can change the rounded input gradient.
        return (-0.5 * grad_output) * ((result * result) * result)


def rsqrt(input, *, out=None):
    if (out is None and input.dtype == mindspore.float32 and input.requires_grad
            and mindspore.get_context('mode') == mindspore.PYNATIVE_MODE
            and msadapter.is_grad_enabled() and input.device.type == 'npu'):
        return _AscendRsqrt.apply(input)
    return _rsqrt(input, out=out)


# sigmoid
has_sigmoid = hasattr(mindspore.mint, 'sigmoid')
def sigmoid(input, *, out=None):
    if use_pyboost() and has_sigmoid:
        return call_ms_func(mindspore.mint.sigmoid, input, out=out)
    return call_ms_func(ops.sigmoid, input, out=out)

# sign
has_sign = hasattr(mindspore.mint, 'sign')
def sign(input, *, out=None):
    if use_pyboost() and has_sign:
        return call_ms_func(mindspore.mint.sign, input, out=out)
    return call_ms_func(ops.sign, input, out=out)

# sgn

# signbit

# sin
has_sin = hasattr(mindspore.mint, 'sin')
def sin(input, *, out=None):
    if use_pyboost() and has_sin:
        return call_ms_func(mindspore.mint.sin, input, out=out)
    return call_ms_func(ops.sin, input, out=out)

# sinc
has_sinc = hasattr(mindspore.mint, 'sinc')
def sinc(input, *, out=None):
    if use_pyboost() and has_sinc:
        return call_ms_func(mindspore.mint.sinc, input, out=out)
    return call_ms_func(ops.sinc, input, out=out)

# sinh
has_sinh = hasattr(mindspore.mint, 'sinh')
def sinh(input, *, out=None):
    if use_pyboost() and has_sinh:
        return call_ms_func(mindspore.mint.sinh, input, out=out)
    return call_ms_func(ops.sinh, input, out=out)

# softmax
def softmax(input, dim, *, dtype=None):
    if use_pyboost():
        return mindspore.mint.nn.functional.softmax(input, dim, dtype=dtype)
    return ops.softmax(input, dim, dtype=dtype)

# sqrt
has_sqrt = hasattr(mindspore.mint, 'sqrt')


def _sqrt(tensor, *, out=None):
    if use_pyboost() and has_sqrt:
        return call_ms_func(mindspore.mint.sqrt, tensor, out=out)
    return call_ms_func(ops.sqrt, tensor, out=out)


class _AscendSqrt(_Function):  # pylint: disable=abstract-method
    """Keep the native forward and match PyTorch's FP32 division in backward."""

    @staticmethod
    def forward(ctx, tensor):
        result = _sqrt(tensor)
        ctx.save_for_backward(result)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        (result,) = ctx.saved_tensors
        return grad_output / (result + result)


def sqrt(input, *, out=None):
    """Return the elementwise square root, preserving native out handling."""
    if (out is None and isinstance(input, mindspore.Tensor) and input.dtype == mindspore.float32
            and input.requires_grad and msadapter.is_grad_enabled()
            and mindspore.get_context("mode") == mindspore.PYNATIVE_MODE and input.device.type == "npu"):
        return _AscendSqrt.apply(input)
    return _sqrt(input, out=out)

# square
has_square = hasattr(mindspore.mint, 'square')
def square(input, *, out=None):
    if use_pyboost() and has_square:
        return call_ms_func(mindspore.mint.square, input, out=out)
    return call_ms_func(ops.square, input, out=out)

# sub
has_sub = hasattr(mindspore.mint, 'sub')
def sub(input, other, *, alpha=1, out=None):
    if use_pyboost() and has_sub:
        return call_ms_func(mindspore.mint.sub, input, other, alpha=alpha, out=out)
    return call_ms_func(ops.sub, input, other, out=out)

# subtract
def subtract(input, other):
    return sub(input, other)

# tan
has_tan = hasattr(mindspore.mint, 'tan')
def tan(input, *, out=None):
    if use_pyboost() and has_tan:
        return call_ms_func(mindspore.mint.tan, input, out=out)
    return call_ms_func(ops.tan, input, out=out)

# tanh
has_tanh = hasattr(mindspore.mint, 'tanh')
def tanh(input, *, out=None):
    if use_pyboost() and has_tanh:
        return call_ms_func(mindspore.mint.tanh, input, out=out)
    return call_ms_func(ops.tanh, input, out=out)

# true_divide
def true_divide(input, other):
    return div(input, other)

# trunc
has_trunc = hasattr(mindspore.mint, 'trunc')
def trunc(input, *, out=None):
    if use_pyboost() and has_trunc:
        return call_ms_func(mindspore.mint.trunc, input, out=out)
    return call_ms_func(ops.trunc, input, out=out)

# xlogy
has_xlogy = hasattr(mindspore.mint, 'xlogy')
def xlogy(input, other, *, out=None):
    if use_pyboost() and has_xlogy:
        return call_ms_func(mindspore.mint.xlogy, input, other, out=out)
    return call_ms_func(ops.xlogy, input, other, out=out)

# relu
def relu(input):
    if use_pyboost():
        return mindspore.mint.nn.functional.relu(input)
    return ops.relu(input)

__all__ = ['abs', 'absolute', 'acos', 'acosh', 'add', 'addcdiv', 'addcmul', 'angle', 'arccosh', 'arcsin', 'arcsinh',
           'arctan', 'arctan2', 'arctanh', 'arrcos', 'asin', 'asinh', 'atan', 'atan2', 'atanh', 'bitwise_and',
           'bitwise_left_shift', 'bitwise_or', 'bitwise_right_shift', 'bitwise_xor', 'ceil', 'clamp', 'clamp_max', 'clamp_max_', 'clamp_min', 'clamp_min_', 'clip', 'cos',
           'cosh', 'deg2rad', 'digamma', 'div', 'divide', 'erf', 'erfc', 'erfinv', 'exp', 'exp2', 'expm1',
           'float_power', 'floor', 'floor_divide', 'fmod', 'frac', 'hypot', 'igamma', 'igammac', 'imag', 'lerp',
           'lgamma', 'log', 'log1p', 'log2', 'logical_and', 'logical_not', 'logical_or', 'logical_xor', 'logit',
           'mul', 'multiply', 'mvlgamma', 'nan_to_num', 'neg', 'negative', 'nextafter', 'polygamma', 'positive',
           'pow', 'rad2deg', 'real', 'reciprocal', 'remainder', 'round', 'rsqrt', 'sigmoid', 'sign', 'sin', 'sinc',
           'sinh', 'softmax', 'sqrt', 'square', 'sub', 'subtract', 'tan', 'tanh', 'true_divide', 'trunc', 'xlogy',
           'relu', 'log10', 'nan_to_num_']

# Keep alpha and mixed-dtype promotion inside the native operation to avoid intermediate rounding.
if hasattr(mint, "_foreach_add"):
    _foreach_add = getattr(mint, "_foreach_add")
    __all__.append("_foreach_add")
if hasattr(mint, "_foreach_add_"):
    _foreach_add_ = getattr(mint, "_foreach_add_")
    __all__.append("_foreach_add_")

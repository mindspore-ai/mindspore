"""fft"""
from mindspore import ops
from mindspore.ops._primitive_cache import _get_cache_prim
from ..configs import use_pyboost
from ..ops.array import narrow
from ..ops._inner import pad

def _rfft(input, n=None, dim=-1, norm="backward"):
    if use_pyboost():
        return ops.rfft(input, n, dim, norm)
    if input.shape[dim] < n:
        pad_inf = (0, n - input.shape[dim])
        pad_dims = (0, 0) * (input.ndim - (dim + 1)) + pad_inf
        input = pad(input, pad_dims)
    else:
        input = narrow(input, dim, 0, n)
    _rfft = _get_cache_prim(ops.FFTWithSize)(input.ndim, False, True, norm)
    return _rfft(input)

def _irfft(input, n=None, dim=-1, norm="backward"):
    if use_pyboost():
        return ops.irfft(input, n, dim, norm)
    if input.shape[dim] < n:
        pad_inf = (0, n - input.shape[dim])
        pad_dims = (0, 0) * (input.ndim - (dim + 1)) + pad_inf
        input = pad(input, pad_dims)
    else:
        input = narrow(input, dim, 0, n)
    _irfft = _get_cache_prim(ops.FFTWithSize)(input.ndim, True, True, norm)
    return _irfft(input)

def _fftn(input, s=None, dim=None, norm=None):
    return ops.fftn(input, s, dim, norm)

def _fft(input, s=None, dim=-1, norm=None):
    return ops.fft(input, s, dim, norm)

def _ifftn(input, s, dim, norm):
    return ops.ifftn(input, s, dim, norm)

def _fftshift(input, dim):
    return ops.fftshift(input, dim)

def _ifftshift(input, dim):
    return ops.ifftshift(input, dim)

def _fft2(input, s=None, dim=(-2, -1), norm=None):
    return ops.fft2(input, s, dim, norm)

def _ifft2(input, s=None, dim=(-2, -1), norm=None):
    return ops.ifft2(input, s, dim, norm)

def _ifft(input, s=None, dim=-1, norm=None):
    return ops.ifft(input, s, dim, norm)

__all__ = ['_rfft', '_irfft', '_fftn', '_fft', '_fftshift', '_ifftn', '_ifftshift', '_fft2', '_ifft2', '_ifft']

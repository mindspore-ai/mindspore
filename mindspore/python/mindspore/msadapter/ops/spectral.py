"""spectral"""
import mindspore
from mindspore import ops
from .._bind import get_default_dtype
from .._layout import strided
from ..configs import HAS_OP_PLUGIN
from ._inner import standardize_device
# stft
def stft(input, n_fft, hop_length=None, win_length=None,
         window=None, center=True, pad_mode='reflect',
         normalized=False, onesided=None, return_complex=None):
    return ops.stft(input, n_fft, hop_length, win_length, window,
                    center, pad_mode.upper(), normalized, onesided, return_complex)

# istft


# bartlett_window


# blackman_window


# hamming_window


# hann_window
def hann_window(window_length, periodic=True, *, dtype=None, layout=None, device=None, requires_grad=False):
    """Return a Hann window of length `window_length`."""
    if not isinstance(requires_grad, bool):
        raise TypeError("hann_window(): argument 'requires_grad' must be bool")
    if layout not in (None, strided):
        raise RuntimeError("hann_window(): only strided layout is supported")
    if not isinstance(window_length, int) or isinstance(window_length, bool):
        raise TypeError("hann_window(): argument 'window_length' must be int")
    if window_length < 0:
        raise ValueError("hann_window(): window_length must be non-negative")
    if not isinstance(periodic, bool):
        raise TypeError("hann_window(): argument 'periodic' must be bool")
    if dtype is None:
        dtype = get_default_dtype()
    if dtype not in (mindspore.float16, mindspore.float32, mindspore.float64, mindspore.bfloat16):
        raise TypeError("hann_window(): dtype must be a floating point dtype")

    if device is not None and standardize_device(device) == 'meta':
        window = mindspore.Tensor(shape=(window_length,), dtype=dtype, device='meta')
        window.requires_grad = requires_grad
        return window

    mint_module = getattr(mindspore, "mint", None)
    if (mint_module is not None and hasattr(mint_module, "hann_window") and
            (mindspore.get_context('device_target') == 'CPU' and HAS_OP_PLUGIN)):
        if device is None:
            window = mint_module.hann_window(window_length, periodic=periodic, dtype=dtype)
        else:
            window = mint_module.hann_window(window_length, periodic=periodic, dtype=dtype,
                                             layout="strided", device=str(device))
        if requires_grad:
            window.requires_grad = True
        return window

    window = ops.hann_window(window_length, periodic=periodic, dtype=dtype)
    # The target package returns float64 for lengths zero and one.
    if window.dtype != dtype:
        window = window.astype(dtype)
    window.requires_grad = requires_grad
    return window

# kaiser_window

__all__ = ['hann_window', 'stft']

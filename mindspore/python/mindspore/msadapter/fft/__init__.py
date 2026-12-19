"""fft"""
from .fft_op import *


def rfft(input, n=None, dim=-1, norm="backward"):
    return _rfft(input, n, dim, norm)

def irfft(input, n=None, dim=-1, norm="backward"):
    return _irfft(input, n, dim, norm)

def fftn(input, s=None, dim=None, norm=None):
    return _fftn(input, s, dim, norm)

def fft(input, s=None, dim=-1, norm=None):
    return _fft(input, s, dim, norm)

def fftshift(input, dim=None):
    return _fftshift(input, dim)

def ifftn(input, s=None, dim=None, norm=None, *, out=None):
    return _ifftn(input, s, dim, norm)

def ifftshift(input, dim=None):
    return _ifftshift(input, dim)

def fft2(input, s=None, dim=(-2, -1), norm=None):
    return _fft2(input, s, dim, norm)

def ifft2(input, s=None, dim=(-2, -1), norm=None):
    return _ifft2(input, s, dim, norm)

def ifft(input, s=None, dim=-1, norm=None):
    return _ifft(input, s, dim, norm)

__all__ = ['fft', 'fftn', 'irfft', 'rfft', 'fftshift', 'ifftn', 'ifftshift', 'fft2', 'ifft2', 'ifft']

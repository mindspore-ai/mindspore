"""Runtime configuration helpers for MSAdapter."""

import logging
import re
from packaging import version
import mindspore
from mindspore._c_expression import MSContext # pylint: disable=no-name-in-module, import-error

DEVICE_TARGET = mindspore.get_context('device_target')
USE_PYBOOST = DEVICE_TARGET == 'Ascend'
DEFAULT_DTYPE = mindspore.float32

_MS_VERSION = version.parse(mindspore.__version__)
MS26 = _MS_VERSION >= version.parse('2.6')
MS27 = _MS_VERSION >= version.parse('2.7')
MS271 = _MS_VERSION >= version.parse('2.7.1')
MS272 = _MS_VERSION >= version.parse('2.7.2')
MS28 = _MS_VERSION >= version.parse('2.8')
_SOC_950 = 950

def _is_op_plugin_enabled():
    """Use the loaded built-in plugin, retaining the legacy standalone package."""
    if mindspore._op_plugin.is_enabled():  # pylint: disable=protected-access
        return True
    try:
        import ms_op_plugin  # pylint: disable=import-outside-toplevel,unused-import
    except ImportError as exc:
        logging.getLogger(__name__).warning("ms_op_plugin is unavailable: %s", exc)
        return False
    return mindspore._op_plugin.initialize()  # pylint: disable=protected-access


HAS_OP_PLUGIN = _is_op_plugin_enabled()

def soc_version():
    if not hasattr(soc_version, 'soc'):
        soc_version.soc = MSContext.get_instance().get_ascend_soc_version()
    return soc_version.soc

def _soc_number(soc):
    """Return the numeric generation of an Ascend SoC version, or 0 if unknown."""
    match = re.match(r"ascend(\d+)", (soc or "").lower())
    return int(match.group(1)) if match else 0

def support_bf16():
    if not hasattr(support_bf16, 'flag'):
        soc = soc_version()
        support_bf16.flag = soc in ["ascend910b", "ascend910_93"] or _soc_number(soc) >= _SOC_950
    return support_bf16.flag

def on_orange_pi():
    if not hasattr(on_orange_pi, 'flag'):
        on_orange_pi.flag = '310b' in soc_version()
    return on_orange_pi.flag

def set_pyboost(mode: bool):
    """set global pyboost"""
    global USE_PYBOOST
    USE_PYBOOST = mode

def use_pyboost():
    """Use Ascend PyBoost only while executing on an Ascend device."""
    return USE_PYBOOST and mindspore.get_current_device().device_target == 'Ascend'


def use_mint_pynative():
    """Use verified mint entries independently of the MSA PyBoost switch."""
    return (mindspore.get_context('device_target') in ('CPU', 'Ascend') and
            mindspore.get_context('mode') == mindspore.PYNATIVE_MODE)


def use_native_view():
    """Prefer native views on supported PyNative backends."""
    return use_pyboost() or use_mint_pynative()

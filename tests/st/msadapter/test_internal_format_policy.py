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
"""Ascend internal format configuration shared with MSAdapter."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import mindspore as ms
from mindspore import msadapter as msa
from mindspore._c_expression import MSContext
from tests.mark_utils import arg_mark

# Import through the compatibility packages installed by MSAdapter.
import torch
from torch_npu._C import _npu_getOption


@pytest.fixture(name="format_policy")
def _format_policy():
    """Restore the process setting even if a check fails."""
    from mindspore._c_expression import AscendOpTuningConf

    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")
    conf = AscendOpTuningConf.get_instance()
    saved = conf.allow_internal_format()
    try:
        yield conf, "950" not in MSContext.get_instance().get_ascend_soc_version()
    finally:
        conf.set_allow_internal_format(saved)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=4.00)
def test_internal_format_roundtrip(format_policy):
    """
    Feature: Ascend internal format selection in PyNative mode.
    Description: Change the setting immediately after dispatching a view and a copy, before reading either.
    Expectation: Both frontends observe every change and existing storage and values remain intact.
    """
    conf, supported = format_policy
    data = np.arange(15 * 17, dtype=np.float16).reshape(15, 17)
    tensor = msa.tensor(data).to("npu")
    view = tensor.transpose(0, 1)
    address = tensor.data_ptr()
    for enabled in (True, False, True):
        pending_view = tensor.transpose(0, 1)
        pending_copy = pending_view.contiguous()
        torch.npu.config.allow_internal_format = enabled
        expected = enabled and supported
        assert conf.allow_internal_format() is expected
        assert _npu_getOption("ALLOW_INTERNAL_FORMAT") == (b"enable" if expected else b"disable")
        assert view.data_ptr() == tensor.data_ptr() == address
        assert pending_view.data_ptr() == address
        assert pending_copy.data_ptr() != address
        np.testing.assert_array_equal(pending_copy.asnumpy(), data.T)
        np.testing.assert_array_equal(view.asnumpy(), data.T)
    conf.set_allow_internal_format(False)
    assert msa.npu.config.allow_internal_format is False
    assert _npu_getOption("ALLOW_INTERNAL_FORMAT") == b"disable"


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=4.00)
def test_internal_format_shared_option(format_policy):
    """
    Feature: Process-wide internal format option.
    Description: Read successive settings on the same worker and query an unknown or invalid key.
    Expectation: Reads observe the latest value across threads and invalid queries leave it unchanged.
    """
    conf, supported = format_policy
    with ThreadPoolExecutor(max_workers=1) as worker:
        for enabled in (False, True):
            conf.set_allow_internal_format(enabled)
            option = worker.submit(_npu_getOption, "ALLOW_INTERNAL_FORMAT")
            assert option.result() == (b"enable" if enabled and supported else b"disable")
    assert _npu_getOption("UNKNOWN_OPTION") is None
    with pytest.raises(RuntimeError, match="must be a string"):
        _npu_getOption(None)
    assert conf.allow_internal_format() is supported

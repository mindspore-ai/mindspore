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
"""Contract tests for ``_get_pg_default_device`` selection and warnings."""

# Import order intentionally installs the MSAdapter Torch proxy first.
# pylint: disable=wrong-import-order,protected-access

from unittest.mock import patch
import warnings

import pytest

from mindspore import msadapter as msa
from msadapter.distributed import distributed_c10d
from msadapter.distributed.c10d.process_group import ProcessGroup


def test_get_pg_default_device_selection_and_warnings():
    """
    Feature: ``_get_pg_default_device`` selection rules.
    Description: Query single-device, empty, multi-device and non-ProcessGroup inputs.
    Expectation: Selection follows PyTorch and emits the expected deprecation/conflict warnings.
    """
    single = ProcessGroup.__new__(ProcessGroup)
    single.device_types = {msa.device("npu:1")}
    with pytest.warns(UserWarning, match="_get_pg_default_device"):
        device = distributed_c10d._get_pg_default_device(single)
    assert str(device) == "npu:1"

    empty = ProcessGroup.__new__(ProcessGroup)
    empty.device_types = set()
    with pytest.warns(UserWarning, match="_get_pg_default_device"):
        with pytest.raises(RuntimeError, match="Default device not found"):
            distributed_c10d._get_pg_default_device(empty)

    multi = ProcessGroup.__new__(ProcessGroup)
    multi.get_device_types = lambda: [msa.device("npu"), msa.device("cpu")]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        selected = distributed_c10d._get_pg_default_device(multi)
    assert str(selected) == "cpu"
    messages = [str(item.message) for item in caught]
    assert any("will be deprecated" in mem for mem in messages)
    assert any("Multiple backends" in mem and "cpu" in mem for mem in messages)

    multi_no_cpu = ProcessGroup.__new__(ProcessGroup)
    multi_no_cpu.get_device_types = lambda: [msa.device("npu:0"), msa.device("npu:1")]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        selected = distributed_c10d._get_pg_default_device(multi_no_cpu)
    assert str(selected) == "npu:0"
    assert any("Multiple backends" in str(item.message) for item in caught)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        backend_device = distributed_c10d._get_pg_default_device(object())
    assert str(backend_device) == "cpu"
    assert any(issubclass(item.category, FutureWarning) for item in caught)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with patch("msadapter.distributed.distributed_c10d._get_default_group", return_value=single):
            selected = distributed_c10d._get_pg_default_device()
    assert str(selected) == "npu:1"
    assert any("will be deprecated" in str(item.message) for item in caught)

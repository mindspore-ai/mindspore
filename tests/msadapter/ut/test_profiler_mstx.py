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
"""Regression coverage for the torch_npu-compatible mstx profiler option."""

import importlib
from types import SimpleNamespace
from unittest.mock import patch

from mindspore.msadapter.profiler import _ExperimentalConfig as MsaExperimentalConfig
from mindspore.msa_thirdparty.torch_npu.profiler import _ExperimentalConfig as NpuExperimentalConfig
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_experimental_config_accepts_mstx():
    """
    Feature: _ExperimentalConfig mstx keyword.
    Description: Construct both MSAdapter and torch_npu experimental configs with mstx.
    Expectation: The keyword is stored alongside the legacy msprof_tx field.
    """
    for config_cls in (MsaExperimentalConfig, NpuExperimentalConfig):
        config = config_cls(mstx=True)
        assert config._mstx is True  # pylint: disable=protected-access
        assert config._msprof_tx is True  # pylint: disable=protected-access
        legacy = config_cls(msprof_tx=True)
        assert legacy._mstx is False  # pylint: disable=protected-access
        assert legacy._msprof_tx is True  # pylint: disable=protected-access


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_profile_forwards_mstx_flag():
    """
    Feature: profiler mstx forwarding.
    Description: Construct a profile with mstx enabled while mocking the MindSpore Profiler.
    Expectation: MindSpore Profiler receives mstx=True.
    """
    for module_name in (
            "mindspore.msadapter.profiler.profiler",
            "mindspore.msa_thirdparty.torch_npu.profiler.profiler"):
        module = importlib.import_module(module_name)
        config = module._ExperimentalConfig(mstx=True)  # pylint: disable=protected-access
        with patch.object(module, "Profiler") as profiler:
            module.profile(experimental_config=config, schedule=SimpleNamespace(scheduler=None))
        assert profiler.call_args.kwargs["mstx"] is True

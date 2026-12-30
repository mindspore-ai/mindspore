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


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_experimental_config_legacy_positional_arguments():
    """
    Feature: Legacy profiler configuration.
    Description: Supply all nine original arguments positionally in both namespaces.
    Expectation: Adding mstx leaves every positional argument in its original slot.
    """
    for config_cls in (MsaExperimentalConfig, NpuExperimentalConfig):
        defaults = vars(config_cls())
        args = (defaults["_profiler_level"], defaults["_aic_metrics"], True, False, False, True, False, 2.5, "db")
        legacy = config_cls(*args)
        assert vars(legacy)["_data_simplification"] is False
        assert vars(legacy)["_msprof_tx"] is False
        for mstx in (False, True):
            config = config_cls(*args, mstx=mstx)
            assert vars(config)["_msprof_tx"] is mstx
            assert vars(config)["_data_simplification"] is False
            assert config.record_op_args is True
            assert vars(config)["_op_attr"] is False
            assert vars(config)["_gc_detect_threshold"] == 2.5
            assert vars(config)["_export_type"] == "db"

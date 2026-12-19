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
"""Tests for the Torch proxy version reported to dependency feature checks."""

import importlib.metadata
import sys

from packaging.version import Version

import mindspore.msadapter
import torch
import torch.nn
from msadapter.proxy import REDIRECT_MAP, TORCH_COMPATIBILITY_VERSION, RedirectFinder
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_torch_proxy_version_is_consistent_with_metadata():
    """Keep module and distribution metadata on the same compatibility version."""
    version = torch.__version__
    assert importlib.metadata.version("torch") == version
    assert importlib.metadata.distribution("torch").version == version
    torch_distributions = [dist for dist in importlib.metadata.distributions()
                           if dist.metadata.get("Name", "").lower() == "torch"]
    assert any(dist.version == version for dist in torch_distributions)
    finder = sys.meta_path[0]
    assert isinstance(finder, RedirectFinder)
    assert vars(finder)["redirect_map"] == REDIRECT_MAP
    assert torch.__class__.__name__ == "ProxyModule"
    assert torch.nn.Linear is mindspore.msadapter.nn.Linear
    assert Version(TORCH_COMPATIBILITY_VERSION) >= Version("2.6.0")


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_torch_proxy_compatibility_version_meets_transformers_minimum():
    """Advertise the adapter's tested minimum API version to dependency checks."""
    assert Version(TORCH_COMPATIBILITY_VERSION).base_version == "2.6.0"

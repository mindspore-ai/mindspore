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

# Import MSAdapter first to install the Torch proxy before importing Torch.
# pylint: disable=wrong-import-order
import mindspore.msadapter
import torch
import torch.nn
from packaging.version import Version

from msadapter.proxy import REDIRECT_MAP, TORCH_COMPATIBILITY_VERSION, RedirectFinder, enable_torch_proxy
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_torch_proxy_version_is_consistent_with_metadata():
    """Keep module and distribution metadata on the same compatibility version."""
    version = torch.__version__
    assert importlib.metadata.version("torch") == version
    assert importlib.metadata.distribution("torch").version == version
    assert importlib.metadata.distribution("ToRcH").version == version
    torch_distributions = [dist for dist in importlib.metadata.distributions()
                           if dist.metadata.get("Name", "").lower() == "torch"]
    assert len(torch_distributions) == 1
    assert torch_distributions[0].version == version
    assert [dist.version for dist in importlib.metadata.distributions(name="torch")] == [version]
    assert [dist.version for dist in importlib.metadata.distributions(name="ToRcH")] == [version]
    assert all(dist.metadata.get("Name", "").lower() != "torch"
               for dist in importlib.metadata.distributions(name="packaging"))
    torch_context = importlib.metadata.DistributionFinder.Context(name="torch")
    assert [dist.version for dist in importlib.metadata.distributions(context=torch_context)] == [version]
    packaging_context = importlib.metadata.DistributionFinder.Context(name="packaging")
    assert all(dist.metadata.get("Name", "").lower() != "torch"
               for dist in importlib.metadata.distributions(context=packaging_context))
    finder = sys.meta_path[0]
    assert isinstance(finder, RedirectFinder)
    assert vars(finder)["redirect_map"] == REDIRECT_MAP
    assert torch.__class__.__name__ == "ProxyModule"
    assert torch.nn.Linear is mindspore.msadapter.nn.Linear
    assert Version(TORCH_COMPATIBILITY_VERSION) >= Version("2.6.0")
    assert repr(torch).startswith("<module 'torch'")


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_torch_proxy_compatibility_version_meets_transformers_minimum():
    """Advertise the adapter's tested minimum API version to dependency checks."""
    assert Version(TORCH_COMPATIBILITY_VERSION).base_version == "2.6.0"


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_torch_proxy_reports_runtime_cxx11_abi():
    """Expose the C++11 ABI of the MindSpore runtime that backs the Torch proxy."""
    assert torch.compiled_with_cxx11_abi() == mindspore.compiled_with_cxx11_abi()
    assert isinstance(torch.compiled_with_cxx11_abi(), bool)


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_torch_proxy_setup_is_idempotent():
    """Repeated setup keeps one top-priority finder and does not rewrap metadata hooks."""
    distribution_hook = importlib.metadata.distribution
    distributions_hook = importlib.metadata.distributions
    finder_count = sum(
        isinstance(finder, RedirectFinder) and finder.redirect_map == REDIRECT_MAP
        for finder in sys.meta_path
    )

    enable_torch_proxy()
    enable_torch_proxy()

    new_finder_count = sum(
        isinstance(finder, RedirectFinder) and finder.redirect_map == REDIRECT_MAP
        for finder in sys.meta_path
    )
    assert new_finder_count == finder_count == 1
    assert importlib.metadata.distribution is distribution_hook
    assert importlib.metadata.distributions is distributions_hook


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_torch_proxy_setup_deduplicates_finders_and_preserves_priority(monkeypatch):
    """Move a reused finder to the front and remove duplicate proxy finders."""
    first_finder = RedirectFinder(REDIRECT_MAP)
    duplicate_finder = RedirectFinder(REDIRECT_MAP)
    sentinel = object()
    monkeypatch.setattr(sys, "meta_path", [sentinel, first_finder, duplicate_finder])

    enable_torch_proxy()

    assert sys.meta_path == [first_finder, sentinel]


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_torch_proxy_setup_does_not_reuse_finder_subclasses(monkeypatch):
    """Keep the original exact RedirectFinder behavior around subclasses."""
    class CustomRedirectFinder(RedirectFinder):
        """Represent an independently customized proxy finder."""

    custom_finder = CustomRedirectFinder(REDIRECT_MAP)
    sentinel = object()
    monkeypatch.setattr(sys, "meta_path", [custom_finder, sentinel])

    enable_torch_proxy()

    assert type(sys.meta_path[0]) is RedirectFinder  # pylint: disable=unidiomatic-typecheck
    assert sys.meta_path[1:] == [custom_finder, sentinel]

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
"""Error-reporting contracts for imports redirected through the Torch proxy."""
# pylint: disable=wrong-import-order

import importlib
from unittest.mock import patch

import pytest

import mindspore.msadapter  # noqa: F401  # pylint: disable=unused-import  installs the Torch proxy
from msadapter.proxy import RedirectFinder


def test_missing_from_import_reports_missing_attribute():
    """
    Feature: Missing attribute on an existing proxied module.
    Description: Import a non-existent name from torch.fx.traceback and torch.nn.
    Expectation: Python raises ImportError for the missing attribute instead of a missing submodule.
    """
    with pytest.raises(ImportError, match="cannot import name 'definitely_missing'") as error:
        from torch.fx.traceback import definitely_missing  # noqa: F401  # pylint: disable=unused-import

    assert "msadapter.fx.traceback.definitely_missing" not in str(error.value)
    with pytest.raises(ImportError, match="cannot import name 'definitely_missing'"):
        from torch.nn import definitely_missing  # noqa: F401  # pylint: disable=unused-import


def test_missing_attribute_access_reports_proxy_module_name():
    """
    Feature: Direct attribute lookup on a proxied module.
    Description: Read a missing attribute and import a missing child from a non-package proxy.
    Expectation: Errors name the public proxy module, matching PyTorch module metadata.
    """
    traceback_module = importlib.import_module("torch.fx.traceback")
    with pytest.raises(AttributeError, match="module 'torch.fx.traceback' has no attribute 'definitely_missing'"):
        getattr(traceback_module, "definitely_missing")
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("torch.fx.traceback.definitely_missing")
    assert traceback_module.__package__ == "torch.fx"
    assert not hasattr(traceback_module, "__path__")
    fx_module = importlib.import_module("torch.fx")
    assert fx_module.__package__ == "torch.fx"
    assert hasattr(fx_module, "__path__")


def test_missing_proxied_module_preserves_module_not_found_contract():
    """
    Feature: Missing module under the Torch namespace.
    Description: Import a module that exists in neither the proxy nor the native package.
    Expectation: ModuleNotFoundError names the requested public module and no native fallback occurs.
    """
    with pytest.raises(ModuleNotFoundError) as error:
        importlib.import_module("torch.definitely_missing_proxy_module")

    assert error.value.name == "torch.definitely_missing_proxy_module"


def test_existing_proxy_imports_still_resolve():
    """
    Feature: Regression coverage for ordinary redirected imports.
    Description: Import a root module and a nested module through the proxy.
    Expectation: Both imports succeed and forward to the canonical MSAdapter modules.
    """
    torch_module = importlib.import_module("torch")
    traceback_module = importlib.import_module("torch.fx.traceback")
    canonical_traceback = importlib.import_module("msadapter.fx.traceback")
    assert torch_module.__name__ == "torch"
    assert traceback_module.__name__ == "torch.fx.traceback"
    assert traceback_module.preserve_node_meta is canonical_traceback.preserve_node_meta
    assert traceback_module.current_meta is canonical_traceback.current_meta


def test_root_torch_package_metadata_and_missing_from_import():
    """
    Feature: Root Torch proxy package metadata.
    Description: Inspect torch package __path__/__package__ and import a missing name.
    Expectation: Root metadata matches package semantics and missing names raise ImportError.
    """
    torch_module = importlib.import_module("torch")
    assert torch_module.__package__ == "torch"
    assert hasattr(torch_module, "__path__")
    with pytest.raises(ImportError, match="cannot import name 'definitely_missing'"):
        from torch import definitely_missing  # noqa: F401  # pylint: disable=unused-import


def test_proxy_getattr_propagates_internal_module_errors():
    """
    Feature: Proxy attribute lookup error classification.
    Description: Simulate a missing dependency inside a candidate proxied submodule.
    Expectation: Internal ModuleNotFoundError propagates instead of becoming AttributeError.
    """
    traceback_module = importlib.import_module("torch.fx.traceback")
    real_import = importlib.import_module

    def fake_import(name, *args, **kwargs):
        if name == "msadapter.fx.traceback.internal_dep":
            raise ModuleNotFoundError("No module named 'hccl'", name="hccl")
        return real_import(name, *args, **kwargs)

    with patch("msadapter.proxy.importlib.import_module", side_effect=fake_import):
        with pytest.raises(ModuleNotFoundError) as error:
            getattr(traceback_module, "internal_dep")
    assert error.value.name == "hccl"


def test_redirect_finder_reraises_internal_module_errors():
    """
    Feature: Redirect finder error classification.
    Description: Simulate a target module whose own body fails to import a dependency.
    Expectation: Only absence of the target path is suppressed; internal import errors propagate.
    """
    finder = RedirectFinder({"proxy": "msadapter"})
    with patch("msadapter.proxy.importlib.import_module",
               side_effect=ModuleNotFoundError("No module named 'hccl'", name="hccl")):
        with pytest.raises(ModuleNotFoundError) as error:
            finder.find_spec("proxy.fx.traceback", None)
    assert error.value.name == "hccl"


def test_redirect_finder_classifies_missing_parent_prefix():
    """
    Feature: Missing parent package classification.
    Description: Simulate a target whose parent package does not exist.
    Expectation: The finder treats the parent-prefix error as missing target path.
    """
    finder = RedirectFinder({"proxy": "msadapter"})
    missing = ModuleNotFoundError("No module named 'msadapter.missing'", name="msadapter.missing")
    with patch("msadapter.proxy.importlib.import_module", side_effect=missing):
        assert finder.find_spec("proxy.missing.child", None) is None


def test_redirect_finder_returns_none_for_missing_target_path():
    """
    Feature: Redirect finder absence handling.
    Description: Simulate a missing target package path under a redirected prefix.
    Expectation: The finder yields to Python's normal ImportError handling by returning None.
    """
    finder = RedirectFinder({"proxy": "msadapter"})
    missing = ModuleNotFoundError("No module named 'msadapter.missing'", name="msadapter.missing")
    with patch("msadapter.proxy.importlib.import_module", side_effect=missing):
        assert finder.find_spec("proxy.missing", None) is None

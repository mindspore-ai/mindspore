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
"""Manually run subprocess checks for the installed MSA frontend entry points."""
import os
import subprocess
import sys

import pytest


_CONTEXT = """
import importlib
import importlib.util
import sys
from pathlib import Path
import mindspore as ms
ms.set_device("CPU")
ms.set_context(mode=ms.PYNATIVE_MODE)
package_root = Path(ms.__file__).resolve().parent
assert "torch" not in sys.modules
"""


def _run_python(tmp_path, code, extra_path=None):
    """Start a fresh interpreter with only the case's explicit import paths."""
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.update({"PYTHONDONTWRITEBYTECODE": "1", "GLOG_v": "3"})
    if extra_path is not None:
        env["PYTHONPATH"] = str(extra_path)
    result = subprocess.run(
        [sys.executable, "-c", _CONTEXT + code], cwd=tmp_path, env=env,
        capture_output=True, text=True, timeout=120, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("table", [None, "local_rank_table.json"])
def test_preserve_rank_table_on_import(tmp_path, table):
    """
    Feature: MSAdapter distributed initialization.
    Description: Import the adapter with and without an explicit HCCL rank table.
    Expectation: Importing the frontend preserves the launcher's choice of communication topology.
    """
    code = """
import os
table = _TABLE_
if table is None:
    os.environ.pop("RANK_TABLE_FILE", None)
else:
    os.environ["RANK_TABLE_FILE"] = table
import mindspore.msadapter
assert os.environ.get("RANK_TABLE_FILE") == table
"""
    _run_python(tmp_path, code.replace("_TABLE_", repr(table)))


@pytest.mark.parametrize("entry", [
    "import mindspore.msadapter\nmsa = mindspore.msadapter",
    "from mindspore import msadapter\nmsa = msadapter",
])
@pytest.mark.parametrize("installed_backends", [False, True])
@pytest.mark.parametrize("inherited_paths", [False, True], ids=["default-parent", "polluted-parent"])
def test_namespace_entry(tmp_path, monkeypatch, entry, installed_backends, inherited_paths):
    """
    Feature: Installed MSA frontend activation.
    Description: Import MSA with optional inherited paths and installed Torch packages.
    Expectation: Imports share initialized modules and calculations use MindSpore.
    """
    if inherited_paths:
        inherited_path = tmp_path / "inherited-backends"
        for name in ("msadapter", "torch", "torch_npu"):
            package = inherited_path / name
            package.mkdir(parents=True)
            (package / "__init__.py").write_text(
                "raise AssertionError('Inherited frontend paths must not be imported')\n"
            )
        monkeypatch.setenv("PYTHONPATH", str(inherited_path))
    extra_path = None
    if installed_backends:
        extra_path = tmp_path / "installed-backends"
        for name in ("torch", "torch_npu"):
            package = extra_path / name
            package.mkdir(parents=True)
            (package / "__init__.py").write_text(
                "raise AssertionError('The installed backend must not be imported')\n"
            )
    code = """
assert importlib.util.find_spec("msadapter") is None
executions = {}
def record(frame, event, arg):
    filename = frame.f_code.co_filename
    if event == "call" and frame.f_code.co_name == "<module>":
        if filename.startswith(str(package_root / "msadapter")):
            executions[filename] = executions.get(filename, 0) + 1
sys.setprofile(record)
_ENTRY_
import msadapter
import torch
from torch.nn import Linear
assert msa is msadapter is ms.msadapter
assert torch.Tensor is ms.Tensor
assert Linear is msa.nn.Linear
for name in ("nn", "proxy", "_inductor.config"):
    canonical = importlib.import_module("msadapter." + name)
    canonical.import_probe = object()
    alias = importlib.import_module("mindspore.msadapter." + name)
    assert alias is canonical
    assert alias.import_probe is canonical.import_probe
    assert alias.__spec__.name == "msadapter." + name
config = importlib.import_module("torch._inductor.config")
assert config.import_probe is msa._inductor.config.import_probe
finder_count = len(sys.meta_path)
generator = msa.Generator
assert importlib.import_module("mindspore.msadapter") is msa
assert importlib.import_module("msadapter") is msa
assert msa.Generator is generator and len(sys.meta_path) == finder_count
sys.setprofile(None)
assert executions and all(count == 1 for count in executions.values()), executions
import torch_npu
assert Path(torch_npu.__file__).resolve().is_relative_to(package_root / "msa_thirdparty")
assert str(package_root) not in sys.path
import multiprocessing
assert not Path(multiprocessing.__file__).resolve().is_relative_to(package_root)
x = torch.tensor([1., 2., 3.], requires_grad=True)
y = (x * x).sum()
y.backward()
assert y.item() == 14. and x.grad.numpy().tolist() == [2., 4., 6.]
"""
    _run_python(tmp_path, code.replace("_ENTRY_", entry), extra_path)


def test_import_mindspore_keeps_normal_backend_selection(tmp_path, monkeypatch):
    """
    Feature: Explicit frontend selection.
    Description: Import MindSpore before importing an installed Torch package.
    Expectation: Ordinary MindSpore import does not activate MSA.
    """
    monkeypatch.setenv("MS_DEV_DISABLE_AUTO_H2D", "0")
    package = tmp_path / "torch"
    package.mkdir()
    (package / "__init__.py").write_text("backend_marker = 'installed-torch'\n")
    _run_python(tmp_path, """
import os
assert os.environ["MS_DEV_DISABLE_AUTO_H2D"] == "0"
assert "msadapter" not in sys.modules and "mindspore.msadapter" not in sys.modules
import torch
assert torch.backend_marker == "installed-torch"
assert str(package_root / "msa_thirdparty") not in sys.path
""", tmp_path)


@pytest.mark.parametrize("initial_mode", [None, "0", "invalid", "1", "2", "3"])
def test_adapter_enables_device_dispatch_after_mindspore_import(tmp_path, monkeypatch, initial_mode):
    """
    Feature: Adapter import enables native device dispatch.
    Description: Import the Adapter after the MindSpore runtime has already been used, with
                 MS_DEV_DISABLE_AUTO_H2D unset or set to "0", "invalid", "1", "2" or "3".
    Expectation: The environment variable is normalized to "1" unless it is already "1", "2" or "3",
                 and meta device operators dispatched through the Adapter succeed.
    """
    if initial_mode is None:
        monkeypatch.delenv("MS_DEV_DISABLE_AUTO_H2D", raising=False)
    else:
        monkeypatch.setenv("MS_DEV_DISABLE_AUTO_H2D", initial_mode)
    expected_mode = initial_mode if initial_mode in ("1", "2", "3") else "1"
    code = """
import os
assert os.environ.get("MS_DEV_DISABLE_AUTO_H2D") == _INITIAL_MODE_
# Exercise the loaded runtime before selecting the Adapter frontend.
assert ms.mint.ones((2, 3)).asnumpy().tolist() == [[1.] * 3, [1.] * 3]
from mindspore import msadapter as msa
assert os.environ["MS_DEV_DISABLE_AUTO_H2D"] == _EXPECTED_MODE_
source = msa.empty((2, 3), device="meta")
result = msa.cat((source, source), dim=0).view(-1)
copied = source.clone()
ms.runtime.synchronize()
assert result.is_meta and tuple(result.shape) == (12,)
assert copied.is_meta and tuple(copied.shape) == (2, 3)
import msadapter
import torch
assert msadapter is msa and torch.Tensor is ms.Tensor
assert os.environ["MS_DEV_DISABLE_AUTO_H2D"] == _EXPECTED_MODE_
"""
    _run_python(tmp_path, code.replace("_INITIAL_MODE_", repr(initial_mode))
                .replace("_EXPECTED_MODE_", repr(expected_mode)))


def test_native_dispatch_mode_setter_updates_cache_without_environment_reads(tmp_path, monkeypatch):
    """
    Feature: Set the cached native dispatch mode through _set_dispatch_mode.
    Description: Call _set_dispatch_mode with 1, 2, 3, the invalid values -1, 4 and "1", and 0, while
                 MS_DEV_DISABLE_AUTO_H2D is changed between calls.
    Expectation: Modes 1, 2 and 3 enable dispatch, invalid values raise ValueError or TypeError and keep
                 the last valid mode, and mode 0 disables dispatch regardless of the environment variable.
    """
    monkeypatch.setenv("MS_DEV_DISABLE_AUTO_H2D", "0")
    _run_python(tmp_path, """
import os
from mindspore._c_expression import _set_dispatch_mode
# Meta inputs always use the meta kernel. Use a real input under a meta
# default device to distinguish dispatch by input from the default route.
source = ms.mint.ones((2, 3))
def cat_on_default_meta():
    with ms.DeviceCtx("meta", 0):
        result = ms.mint.cat((source, source), dim=0)
    ms.runtime.synchronize()
    assert tuple(result.shape) == (4, 3)
    return result
for mode in (1, 2, 3):
    _set_dispatch_mode(mode)
    os.environ["MS_DEV_DISABLE_AUTO_H2D"] = "0"
    assert not cat_on_default_meta().is_meta
for mode in (-1, 4):
    try:
        _set_dispatch_mode(mode)
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid dispatch mode was accepted")
try:
    _set_dispatch_mode("1")
except TypeError:
    pass
else:
    raise AssertionError("String dispatch mode was accepted")
# Failed updates leave the last valid cached mode in effect.
assert not cat_on_default_meta().is_meta
_set_dispatch_mode(0)
os.environ["MS_DEV_DISABLE_AUTO_H2D"] = "1"
assert cat_on_default_meta().is_meta
""")


def test_already_imported_torch_is_rejected(tmp_path, monkeypatch):
    """
    Feature: Frontend selection before Torch initialization.
    Description: Request MSA after an installed Torch package is already imported.
    Expectation: A clear error leaves the loaded backend and search path unchanged.
    """
    monkeypatch.setenv("MS_DEV_DISABLE_AUTO_H2D", "0")
    package = tmp_path / "torch"
    package.mkdir()
    (package / "__init__.py").write_text("backend_marker = 'installed-torch'\n")
    _run_python(tmp_path, """
import os
import torch
loaded_torch = torch
search_path = list(sys.path)
try:
    import mindspore.msadapter
except RuntimeError as exc:
    assert "before torch" in str(exc)
else:
    raise AssertionError("An already loaded Torch backend must not be replaced")
assert sys.modules["torch"] is loaded_torch
assert os.environ["MS_DEV_DISABLE_AUTO_H2D"] == "0"
assert "msadapter" not in sys.modules and "mindspore.msadapter" not in sys.modules
assert sys.path == search_path
""", tmp_path)


@pytest.mark.parametrize("torch_first", [False, True])
def test_legacy_entry_shares_the_namespace_package(tmp_path, torch_first):
    """
    Feature: Existing standalone frontend paths.
    Description: Start with the legacy MSA or compatibility Torch import entry.
    Expectation: A later MindSpore namespace import reuses the same initialized MSA.
    """
    code = """
frontend = Path.cwd() / "frontend"
frontend.mkdir()
(frontend / "msadapter").symlink_to(package_root / "msadapter", target_is_directory=True)
sys.path[:0] = [str(package_root / "msa_thirdparty"), str(frontend)]
_TORCH_FIRST_
import msadapter
generator = msadapter.Generator
finder_count = len(sys.meta_path)
from mindspore import msadapter as msa
import mindspore.msadapter
import torch
assert msa is msadapter is sys.modules["mindspore.msadapter"]
assert msa.Generator is generator and len(sys.meta_path) == finder_count
assert torch.Tensor is ms.Tensor
"""
    _run_python(tmp_path, code.replace("_TORCH_FIRST_", "import torch" if torch_first else ""))


@pytest.mark.parametrize("entry", [
    "msadapter.distributed.nn.functional",
    "mindspore.msadapter.distributed.nn.functional",
    "torch.distributed.nn.functional",
])
@pytest.mark.parametrize("rpc_first", [False, True], ids=["nn-first", "rpc-first"])
def test_distributed_nn_binds_rpc(tmp_path, entry, rpc_first):
    """
    Feature: Distributed frontend imports without an implicit RPC prerequisite.
    Description: Import distributed.nn through each alias in a fresh interpreter.
    Expectation: Imports succeed in either order and exports follow RPC availability.
    """
    code = """
from mindspore import msadapter as msa
_RPC_FIRST_
functional = importlib.import_module(_ENTRY_)
rpc = importlib.import_module("msadapter.distributed.rpc")
canonical = importlib.import_module("msadapter.distributed.nn.functional")
assert msa.distributed.rpc is rpc
assert functional.all_reduce is canonical.all_reduce
assert hasattr(msa.distributed.nn, "RemoteModule") == bool(rpc.is_available())
assert Path(rpc.__file__).resolve().is_relative_to(package_root / "msadapter")
"""
    preload = 'importlib.import_module("msadapter.distributed.rpc")' if rpc_first else ""
    _run_python(tmp_path, code.replace("_RPC_FIRST_", preload).replace("_ENTRY_", repr(entry)))

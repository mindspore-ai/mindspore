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
"""Check MSAdapter imports with optional dependencies and features."""
import subprocess
import sys
import textwrap


def _run(script, *, before_import=""):
    script = before_import + "\nfrom mindspore import msadapter\n" + textwrap.dedent(script)
    result = subprocess.run([sys.executable, "-c", script],
                            capture_output=True, text=True, check=False, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr


def test_import_without_ml_dtypes():
    """
    Feature: Optional ml_dtypes dependency.
    Description: Block ml_dtypes before the first MSAdapter import in a fresh interpreter.
    Expectation: Creation ops use the native NumPy BF16 type and can construct a BF16 tensor.
    """
    _run('''
        import numpy as np
        from mindspore.common import np_dtype
        from msadapter.ops import creation
        assert creation.np_bfloat16 is np_dtype.bfloat16
        data = np.array([1., -2.], dtype=creation.np_bfloat16)
        x = msadapter.from_numpy(data)
        assert x.dtype == msadapter.bfloat16
        np.testing.assert_array_equal(x.asnumpy().astype(np.float32), [1., -2.])
    ''', before_import='import sys\nsys.modules["ml_dtypes"] = None')


def test_fsdp_import_does_not_load_implementation():
    """
    Feature: Optional FSDP imports.
    Description: Import the entry point without requesting execution.
    Expectation: The callable exists without loading the FSDP runtime.
    """
    _run('''
        import sys
        from msadapter.distributed._composable.fsdp import fully_shard
        assert callable(fully_shard)
        assert "msadapter.distributed._composable.fsdp._fully_shard_impl" not in sys.modules
        assert "msadapter.distributed._composable.fsdp._fsdp_param" not in sys.modules
    ''')


def test_fsdp_lazy_call_and_state_forwarding():
    """
    Feature: Deferred FSDP execution.
    Description: Resolve the callable and its state method against a mock implementation.
    Expectation: Arguments and returned object identity are preserved.
    """
    _run('''
        import importlib
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        import msadapter.distributed._composable.fsdp as fsdp
        lazy = fsdp.fully_shard
        module = object()
        implementation = SimpleNamespace(fully_shard=Mock())
        entry = importlib.import_module("msadapter.distributed._composable.fsdp.fully_shard")
        with patch.object(entry, "_load_implementation", return_value=implementation):
            assert lazy(module, reshard_after_forward=False) is implementation.fully_shard.return_value
            implementation.fully_shard.assert_called_once_with(module, reshard_after_forward=False)
            assert lazy.state(module) is implementation.fully_shard.state.return_value
            implementation.fully_shard.state.assert_called_once_with(module)
    ''')


def test_fsdp_missing_fx_rejects_execution():
    """
    Feature: Unsupported FSDP capability boundary.
    Description: Invoke FSDP without FX side-effect registration.
    Expectation: A clear error is raised rather than returning an unchanged module.
    """
    _run('''
        from types import SimpleNamespace
        from unittest.mock import patch
        import msadapter
        from msadapter.distributed._composable.fsdp import fully_shard
        with patch.object(msadapter, "fx", SimpleNamespace()):
            try:
                fully_shard(object())
            except NotImplementedError as exc:
                assert "FX side-effect registration" in str(exc)
            else:
                raise AssertionError("Unsupported sharding silently succeeded")
    ''')


def test_cuda_graph_annotation_and_execution_boundary():
    """
    Feature: CUDA graph import compatibility.
    Description: Resolve a return annotation and try to enter a capture region.
    Expectation: Annotation resolution succeeds; capture fails before executing the body.
    """
    _run('''
        import msadapter as torch
        def annotated() -> torch.cuda.graph:
            return None
        assert annotated.__annotations__["return"] is torch.cuda.graph
        executed = []
        try:
            with torch.cuda.graph(object()):
                executed.append(True)
        except NotImplementedError as exc:
            assert "CUDA graph capture" in str(exc)
        else:
            raise AssertionError("Unsupported capture silently succeeded")
        assert not executed
    ''')


def test_torch_proxy_optional_imports():
    """
    Feature: Third-party Torch import compatibility.
    Description: Use the FSDP import and graph annotation through the Torch proxy.
    Expectation: Both symbols resolve without loading the optional FSDP implementation.
    """
    _run('''
        import sys
        import torch
        from torch.distributed._composable.fsdp import fully_shard
        assert callable(fully_shard)
        from msadapter.distributed._composable.fsdp import fully_shard as adapter_entry
        assert fully_shard is adapter_entry
        for prefix in ("torch", "msadapter"):
            for suffix in ("_fsdp_param", "_fully_shard_impl"):
                assert prefix + ".distributed._composable.fsdp." + suffix not in sys.modules
        def annotated() -> torch.cuda.graph:
            return None
        assert annotated.__annotations__["return"] is torch.cuda.graph
    ''')


def test_fsdp_introspection_and_missing_fx():
    """
    Feature: Lazy FSDP introspection.
    Description: Inspect the callable while the entire FX attribute is absent.
    Expectation: Introspection stays lazy and execution raises the capability error.
    """
    _run('''
        import inspect
        from unittest.mock import patch
        import msadapter
        from msadapter.distributed._composable.fsdp import fully_shard
        with patch.dict(msadapter.__dict__):
            msadapter.__dict__.pop("fx", None)
            assert fully_shard.__name__ == "fully_shard"
            assert not hasattr(fully_shard, "__wrapped__")
            assert not hasattr(fully_shard, "__signature__")
            assert callable(fully_shard.state)
            assert inspect.signature(fully_shard) is not None
            for call in (fully_shard, fully_shard.state):
                try:
                    call(object())
                except NotImplementedError as exc:
                    assert "FX side-effect registration" in str(exc)
                else:
                    raise AssertionError("Missing FX was silently accepted")
    ''')


def test_fsdp_submodule_import_and_success_cache():
    """
    Feature: Stable FSDP export across import orders.
    Description: Import the compatibility submodule and resolve a mock runtime repeatedly.
    Expectation: Package export stays callable and runtime resolution is cached.
    """
    _run('''
        import importlib
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        import msadapter
        entry = importlib.import_module("msadapter.distributed._composable.fsdp.fully_shard")
        from msadapter.distributed._composable.fsdp import fully_shard
        import msadapter.distributed._composable.fsdp as package
        assert fully_shard is entry.fully_shard
        assert callable(fully_shard)
        runtime = SimpleNamespace(fully_shard=Mock(), FSDPModule=object(), UnshardHandle=object(),
                                  register_fsdp_forward_method=Mock())
        fx = SimpleNamespace(node=SimpleNamespace(has_side_effect=lambda value: value))
        with patch.object(msadapter, "fx", fx, create=True), \
             patch.object(entry, "import_module", return_value=runtime) as load:
            fully_shard(object())
            fully_shard.state(object())
            assert package.FSDPModule is runtime.FSDPModule
            from msadapter.distributed._composable.fsdp.fully_shard import FSDPModule, UnshardHandle
            assert FSDPModule is runtime.FSDPModule
            assert UnshardHandle is runtime.UnshardHandle
            assert package.fully_shard is fully_shard
            load.assert_called_once_with("._fully_shard_impl", entry.__package__)
    ''')

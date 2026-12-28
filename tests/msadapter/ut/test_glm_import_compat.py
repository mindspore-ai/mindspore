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
"""Minimal reproduction for the HyperParallel GLM import-compatibility gaps."""

# These checks intentionally inspect Torch-compatible private metadata names.
# pylint: disable=protected-access,wrong-import-order

from mindspore import msadapter as msa
from torch._dynamo import forbid_in_graph, mark_dynamic
from torch._subclasses.fake_tensor import unset_fake_temporarily
from torch.fx.experimental.proxy_tensor import get_proxy_mode
from torch.fx.traceback import current_meta, get_current_meta
from torch.overrides import (
    BaseTorchFunctionMode,
    TorchFunctionMode,
    _get_current_function_mode,
    _get_current_function_mode_stack,
)
from torch.utils._python_dispatch import _disable_current_modes, _get_current_dispatch_mode_stack


def test_glm_hyperparallel_import_smoke():
    """
    Feature: Minimal GLM/HyperParallel import-compatibility reproducer.
    Description: Import and exercise every API that previously raised ImportError/AttributeError.
    Expectation: Imports resolve and eager metadata, stack helpers and mode scopes stay functional.
    """
    tensor = msa.tensor([1.0, 2.0])
    mark_dynamic(tensor, 0, min=1, max=4)
    assert tensor._dynamo_dynamic_indices == {0}

    def probe():
        return 1

    assert forbid_in_graph(probe) is probe
    assert probe._dynamo_forbidden is True

    with unset_fake_temporarily() as suspended:
        assert suspended is None
    assert get_proxy_mode() is None
    assert get_current_meta() is current_meta
    assert _get_current_dispatch_mode_stack() == []
    with _disable_current_modes() as disabled:
        assert disabled == []

    class Mode(TorchFunctionMode):
        """Minimal mode placeholder used by HyperParallel imports."""

        def __torch_function__(self, func, types, args=(), kwargs=None):
            del types
            return func(*args, **(kwargs or {}))

    class PassThrough(BaseTorchFunctionMode):
        """Minimal pass-through mode."""

    outer = Mode()
    inner = Mode()
    with outer:
        assert _get_current_function_mode() is outer
        assert _get_current_function_mode_stack() == [outer]
        with inner:
            assert _get_current_function_mode() is inner
            assert _get_current_function_mode_stack() == [outer, inner]
    assert _get_current_function_mode_stack() == []
    assert PassThrough().__torch_function__(lambda value: value + 1, (), (2,)) == 3

    current_meta["custom"] = {"parallel_region": True}
    try:
        assert get_current_meta()["custom"] == {"parallel_region": True}
    finally:
        current_meta.pop("custom", None)

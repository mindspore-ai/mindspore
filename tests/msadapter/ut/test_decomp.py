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
"""Test the optional PyTorch decomposition-table compatibility boundary."""

import importlib
import sys

import pytest

import mindspore.msadapter as msadapter
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_get_decompositions_import_and_registry_contract():
    """
    Feature: Optional FX decomposition-table import.
    Description: Resolve the helper through the Torch proxy and query entries.
    Expectation: Known registered entries are returned and unknown entries are omitted.
    """
    torch_decomp = importlib.import_module("torch._decomp")
    from torch._decomp import (
        decomposition_table,
        get_decompositions,
        global_decomposition_table,
    )

    assert sys.modules["msadapter"] is msadapter
    assert torch_decomp.get_decompositions is get_decompositions
    assert get_decompositions([]) == {}
    assert global_decomposition_table["post_autograd"] is decomposition_table

    marker = object()
    registered = object()
    decomposition_table[marker] = registered
    try:
        assert get_decompositions([marker, "unknown"]) == {marker: registered}
        with pytest.raises(AssertionError):
            get_decompositions([], type="invalid")
    finally:
        del decomposition_table[marker]


@arg_mark(plat_marks=["cpu_linux", "platform_ascend"], level_mark="level0", card_mark="onecard")
def test_decomp_aliases_and_register_decomposition():
    """
    Feature: Decomposition aliases and registration.
    Description: Register an overload packet and validate duplicate and type errors.
    Expectation: Aliases share their registry and packet overloads expand on registration.
    """
    torch_decomp = importlib.import_module("torch._decomp")
    table = torch_decomp.global_decomposition_table
    assert table["post_autograd"] is torch_decomp.decomposition_table
    assert table["pre_autograd"] is torch_decomp.pre_autograd_decomposition_table
    assert table["meta"] is torch_decomp.meta_table

    class FakePacket:
        """Expose the overload-packet protocol used by get_decompositions."""

        def __init__(self, overloads):
            self._overloads = overloads

        def op_overloads(self):
            return list(self._overloads)

    first_overload = "aten.fake_op.default"
    second_overload = "aten.fake_op.out"
    packet = FakePacket((first_overload, second_overload))

    def decomposition(tensor):
        return tensor

    decorated = torch_decomp.register_decomposition(packet)(decomposition)
    try:
        assert decorated is decomposition
        assert torch_decomp.get_decompositions([packet]) == {
            first_overload: decomposition,
            second_overload: decomposition,
        }
        with pytest.raises(RuntimeError, match="duplicate registrations"):
            torch_decomp.register_decomposition(packet)(decomposition)
    finally:
        for overload in (first_overload, second_overload):
            torch_decomp.decomposition_table.pop(overload, None)

    with pytest.raises(AssertionError, match="type must be one of"):
        torch_decomp.register_decomposition(packet, type="invalid")
    custom_table = {}
    direct = torch_decomp.register_decomposition("aten.direct", registry=custom_table)(
        decomposition
    )
    assert direct is decomposition
    assert custom_table == {"aten.direct": decomposition}

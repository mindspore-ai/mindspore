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
"""Contract tests for the import surface of ``msadapter._ops``.

HyperParallel binds ``OpOverload`` and ``OpOverloadPacket`` from ``torch._ops`` at module
scope and passes both classes to ``isinstance``. These tests pin exactly that much; they say
nothing about operator naming or overload resolution, which the Adapter does not implement.
"""

import pytest

# The frontend is reached through the MindSpore namespace: importing it registers the
# ``msadapter`` alias, which the explicit imports below rely on.
from mindspore import msadapter  # noqa: F401  # pylint: disable=unused-import
import msadapter._ops as msa_ops
from msadapter._ops import OpOverload, OpOverloadPacket


def test_ops_overload_import_surface():
    """
    Feature: torch._ops import surface.
    Description: Run the module-level import statement HyperParallel uses and inspect the result.
    Expectation: Both names resolve to distinct classes through the torch proxy and are exported.
    """
    from torch._ops import OpOverload as ProxiedOpOverload
    from torch._ops import OpOverloadPacket as ProxiedOpOverloadPacket

    assert ProxiedOpOverload is OpOverload
    assert ProxiedOpOverloadPacket is OpOverloadPacket
    assert isinstance(OpOverload, type)
    assert isinstance(OpOverloadPacket, type)
    assert set(msa_ops.__all__) == {"OpOverload", "OpOverloadPacket"}

    # The classes must be peers: sac.py checks "not isinstance(op, OpOverload)" and then
    # "isinstance(op, OpOverloadPacket)" as a pair, so inheritance either way would break it.
    assert not issubclass(OpOverloadPacket, OpOverload)
    assert not issubclass(OpOverload, OpOverloadPacket)
    assert isinstance(OpOverloadPacket(), OpOverloadPacket)
    assert not isinstance(OpOverloadPacket(), OpOverload)


def test_op_overload_behaviour_is_unchanged():
    """
    Feature: existing OpOverload contract.
    Description: Build an overload with and without a bound op and use it as a dict key.
    Expectation: The legacy signature, repr, call behaviour and hashability are preserved.
    """
    def add(x, y=1):
        return x + y

    overload = OpOverload("aten::add.Tensor", add)
    assert overload(1, 2) == 3
    assert repr(overload) == "OpOverload(aten::add.Tensor)"

    unbound = OpOverload("aten::add.Tensor")
    with pytest.raises(NotImplementedError, match=r"OpOverload aten::add\.Tensor is not implemented"):
        unbound(1, 2)

    # distributed/tensor/_sharding_prop.py keeps OpOverload instances as dict keys.
    assert len({OpOverload("aten::add.Tensor"), OpOverload("aten::add.Tensor")}) == 2

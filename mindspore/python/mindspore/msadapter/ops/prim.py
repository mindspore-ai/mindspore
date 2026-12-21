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
"""Device metadata query used by selective activation checkpointing."""

from msadapter._ops import OpOverload, OpOverloadPacket


def _device(a):
    """Forward prim::device(Tensor a) to the tensor's device property."""
    return a.device


class _DevicePacket(OpOverloadPacket):
    """Keep the same overload object across lookups in SAC's ignore set."""

    default = OpOverload("prim::device", _device)

    def __call__(self, a):
        return self.default(a)


device = _DevicePacket()

__all__ = ["device"]

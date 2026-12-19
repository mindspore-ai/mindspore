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
"""Import-parity name for ``torch.fx.passes.fake_tensor_prop``.

MindSpore has no fake-tensor subsystem, so ``FakeTensorProp`` can only exist as
an unconstructible name. Importing it remains compatible while an attempted
fake execution fails explicitly instead of running real kernels or returning
incomplete metadata.
"""

_NOT_IMPLEMENTED_MESSAGE = (
    "MSAdapter does not support fake-tensor propagation. "
    "FakeTensorProp requires PyTorch FakeTensor semantics."
)


class FakeTensorProp:
    """Placeholder name with an explicit unsupported execution boundary."""

    def __new__(cls, module, mode=None):
        del module, mode
        raise NotImplementedError(_NOT_IMPLEMENTED_MESSAGE)


__all__ = ["FakeTensorProp"]

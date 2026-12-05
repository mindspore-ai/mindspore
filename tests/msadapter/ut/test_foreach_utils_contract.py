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
"""Regression coverage for the foreach type registry used by HyperParallel."""

from msadapter import Tensor
from msadapter.optim.optimizer import _foreach_supported_types as optimizer_types
from msadapter.utils._foreach_utils import _foreach_supported_types as adapter_types
from torch.utils._foreach_utils import _foreach_supported_types as proxy_types


def test_foreach_type_registration_through_proxy():
    """
    Feature: HyperParallel DTensor registration.
    Description: Register a caller-defined tensor type through the torch import path.
    Expectation: The adapter observes registration and the optimizer registry stays independent.
    """
    class CallerTensor(Tensor):
        """Represent a caller-defined tensor subclass."""

    assert Tensor in proxy_types
    assert proxy_types is adapter_types
    assert proxy_types is not optimizer_types
    proxy_types.append(CallerTensor)
    try:
        assert CallerTensor in adapter_types
        assert CallerTensor not in optimizer_types
    finally:
        proxy_types.remove(CallerTensor)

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
"""Test that op execution failures preserve user grad state."""
import numpy as np
import pytest
from mindspore import Tensor
from mindspore.common.api import _pynative_executor
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend', 'cpu_linux'], level_mark='level1', card_mark='onecard', mem_peak=0.01)
@pytest.mark.parametrize("grad_flag,enable_grad", [(True, True), (True, False), (False, True)])
def test_exception_preserves_grad_state(grad_flag, enable_grad):
    """
    Feature: Exception recovery grad state.
    Description: Trigger a failing op execution with different grad state combinations.
    Expectation: ClearRes recovery keeps grad_flag and enable_grad unchanged for later ops.
    """
    prev_grad_flag = _pynative_executor.grad_flag()
    prev_enable_grad = _pynative_executor.enable_grad()
    try:
        _pynative_executor.set_grad_flag(grad_flag)
        _pynative_executor.set_enable_grad(enable_grad)
        with pytest.raises((ValueError, RuntimeError)):
            Tensor(np.ones((2, 3), dtype=np.float32)).reshape((2, 2))
            _pynative_executor.sync()
        assert _pynative_executor.grad_flag() == grad_flag
        assert _pynative_executor.enable_grad() == enable_grad
    finally:
        _pynative_executor.set_grad_flag(prev_grad_flag)
        _pynative_executor.set_enable_grad(prev_enable_grad)

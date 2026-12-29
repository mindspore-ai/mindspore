# Copyright 2021 Huawei Technologies Co., Ltd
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
"""Test synchronous and asynchronous PyNative operator execution."""
import pytest

import mindspore as ms
from mindspore import runtime as rt
from mindspore._c_expression import RuntimeConf
from tests.device_utils import set_device
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['cpu_linux'], level_mark='level1', card_mark='onecard')
def test_launch_blocking_error_timing():
    """
    Feature: PyNative launch blocking.
    Description: Submit an invalid Add in both modes after warm-up.
    Expectation: A synchronous call reports the error immediately. An asynchronous call defers it to the result.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    conf = RuntimeConf.get_instance()
    host, launch = conf.get_host_blocking(), conf.get_launch_blocking()
    x = ms.Tensor([1., 2.])
    y = ms.Tensor([1., 2., 3.])
    try:
        rt.host_blocking(False)
        rt.launch_blocking(False)
        ms.ops.add(x, x).asnumpy()
        rt.launch_blocking()
        with pytest.raises(ValueError, match="Add"):
            ms.ops.add(x, y)
        rt.launch_blocking(False)
        result = ms.ops.add(x, y)
        with pytest.raises(ValueError, match="Add"):
            result.asnumpy()
    finally:
        rt.launch_blocking(launch)
        rt.host_blocking(host)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1', card_mark='onecard', mem_peak=1024.0)
def test_launch_blocking_stream_completion():
    """
    Feature: Device synchronization after launch.
    Description: Warm up MatMul, enable launch blocking and turn it off again on the same stream.
    Expectation: Blocking calls finish on the device before returning. Switching drains outstanding work.
    """
    set_device()
    ms.set_context(mode=ms.PYNATIVE_MODE)
    original = RuntimeConf.get_instance().get_launch_blocking()
    x = ms.ops.ones((4096, 4096), ms.float16)
    stream = rt.current_stream()
    try:
        rt.launch_blocking(False)
        ms.ops.matmul(x, x)
        stream.synchronize()
        for enable in (False, True, False):
            rt.launch_blocking(enable)
            assert stream.query()
            # An async operation may finish before a single query, so sample several launches.
            completed = []
            for _ in range(5):
                result = ms.ops.matmul(x, x)
                completed.append(stream.query())
            assert all(completed) == enable
        rt.launch_blocking()
        assert stream.query()
        assert result[0, 0].asnumpy() == 4096
    finally:
        rt.launch_blocking(original)

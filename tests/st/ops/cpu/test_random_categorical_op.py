# Copyright 2020 Huawei Technologies Co., Ltd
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
from tests.mark_utils import arg_mark

import platform
import numpy as np
import pytest

import mindspore.context as context
import mindspore.nn as nn
import mindspore as ms
from mindspore import Tensor
from mindspore.ops import operations as P


class RCnet(nn.Cell):
    def __init__(self, dtype=ms.int64):
        super(RCnet, self).__init__()
        self.rc = P.RandomCategorical(dtype)

    def construct(self, logits, num_sample, seed):
        return self.rc(logits, num_sample, seed)


TARGET = "CPU"


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos'], level_mark='level1', card_mark='onecard')
def test_rc_graph_fp16_int64():
    """
    Feature: RandomCategorical cpu kernel
    Description: test the correctness of shape and result
    Expectation: success.
    """
    context.set_context(mode=context.GRAPH_MODE, device_target=TARGET)

    x = Tensor(np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]), ms.float16)
    num_sample = 10
    seed = 5
    dtype = ms.int64
    expect = np.array([[4, 4, 2, 4, 4, 3, 4, 4, 4, 4], [4, 4, 2, 4, 4, 3, 4, 4, 4, 4]], dtype=np.int64)
    expect_mac = np.array([[4, 4, 1, 4, 4, 0, 4, 3, 4, 3], [4, 4, 1, 4, 4, 0, 4, 3, 4, 3]], dtype=np.int64)
    expect_windows = np.array([[3, 3, 4, 4, 3, 4, 4, 4, 3, 3], [3, 3, 4, 4, 3, 4, 4, 4, 3, 3]], dtype=np.int64)

    random_cateogoric = RCnet(dtype)
    output = random_cateogoric(x, num_sample, seed)
    if platform.system().lower() == "darwin":
        diff = output.asnumpy() - expect_mac
    elif platform.system().lower() == "windows":
        diff = output.asnumpy() - expect_windows
    else:
        diff = output.asnumpy() - expect

    assert expect.dtype == output.asnumpy().dtype
    assert np.all(diff == 0)


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos'], level_mark='level1', card_mark='onecard')
def test_rc_graph_fp32_int64():
    """
    Feature: RandomCategorical cpu kernel
    Description: test the correctness of shape and result
    Expectation: success.
    """
    context.set_context(mode=context.GRAPH_MODE, device_target=TARGET)

    x = Tensor(np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]), ms.float32)
    num_sample = 10
    seed = 5
    dtype = ms.int64
    expect = np.array([[4, 4, 2, 4, 4, 3, 4, 4, 4, 4], [4, 4, 2, 4, 4, 3, 4, 4, 4, 4]], dtype=np.int64)
    expect_mac = np.array([[4, 4, 1, 4, 4, 0, 4, 3, 4, 3], [4, 4, 1, 4, 4, 0, 4, 3, 4, 3]], dtype=np.int64)
    expect_windows = np.array([[3, 3, 4, 4, 3, 4, 4, 4, 3, 3], [3, 3, 4, 4, 3, 4, 4, 4, 3, 3]], dtype=np.int64)

    random_cateogoric = RCnet(dtype)
    output = random_cateogoric(x, num_sample, seed)
    if platform.system().lower() == "darwin":
        diff = output.asnumpy() - expect_mac
    elif platform.system().lower() == "windows":
        diff = output.asnumpy() - expect_windows
    else:
        diff = output.asnumpy() - expect
    assert expect.dtype == output.asnumpy().dtype
    assert np.all(diff == 0)


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos'], level_mark='level1', card_mark='onecard')
def test_rc_graph_fp64_int64():
    """
    Feature: RandomCategorical cpu kernel
    Description: test the correctness of shape and result
    Expectation: success.
    """
    context.set_context(mode=context.GRAPH_MODE, device_target=TARGET)

    x = Tensor(np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]), ms.float64)
    num_sample = 10
    seed = 5
    dtype = ms.int64
    expect = np.array([[4, 4, 2, 4, 4, 3, 4, 4, 4, 4], [4, 4, 2, 4, 4, 3, 4, 4, 4, 4]], dtype=np.int64)
    expect_mac = np.array([[4, 4, 1, 4, 4, 0, 4, 3, 4, 3], [4, 4, 1, 4, 4, 0, 4, 3, 4, 3]], dtype=np.int64)
    expect_windows = np.array([[3, 3, 4, 4, 3, 4, 4, 4, 3, 3], [3, 3, 4, 4, 3, 4, 4, 4, 3, 3]], dtype=np.int64)

    random_cateogoric = RCnet(dtype)
    output = random_cateogoric(x, num_sample, seed)
    if platform.system().lower() == "darwin":
        diff = output.asnumpy() - expect_mac
    elif platform.system().lower() == "windows":
        diff = output.asnumpy() - expect_windows
    else:
        diff = output.asnumpy() - expect
    assert expect.dtype == output.asnumpy().dtype
    assert np.all(diff == 0)


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos'], level_mark='level1', card_mark='onecard')
def test_rc_graph_fp16_int16():
    """
    Feature: RandomCategorical cpu kernel
    Description: test the correctness of shape and result
    Expectation: success.
    """
    context.set_context(mode=context.GRAPH_MODE, device_target=TARGET)

    x = Tensor(np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]), ms.float16)
    num_sample = 10
    seed = 5
    dtype = ms.int16
    expect = np.array([[4, 4, 2, 4, 4, 3, 4, 4, 4, 4], [4, 4, 2, 4, 4, 3, 4, 4, 4, 4]], dtype=np.int16)
    expect_mac = np.array([[4, 4, 1, 4, 4, 0, 4, 3, 4, 3], [4, 4, 1, 4, 4, 0, 4, 3, 4, 3]], dtype=np.int16)
    expect_windows = np.array([[3, 3, 4, 4, 3, 4, 4, 4, 3, 3], [3, 3, 4, 4, 3, 4, 4, 4, 3, 3]], dtype=np.int16)

    random_cateogoric = RCnet(dtype)
    output = random_cateogoric(x, num_sample, seed)
    if platform.system().lower() == "darwin":
        diff = output.asnumpy() - expect_mac
    elif platform.system().lower() == "windows":
        diff = output.asnumpy() - expect_windows
    else:
        diff = output.asnumpy() - expect
    assert expect.dtype == output.asnumpy().dtype
    assert np.all(diff == 0)


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos'], level_mark='level1', card_mark='onecard')
def test_rc_graph_fp16_int32():
    """
    Feature: RandomCategorical cpu kernel
    Description: test the correctness of shape and result
    Expectation: success.
    """
    context.set_context(mode=context.GRAPH_MODE, device_target=TARGET)

    x = Tensor(np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]), ms.float16)
    num_sample = 10
    seed = 5
    dtype = ms.int32
    expect = np.array([[4, 4, 2, 4, 4, 3, 4, 4, 4, 4], [4, 4, 2, 4, 4, 3, 4, 4, 4, 4]], dtype=np.int32)
    expect_mac = np.array([[4, 4, 1, 4, 4, 0, 4, 3, 4, 3], [4, 4, 1, 4, 4, 0, 4, 3, 4, 3]], dtype=np.int32)
    expect_windows = np.array([[3, 3, 4, 4, 3, 4, 4, 4, 3, 3], [3, 3, 4, 4, 3, 4, 4, 4, 3, 3]], dtype=np.int32)

    random_cateogoric = RCnet(dtype)
    output = random_cateogoric(x, num_sample, seed)
    if platform.system().lower() == "darwin":
        diff = output.asnumpy() - expect_mac
    elif platform.system().lower() == "windows":
        diff = output.asnumpy() - expect_windows
    else:
        diff = output.asnumpy() - expect
    assert expect.dtype == output.asnumpy().dtype
    assert np.all(diff == 0)


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos'], level_mark='level1', card_mark='onecard')
def test_rc_pynative_fp16_int64():
    """
    Feature: RandomCategorical cpu kernel
    Description: test the correctness of shape and result
    Expectation: success.
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target=TARGET)

    x = Tensor(np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]), ms.float16)
    num_sample = 10
    seed = 5
    dtype = ms.int64
    expect = np.array([[4, 4, 2, 4, 4, 3, 4, 4, 4, 4], [4, 4, 2, 4, 4, 3, 4, 4, 4, 4]], dtype=np.int64)
    expect_mac = np.array([[4, 4, 1, 4, 4, 0, 4, 3, 4, 3], [4, 4, 1, 4, 4, 0, 4, 3, 4, 3]], dtype=np.int64)
    expect_windows = np.array([[3, 3, 4, 4, 3, 4, 4, 4, 3, 3], [3, 3, 4, 4, 3, 4, 4, 4, 3, 3]], dtype=np.int64)

    random_cateogoric = RCnet(dtype)
    output = random_cateogoric(x, num_sample, seed)
    if platform.system().lower() == "darwin":
        diff = output.asnumpy() - expect_mac
    elif platform.system().lower() == "windows":
        diff = output.asnumpy() - expect_windows
    else:
        diff = output.asnumpy() - expect
    assert expect.dtype == output.asnumpy().dtype
    assert np.all(diff == 0)


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos'], level_mark='level1', card_mark='onecard')
def test_rc_pynative_fp32_int64():
    """
    Feature: RandomCategorical cpu kernel
    Description: test the correctness of shape and result
    Expectation: success.
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target=TARGET)

    x = Tensor(np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]), ms.float32)
    num_sample = 10
    seed = 5
    dtype = ms.int64
    expect = np.array([[4, 4, 2, 4, 4, 3, 4, 4, 4, 4], [4, 4, 2, 4, 4, 3, 4, 4, 4, 4]], dtype=np.int64)
    expect_mac = np.array([[4, 4, 1, 4, 4, 0, 4, 3, 4, 3], [4, 4, 1, 4, 4, 0, 4, 3, 4, 3]], dtype=np.int64)
    expect_windows = np.array([[3, 3, 4, 4, 3, 4, 4, 4, 3, 3], [3, 3, 4, 4, 3, 4, 4, 4, 3, 3]], dtype=np.int64)

    random_cateogoric = RCnet(dtype)
    output = random_cateogoric(x, num_sample, seed)
    if platform.system().lower() == "darwin":
        diff = output.asnumpy() - expect_mac
    elif platform.system().lower() == "windows":
        diff = output.asnumpy() - expect_windows
    else:
        diff = output.asnumpy() - expect
    assert expect.dtype == output.asnumpy().dtype
    assert np.all(diff == 0)


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos'], level_mark='level1', card_mark='onecard')
def test_rc_pynative_fp64_int64():
    """
    Feature: RandomCategorical cpu kernel
    Description: test the correctness of shape and result
    Expectation: success.
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target=TARGET)

    x = Tensor(np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]), ms.float64)
    num_sample = 10
    seed = 5
    dtype = ms.int64
    expect = np.array([[4, 4, 2, 4, 4, 3, 4, 4, 4, 4], [4, 4, 2, 4, 4, 3, 4, 4, 4, 4]], dtype=np.int64)
    expect_mac = np.array([[4, 4, 1, 4, 4, 0, 4, 3, 4, 3], [4, 4, 1, 4, 4, 0, 4, 3, 4, 3]], dtype=np.int64)
    expect_windows = np.array([[3, 3, 4, 4, 3, 4, 4, 4, 3, 3], [3, 3, 4, 4, 3, 4, 4, 4, 3, 3]], dtype=np.int64)

    random_cateogoric = RCnet(dtype)
    output = random_cateogoric(x, num_sample, seed)
    if platform.system().lower() == "darwin":
        diff = output.asnumpy() - expect_mac
    elif platform.system().lower() == "windows":
        diff = output.asnumpy() - expect_windows
    else:
        diff = output.asnumpy() - expect
    assert expect.dtype == output.asnumpy().dtype
    assert np.all(diff == 0)


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos'], level_mark='level1', card_mark='onecard')
def test_rc_pynative_fp16_int16():
    """
    Feature: RandomCategorical cpu kernel
    Description: test the correctness of shape and result
    Expectation: success.
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target=TARGET)

    x = Tensor(np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]), ms.float16)
    num_sample = 10
    seed = 5
    dtype = ms.int16
    expect = np.array([[4, 4, 2, 4, 4, 3, 4, 4, 4, 4], [4, 4, 2, 4, 4, 3, 4, 4, 4, 4]], dtype=np.int16)
    expect_mac = np.array([[4, 4, 1, 4, 4, 0, 4, 3, 4, 3], [4, 4, 1, 4, 4, 0, 4, 3, 4, 3]], dtype=np.int16)
    expect_windows = np.array([[3, 3, 4, 4, 3, 4, 4, 4, 3, 3], [3, 3, 4, 4, 3, 4, 4, 4, 3, 3]], dtype=np.int16)

    random_cateogoric = RCnet(dtype)
    output = random_cateogoric(x, num_sample, seed)
    if platform.system().lower() == "darwin":
        diff = output.asnumpy() - expect_mac
    elif platform.system().lower() == "windows":
        diff = output.asnumpy() - expect_windows
    else:
        diff = output.asnumpy() - expect
    assert expect.dtype == output.asnumpy().dtype
    assert np.all(diff == 0)


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos'], level_mark='level1', card_mark='onecard')
def test_rc_pynative_fp16_int32():
    """
    Feature: RandomCategorical cpu kernel
    Description: test the correctness of shape and result
    Expectation: success.
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target=TARGET)

    x = Tensor(np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]), ms.float16)
    num_sample = 10
    seed = 5
    dtype = ms.int32
    expect = np.array([[4, 4, 2, 4, 4, 3, 4, 4, 4, 4], [4, 4, 2, 4, 4, 3, 4, 4, 4, 4]], dtype=np.int32)
    expect_mac = np.array([[4, 4, 1, 4, 4, 0, 4, 3, 4, 3], [4, 4, 1, 4, 4, 0, 4, 3, 4, 3]], dtype=np.int32)
    expect_windows = np.array([[3, 3, 4, 4, 3, 4, 4, 4, 3, 3], [3, 3, 4, 4, 3, 4, 4, 4, 3, 3]], dtype=np.int32)

    random_cateogoric = RCnet(dtype)
    output = random_cateogoric(x, num_sample, seed)
    if platform.system().lower() == "darwin":
        diff = output.asnumpy() - expect_mac
    elif platform.system().lower() == "windows":
        diff = output.asnumpy() - expect_windows
    else:
        diff = output.asnumpy() - expect
    assert expect.dtype == output.asnumpy().dtype
    assert np.all(diff == 0)


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos'], level_mark='level1', card_mark='onecard')
def test_rc_pynative_fp16_int32_result_random():
    """
    Feature: RandomCategorical cpu kernel
    Description: test the correctness of shape and result
    Expectation: success.
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target=TARGET)

    x = Tensor(np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]]), ms.float16)
    num_sample = 2
    seed = 0
    dtype = ms.int32
    diff = 0
    random_cateogoric = RCnet(dtype)
    expect = random_cateogoric(x, num_sample, seed)
    for _ in range(10):
        output = random_cateogoric(x, num_sample, seed)
        diff += abs(output.asnumpy() - expect)
    assert np.any(diff != 0)


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos'], level_mark='level1', card_mark='onecard')
def test_rc_graph_fp16_int32_result_random():
    """
    Feature: RandomCategorical cpu kernel
    Description: test the correctness of shape and result
    Expectation: success.
    """
    context.set_context(mode=context.GRAPH_MODE, device_target=TARGET)

    x = Tensor(np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]]), ms.float16)
    num_sample = 2
    seed = 0
    dtype = ms.int32
    diff = 0
    random_cateogoric = RCnet(dtype)
    expect = random_cateogoric(x, num_sample, seed)
    for _ in range(10):
        output = random_cateogoric(x, num_sample, seed)
        diff += abs(output.asnumpy() - expect)
    assert np.any(diff != 0)


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos'], level_mark='level1', card_mark='onecard')
def test_rc_pynative_fp16_int32_dynamic_shape():
    """
    Feature: random_cateogoric operation dynamic shape test
    Description: test random_cateogoric dynamic shape operation
    Expectation: random_cateogoric output == expect
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target=TARGET)

    x = Tensor(np.array([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]), ms.float16)
    num_sample = 10
    seed = 5
    dtype = ms.int32
    expect = np.array([[4, 4, 2, 4, 4, 3, 4, 4, 4, 4], [4, 4, 2, 4, 4, 3, 4, 4, 4, 4]], dtype=np.int32)
    expect_mac = np.array([[4, 4, 1, 4, 4, 0, 4, 3, 4, 3], [4, 4, 1, 4, 4, 0, 4, 3, 4, 3]], dtype=np.int64)
    expect_windows = np.array([[3, 3, 4, 4, 3, 4, 4, 4, 3, 3], [3, 3, 4, 4, 3, 4, 4, 4, 3, 3]], dtype=np.int64)
    x_dyn = Tensor(shape=[None for _ in x.shape], dtype=x.dtype)
    random_cateogoric = RCnet(dtype)
    random_cateogoric.set_inputs(x_dyn, num_sample, seed)
    output = random_cateogoric(x, num_sample, seed)
    if platform.system().lower() == "darwin":
        diff = output.asnumpy() - expect_mac
    elif platform.system().lower() == "windows":
        diff = output.asnumpy() - expect_windows
    else:
        diff = output.asnumpy() - expect
    assert expect.dtype == output.asnumpy().dtype
    assert np.all(diff == 0)


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos'], level_mark='level2', card_mark='onecard')
def test_rc_fp16_large_num_classes_cdf_precision():
    """
    Feature: RandomCategorical cpu kernel
    Description: FP16 CDF must not stagnate at 2048 and drop classes >= 2048
    Expectation: samples cover all classes and the upper half gets about half of the samples
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target=TARGET)
    num_classes = 4096
    num_sample = 20000
    logits = Tensor(np.zeros((1, num_classes), dtype=np.float16), ms.float16)
    random_categorical = P.RandomCategorical(ms.int32)
    samples = random_categorical(logits, num_sample, 0).asnumpy()[0]
    assert samples.min() >= 0
    assert samples.max() < num_classes
    # Uniform logits give probability 0.5 for the upper half. The old FP16 CDF stagnates at 2048
    # and produces no samples in the upper half; keep a wide tolerance around the theoretical rate.
    upper_count = int(np.sum(samples >= num_classes // 2))
    assert 0.4 * num_sample <= upper_count <= 0.6 * num_sample


@arg_mark(plat_marks=['cpu_linux', 'cpu_windows', 'cpu_macos'], level_mark='level2', card_mark='onecard')
def test_rc_fp16_nonfinite_logits_in_range():
    """
    Feature: RandomCategorical cpu kernel
    Description: Non-finite logits are skipped and sampled indices stay in range
    Expectation: the only finite class is always sampled; all non-finite logits fall back safely
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target=TARGET)
    num_classes = 4096
    random_categorical = P.RandomCategorical(ms.int32)

    logits = np.full((1, num_classes), -np.inf, dtype=np.float16)
    logits[0, 3000] = 0.0
    samples = random_categorical(Tensor(logits, ms.float16), 64, 0).asnumpy()[0]
    assert np.all(samples == 3000)

    all_nonfinite = Tensor(np.full((1, num_classes), -np.inf, dtype=np.float16), ms.float16)
    samples = random_categorical(all_nonfinite, 64, 0).asnumpy()[0]
    assert np.all(samples == 0)
    assert samples.min() >= 0
    assert samples.max() < num_classes

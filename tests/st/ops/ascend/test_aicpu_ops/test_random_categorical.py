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
import numpy as np
import pytest
import mindspore
import mindspore.nn as nn
import mindspore.context as context
from mindspore import Tensor
from mindspore.ops import operations as P
from tests.st.utils import test_utils
from tests.mark_utils import arg_mark


class Net(nn.Cell):
    def __init__(self, num_sample):
        super(Net, self).__init__()
        self.random_categorical = P.RandomCategorical(mindspore.int64)
        self.num_sample = num_sample

    def construct(self, logits, seed=0):
        return self.random_categorical(logits, self.num_sample, seed)


@arg_mark(plat_marks=['platform_ascend'], level_mark='level1',
        card_mark='onecard', mem_peak=2048.03)
@pytest.mark.parametrize('mode', [context.GRAPH_MODE, context.PYNATIVE_MODE])
@test_utils.run_test_with_On
def test_net(mode):
    """
    Feature: test RandomCategorical op.
    Description: test RandomCategorical op.
    Expectation: success.
    """
    context.set_context(mode=mode, device_target="Ascend")
    x = np.random.random((10, 5)).astype(np.float32)
    net = Net(8)
    output = net(Tensor(x))
    expect_output_shape = (10, 8)
    assert output.shape == expect_output_shape


@arg_mark(plat_marks=['platform_ascend'], level_mark='level2', card_mark='onecard')
def test_fp16_large_num_classes():
    """
    Feature: test RandomCategorical AICPU kernel
    Description: FP16 CDF must not stagnate at 2048 and drop classes >= 2048
    Expectation: samples cover all classes and the upper half gets about half of the samples
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    num_classes = 4096
    num_sample = 10000
    logits = Tensor(np.zeros((1, num_classes), dtype=np.float16))
    random_categorical = P.RandomCategorical(mindspore.int32)
    samples = random_categorical(logits, num_sample, 0).asnumpy()[0]
    assert samples.min() >= 0
    assert samples.max() < num_classes
    upper_count = int(np.sum(samples >= num_classes // 2))
    assert 0.4 * num_sample <= upper_count <= 0.6 * num_sample


@arg_mark(plat_marks=['platform_ascend'], level_mark='level2', card_mark='onecard')
def test_fp16_nonfinite_logits_in_range():
    """
    Feature: test RandomCategorical AICPU kernel
    Description: Non-finite logits are skipped and sampled indices stay in range
    Expectation: the only finite class is always sampled; all non-finite logits fall back safely
    """
    context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend")
    num_classes = 4096
    random_categorical = P.RandomCategorical(mindspore.int32)

    logits = np.full((1, num_classes), -np.inf, dtype=np.float16)
    logits[0, 3000] = 0.0
    samples = random_categorical(Tensor(logits), 64, 0).asnumpy()[0]
    assert np.all(samples == 3000)

    all_nonfinite = Tensor(np.full((1, num_classes), -np.inf, dtype=np.float16))
    samples = random_categorical(all_nonfinite, 64, 0).asnumpy()[0]
    assert np.all(samples == 0)
    assert samples.min() >= 0
    assert samples.max() < num_classes

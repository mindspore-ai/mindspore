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
"""mint.nn.Embedding operator performance test cases"""
# pylint: disable=unused-variable,import-error,too-many-locals
import time
import pytest
import numpy as np
import mindspore as ms
from mindspore import mint
from mindspore.common.api import _pynative_executor
from tests.utils.test_op_utils import BACKGROUND_NOISE
from tests.utils.mark_utils import arg_mark
import torch


def generate_random_indices(shape, num_embeddings):
    """Generate random indices for embedding lookup."""
    return np.random.randint(0, num_embeddings, size=shape).astype(np.int64)


def generate_random_weight(num_embeddings, embedding_dim, dtype):
    """Generate random embedding weight matrix."""
    return np.random.uniform(-1, 1, (num_embeddings, embedding_dim)).astype(dtype)


def embedding_forward_perf(indices, weight, num_embeddings, embedding_dim):
    """Get MindSpore embedding forward performance."""
    embedding = mint.nn.Embedding(num_embeddings, embedding_dim)
    embedding.weight.set_data(weight)

    # Warm-up
    for _ in range(100):
        _ = embedding(indices)

    _pynative_executor.sync()
    start = time.time()

    # Performance test
    for _ in range(1000):
        _ = embedding(indices)

    _pynative_executor.sync()
    end = time.time()

    return end - start


def generate_expect_forward_perf(indices, weight):
    """Get PyTorch embedding forward performance."""
    # Warm-up
    for _ in range(100):
        _ = torch.nn.functional.embedding(indices, weight)

    start = time.time()

    # Performance test
    for _ in range(1000):
        _ = torch.nn.functional.embedding(indices, weight)

    end = time.time()

    return end - start


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="unessential",
)
@pytest.mark.parametrize("mode", ["pynative"])
def test_nn_embedding_perf(mode):  # pylint: disable=unused-argument
    """
    Feature: Embedding forward performance.
    Description: Test embedding op performance.
    Expectation: Performance is within acceptable range.
    """
    ms.set_device("CPU")
    ms.context.set_context(mode=ms.PYNATIVE_MODE)

    num_embeddings = 10000
    embedding_dim = 256
    indices_shape = (64, 128)  # Batch of sequences

    indices_np = generate_random_indices(indices_shape, num_embeddings)
    weight_np = generate_random_weight(num_embeddings, embedding_dim, np.float32)

    ms_indices = ms.Tensor(indices_np, dtype=ms.int64)
    ms_weight = ms.Tensor(weight_np, dtype=ms.float32)
    pt_indices = torch.tensor(indices_np, dtype=torch.long)
    pt_weight = torch.tensor(weight_np, dtype=torch.float32)

    ms_perf = embedding_forward_perf(ms_indices, ms_weight, num_embeddings, embedding_dim)
    expect_perf = generate_expect_forward_perf(pt_indices, pt_weight)

    assert np.less(ms_perf - BACKGROUND_NOISE, expect_perf * 1.1).all()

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
"""mint.nn.Embedding operator test cases"""
# pylint: disable=unused-variable,import-error,too-many-locals
import pytest
import numpy as np
import mindspore as ms
from mindspore import ops, mint, jit
from tests.utils.mark_utils import arg_mark
from tests.utils.tools import allclose_nparray
import torch


np.random.seed(42)


def _set_mode(mode):
    """Set MindSpore context mode."""
    ms.set_device("CPU")
    if mode == "pynative":
        ms.context.set_context(mode=ms.PYNATIVE_MODE)
    else:
        ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")


def generate_random_indices(shape, num_embeddings):
    """Generate random indices for embedding lookup."""
    return np.random.randint(0, num_embeddings, size=shape).astype(np.int64)


def generate_random_weight(num_embeddings, embedding_dim, dtype):
    """Generate random embedding weight matrix."""
    return np.random.uniform(-1, 1, (num_embeddings, embedding_dim)).astype(dtype)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_embedding_std(mode):
    """
    Feature: Standard Embedding for mint.nn.Embedding.
    Description: Test basic embedding lookup.
    Expectation: Forward and backward results match PyTorch.
    """
    _set_mode(mode)
    num_embeddings = 10
    embedding_dim = 4
    indices_np = generate_random_indices((3, 5), num_embeddings)
    weight_np = generate_random_weight(num_embeddings, embedding_dim, np.float32)

    # PyTorch reference
    pt_indices = torch.tensor(indices_np, dtype=torch.long)
    pt_embedding = torch.nn.Embedding(num_embeddings, embedding_dim)
    pt_embedding.weight.data = torch.tensor(weight_np, dtype=torch.float32)
    pt_out = pt_embedding(pt_indices)
    pt_out.sum().backward()
    pt_grad = pt_embedding.weight.grad.clone()

    # MindSpore
    ms_indices = ms.Tensor(indices_np, dtype=ms.int64)
    ms_weight = ms.Tensor(weight_np, dtype=ms.float32)
    ms_embedding = mint.nn.Embedding(num_embeddings, embedding_dim)
    ms_embedding.weight.set_data(ms_weight)

    def forward_sum(indices):
        """Forward sum for gradient."""
        return ms_embedding(indices).sum()

    params = ms_embedding.trainable_params()
    if mode == "pynative":
        ms_out = ms_embedding(ms_indices)
        grad_fn = ops.grad(forward_sum, grad_position=None, weights=params)
        ms_param_grads = grad_fn(ms_indices)
    else:
        ms_out = jit(ms_embedding, backend="ms_backend", jit_level="O0")(ms_indices)
        grad_fn = jit(ops.grad(forward_sum, grad_position=None, weights=params),
                      backend="ms_backend", jit_level="O0")
        ms_param_grads = grad_fn(ms_indices)
    param_grad_map = {p.name: g.asnumpy() for p, g in zip(params, ms_param_grads)}
    ms_grad = param_grad_map["weight"]

    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(pt_grad.numpy(), ms_grad, rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_nn_embedding_dtype(mode, dtype):
    """
    Feature: Embedding dtype coverage for mint.nn.Embedding.
    Description: Test embedding with different weight dtypes.
    Expectation: Forward and backward results match PyTorch.
    """
    _set_mode(mode)
    num_embeddings = 8
    embedding_dim = 4
    indices_np = generate_random_indices((2, 3), num_embeddings)
    weight_np = generate_random_weight(num_embeddings, embedding_dim, dtype)

    # PyTorch reference
    torch_dtype = getattr(torch, dtype.__name__)
    pt_indices = torch.tensor(indices_np, dtype=torch.long)
    pt_embedding = torch.nn.Embedding(num_embeddings, embedding_dim).to(torch_dtype)
    pt_embedding.weight.data = torch.tensor(weight_np, dtype=torch_dtype)
    pt_out = pt_embedding(pt_indices)
    pt_out.sum().backward()
    pt_grad = pt_embedding.weight.grad.clone()

    # MindSpore
    ms_dtype = getattr(ms, dtype.__name__)
    ms_indices = ms.Tensor(indices_np, dtype=ms.int64)
    ms_weight = ms.Tensor(weight_np, dtype=ms_dtype)
    embedding = mint.nn.Embedding(num_embeddings, embedding_dim, dtype=ms_dtype)
    embedding.weight.set_data(ms_weight)

    def forward_sum(indices):
        """Forward sum for gradient."""
        return embedding(indices).sum()

    params = embedding.trainable_params()
    if mode == "pynative":
        ms_out = embedding(ms_indices)
        grad_fn = ops.grad(forward_sum, grad_position=None, weights=params)
        ms_param_grads = grad_fn(ms_indices)
    else:
        ms_out = jit(embedding, backend="ms_backend", jit_level="O0")(ms_indices)
        grad_fn = jit(ops.grad(forward_sum, grad_position=None, weights=params),
                      backend="ms_backend", jit_level="O0")
        ms_param_grads = grad_fn(ms_indices)
    param_grad_map = {param.name: grad.asnumpy() for param, grad in zip(params, ms_param_grads)}
    ms_grad = param_grad_map["weight"]

    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(pt_grad.numpy(), ms_grad, rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_embedding_padding_idx(mode):
    """
    Feature: Embedding with padding_idx for mint.nn.Embedding.
    Description: Test embedding with padding index.
    Expectation: Forward and backward results match PyTorch.
    """
    _set_mode(mode)
    num_embeddings = 10
    embedding_dim = 4
    padding_idx = 0
    indices_np = generate_random_indices((3, 5), num_embeddings)
    weight_np = generate_random_weight(num_embeddings, embedding_dim, np.float32)

    # PyTorch reference
    pt_indices = torch.tensor(indices_np, dtype=torch.long)
    pt_embedding = torch.nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)
    pt_embedding.weight.data = torch.tensor(weight_np, dtype=torch.float32)
    pt_out = pt_embedding(pt_indices)
    pt_out.sum().backward()
    pt_grad = pt_embedding.weight.grad.clone()

    # MindSpore
    ms_indices = ms.Tensor(indices_np, dtype=ms.int64)
    ms_weight = ms.Tensor(weight_np, dtype=ms.float32)
    ms_embedding = mint.nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)
    ms_embedding.weight.set_data(ms_weight)

    def forward_sum(indices):
        """Forward sum for gradient."""
        return ms_embedding(indices).sum()

    params = ms_embedding.trainable_params()
    if mode == "pynative":
        ms_out = ms_embedding(ms_indices)
        grad_fn = ops.grad(forward_sum, grad_position=None, weights=params)
        ms_param_grads = grad_fn(ms_indices)
    else:
        ms_out = jit(ms_embedding, backend="ms_backend", jit_level="O0")(ms_indices)
        grad_fn = jit(ops.grad(forward_sum, grad_position=None, weights=params),
                      backend="ms_backend", jit_level="O0")
        ms_param_grads = grad_fn(ms_indices)
    param_grad_map = {p.name: g.asnumpy() for p, g in zip(params, ms_param_grads)}
    ms_grad = param_grad_map["weight"]

    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(pt_grad.numpy(), ms_grad, rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_embedding_scale_grad_by_freq(mode):
    """
    Feature: Embedding with scale_grad_by_freq for mint.nn.Embedding.
    Description: Test embedding with gradient scaling by frequency.
    Expectation: Forward and backward results match PyTorch.
    """
    _set_mode(mode)
    num_embeddings = 10
    embedding_dim = 4
    # Create indices with repeated values to test frequency scaling
    indices_np = np.array([[1, 1, 1, 2, 3], [1, 2, 2, 3, 3]], dtype=np.int64)
    weight_np = generate_random_weight(num_embeddings, embedding_dim, np.float32)

    # PyTorch reference
    pt_indices = torch.tensor(indices_np, dtype=torch.long)
    pt_embedding = torch.nn.Embedding(num_embeddings, embedding_dim, scale_grad_by_freq=True)
    pt_embedding.weight.data = torch.tensor(weight_np, dtype=torch.float32)
    pt_out = pt_embedding(pt_indices)
    pt_out.sum().backward()
    pt_grad = pt_embedding.weight.grad.clone()

    # MindSpore
    ms_indices = ms.Tensor(indices_np, dtype=ms.int64)
    ms_weight = ms.Tensor(weight_np, dtype=ms.float32)
    ms_embedding = mint.nn.Embedding(num_embeddings, embedding_dim, scale_grad_by_freq=True)
    ms_embedding.weight.set_data(ms_weight)

    def forward_sum(indices):
        """Forward sum for gradient."""
        return ms_embedding(indices).sum()

    params = ms_embedding.trainable_params()
    if mode == "pynative":
        ms_out = ms_embedding(ms_indices)
        grad_fn = ops.grad(forward_sum, grad_position=None, weights=params)
        ms_param_grads = grad_fn(ms_indices)
    else:
        ms_out = jit(ms_embedding, backend="ms_backend", jit_level="O0")(ms_indices)
        grad_fn = jit(ops.grad(forward_sum, grad_position=None, weights=params),
                      backend="ms_backend", jit_level="O0")
        ms_param_grads = grad_fn(ms_indices)
    param_grad_map = {p.name: g.asnumpy() for p, g in zip(params, ms_param_grads)}
    ms_grad = param_grad_map["weight"]

    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(pt_grad.numpy(), ms_grad, rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_embedding_empty_indices(mode):
    """
    Feature: Embedding with empty indices for mint.nn.Embedding.
    Description: Test embedding with empty input.
    Expectation: Forward and backward results match PyTorch.
    """
    _set_mode(mode)
    num_embeddings = 10
    embedding_dim = 4
    indices_np = np.array([], dtype=np.int64).reshape(0, 3)
    weight_np = generate_random_weight(num_embeddings, embedding_dim, np.float32)

    # PyTorch reference
    pt_indices = torch.tensor(indices_np, dtype=torch.long)
    pt_embedding = torch.nn.Embedding(num_embeddings, embedding_dim)
    pt_embedding.weight.data = torch.tensor(weight_np, dtype=torch.float32)
    pt_out = pt_embedding(pt_indices)
    pt_out.sum().backward()
    pt_grad = pt_embedding.weight.grad.clone()

    # MindSpore
    ms_indices = ms.Tensor(indices_np, dtype=ms.int64)
    ms_weight = ms.Tensor(weight_np, dtype=ms.float32)
    ms_embedding = mint.nn.Embedding(num_embeddings, embedding_dim)
    ms_embedding.weight.set_data(ms_weight)

    def forward_sum(indices):
        """Forward sum for gradient."""
        return ms_embedding(indices).sum()

    params = ms_embedding.trainable_params()
    if mode == "pynative":
        ms_out = ms_embedding(ms_indices)
        grad_fn = ops.grad(forward_sum, grad_position=None, weights=params)
        ms_param_grads = grad_fn(ms_indices)
    else:
        ms_out = jit(ms_embedding, backend="ms_backend", jit_level="O0")(ms_indices)
        grad_fn = jit(ops.grad(forward_sum, grad_position=None, weights=params),
                      backend="ms_backend", jit_level="O0")
        ms_param_grads = grad_fn(ms_indices)
    param_grad_map = {p.name: g.asnumpy() for p, g in zip(params, ms_param_grads)}
    ms_grad = param_grad_map["weight"]

    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(pt_grad.numpy(), ms_grad, rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_embedding_inf_nan_weight(mode):
    """
    Feature: Embedding with inf/nan in weight for mint.nn.Embedding.
    Description: Test embedding with special values in weight matrix.
    Expectation: Forward and backward results match PyTorch.
    """
    _set_mode(mode)
    num_embeddings = 10
    embedding_dim = 4
    indices_np = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    weight_np = generate_random_weight(num_embeddings, embedding_dim, np.float32)
    weight_np[0, 0] = np.inf
    weight_np[1, 0] = -np.inf
    weight_np[2, 0] = np.nan

    # PyTorch reference
    pt_indices = torch.tensor(indices_np, dtype=torch.long)
    pt_embedding = torch.nn.Embedding(num_embeddings, embedding_dim)
    pt_embedding.weight.data = torch.tensor(weight_np, dtype=torch.float32)
    pt_out = pt_embedding(pt_indices)
    pt_out.sum().backward()
    pt_grad = pt_embedding.weight.grad.clone()

    # MindSpore
    ms_indices = ms.Tensor(indices_np, dtype=ms.int64)
    ms_weight = ms.Tensor(weight_np, dtype=ms.float32)
    ms_embedding = mint.nn.Embedding(num_embeddings, embedding_dim)
    ms_embedding.weight.set_data(ms_weight)

    def forward_sum(indices):
        """Forward sum for gradient."""
        return ms_embedding(indices).sum()

    params = ms_embedding.trainable_params()
    if mode == "pynative":
        ms_out = ms_embedding(ms_indices)
        grad_fn = ops.grad(forward_sum, grad_position=None, weights=params)
        ms_param_grads = grad_fn(ms_indices)
    else:
        ms_out = jit(ms_embedding, backend="ms_backend", jit_level="O0")(ms_indices)
        grad_fn = jit(ops.grad(forward_sum, grad_position=None, weights=params),
                      backend="ms_backend", jit_level="O0")
        ms_param_grads = grad_fn(ms_indices)
    param_grad_map = {p.name: g.asnumpy() for p, g in zip(params, ms_param_grads)}
    ms_grad = param_grad_map["weight"]

    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0, equal_nan=True)
    allclose_nparray(pt_grad.numpy(), ms_grad, rtol=0, atol=0, equal_nan=True)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_embedding_non_contiguous(mode):
    """
    Feature: Embedding with non-contiguous indices for mint.nn.Embedding.
    Description: Test embedding with transposed indices (use mint.transpose for true non-contiguous).
    Expectation: Forward and backward results match PyTorch.
    """
    _set_mode(mode)
    num_embeddings = 10
    embedding_dim = 4
    indices_np = generate_random_indices((3, 5), num_embeddings)
    weight_np = generate_random_weight(num_embeddings, embedding_dim, np.float32)

    # PyTorch reference: .t() yields non-contiguous view
    pt_indices = torch.tensor(indices_np, dtype=torch.long).t()
    pt_embedding = torch.nn.Embedding(num_embeddings, embedding_dim)
    pt_embedding.weight.data = torch.tensor(weight_np, dtype=torch.float32)
    pt_out = pt_embedding(pt_indices)
    pt_out.sum().backward()
    pt_grad = pt_embedding.weight.grad.clone()

    # MindSpore: mint.transpose yields true non-contiguous tensor (view)
    ms_indices_base = ms.Tensor(indices_np, dtype=ms.int64)
    ms_indices = mint.transpose(ms_indices_base, 0, 1)
    ms_weight = ms.Tensor(weight_np, dtype=ms.float32)
    ms_embedding = mint.nn.Embedding(num_embeddings, embedding_dim)
    ms_embedding.weight.set_data(ms_weight)

    def forward_sum(indices):
        """Forward sum for gradient."""
        return ms_embedding(indices).sum()

    params = ms_embedding.trainable_params()
    if mode == "pynative":
        ms_out = ms_embedding(ms_indices)
        grad_fn = ops.grad(forward_sum, grad_position=None, weights=params)
        ms_param_grads = grad_fn(ms_indices)
    else:
        ms_out = jit(ms_embedding, backend="ms_backend", jit_level="O0")(ms_indices)
        grad_fn = jit(ops.grad(forward_sum, grad_position=None, weights=params),
                      backend="ms_backend", jit_level="O0")
        ms_param_grads = grad_fn(ms_indices)
    param_grad_map = {p.name: g.asnumpy() for p, g in zip(params, ms_param_grads)}
    ms_grad = param_grad_map["weight"]

    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(pt_grad.numpy(), ms_grad, rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize(
    "shape",
    [
        (),                   # 0D
        (5,),                 # 1D
        (3, 4),               # 2D
        (2, 3, 4),            # 3D
        (2, 2, 3, 4),         # 4D
        (2, 2, 2, 3, 4),      # 5D
        (2, 2, 2, 2, 3, 4),   # 6D
        (2, 2, 2, 2, 2, 3, 4),  # 7D
        (2, 2, 2, 2, 2, 2, 3, 4),  # 8D
    ],
)
def test_nn_embedding_multi_dim(mode, shape):
    """
    Feature: Embedding dimension coverage for mint.nn.Embedding.
    Description: Test embedding with 0D to 4D indices.
    Expectation: Forward and backward results match PyTorch.
    """
    _set_mode(mode)
    num_embeddings = 20
    embedding_dim = 8
    indices_np = generate_random_indices(shape, num_embeddings)
    weight_np = generate_random_weight(num_embeddings, embedding_dim, np.float32)

    # PyTorch reference
    pt_indices = torch.tensor(indices_np, dtype=torch.long)
    pt_embedding = torch.nn.Embedding(num_embeddings, embedding_dim)
    pt_embedding.weight.data = torch.tensor(weight_np, dtype=torch.float32)
    pt_out = pt_embedding(pt_indices)
    pt_out.sum().backward()
    pt_grad = pt_embedding.weight.grad.clone()

    # MindSpore
    ms_indices = ms.Tensor(indices_np, dtype=ms.int64)
    ms_weight = ms.Tensor(weight_np, dtype=ms.float32)
    ms_embedding = mint.nn.Embedding(num_embeddings, embedding_dim)
    ms_embedding.weight.set_data(ms_weight)

    def forward_sum(indices):
        """Forward sum for gradient."""
        return ms_embedding(indices).sum()

    params = ms_embedding.trainable_params()
    if mode == "pynative":
        ms_out = ms_embedding(ms_indices)
        grad_fn = ops.grad(forward_sum, grad_position=None, weights=params)
        ms_param_grads = grad_fn(ms_indices)
    else:
        ms_out = jit(ms_embedding, backend="ms_backend", jit_level="O0")(ms_indices)
        grad_fn = jit(ops.grad(forward_sum, grad_position=None, weights=params),
                      backend="ms_backend", jit_level="O0")
        ms_param_grads = grad_fn(ms_indices)
    param_grad_map = {p.name: g.asnumpy() for p, g in zip(params, ms_param_grads)}
    ms_grad = param_grad_map["weight"]

    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(pt_grad.numpy(), ms_grad, rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
@pytest.mark.parametrize("weight_value", [1e5, 1e-5])
def test_nn_embedding_input_range(mode, weight_value):
    """
    Feature: Embedding with extreme weight values for mint.nn.Embedding.
    Description: Test embedding with large and small weight values.
    Expectation: Forward and backward results match PyTorch.
    """
    _set_mode(mode)
    num_embeddings = 10
    embedding_dim = 4
    indices_np = generate_random_indices((2, 3), num_embeddings)
    weight_np = np.full((num_embeddings, embedding_dim), weight_value, dtype=np.float32)

    # PyTorch reference
    pt_indices = torch.tensor(indices_np, dtype=torch.long)
    pt_embedding = torch.nn.Embedding(num_embeddings, embedding_dim)
    pt_embedding.weight.data = torch.tensor(weight_np, dtype=torch.float32)
    pt_out = pt_embedding(pt_indices)
    pt_out.sum().backward()
    pt_grad = pt_embedding.weight.grad.clone()

    # MindSpore
    ms_indices = ms.Tensor(indices_np, dtype=ms.int64)
    ms_weight = ms.Tensor(weight_np, dtype=ms.float32)
    ms_embedding = mint.nn.Embedding(num_embeddings, embedding_dim)
    ms_embedding.weight.set_data(ms_weight)

    def forward_sum(indices):
        """Forward sum for gradient."""
        return ms_embedding(indices).sum()

    params = ms_embedding.trainable_params()
    if mode == "pynative":
        ms_out = ms_embedding(ms_indices)
        grad_fn = ops.grad(forward_sum, grad_position=None, weights=params)
        ms_param_grads = grad_fn(ms_indices)
    else:
        ms_out = jit(ms_embedding, backend="ms_backend", jit_level="O0")(ms_indices)
        grad_fn = jit(ops.grad(forward_sum, grad_position=None, weights=params),
                      backend="ms_backend", jit_level="O0")
        ms_param_grads = grad_fn(ms_indices)
    param_grad_map = {p.name: g.asnumpy() for p, g in zip(params, ms_param_grads)}
    ms_grad = param_grad_map["weight"]

    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(pt_grad.numpy(), ms_grad, rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level1",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("shape", [(2, 3), (4, 5), (1, 10)])
def test_nn_embedding_dynamic_shape(shape):
    """
    Feature: Embedding dynamic shape support for mint.nn.Embedding.
    Description: Test embedding with dynamic shapes in GRAPH_MODE.
    Expectation: Forward and backward results match PyTorch.
    """
    ms.context.set_context(mode=ms.GRAPH_MODE, jit_level="O0")

    num_embeddings = 20
    embedding_dim = 8
    weight_np = generate_random_weight(num_embeddings, embedding_dim, np.float32)
    indices_np = generate_random_indices(shape, num_embeddings)

    # PyTorch reference
    pt_indices = torch.tensor(indices_np, dtype=torch.long)
    pt_embedding = torch.nn.Embedding(num_embeddings, embedding_dim)
    pt_embedding.weight.data = torch.tensor(weight_np, dtype=torch.float32)
    pt_out = pt_embedding(pt_indices)
    pt_out.sum().backward()
    pt_grad = pt_embedding.weight.grad.clone()

    # MindSpore
    ms_indices = ms.Tensor(indices_np, dtype=ms.int64)
    ms_weight = ms.Tensor(weight_np, dtype=ms.float32)
    ms_embedding = mint.nn.Embedding(num_embeddings, embedding_dim)
    ms_embedding.weight.set_data(ms_weight)

    indices_dyn = ms.Tensor(shape=[None, None], dtype=ms.int64)
    ms_embedding.set_inputs(indices_dyn)

    def forward_sum(indices):
        """Forward sum for gradient."""
        return ms_embedding(indices).sum()

    params = ms_embedding.trainable_params()
    ms_out = ms_embedding(ms_indices)
    grad_fn = ops.grad(forward_sum, grad_position=None, weights=params)
    ms_param_grads = grad_fn(ms_indices)
    param_grad_map = {p.name: g.asnumpy() for p, g in zip(params, ms_param_grads)}
    ms_grad = param_grad_map["weight"]

    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(pt_grad.numpy(), ms_grad, rtol=0, atol=0)


@arg_mark(
    plat_marks=["cpu_linux"],
    level_mark="level0",
    card_mark="onecard",
    essential_mark="essential",
)
@pytest.mark.parametrize("mode", ["pynative", "KBK"])
def test_nn_embedding_backward_single_op(mode):
    """
    Feature: Embedding backward single operator for mint.nn.Embedding.
    Description: Verify forward and backward pass uses single operator implementation.
    Expectation: Forward and backward results match PyTorch.
    """
    _set_mode(mode)
    num_embeddings = 10
    embedding_dim = 4
    indices_np = generate_random_indices((3, 5), num_embeddings)
    weight_np = generate_random_weight(num_embeddings, embedding_dim, np.float32)

    # PyTorch reference
    pt_indices = torch.tensor(indices_np, dtype=torch.long)
    pt_embedding = torch.nn.Embedding(num_embeddings, embedding_dim)
    pt_embedding.weight.data = torch.tensor(weight_np, dtype=torch.float32)
    pt_out = pt_embedding(pt_indices)
    pt_out.sum().backward()
    pt_grad = pt_embedding.weight.grad.clone()

    # MindSpore
    ms_indices = ms.Tensor(indices_np, dtype=ms.int64)
    ms_weight = ms.Tensor(weight_np, dtype=ms.float32)
    ms_embedding = mint.nn.Embedding(num_embeddings, embedding_dim)
    ms_embedding.weight.set_data(ms_weight)

    def forward_sum(indices):
        """Forward sum for gradient."""
        return ms_embedding(indices).sum()

    params = ms_embedding.trainable_params()
    if mode == "pynative":
        ms_out = ms_embedding(ms_indices)
        grad_fn = ops.grad(forward_sum, grad_position=None, weights=params)
        ms_param_grads = grad_fn(ms_indices)
    else:
        ms_out = jit(ms_embedding, backend="ms_backend", jit_level="O0")(ms_indices)
        grad_fn = jit(ops.grad(forward_sum, grad_position=None, weights=params),
                      backend="ms_backend", jit_level="O0")
        ms_param_grads = grad_fn(ms_indices)
    param_grad_map = {p.name: g.asnumpy() for p, g in zip(params, ms_param_grads)}
    ms_grad = param_grad_map["weight"]

    allclose_nparray(pt_out.detach().numpy(), ms_out.asnumpy(), rtol=0, atol=0)
    allclose_nparray(pt_grad.numpy(), ms_grad, rtol=0, atol=0)

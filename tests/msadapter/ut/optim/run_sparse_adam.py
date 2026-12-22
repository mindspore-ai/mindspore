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
"""Exercise masked updates without loading a second frontend."""
import copy
import importlib

import numpy as np
import pytest

import mindspore as ms
from mindspore.ops.auto_generate import less_scalar


@pytest.fixture(scope="module", name="torch")
def torch_proxy():
    """Use the in-tree proxy on CPU."""
    ms.set_device("CPU")
    importlib.import_module("mindspore.msadapter")
    frontend = importlib.import_module("torch")
    assert frontend.Tensor is ms.Tensor
    return frontend


def test_masked_updates(torch):
    """Coalesce duplicate coordinates, retain explicit zeros and skip absent gradients."""
    p = torch.nn.Parameter(torch.ones(5, 2))
    optimizer = torch.optim.SparseAdam([p], lr=0.01)
    optimizer.step()
    assert not optimizer.state
    p.grad = torch.sparse_coo_tensor([[3, 1, 3]], [[1., 2.], [0., 0.], [2., -1.]], size=p.shape)
    assert p.layout == torch.strided and p.grad.layout == torch.sparse_coo and p.grad.is_sparse
    grad = p.grad.coalesce()
    np.testing.assert_array_equal(grad.indices().asnumpy(), [[1, 3]])
    np.testing.assert_array_equal(grad.values().asnumpy(), [[0., 0.], [3., 1.]])
    optimizer.step()
    state = optimizer.state[p]
    assert state["step"] == 1
    np.testing.assert_allclose(state["exp_avg"].asnumpy()[3], [0.3, 0.1], atol=1e-7)
    np.testing.assert_allclose(state["exp_avg_sq"].asnumpy()[3], [0.009, 0.001], atol=1e-7)
    expected = np.ones((5, 2), dtype=np.float32)
    expected[3] = 0.99
    np.testing.assert_allclose(p.detach().asnumpy(), expected, atol=1e-7)
    p.grad = torch.sparse_coo_tensor([[1]], [[1., -2.]], size=p.shape)
    optimizer.step()
    np.testing.assert_array_equal(p.detach().asnumpy()[3], expected[3])
    np.testing.assert_allclose(state["exp_avg"].asnumpy()[3], [0.3, 0.1], atol=1e-7)
    np.testing.assert_allclose(state["exp_avg_sq"].asnumpy()[3], [0.009, 0.001], atol=1e-7)
    optimizer.zero_grad()
    assert p.grad is None
    p.grad = torch.ones_like(p)
    with pytest.raises(RuntimeError, match="sparse COO"):
        optimizer.step()


def test_coo_components(torch):
    """Expose actual COO components, validate coordinates and preserve dense conversions."""
    grad = torch.sparse_coo_tensor([[0, 0]], [[2.0, -1.0], [1.0, 4.0]], size=(2, 2),
                                   device=torch.device("cpu"), dtype=torch.float32)
    assert grad.device.type == "cpu" and not grad.is_coalesced()
    # pylint: disable-next=protected-access
    np.testing.assert_array_equal(grad._values().asnumpy(), [[2.0, -1.0], [1.0, 4.0]])
    dense = grad.to_dense()
    assert not dense.is_sparse and dense.layout == torch.strided
    np.testing.assert_array_equal(dense.asnumpy(), [[3.0, 3.0], [0.0, 0.0]])
    np.testing.assert_array_equal(dense.to_sparse(1).coalesce().values().asnumpy(), [[3.0, 3.0]])
    with pytest.raises(NotImplementedError):
        torch.sparse_coo_tensor([[0]], [1.0], requires_grad=True)
    with pytest.raises(NotImplementedError):
        torch.sparse_coo_tensor([[0]], [1.0], pin_memory=True)


def test_empty_and_explicit_zero(torch):
    """An empty gradient advances time, while a stored zero also decays the selected moments."""
    p = torch.nn.Parameter(torch.ones(3, 2))
    opt = torch.optim.SparseAdam([p], betas=(0.5, 0.75), lr=0.02, maximize=True)
    p.grad = torch.sparse_coo_tensor([[1]], [[1.0, -1.0]], size=p.shape)
    opt.step()
    before = p.detach().asnumpy().copy()
    np.testing.assert_allclose(before[1], [1.02, 0.98], atol=1e-7)
    p.grad = torch.sparse_coo_tensor(torch.empty((1, 0), dtype=torch.long), torch.empty((0, 2)), size=p.shape)
    opt.step()
    assert opt.state[p]["step"] == 2
    np.testing.assert_array_equal(p.detach().asnumpy(), before)
    p.grad = torch.sparse_coo_tensor([[1]], [[0.0, 0.0]], size=p.shape)
    opt.step()
    assert opt.state[p]["step"] == 3
    np.testing.assert_allclose(opt.state[p]["exp_avg"].asnumpy()[1], [-0.25, 0.25])
    np.testing.assert_allclose(opt.state[p]["exp_avg_sq"].asnumpy()[1], [0.1875, 0.1875])
    assert p.detach().asnumpy()[1, 0] > before[1, 0]


def test_resume_sparse_adam(torch):
    """Restore the step and both moments, then compare the next update for scalar COO entries."""
    p = torch.nn.Parameter(torch.ones(3, 2))
    opt = torch.optim.SparseAdam([p], lr=0.02)
    p.grad = torch.sparse_coo_tensor([[0, 1], [0, 0]], [1.0, -1.0], size=p.shape)
    opt.step()
    other = torch.nn.Parameter(p.detach().clone())
    resumed = torch.optim.SparseAdam([other])
    resumed.load_state_dict(copy.deepcopy(opt.state_dict()))
    for param, optimizer in ((p, opt), (other, resumed)):
        param.grad = torch.sparse_coo_tensor([[1, 0], [0, 1]], [0.5, -0.25], size=param.shape)
        optimizer.step()
    assert resumed.state[other]["step"] == opt.state[p]["step"] == 2
    np.testing.assert_array_equal(other.detach().asnumpy(), p.detach().asnumpy())
    for key in ("exp_avg", "exp_avg_sq"):
        np.testing.assert_array_equal(resumed.state[other][key].asnumpy(), opt.state[p][key].asnumpy())


def test_invalid_parameter_group(torch):
    """Reject sparse parameters and invalid hyperparameters."""
    with pytest.raises(ValueError, match="dense parameters"):
        torch.optim.SparseAdam([torch.sparse_coo_tensor([[1]], [1.0], size=(2,))])
    for kwargs in ({"lr": -1}, {"eps": 0}, {"betas": (0.9, 1.0)}):
        with pytest.raises(ValueError):
            torch.optim.SparseAdam([torch.nn.Parameter(torch.ones(2))], **kwargs)


def test_host_row_bounds(torch):
    """Check the scalar overload used for CPU row IDs under an Ascend device context."""
    rows = torch.tensor([-1, 0, 2], dtype=torch.long, device="cpu")
    assert bool(less_scalar(rows.min(), 0))
    assert not bool(less_scalar(rows.max(), 0))
    np.testing.assert_array_equal(less_scalar(rows, 0).asnumpy(), [True, False, False])

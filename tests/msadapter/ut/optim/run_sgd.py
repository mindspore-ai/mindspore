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
"""SGD regressions shared by the CPU and Ascend Torch frontends."""

import sys

import numpy as np


def check_sgd(torch, device):
    """Check the first step, deferred reads, parameter aliases and untouched gradients."""
    for steps in (1, 2):
        param = torch.nn.Parameter(torch.tensor([1., 2.], device=device))
        alias = param.detach()
        grad = torch.tensor([1., 2.], device=device)
        param.grad = grad
        optimizer = torch.optim.SGD([param], lr=0.1)
        with torch.no_grad():
            for _ in range(steps):
                assert optimizer.step() is None
        expected = [0.9, 1.8] if steps == 1 else [0.8, 1.6]
        np.testing.assert_allclose(param.tolist(), expected, rtol=0, atol=1e-6)
        np.testing.assert_allclose(alias.tolist(), expected, rtol=0, atol=1e-6)
        np.testing.assert_array_equal(grad.tolist(), [1., 2.])
        assert not optimizer.state


def check_momentum(torch, device):
    """Dampen only subsequent gradients and retain the buffer over a missing step."""
    param = torch.nn.Parameter(torch.tensor([1., 2.], device=device))
    other = torch.nn.Parameter(torch.tensor([3., 4.], device=device))
    optimizer = torch.optim.SGD([param, other], lr=0.1, momentum=0.9, dampening=0.25)
    grad = torch.tensor([1., 2.], device=device)
    param.grad = grad
    enabled = torch.is_grad_enabled()
    optimizer.step()
    assert torch.is_grad_enabled() == enabled
    assert other not in optimizer.state
    param.grad = None
    other.grad = torch.tensor([2., 1.], device=device)
    optimizer.step()
    other.grad = None
    param.grad = grad
    optimizer.step()
    np.testing.assert_allclose(param.tolist(), [0.735, 1.47], rtol=0, atol=1e-6)
    np.testing.assert_allclose(other.tolist(), [2.8, 3.9], rtol=0, atol=1e-6)
    np.testing.assert_allclose(optimizer.state[param]["momentum_buffer"].tolist(), [1.65, 3.3], rtol=0, atol=1e-6)
    np.testing.assert_array_equal(grad.tolist(), [1., 2.])


def check_momentum_restore(torch, device):
    """Compare a CPU checkpoint resumed on the target device with uninterrupted training."""
    def first_step(target_device):
        param = torch.nn.Parameter(torch.tensor([1., 2.], device=target_device))
        optimizer = torch.optim.SGD([param], lr=0.1, momentum=0.9, dampening=0.25)
        param.grad = torch.tensor([1., 2.], device=target_device)
        optimizer.step()
        return param, optimizer

    source, saved = first_step("cpu")
    reference, continuous = first_step(device)
    restored = torch.nn.Parameter(source.detach().to(device).clone())
    resumed = torch.optim.SGD([restored], lr=0.1)
    resumed.load_state_dict(saved.state_dict())
    buffer = resumed.state[restored]["momentum_buffer"]
    assert buffer.device == restored.device
    assert buffer.dtype == restored.dtype
    for param, optimizer in ((reference, continuous), (restored, resumed)):
        param.grad = torch.tensor([3., -1.], device=device)
        optimizer.step()
    expected = continuous.state[reference]["momentum_buffer"]
    np.testing.assert_allclose(restored.tolist(), reference.tolist(), rtol=0, atol=1e-6)
    np.testing.assert_allclose(buffer.tolist(), expected.tolist(), rtol=0, atol=1e-6)


def check_groups(torch, device):
    """Exercise Nesterov and maximization with weight decay in separate groups."""
    first, second, skipped = [torch.nn.Parameter(torch.tensor([1., 2.], device=device)) for _ in range(3)]
    optimizer = torch.optim.SGD([
        {"params": [first], "momentum": 0.9, "nesterov": True},
        {"params": [second, skipped], "maximize": True, "weight_decay": 0.1},
    ], lr=0.1)
    # Use the single-tensor SGD reference (foreach=False), which leaves .grad unchanged.
    first.grad = torch.tensor([1., 2.], device=device)
    second.grad = torch.tensor([1., 2.], device=device)
    optimizer.step()
    optimizer.step()
    np.testing.assert_allclose(first.tolist(), [0.539, 1.078], rtol=0, atol=1e-6)
    np.testing.assert_allclose(second.tolist(), [1.1791, 2.3582], rtol=0, atol=1e-6)
    np.testing.assert_array_equal(first.grad.tolist(), [1., 2.])
    np.testing.assert_array_equal(second.grad.tolist(), [1., 2.])
    np.testing.assert_array_equal(skipped.tolist(), [1., 2.])
    assert second not in optimizer.state and skipped not in optimizer.state


if __name__ == "__main__":
    import mindspore as ms

    ms.set_device(sys.argv[1])
    import msadapter  # pylint: disable=unused-import
    import torch as torch_api

    target = "cpu" if sys.argv[1] == "CPU" else "npu"
    check_sgd(torch_api, target)
    check_momentum(torch_api, target)
    check_momentum_restore(torch_api, target)
    check_groups(torch_api, target)

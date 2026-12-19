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
"""Regression coverage for subclass dispatch across Python/C++ backward seed boundaries."""

import numpy as np

from mindspore import msadapter as msa
import torch
import torch.nn.functional as torch_functional

# The helpers and assertions intentionally reach into dispatcher internals.
# pylint: disable=protected-access


def _unwrap(value, cls):
    """Replace dispatch subclass instances with their local tensors."""
    if isinstance(value, cls):
        return value._local_tensor
    if isinstance(value, tuple):
        return tuple(_unwrap(item, cls) for item in value)
    if isinstance(value, list):
        return [_unwrap(item, cls) for item in value]
    return value


def _wrap(value, cls):
    """Wrap plain tensors back into the dispatch subclass."""
    if isinstance(value, msa.Tensor) and not isinstance(value, cls):
        wrapped = msa.Tensor._make_subclass(cls, value)
        wrapped._local_tensor = value
        return wrapped
    if isinstance(value, tuple):
        return tuple(_wrap(item, cls) for item in value)
    if isinstance(value, list):
        return [_wrap(item, cls) for item in value]
    return value


class DTensor(msa.Tensor):
    """Minimal dispatch subclass that forwards operators through __ms_dispatch__."""

    def __new__(cls, local_tensor):
        t = msa.Tensor._make_subclass(cls, local_tensor)
        t._local_tensor = local_tensor
        return t

    def __init__(self, local_tensor):
        # The Tensor is created by _make_subclass in __new__.
        pass

    def asnumpy(self):
        return self._local_tensor.asnumpy()

    @property
    def local_tensor(self):
        """Return the underlying local tensor."""
        return self._local_tensor

    @classmethod
    def __ms_dispatch__(cls, func, args=(), kwargs=None):
        local_args = [_unwrap(arg, cls) for arg in args]
        local_kwargs = {key: _unwrap(value, cls) for key, value in (kwargs or {}).items()}
        return _wrap(func(*local_args, **local_kwargs), cls)


class TorchFunctionTensor(torch.Tensor):
    """Tensor subclass that dispatches torch APIs and executes their MSAdapter op."""

    calls = []

    def __new__(cls, local_tensor):
        tensor = torch.Tensor._make_subclass(cls, local_tensor)
        tensor._local_tensor = local_tensor
        return tensor

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        cls.calls.append((func, types, args, kwargs or {}))
        kwargs = kwargs or {}

        local_args = _unwrap(args, cls)
        local_kwargs = {key: _unwrap(value, cls) for key, value in kwargs.items()}
        return _wrap(func(*local_args, **local_kwargs), cls)


class TorchDispatchTensor(torch.Tensor):
    """Tensor subclass used to test the explicit MSAdapter dispatch bridge."""

    calls = []

    def __new__(cls, local_tensor):
        tensor = torch.Tensor._make_subclass(cls, local_tensor)
        tensor._local_tensor = local_tensor
        return tensor

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        cls.calls.append(func.__name__)
        kwargs = kwargs or {}

        local_args = _unwrap(args, cls)
        local_kwargs = {key: _unwrap(value, cls) for key, value in kwargs.items()}
        return _wrap(func(*local_args, **local_kwargs), cls)


class ScalarFunction(msa.autograd.Function):
    """Custom Function whose output is a dispatch subclass scalar."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        # Scalar dispatch subclass output: loss.backward() creates the implicit seed here.
        return DTensor(x.sum())

    @staticmethod
    def backward(ctx, grad_output):
        # The seed crosses Python -> C++ -> Python and must stay the DTensor wrapper.
        assert isinstance(grad_output, DTensor), type(grad_output)
        (saved_x,) = ctx.saved_tensors
        return grad_output * msa.ones_like(saved_x)


def test_dispatch_backward_implicit_seed():
    """
    Feature: dispatch subclass backward.
    Description: Run loss.backward() on a dispatch subclass scalar output with the implicit seed.
    Expectation: Backward receives the DTensor seed wrapper and produces the expected gradient.
    """
    x = msa.tensor([2.0, 3.0], requires_grad=True)
    loss = ScalarFunction.apply(x)
    assert type(loss).__name__ == "DTensor"

    # Implicit seed: _make_grads -> ones_like(loss) -> DTensor seed -> run_backward(tuple).
    loss.backward()

    np.testing.assert_allclose(x.grad.asnumpy(), np.ones(2, dtype=np.float32))


def test_dispatch_grad_with_dtensor_grad_outputs():
    """
    Feature: dispatch subclass grad.
    Description: Run autograd.grad with a DTensor grad_output.
    Expectation: The grad API keeps the DTensor seed wrapper and returns the expected gradient.
    """
    x = msa.tensor([2.0, 3.0], requires_grad=True)
    loss = ScalarFunction.apply(x)

    sens = DTensor(msa.tensor(1.0))
    (grad,) = msa.autograd.grad((loss,), (x,), grad_outputs=(sens,))

    np.testing.assert_allclose(grad.asnumpy(), np.ones(2, dtype=np.float32))


def test_nn_functional_linear_dispatches_tensor_subclass():
    """
    Feature: torch.nn.functional.linear dispatches through the MSAdapter proxy.
    Description: Call linear with a subclass that overrides __torch_function__.
    Expectation: The hook is invoked, receives the call, and the output keeps the subclass.
    """
    TorchFunctionTensor.calls.clear()
    x = TorchFunctionTensor(torch.tensor([[1.0, 2.0]]))
    weight = torch.tensor([[3.0, 4.0]])

    result = torch_functional.linear(x, weight)

    assert isinstance(result, TorchFunctionTensor)
    np.testing.assert_allclose(result._local_tensor.asnumpy(), [[11.0]])
    func, types, args, kwargs = TorchFunctionTensor.calls[-1]
    assert func is torch_functional.linear
    assert types == (TorchFunctionTensor,)
    assert args[0] is x
    assert args[1] is weight
    # bias may be forwarded positionally or as a keyword; both are valid.
    bias = args[2] if len(args) > 2 else kwargs.get("bias")
    assert bias is None


def test_tensor_split_dispatches_tensor_subclass():
    """
    Feature: torch.Tensor.split dispatches through the MSAdapter proxy.
    Description: Split a subclass tensor that overrides __torch_function__.
    Expectation: The hook is invoked and every chunk keeps the subclass.
    """
    TorchFunctionTensor.calls.clear()
    x = TorchFunctionTensor(torch.tensor([[1.0, 2.0, 3.0, 4.0]]))

    result = x.split([2, 2], dim=-1)

    assert len(result) == 2
    assert all(isinstance(output, TorchFunctionTensor) for output in result)
    np.testing.assert_allclose(result[0]._local_tensor.asnumpy(), [[1.0, 2.0]])
    np.testing.assert_allclose(result[1]._local_tensor.asnumpy(), [[3.0, 4.0]])
    func, types, args, kwargs = TorchFunctionTensor.calls[-1]
    assert func.__name__ == "split"
    assert types == (TorchFunctionTensor,)
    assert args[0] is x
    # split_size and dim may be forwarded positionally or as keywords.
    split_size = args[1] if len(args) > 1 else kwargs.get("split_size_or_sections")
    dim = args[2] if len(args) > 2 else kwargs.get("dim", 0)
    assert split_size == [2, 2]
    assert dim == -1


def test_torch_dispatch_hook_is_bridged_at_msadapter_entrypoints():
    """
    Feature: Entrypoint bridging for subclasses that only override __torch_dispatch__.
    Description: Call linear and split on a dispatch-only subclass.
    Expectation: Both calls reach the hook and return subclass instances.
    """
    TorchDispatchTensor.calls.clear()
    x = TorchDispatchTensor(torch.tensor([[1.0, 2.0, 3.0, 4.0]]))
    weight = torch.tensor([[1.0, 0.0, 0.0, 0.0]])

    output = torch_functional.linear(x, weight)
    chunks = x.split([2, 2], dim=-1)

    assert TorchDispatchTensor.calls == ["linear", "split"]
    assert isinstance(output, TorchDispatchTensor)
    assert all(isinstance(chunk, TorchDispatchTensor) for chunk in chunks)
    np.testing.assert_allclose(output._local_tensor.asnumpy(), [[1.0]])
    np.testing.assert_allclose(chunks[0]._local_tensor.asnumpy(), [[1.0, 2.0]])
    np.testing.assert_allclose(chunks[1]._local_tensor.asnumpy(), [[3.0, 4.0]])

"""Regression coverage for subclass dispatch across Python/C++ backward seed boundaries."""

import numpy as np

from mindspore import msadapter as msa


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
        def wrap(value):
            if isinstance(value, msa.Tensor):
                return DTensor(value)
            if isinstance(value, (tuple, list)):
                return type(value)(wrap(item) for item in value)
            return value

        local_args = [arg.local_tensor if isinstance(arg, DTensor) else arg for arg in args]
        return wrap(func(*local_args, **(kwargs or {})))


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

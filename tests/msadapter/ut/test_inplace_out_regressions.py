"""Regression coverage for parameter initialization and output buffers."""

# These cases intentionally inspect private storage helpers, and the pytest
# fixture name is also used as a test argument name.
# pylint: disable=protected-access,redefined-outer-name

import importlib

import numpy as np
import pytest

import mindspore as ms
import msadapter as msa


@pytest.mark.parametrize(
    "name,shape,args",
    [
        ("uniform_", (3, 3), ()),
        ("normal_", (3, 3), ()),
        ("constant_", (3, 3), (2.0,)),
        ("ones_", (3, 3), ()),
        ("zeros_", (3, 3), ()),
        ("eye_", (3, 3), ()),
        ("dirac_", (2, 2, 3), ()),
        ("orthogonal_", (3, 3), ()),
        ("sparse_", (3, 3), (0.5,)),
    ],
)
def test_initializer_accepts_trainable_leaf(name, shape, args):
    """
    Feature: inplace out regressions.
    Description: Apply the parametrized initializer to a trainable leaf with gradients enabled.
    Expectation: The same tensor and storage are returned with finite values and leaf status intact.
    """
    parameter = msa.nn.Parameter(msa.zeros(shape))
    pointer = parameter._data_ptr()
    with msa.enable_grad():
        result = getattr(msa.nn.init, name)(parameter, *args)
        assert msa.is_grad_enabled()
    assert result is parameter
    assert parameter.requires_grad
    assert parameter.is_leaf
    assert parameter._data_ptr() == pointer
    assert np.isfinite(parameter.asnumpy()).all()


def test_initializer_updates_existing_alias():
    """
    Feature: inplace out regressions.
    Description: Initialize a parameter that already has a detached alias.
    Expectation: The alias observes the initialized values.
    """
    parameter = msa.nn.Parameter(msa.zeros(3))
    alias = parameter.detach()
    with msa.enable_grad():
        msa.nn.init.constant_(parameter, 7.0)
    np.testing.assert_array_equal(alias.asnumpy(), [7.0, 7.0, 7.0])


def test_linear_constructs_with_grad_enabled():
    """
    Feature: inplace out regressions.
    Description: Construct a Linear layer with gradients enabled.
    Expectation: Its weight has the requested shape and remains a trainable leaf.
    """
    with msa.enable_grad():
        layer = msa.nn.Linear(2, 2)
    assert tuple(layer.weight.shape) == (2, 2)
    assert layer.weight.requires_grad
    assert layer.weight.is_leaf


def test_initialize_accepts_trainable_leaf():
    """
    Feature: inplace out regressions.
    Description: Initialize a trainable leaf with the named ones initializer.
    Expectation: Values become ones while gradient mode and leaf status are retained.
    """
    parameter = msa.nn.Parameter(msa.zeros(2))
    with msa.enable_grad():
        msa.initialize(parameter, "ones")
        assert msa.is_grad_enabled()
    np.testing.assert_array_equal(parameter.asnumpy(), [1.0, 1.0])
    assert parameter.requires_grad
    assert parameter.is_leaf


def test_initialize_copies_existing_tensor():
    """
    Feature: inplace out regressions.
    Description: Initialize a parameter from an existing tensor while holding a detached alias.
    Expectation: The alias observes the copied values and the parameter remains a trainable leaf.
    """
    parameter = msa.nn.Parameter(msa.zeros(2))
    alias = parameter.detach()
    with msa.enable_grad():
        msa.initialize(parameter, msa.tensor([2.0, 5.0]))
        assert msa.is_grad_enabled()
    np.testing.assert_array_equal(alias.asnumpy(), [2.0, 5.0])
    assert parameter.requires_grad
    assert parameter.is_leaf


@pytest.fixture(params=("where", "cumsum", "exp", "exp_compat"))
def out_operation(request, monkeypatch):
    """Build one out= operation and its expected result."""
    if request.param == "where":
        return (
            lambda x, out: msa.where(
                msa.tensor([True, False]), x, msa.tensor([3.0, 4.0]), out=out
            ),
            [1.0, 4.0],
        )
    if request.param == "cumsum":
        return lambda x, out: msa.cumsum(x, 0, out=out), [1.0, 3.0]
    if request.param == "exp_compat":
        module = importlib.import_module("msadapter.ops.pointwise")
        monkeypatch.setattr(module, "has_inplace_exp", False)
    return lambda x, out: msa.exp(x, out=out), [2.7182818, 7.3890561]


@pytest.mark.parametrize("shape", [(0,), (2, 0)])
def test_out_resizes_empty_buffer(out_operation, shape):
    """
    Feature: inplace out regressions.
    Description: Apply the parametrized out operation to an empty output buffer.
    Expectation: The buffer is resized, filled with reference values and returned by identity.
    """
    operation, expected = out_operation
    out = msa.empty(shape)
    result = operation(msa.tensor([1.0, 2.0]), out)
    assert tuple(out.shape) == (2,)
    np.testing.assert_allclose(out.asnumpy(), expected, rtol=1e-5)
    assert result is out


@pytest.mark.parametrize("shape", [(1,), (3,), (2, 2)])
def test_out_rejects_nonempty_mismatched_buffer(out_operation, shape):
    """
    Feature: inplace out regressions.
    Description: Apply an out operation to a nonempty buffer with a mismatched shape.
    Expectation: RuntimeError is raised without changing the buffer shape, storage or values.
    """
    operation, _ = out_operation
    out = msa.zeros(shape)
    pointer = out._data_ptr()
    with pytest.raises(RuntimeError, match="out shape"):
        operation(msa.tensor([1.0, 2.0]), out)
    assert tuple(out.shape) == shape
    assert out._data_ptr() == pointer
    np.testing.assert_array_equal(out.asnumpy(), np.zeros(shape))


def test_out_returns_original_buffer_and_preserves_alias(out_operation):
    """
    Feature: inplace out regressions.
    Description: Apply an out operation to a compatible buffer with a detached alias.
    Expectation: The original storage and identity are retained and the alias sees the result.
    """
    operation, expected = out_operation
    out = msa.zeros(2)
    alias = out.detach()
    pointer = out._data_ptr()
    result = operation(msa.tensor([1.0, 2.0]), out)
    assert result is out
    assert out._data_ptr() == pointer
    np.testing.assert_allclose(alias.asnumpy(), expected, rtol=1e-5)


@pytest.mark.parametrize("dtype", [msa.float64, msa.int32])
def test_where_rejects_mismatched_out_dtype_before_resize(dtype):
    """
    Feature: inplace out regressions.
    Description: Call where with an empty output buffer of the wrong dtype.
    Expectation: RuntimeError is raised before the empty buffer is resized.
    """
    value = msa.tensor([1.0, 2.0], dtype=msa.float32)
    out = msa.empty(0, dtype=dtype)
    with pytest.raises(RuntimeError, match="Expected out dtype"):
        msa.where(msa.tensor([True, False]), value, value, out=out)
    assert tuple(out.shape) == (0,)


@pytest.mark.parametrize("compat", [False, True])
def test_exp_accepts_input_as_output(monkeypatch, compat):
    """
    Feature: inplace out regressions.
    Description: Use the input tensor as exp output on both native and compatibility paths.
    Expectation: The input is returned by identity with the expected exponential values.
    """
    if compat:
        module = importlib.import_module("msadapter.ops.pointwise")
        monkeypatch.setattr(module, "has_inplace_exp", False)
    value = msa.tensor([1.0, 2.0])
    result = msa.exp(value, out=value)
    assert result is value
    np.testing.assert_allclose(value.asnumpy(), [2.7182818, 7.3890561], rtol=1e-5)


def test_matmul_out_returns_original_buffer():
    """
    Feature: shared Tensor out= helper.
    Description: Call matmul with an empty output buffer through the shared out helper.
    Expectation: The buffer is resized, filled and returned by identity.
    """
    if ms.get_context('device_target') == 'GPU':
        pytest.skip("GPU copy_ fallback is unavailable; track matmul out support separately")

    value = msa.tensor([[1.0, 2.0], [3.0, 4.0]])
    out = msa.empty((0, 0))

    result = msa.matmul(value, value, out=out)

    assert result is out
    assert tuple(out.shape) == (2, 2)
    np.testing.assert_array_equal(out.asnumpy(), [[7.0, 10.0], [15.0, 22.0]])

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
"""Meta device construction and storage materialization regressions.

Run the CPU and meta cases with::

    python -m pytest -q tests/msadapter/ut/test_meta_device.py

The tests cover CPU/Meta behavior without requiring an accelerator.
"""

# Native version counters and gradient edges are part of the compatibility contract.
# pylint: disable=protected-access

from unittest.mock import patch

import numpy as np
import pytest

import mindspore as ms
from mindspore import msadapter as msa
from mindspore.graph.api import _pynative_executor


@pytest.fixture(autouse=True)
def cpu_context():
    """Keep metadata tests independent of the default accelerator device."""
    with ms.DeviceCtx("CPU", 0), msa.enable_grad():
        _pynative_executor.set_grad_flag(True)
        try:
            yield
        finally:
            try:
                _pynative_executor.sync()
            finally:
                # Negative native inference clears the executor's recording flag.
                # Restore the mode selected by MSA initialization for later tests.
                _pynative_executor.set_grad_flag(True)


def assert_meta(tensor, shape, dtype=msa.float32):
    """Check native device metadata without reading or allocating tensor data."""
    assert tensor.is_meta
    assert tensor.device.type == "meta"
    assert tuple(tensor.shape) == tuple(shape)
    assert tensor.dtype == dtype


@pytest.mark.parametrize("keyword", [False, True])
@pytest.mark.parametrize("descriptor", ["meta", msa.device("meta")])
def test_to_meta_uses_native_conversion(descriptor, keyword):
    """
    Feature: Meta device conversion.
    Description: N18: convert CPU tensors with positional and keyword device descriptors.
    Expectation: Shape, dtype and gradients are retained without changing the source.
    """
    source = msa.tensor([[1., 2., 3.], [4., 5., 6.]], requires_grad=True)
    if keyword:
        result = source.to(device=descriptor, dtype=msa.float64)
    else:
        result = source.to(descriptor, msa.float64)
    assert_meta(result, (2, 3), msa.float64)
    assert result.requires_grad
    assert not result.is_leaf and result.grad_fn is not None
    assert source.device.type == "cpu" and not source.is_meta
    assert source.requires_grad and source.dtype == msa.float32
    np.testing.assert_array_equal(source.asnumpy(), [[1., 2., 3.], [4., 5., 6.]])


def test_to_meta_connects_the_original_autograd_graph():
    """A CPU-to-meta conversion must remain connected to its non-leaf input."""
    leaf = msa.tensor([1., 2.], requires_grad=True)
    source = leaf * 2
    result = source.to("meta")
    assert result.requires_grad and not result.is_leaf
    edge, output_index = result.grad_fn.next_functions[0]
    assert edge._unique_id() == source.grad_fn._unique_id()
    assert output_index == 0
    # Reaching the conversion backward proves the input was found in the graph.
    # Returning actual CPU data from a meta gradient is impossible, as in Torch.
    with pytest.raises(RuntimeError, match="Cannot copy from tensor which is on meta device"):
        msa.autograd.grad(result, leaf, msa.ones((2,), device="meta"))
    assert leaf.grad is None


def test_to_meta_allows_inplace_update_of_the_conversion_result():
    """A converted non-leaf tensor is an independent result, not a custom view."""
    source = msa.tensor([1., 2.], requires_grad=True)
    result = source.to("meta")
    assert result.fill_(3) is result
    assert result.is_meta and result.requires_grad and not result.is_leaf


@pytest.mark.parametrize("dtype", [msa.float32, msa.float64, msa.complex64])
def test_meta_conversion_backward_restores_source_dtype(dtype):
    """Meta-to-meta copies propagate real meta gradients in the source dtype."""
    source = msa.empty((2, 3), device="meta", dtype=dtype, requires_grad=True)
    target_dtype = msa.float64 if dtype != msa.float64 else msa.float32
    result = source.to("meta", dtype=target_dtype)
    assert_meta(result, (2, 3), target_dtype)
    assert result.requires_grad and not result.is_leaf
    (gradient,) = msa.autograd.grad(
        result, source, msa.ones((2, 3), device="meta", dtype=target_dtype))
    assert_meta(gradient, (2, 3), dtype)


@pytest.mark.parametrize("mode", ["no_grad", "integer", "requires_grad_false"])
def test_to_meta_without_differentiable_conversion(mode):
    """No-grad mode and non-differentiable inputs or outputs create no edge."""
    source = msa.tensor([1., 2.], requires_grad=mode != "requires_grad_false")
    if mode == "no_grad":
        with msa.no_grad():
            result = source.to("meta")
    else:
        result = source.to("meta", dtype=msa.int64 if mode == "integer" else msa.float32)
    assert result.is_meta
    assert not result.requires_grad and result.is_leaf and result.grad_fn is None


@pytest.mark.parametrize("no_grad", [False, True])
def test_to_meta_noop_preserves_identity_and_copy_records_grad(no_grad):
    """Same-device no-op preserves the source; explicit copy creates an edge."""
    source = msa.empty((2, 3), device="meta", requires_grad=True)
    context = msa.no_grad() if no_grad else msa.enable_grad()
    with context:
        assert source.to("meta") is source
        assert source.to(device=msa.device("meta"), dtype=source.dtype) is source
        result = source.to("meta", copy=True)
    assert result is not source
    assert_meta(result, (2, 3))
    assert result.requires_grad == (not no_grad)
    assert result.is_leaf == no_grad
    assert (result.grad_fn is None) == no_grad


def test_to_meta_implicit_device_preserves_identity():
    """
    Feature: Meta tensor identity for Tensor.to.
    Description: Request the same dtype or a matching tensor with the device omitted or set to None.
    Expectation: Each no-op conversion returns the original object, including with non_blocking=True.
    """
    source = msa.empty((2, 3), device="meta")
    other = msa.empty((1,), device="meta", dtype=source.dtype)

    assert source.to(source.dtype) is source
    assert source.to(dtype=source.dtype) is source
    assert source.to(other) is source
    assert source.to(other=other) is source
    assert source.to(None, source.dtype, True) is source
    assert source.to(device=None, dtype=source.dtype) is source


def test_to_meta_explicit_copy_preserves_new_object():
    """
    Feature: Explicit copies of Meta tensors with Tensor.to.
    Description: Pass copy=True by position or keyword to the device, dtype and other overloads.
    Expectation: Every overload returns a new object even when the target matches the source.
    """
    source = msa.empty((2, 3), device="meta")
    other = msa.empty((1,), device="meta", dtype=source.dtype)

    assert source.to(source.dtype, False, True) is not source
    assert source.to(other, False, True) is not source
    assert source.to(other=other, copy=True) is not source
    assert source.to(None, False, True) is not source
    assert source.to(None, source.dtype, False, True) is not source
    assert source.to("meta", source.dtype, False, True) is not source


@pytest.mark.parametrize("requires_grad", [False, True])
def test_parameter_meta_comes_from_native_tensor(requires_grad):
    """
    Feature: Parameter meta state.
    Description: N19/N20: construct meta parameters and copy CPU parameter attributes.
    Expectation: Meta state follows native storage and cannot be overwritten by Python attributes.
    """
    source = msa.empty((2, 3), device="meta", requires_grad=True)
    parameter = msa.nn.Parameter(source, requires_grad=requires_grad)
    assert_meta(parameter, (2, 3))
    assert parameter.requires_grad == requires_grad
    assert source.requires_grad
    assert parameter.is_leaf
    cpu_parameter = msa.nn.Parameter(msa.zeros((2, 3), device="cpu"))
    cpu_parameter.custom_attribute = "preserved"
    parameter.__dict__.update(cpu_parameter.__dict__)
    assert_meta(parameter, (2, 3))
    assert parameter.custom_attribute == "preserved"
    assert "meta" not in cpu_parameter.__dict__
    assert "_is_meta" not in cpu_parameter.__dict__
    assert not cpu_parameter.is_meta


@pytest.mark.parametrize("name", ["zeros", "ones"])
@pytest.mark.parametrize("shape", [(), (0,), (2, 3), [], [2, 3]])
@pytest.mark.parametrize("descriptor", ["meta", msa.device("meta")])
def test_factories_respect_meta_device(name, shape, descriptor):
    """
    Feature: Meta tensor factories.
    Description: N30: use explicit and inherited devices with scalar, empty and normal shapes.
    Expectation: Factory dtype, device and gradient flags match the request.
    """
    before = ms.get_current_device()
    factory = getattr(msa, name)
    result = factory(shape, device=descriptor, dtype=msa.float64, requires_grad=True)
    assert_meta(result, shape, msa.float64)
    assert result.requires_grad
    source = msa.empty((0,), device="meta", dtype=msa.float64)
    inherited = getattr(source, "new_" + name)(shape)
    assert_meta(inherited, shape, msa.float64)
    overridden = getattr(source, "new_" + name)(shape, device="cpu", dtype=msa.float32)
    assert overridden.device.type == "cpu" and not overridden.is_meta
    expected = np.zeros(shape) if name == "zeros" else np.ones(shape)
    np.testing.assert_array_equal(overridden.asnumpy(), expected)
    assert ms.get_current_device() == before


def test_factory_device_context_is_restored_on_error():
    """
    Feature: Factory device scope.
    Description: Create an invalid shape in an explicit meta scope and inspect the active device.
    Expectation: The error propagates and the preceding device is restored.
    """
    before = ms.get_current_device()
    with pytest.raises((ValueError, RuntimeError)):
        msa.zeros((-1,), device="meta")
    assert ms.get_current_device() == before
    assert_meta(msa.tensor([1., 2.], device="meta"), (2,))


@pytest.mark.parametrize("layer", ["linear", "layernorm"])
@pytest.mark.parametrize("bias", [False, True])
def test_layers_create_meta_parameters_without_host_initialization(layer, bias):
    """
    Feature: Meta module construction.
    Description: N21/N22/N25: initialize Linear and LayerNorm on meta with host initialization forbidden.
    Expectation: Parameters have the requested meta metadata without allocating NumPy buffers.
    """
    with patch.object(msa.nn.init, "initializer", side_effect=AssertionError("host allocation")):
        if layer == "linear":
            module = msa.nn.Linear(3, 2, bias=bias, device="meta", dtype=msa.float64)
            assert_meta(module.weight, (2, 3), msa.float64)
            bias_shape = (2,)
        else:
            module = msa.nn.LayerNorm(3, bias=bias, device="meta", dtype=msa.float64)
            assert_meta(module.weight, (3,), msa.float64)
            bias_shape = (3,)
    assert module.weight.requires_grad
    if bias:
        assert_meta(module.bias, bias_shape, msa.float64)
    else:
        assert module.bias is None


@pytest.mark.parametrize("descriptor", ["meta", msa.device("meta")])
@pytest.mark.parametrize("dtype", [msa.float32, msa.float64])
@pytest.mark.parametrize("padding_idx", [None, 0, -1])
@pytest.mark.parametrize("freeze", [False, True])
def test_embedding_creates_meta_weights_without_sampling(descriptor, dtype, padding_idx, freeze):
    """Embedding honors its device without allocating host weights or consuming RNG."""
    with patch.object(msa.nn.init, "initializer", side_effect=AssertionError("host allocation")), \
         patch.object(msa.default_generator, "_step", side_effect=AssertionError("meta RNG step")):
        module = msa.nn.Embedding(4, 3, padding_idx=padding_idx, _freeze=freeze,
                                  device=descriptor, dtype=dtype)
    assert_meta(module.weight, (4, 3), dtype)
    assert module.weight.requires_grad == (not freeze)
    assert module.weight.is_leaf
    assert module.padding_idx == (3 if padding_idx == -1 else padding_idx)


@pytest.mark.parametrize("freeze", [False, True])
def test_embedding_supplied_weight_preserves_storage_and_device(freeze):
    """As in Torch, an explicit weight retains its storage, dtype and device."""
    values = np.arange(12, dtype=np.float64).reshape(4, 3)
    source = msa.tensor(values, dtype=msa.float64, device="cpu")
    module = msa.nn.Embedding(4, 3, _weight=source, _freeze=freeze,
                              device="meta", dtype=msa.float32)
    assert module.weight.device.type == "cpu" and module.weight.dtype == msa.float64
    assert module.weight.data_ptr() == source.data_ptr()
    assert module.weight.requires_grad == (not freeze)
    np.testing.assert_array_equal(module.weight.asnumpy(), values)


@pytest.mark.parametrize("name,args", [
    ("uniform_", (-1., 1.)),
    ("normal_", (0., 1.)),
    ("constant_", (3.,)),
    ("zeros_", ()),
    ("ones_", ()),
])
def test_meta_initialization_keeps_identity_and_host_rng(name, args):
    """
    Feature: Meta in-place initialization.
    Description: N22/N23: initialize meta tensors using native inference and inspect host RNG state.
    Expectation: Python identity, tensor metadata and host random state remain unchanged.
    """
    tensor = msa.empty((2, 3), device="meta", requires_grad=True)
    state = np.random.get_state()
    with patch.object(msa.nn.init, "initializer", side_effect=AssertionError("host allocation")):
        result = getattr(msa.nn.init, name)(tensor, *args)
    assert result is tensor
    assert_meta(result, (2, 3))
    assert result.requires_grad
    restored = np.random.get_state()
    assert state[0] == restored[0] and state[2:] == restored[2:]
    np.testing.assert_array_equal(state[1], restored[1])


def test_native_meta_dispatch_preserves_shapes_and_strides():
    """
    Feature: Native meta operator dispatch.
    Description: N23/N24/N26-N29: infer random, log, cat, chunk, slice and view operations.
    Expectation: Shapes and strides are correct and an invalid view raises after synchronization.
    """
    tensor = msa.empty((4, 3), device="meta")
    assert tensor.uniform_(1, 16) is tensor
    assert_meta(tensor.log(), (4, 3))
    assert_meta(msa.cat((tensor, tensor), dim=0), (8, 3))
    shards = msa.chunk(tensor, 3, dim=0)
    assert len(shards) == 2
    for shard in shards:
        assert_meta(shard, (2, 3))
    tail = tensor[4:]
    assert_meta(tail, (0, 3))
    assert tail.stride() == tensor.stride()
    flattened = tensor.view(-1)
    assert_meta(flattened, (12,))
    assert flattened.stride() == [1]
    with pytest.raises((ValueError, RuntimeError)):
        tensor.view(5)
        _pynative_executor.sync()


@pytest.mark.parametrize("recurse", [False, True])
def test_to_empty_materializes_parameters_buffers_and_children(recurse):
    """
    Feature: Module storage materialization.
    Description: N31: allocate CPU storage for meta parameters, buffers and optional child modules.
    Expectation: Identity and gradient flags are preserved and recurse controls child allocation.
    """
    module = msa.nn.Module()
    module.weight = msa.nn.Parameter(msa.empty((2, 3), device="meta"))
    module.register_buffer("running", msa.empty((0,), device="meta", dtype=msa.int64))
    module.register_parameter("absent", None)
    module.register_buffer("absent_buffer", None)
    module.child = msa.nn.Linear(3, 2, device="meta")
    parameter = module.weight
    child_parameter = module.child.weight
    result = module.to_empty(device=msa.device("cpu"), recurse=recurse)
    assert result is module and module.weight is parameter
    assert module.weight.device.type == "cpu" and not module.weight.is_meta
    assert module.weight.requires_grad
    assert module.running.device.type == "cpu" and tuple(module.running.shape) == (0,)
    assert module.running.dtype == msa.int64
    assert module.child.weight is child_parameter
    assert module.child.weight.is_meta != recurse
    assert module.absent is None and module.absent_buffer is None
    with msa.no_grad():
        module.weight.copy_(msa.ones((2, 3), device="cpu"))
    np.testing.assert_array_equal(module.weight.asnumpy(), np.ones((2, 3)))


def test_empty_like_respects_tensor_subclass_dispatch():
    """
    Feature: Tensor subclass factory dispatch.
    Description: N32: call empty_like on a Tensor subclass with a high-level override.
    Expectation: The override runs once with the original arguments and its return value is retained.
    """
    calls = []
    marker = object()

    class DistributedTensor(msa.Tensor):
        """Record high-level factory dispatch without requiring communication."""

        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            calls.append((func, types, args, kwargs))
            return marker

    tensor = DistributedTensor(msa.empty((2, 3), device="meta"))
    assert msa.empty_like(tensor, device="cpu", dtype=msa.float64) is marker
    assert len(calls) == 1
    assert calls[0][0] is msa.empty_like
    assert calls[0][2] == (tensor,)
    assert calls[0][3]["device"] == "cpu"
    assert calls[0][3]["dtype"] == msa.float64


def test_materialized_linear_computes_real_values_and_gradients():
    """
    Feature: Materialized module computation.
    Description: N31: materialize a meta Linear on CPU, initialize storage and run forward/backward.
    Expectation: Output and gradients match the analytical reference.
    """
    module = msa.nn.Linear(3, 2, device="meta").to_empty(device="cpu")
    with msa.no_grad():
        module.weight.copy_(msa.ones((2, 3), device="cpu") * 2)
        module.bias.copy_(msa.zeros((2,), device="cpu"))
    inputs = msa.ones((1, 3), device="cpu", requires_grad=True)
    output = module(inputs).sum()
    output.backward()
    np.testing.assert_array_equal(output.asnumpy(), 12.)
    np.testing.assert_array_equal(inputs.grad.asnumpy(), [[4., 4., 4.]])
    np.testing.assert_array_equal(module.weight.grad.asnumpy(), np.ones((2, 3)))


@pytest.mark.parametrize("dtype", [msa.float32, msa.int64])
def test_to_meta_does_not_enable_gradients_under_no_grad(dtype):
    """
    Feature: Meta conversion gradient modes.
    Description: Convert a differentiable CPU tensor to meta in no_grad with float and integer dtypes.
    Expectation: The result has no gradient requirement and the source remains differentiable.
    """
    source = msa.tensor([1., 2.], requires_grad=True)
    with msa.no_grad():
        converted = source.to(device="meta", dtype=dtype)
    assert_meta(converted, (2,), dtype)
    assert not converted.requires_grad
    assert source.requires_grad


def test_copy_into_meta_returns_destination():
    """Meta destinations accept copy_ without reading source data or allocating storage."""
    target = msa.empty((2, 3), device="meta", requires_grad=True)
    source = msa.ones((2, 3), device="cpu")
    with msa.no_grad():
        result = target.copy_(source, non_blocking=True)
    _pynative_executor.sync()
    assert result is target
    assert_meta(target, (2, 3))
    assert target.requires_grad
    np.testing.assert_array_equal(source.asnumpy(), np.ones((2, 3)))


def test_copy_into_meta_checks_leaf_autograd():
    """A metadata-only copy must still reject mutations on a differentiable leaf."""
    target = msa.empty((2, 3), device="meta", requires_grad=True)
    source = msa.ones((2, 3), device="cpu")
    with pytest.raises(RuntimeError, match="leaf"):
        target.copy_(source)
        _pynative_executor.sync()


@pytest.mark.parametrize("name,args,expected", [
    ("normal_", (2., 0.), 2.),
    ("uniform_", (1., 2.), None),
    ("ones_", (), 1.),
    ("zeros_", (), 0.),
    ("constant_", (3.,), 3.),
])
def test_initializers_dispatch_to_local_storage_and_preserve_subclass(name, args, expected):
    """Initialize a sharded-style subclass through its hook, preserving local storage and identity."""
    calls = []

    class ShardedTensor(msa.Tensor):
        """Expose a global shape while storing only one local shard."""

        def __new__(cls, local):
            value = msa.Tensor._make_subclass(cls, local)
            value.local = local
            return value

        def __init__(self, local):
            pass

        @property
        def shape(self):
            return (4, 3)

        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            assert not msa.is_grad_enabled()
            calls.append(func.__name__)
            value, *remaining = args
            func(value.local, *remaining, **(kwargs or {}))
            return value

        def copy_(self, *args, **kwargs):
            raise AssertionError("Initializer must operate on the local shard, without a plain Tensor source")

    local = msa.empty((2, 3), device="cpu")
    local.fill_(7)
    value = ShardedTensor(local)
    pointer = local.data_ptr()
    with patch.object(msa.nn.init, "initializer", wraps=msa.nn.init.initializer) as initializer:
        result = getattr(msa.nn.init, name)(value, *args)
    # CPU-only builds may use a host initializer, but only for the local shard.
    for call in initializer.call_args_list:
        assert tuple(call.args[1]) == (2, 3)
    assert result is value
    assert value.shape == (4, 3) and local.shape == (2, 3)
    assert local.data_ptr() == pointer
    assert calls == [name if name in ("normal_", "uniform_") else "fill_"]
    values = local.asnumpy()
    if expected is None:
        assert np.all((values >= 1.) & (values < 2.))
    else:
        np.testing.assert_array_equal(values, np.full((2, 3), expected))


def test_uniform_method_dispatch_preserves_subclass_identity():
    """An inherited in-place random method returns the original subclass object."""
    calls = []

    class DistributedTensor(msa.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            calls.append(func.__name__)
            with msa._C.DisableTorchFunctionSubclass():
                func(*args, **(kwargs or {}))
            return args[0]

    value = DistributedTensor(msa.empty((2, 3), device="meta"))
    assert value.uniform_(1, 16) is value
    assert calls == ["uniform_"]
    assert_meta(value, (2, 3))


@pytest.mark.parametrize("name", ["normal_", "uniform_"])
@pytest.mark.parametrize("entry", ["method", "init", "native"])
@pytest.mark.parametrize("custom_generator", [False, True])
@pytest.mark.parametrize("shape", [(), (2, 3), (0, 3)])
def test_meta_random_mutation_preserves_generator_state(name, entry, custom_generator, shape):
    """Torch meta random mutations retain identity and bump versions without stepping RNG."""
    generator = msa.Generator() if custom_generator else msa.default_generator
    saved = generator.get_state()
    try:
        generator.manual_seed(123)
        before = generator.get_state().asnumpy().copy()
        value = msa.empty(shape, device="meta", requires_grad=True)
        version = value._version
        with patch.object(generator, "_step", side_effect=AssertionError("meta RNG step")), msa.no_grad():
            if entry == "method":
                result = getattr(value, name)(generator=generator)
            elif entry == "init":
                result = getattr(msa.nn.init, name)(value, generator=generator)
            else:
                result = getattr(ms.ops.function.random_func, name)(value, generator=generator)
        _pynative_executor.sync()
        if entry != "native":
            assert result is value
        assert_meta(result, shape)
        assert result.requires_grad and value.requires_grad and value.is_leaf
        assert value._version == version + 1
        assert result._version == value._version
        np.testing.assert_array_equal(generator.get_state().asnumpy(), before)
    finally:
        generator.set_state(saved)


@pytest.mark.parametrize("name", ["normal_", "uniform_"])
def test_meta_random_mutation_updates_view_version(name):
    """A meta mutation bumps the shared version counter of the base and its view."""
    base = msa.empty((2, 3), device="meta")
    view = base.view(3, 2)
    version = base._version
    with msa.no_grad():
        assert getattr(view, name)() is view
    _pynative_executor.sync()
    assert base._version == view._version == version + 1


@pytest.mark.parametrize("entry", ["method", "init"])
@pytest.mark.parametrize("std", [-1, -1., float("nan")])
@pytest.mark.parametrize("shape", [(2, 3), (0, 3)])
def test_meta_normal_rejects_invalid_std_without_mutation(entry, std, shape):
    """Torch validates normal's std even for empty meta tensors, without consuming RNG."""
    generator = msa.Generator()
    generator.manual_seed(123)
    before = generator.get_state().asnumpy().copy()
    value = msa.empty(shape, device="meta")
    version = value._version
    with pytest.raises(RuntimeError, match="normal expects std >= 0.0"), msa.no_grad():
        if entry == "method":
            value.normal_(std=std, generator=generator)
        else:
            msa.nn.init.normal_(value, std=std, generator=generator)
        _pynative_executor.sync()
    assert value._version == version
    np.testing.assert_array_equal(generator.get_state().asnumpy(), before)


@pytest.mark.parametrize("name", ["normal_", "uniform_"])
def test_meta_random_mutation_checks_leaf_autograd(name):
    """Meta inplace random methods retain Torch's leaf-inplace autograd restriction."""
    value = msa.empty((2, 3), device="meta", requires_grad=True)
    generator = msa.Generator()
    before = generator.get_state().asnumpy().copy()
    with pytest.raises(RuntimeError, match="leaf.*in.?place"):
        getattr(value, name)(generator=generator)
        _pynative_executor.sync()
    np.testing.assert_array_equal(generator.get_state().asnumpy(), before)


@pytest.mark.parametrize("name", ["normal_", "uniform_"])
def test_meta_random_mutation_keeps_nonleaf_autograd(name):
    """Meta random mutation of a non-leaf keeps a native differentiable inplace node."""
    source = msa.empty((2, 3), device="meta", requires_grad=True)
    value = source * 2
    version = value._version
    assert getattr(value, name)() is value
    _pynative_executor.sync()
    assert value.requires_grad and not value.is_leaf and value.grad_fn is not None
    assert value._version == version + 1
    (gradient,) = msa.autograd.grad(value, source, msa.ones((2, 3), device="meta"))
    assert_meta(gradient, (2, 3))


@pytest.mark.parametrize("name", ["normal_", "uniform_"])
def test_meta_random_mutation_rejects_invalid_generator(name):
    """Skipping RNG for meta tensors must still reject non-Generator arguments."""
    value = msa.empty((2, 3), device="meta")
    with pytest.raises(TypeError, match="[Gg]enerator"):
        getattr(value, name)(generator=object())


@pytest.mark.parametrize("name", ["normal_", "uniform_"])
@pytest.mark.parametrize("dtype", [
    msa.float16, msa.float32, msa.float64, msa.bfloat16, msa.complex64, msa.complex128,
])
def test_meta_random_mutation_preserves_dtype(name, dtype):
    """Torch's metadata-only random methods support real and complex tensors."""
    value = msa.empty((2, 3), device="meta", dtype=dtype)
    version = value._version
    with msa.no_grad():
        assert getattr(value, name)() is value
    _pynative_executor.sync()
    assert_meta(value, (2, 3), dtype)
    assert value._version == version + 1


@pytest.mark.parametrize("dtype", [msa.int64, msa.bool_])
def test_meta_normal_rejects_integral_dtype(dtype):
    """Normal's meta contract rejects integral tensors before recording a mutation."""
    value = msa.empty((2, 3), device="meta", dtype=dtype)
    with pytest.raises(RuntimeError, match="floating-point or complex dtype"):
        value.normal_()
        _pynative_executor.sync()
    assert value._version == 0


@pytest.mark.parametrize("dtype", [msa.int64, msa.bool_])
def test_meta_uniform_keeps_integral_metadata(dtype):
    """Torch's uniform meta no-op retains integral metadata without sampling."""
    value = msa.empty((2, 3), device="meta", dtype=dtype)
    with msa.no_grad():
        assert value.uniform_() is value
    _pynative_executor.sync()
    assert_meta(value, (2, 3), dtype)
    assert value._version == 1


@pytest.mark.parametrize("dtype,constant", [
    (msa.float64, 0.123456789012345),
    (msa.int64, 2 ** 40 + 1),
])
def test_constant_initialization_preserves_cpu_scalar_precision(dtype, constant):
    """Delegating constant initialization to fill_ must retain float64 and int64 values."""
    value = msa.empty((2, 3), dtype=dtype, device="cpu")
    assert msa.nn.init.constant_(value, constant) is value
    expected = np.full((2, 3), constant)
    np.testing.assert_array_equal(value.asnumpy(), expected)

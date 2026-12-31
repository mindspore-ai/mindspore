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
"""Contract tests for ``torch.nn.Buffer`` and Module buffer registration."""

# Import order intentionally installs the MSAdapter Torch proxy first.
# pylint: disable=wrong-import-order,protected-access

import pytest

from mindspore import msadapter as msa
from msadapter.nn import parameter as parameter_module
from msadapter.nn.modules import module as module_module
from torch import nn as torch_nn
from torch.nn import Buffer as TorchBuffer
from torch.nn import UninitializedBuffer as TorchUninitializedBuffer
from torch.nn.parameter import is_lazy as torch_is_lazy


def test_buffer_exports_and_identities():
    """
    Feature: Public Buffer names and __all__ exports.
    Description: Resolve Buffer/UninitializedBuffer through torch and msadapter namespaces.
    Expectation: Names point to the same classes, while torch.nn does not export is_lazy.
    """
    assert TorchBuffer is msa.nn.Buffer is parameter_module.Buffer
    assert TorchUninitializedBuffer is msa.nn.UninitializedBuffer
    assert torch_nn.Buffer is TorchBuffer
    assert torch_nn.UninitializedBuffer is TorchUninitializedBuffer
    assert torch_is_lazy is parameter_module.is_lazy
    assert set(parameter_module.__all__) == {
        "Parameter", "UninitializedParameter", "is_lazy", "Buffer", "UninitializedBuffer",
        "UninitializedTensorMixin"}
    assert not hasattr(torch_nn, "is_lazy")


def test_buffer_constructor_flags_storage_and_source_isolation():
    """
    Feature: Buffer construction semantics.
    Description: Construct buffers from tensors, Parameters, meta tensors and existing buffers.
    Expectation: Storage is shared, autograd is detached, flags are stored, and source is unchanged.
    """
    empty = TorchBuffer()
    assert isinstance(empty, msa.nn.Buffer)
    assert empty.shape == (0,)
    assert empty.dtype == msa.float32
    assert empty.persistent is True
    assert empty._is_buffer is True

    source = msa.tensor([1.0, -2.0, float("nan"), float("inf")])
    buffer = TorchBuffer(source)
    assert isinstance(buffer, msa.nn.Buffer)
    assert buffer is not source
    assert buffer.data_ptr() == source.data_ptr()
    assert buffer.requires_grad is False
    assert buffer.persistent is True
    assert buffer._is_buffer is True
    assert not hasattr(source, "_is_buffer")
    assert buffer.tolist()[0] == source.tolist()[0]
    assert buffer.tolist()[1] == source.tolist()[1]

    grad_source = msa.tensor([2.0], requires_grad=True)
    grad_buffer = TorchBuffer(grad_source)
    assert grad_buffer.requires_grad is True
    assert grad_buffer.data_ptr() == grad_source.data_ptr()

    parameter = msa.nn.Parameter(msa.tensor([3.0, 4.0]))
    from_param = TorchBuffer(data=parameter, persistent=False)
    assert from_param.persistent is False
    assert from_param.requires_grad is True
    assert from_param.data_ptr() == parameter.data_ptr()

    copied = TorchBuffer(buffer, persistent=True)
    assert copied.data_ptr() == buffer.data_ptr()
    assert copied.persistent is True

    for raw in (False, 0, None, "no"):
        marker = TorchBuffer(msa.tensor([5.0]), persistent=raw)
        assert marker.persistent == raw

    with pytest.raises(TypeError):
        TorchBuffer(msa.tensor([1.0]), False)
    for invalid in ([1.0], 42, "x"):
        with pytest.raises(AttributeError):
            TorchBuffer(invalid)


def test_buffer_preserves_dtype_shape_and_special_values():
    """
    Feature: Buffer value preservation.
    Description: Wrap scalar, empty, integer-boundary, bool and float special values.
    Expectation: Dtype, shape and exact values are preserved without casting.
    """
    cases = [
        (msa.tensor(2.5), ()),
        (msa.tensor([-2 ** 63, 2 ** 63 - 1], dtype=msa.int64), (2,)),
        (msa.tensor([True, False]), (2,)),
        (msa.tensor([float("-inf"), -0.0, 0.0, float("inf")]), (4,)),
        (msa.tensor([], dtype=msa.float16), (0,)),
    ]
    for source, shape in cases:
        buffer = TorchBuffer(source)
        assert tuple(buffer.shape) == shape
        assert buffer.dtype == source.dtype
        if not shape:
            assert buffer.item() == source.item()
        elif shape != (0,):
            assert buffer.tolist() == source.tolist()

    meta_source = msa.tensor([1.0, 2.0], device="meta")
    meta_buffer = TorchBuffer(meta_source)
    assert str(meta_buffer.device) == "meta"
    assert tuple(meta_buffer.shape) == (2,)
    assert meta_buffer.persistent is True


def test_uninitialized_buffer_signature_flags_and_materialize():
    """
    Feature: UninitializedBuffer API parity.
    Description: Construct lazy buffers with every flag, validate errors and materialize on CPU.
    Expectation: Lazy flags, isinstance/is_lazy, shape guards and materialization match PyTorch.
    """
    default = msa.nn.UninitializedBuffer()
    assert isinstance(default, msa.nn.UninitializedBuffer)
    assert isinstance(default, msa.nn.Buffer)
    assert default.requires_grad is False
    assert default.persistent is True
    assert default._is_buffer is True
    assert msa.nn.parameter.is_lazy(default) is True
    with pytest.raises(RuntimeError, match="Can't access the shape"):
        _ = default.shape
    with pytest.raises(RuntimeError, match="Can't share memory"):
        default.share_memory_()

    lazy = TorchUninitializedBuffer(requires_grad=True, device="meta", dtype=msa.float16, persistent=False)
    assert lazy.requires_grad is True
    assert str(lazy.device) == "meta"
    assert lazy.dtype == msa.float16
    assert lazy.persistent is False
    assert isinstance(lazy, msa.nn.Buffer)
    assert msa.nn.parameter.is_lazy(lazy) is True
    lazy.materialize((2, 3), device="cpu", dtype=msa.float16)
    assert type(lazy) is msa.Tensor  # pylint: disable=unidiomatic-typecheck
    assert tuple(lazy.shape) == (2, 3)
    assert lazy.dtype == msa.float16
    assert lazy.persistent is False
    assert lazy._is_buffer is True

    with pytest.raises(TypeError):
        msa.nn.UninitializedBuffer(requires_grad=1)
    assert msa.nn.parameter.is_lazy(msa.nn.UninitializedParameter()) is True
    assert msa.nn.parameter.is_lazy(msa.nn.Parameter(msa.tensor([1.0]))) is False


def test_module_auto_registers_and_iterates_buffers():
    """
    Feature: Module buffer auto-registration.
    Description: Assign persistent and non-persistent Buffer attributes to a Module.
    Expectation: Buffers appear in _buffers/named_buffers/state_dict with correct persistence.
    """
    module = msa.nn.Module()
    module.persistent = TorchBuffer(msa.tensor([1.0, 2.0]))
    module.nonpersistent = TorchBuffer(msa.tensor([3.0]), persistent=False)
    assert "persistent" in module._buffers
    assert "nonpersistent" in module._buffers
    assert "persistent" not in module.__dict__
    assert module.get_buffer("persistent") is module.persistent
    assert [name for name, _ in module.named_buffers()] == ["persistent", "nonpersistent"]
    state = module.state_dict()
    assert list(state) == ["persistent"]
    assert state["persistent"] is not module.persistent
    kept = module.state_dict(keep_vars=True)
    assert kept["persistent"] is module.persistent
    assert isinstance(kept["persistent"], msa.nn.Buffer)
    assert not list(module.parameters())

    child = msa.nn.Module()
    child.weight = msa.nn.Parameter(msa.tensor([4.0]))
    child.buf = TorchBuffer(msa.tensor([5.0]), persistent=False)
    parent = msa.nn.Module()
    parent.child = child
    assert list(parent.state_dict()) == ["child.weight"]
    assert [name for name, _ in parent.named_buffers()] == ["child.buf"]


def test_module_buffer_replacement_none_and_deletion_semantics():
    """
    Feature: Buffer replacement and persistence tracking.
    Description: Replace buffers with Buffer/Tensor/None and delete them.
    Expectation: Persistence follows Buffer.persistent or the existing tracking set.
    """
    module = msa.nn.Module()
    module.buf = TorchBuffer(msa.tensor([1.0]))
    module.buf = TorchBuffer(msa.tensor([2.0]), persistent=False)
    assert "buf" in module._non_persistent_buffers_set
    assert not list(module.state_dict())
    module.buf = msa.tensor([3.0])
    assert "buf" in module._non_persistent_buffers_set
    module.buf = None
    assert module.buf is None
    assert "buf" in module._non_persistent_buffers_set
    module.buf = TorchBuffer(msa.tensor([4.0]))
    assert "buf" not in module._non_persistent_buffers_set
    assert list(module.state_dict()) == ["buf"]

    module.register_buffer("direct", TorchBuffer(msa.tensor([5.0]), persistent=False))
    assert "direct" not in module._non_persistent_buffers_set
    module.register_buffer("direct2", TorchBuffer(msa.tensor([6.0]), persistent=False), persistent=False)
    assert "direct2" in module._non_persistent_buffers_set

    del module.buf
    assert "buf" not in module._buffers
    assert "buf" not in module._non_persistent_buffers_set
    with pytest.raises(AttributeError):
        _ = module.buf


def test_module_buffer_state_dict_load_preserves_object_and_flags():
    """
    Feature: Buffer state_dict loading.
    Description: Load state into existing module buffers and check strict/unexpected handling.
    Expectation: Existing Buffer identity and flags survive copy loads; non-persistent keys are strict errors.
    """
    source = msa.nn.Module()
    source.buf = TorchBuffer(msa.tensor([7.0, 8.0]))
    source.other = TorchBuffer(msa.tensor([9.0]), persistent=False)

    target = msa.nn.Module()
    target.buf = TorchBuffer(msa.tensor([0.0, 0.0]), persistent=True)
    existing = target.buf
    result = target.load_state_dict(source.state_dict())
    assert not result.missing_keys and not result.unexpected_keys
    assert target.buf is existing
    assert isinstance(target.buf, msa.nn.Buffer)
    assert target.buf.tolist() == [7.0, 8.0]

    with pytest.raises(RuntimeError, match="Unexpected key"):
        target.load_state_dict({"other": msa.tensor([1.0])})
    with pytest.raises(RuntimeError, match="Missing key"):
        target.load_state_dict({}, strict=True)


def test_module_register_buffer_override_signatures():
    """
    Feature: PyTorch compatibility for custom register_buffer overrides.
    Description: Assign persistent/non-persistent buffers through subclasses with varied signatures.
    Expectation: Named persistent argument is forwarded or rejected exactly like PyTorch.
    """
    class WithoutPersistent(msa.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = []

        def register_buffer(self, name, tensor):
            self.calls.append((name, tensor))
            super().register_buffer(name, tensor)

    module = WithoutPersistent()
    module.persistent = TorchBuffer(msa.tensor([1.0]))
    assert module.calls[-1][0] == "persistent"
    assert list(module.state_dict()) == ["persistent"]
    with pytest.raises(RuntimeError, match="non-persistent buffer"):
        module.nonpersistent = TorchBuffer(msa.tensor([2.0]), persistent=False)

    class WithPersistent(msa.nn.Module):
        def __init__(self):
            super().__init__()
            self.flags = {}

        def register_buffer(self, name, tensor, persistent=True):
            self.flags[name] = persistent
            super().register_buffer(name, tensor, persistent=persistent)

    received = WithPersistent()
    received.buf = TorchBuffer(msa.tensor([3.0]), persistent=False)
    assert received.flags == {"buf": False}

    class VarKwargs(msa.nn.Module):
        def register_buffer(self, name, tensor, **kwargs):
            del kwargs
            super().register_buffer(name, tensor)

    var_module = VarKwargs()
    var_module.buf = TorchBuffer(msa.tensor([4.0]))
    assert "buf" in var_module._buffers
    with pytest.raises(RuntimeError, match="non-persistent buffer"):
        var_module.other = TorchBuffer(msa.tensor([5.0]), persistent=False)


def test_module_buffer_errors_and_hook_once():
    """
    Feature: Buffer error paths and registration hook count.
    Description: Register invalid names/values and install a global buffer registration hook.
    Expectation: PyTorch error types are raised and hooks run once per registered buffer.
    """
    class Bad(msa.nn.Module):
        def __init__(self):
            self.buf = TorchBuffer(msa.tensor([1.0]))

    with pytest.raises(AttributeError, match="cannot assign buffer before Module.__init__"):
        Bad()

    module = msa.nn.Module()
    with pytest.raises(AttributeError, match="cannot assign buffer before Module.__init__"):
        object.__new__(Bad).register_buffer("buf", TorchBuffer(msa.tensor([1.0])))
    with pytest.raises(TypeError):
        module.register_buffer(1, msa.tensor([1.0]))
    with pytest.raises(KeyError):
        module.register_buffer("a.b", msa.tensor([1.0]))
    with pytest.raises(KeyError):
        module.register_buffer("", msa.tensor([1.0]))
    with pytest.raises(TypeError):
        module.register_buffer("bad", [1.0])
    module.ordinary = 1
    with pytest.raises(KeyError):
        module.register_buffer("ordinary", msa.tensor([1.0]))
    module.buf = TorchBuffer(msa.tensor([1.0]))
    with pytest.raises(TypeError):
        module.buf = "invalid"

    seen = []

    def hook(mod, name, tensor):
        seen.append((id(mod), name, tensor is not None))

    handle = module_module.register_module_buffer_registration_hook(hook)
    try:
        module.hooked = TorchBuffer(msa.tensor([6.0]))
    finally:
        handle.remove()
    assert seen == [(id(module), "hooked", True)]
    assert module.hooked.tolist() == [6.0]


def test_uninitialized_buffer_lazy_guard_and_allowed_methods():
    """
    Feature: Lazy operation guard and allowed UninitializedBuffer methods.
    Description: Exercise forbidden add/detach/state_dict and allowed size/to/cast/copy_ calls.
    Expectation: Behavior and result types follow PyTorch's lazy uninitialized contract.
    """
    lazy = msa.nn.UninitializedBuffer(device="cpu", dtype=msa.float16)
    assert isinstance(lazy, msa.nn.parameter.UninitializedTensorMixin)
    with pytest.raises(ValueError, match="Attempted to use an uninitialized"):
        _ = lazy + 1
    with pytest.raises(ValueError, match="Attempted to use an uninitialized"):
        lazy.detach()
    assert list(lazy.size()) == [0]
    assert lazy.size(0) == 0

    converted = lazy.to(msa.float32)
    assert isinstance(converted, msa.nn.UninitializedBuffer)
    assert converted.dtype == msa.float32
    assert converted is not lazy
    assert lazy.to(msa.float16) is lazy
    assert lazy.half() is lazy
    assert isinstance(lazy.float(), msa.nn.UninitializedBuffer)
    assert isinstance(lazy.double(), msa.nn.UninitializedBuffer)
    assert isinstance(lazy.int(), msa.nn.UninitializedBuffer)
    assert isinstance(lazy.long(), msa.nn.UninitializedBuffer)
    assert lazy.copy_(msa.tensor([1.0])) is lazy

    module = msa.nn.Module()
    module.buf = lazy
    with pytest.raises(ValueError, match="Attempted to use an uninitialized"):
        module.state_dict()


def test_buffer_module_override_edges_and_lazy_registration():
    """
    Feature: Buffer registration edge coverage.
    Description: Cover Tensor-like wrappers, keyword-only overrides, ordinary attrs and lazy buffer materialize.
    Expectation: Registration rules and materialization defaults align with PyTorch.
    """
    class Wrapper:
        """Non-Tensor object exposing __torch_function__."""

        def __torch_function__(self, func, types, args=(), kwargs=None):
            del func, types, args, kwargs
            return NotImplemented

    module = msa.nn.Module()
    wrapper = Wrapper()
    module.register_buffer("wrapped", wrapper)
    assert module.get_buffer("wrapped") is wrapper
    module.lazy = msa.nn.UninitializedBuffer(device="cpu", persistent=True)
    assert "lazy" in module._buffers
    nonpersistent_module = msa.nn.Module()
    nonpersistent_module.lazy = msa.nn.UninitializedBuffer(device="cpu", persistent=False)
    assert "lazy" in nonpersistent_module._non_persistent_buffers_set

    module.ordinary = 1
    with pytest.raises(KeyError, match="already exists"):
        module.ordinary = TorchBuffer(msa.tensor([1.0]))

    class KeywordOnlyPersistent(msa.nn.Module):
        def register_buffer(self, name, tensor, *, persistent=True):  # pylint: disable=useless-parent-delegation
            super().register_buffer(name, tensor, persistent=persistent)

    keyword_module = KeywordOnlyPersistent()
    with pytest.raises(TypeError):
        keyword_module.buf = TorchBuffer(msa.tensor([1.0]))

    lazy = msa.nn.UninitializedBuffer(device="cpu", dtype=msa.float16)
    lazy.materialize((2, 3))
    assert tuple(lazy.shape) == (2, 3)
    assert lazy.dtype == msa.float16
    assert lazy._is_buffer is True
    assert isinstance(lazy, msa.nn.Buffer)

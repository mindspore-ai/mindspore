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
"""Tests for functional collective operator packets and argument handling."""

import importlib

import pytest

from mindspore import msadapter
from msadapter.distributed.c10d.process_group import register_work
from msadapter.ops import _c10d_functional as c10d_functional


class FakeTensor:
    """Small tensor stand-in for device-independent dispatch tests."""

    def __init__(self, shape, dtype="float32", device="cpu"):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self.device = device

    def clone(self):
        """Return a new tensor object with matching metadata."""
        return FakeTensor(self.shape, self.dtype, self.device)


class FakeProcessGroup:
    """Process group exposing only the size query used by functional ops."""

    def size(self):
        """Return the configured group size."""
        return 2


class FakeWork:
    """Collective work object recording wait calls."""

    def __init__(self):
        self.wait_count = 0

    def wait(self):
        """Record one completion wait."""
        self.wait_count += 1


class FakeStorage:
    """Storage wrapper exposing the identity used by the process work registry."""

    def __init__(self, storage_id):
        self.storage_id = storage_id

    def getWeakStorageImpl(self):
        """Return a stable key for the registered tensor storage."""
        return self.storage_id


class FakeTensorWithStorage(FakeTensor):
    """Tensor stand-in compatible with the process-group work registry."""

    def __init__(self, shape):
        super().__init__(shape)
        self.storage_id = object()

    def has_storage(self):
        """Report that this test tensor owns storage."""
        return True

    def storage(self):
        """Return the fake storage record."""
        return FakeStorage(self.storage_id)


@pytest.fixture(name="dispatch_setup")
def _dispatch_setup(monkeypatch):
    """Replace device allocation and communication with deterministic probes."""
    calls = []
    registered = []
    process_group = FakeProcessGroup()
    work = FakeWork()

    def record_collective(name):
        def collective(*args, **kwargs):
            calls.append((name, args, kwargs))
            return work
        return collective

    monkeypatch.setattr(msadapter, "Tensor", FakeTensor)
    monkeypatch.setattr(
        msadapter,
        "empty",
        FakeTensor,
    )

    def resolve_process_group(_):
        return process_group

    monkeypatch.setattr(
        c10d_functional.c10d,
        "_resolve_process_group",
        resolve_process_group,
        raising=False,
    )
    monkeypatch.setattr(c10d_functional.c10d, "all_reduce", record_collective("all_reduce"))
    monkeypatch.setattr(c10d_functional.c10d, "broadcast", record_collective("broadcast"))
    monkeypatch.setattr(
        c10d_functional.c10d,
        "all_gather_into_tensor",
        record_collective("all_gather_into_tensor"),
    )
    monkeypatch.setattr(
        c10d_functional.c10d,
        "reduce_scatter_tensor",
        record_collective("reduce_scatter_tensor"),
    )
    monkeypatch.setattr(
        c10d_functional.c10d,
        "all_to_all_single",
        record_collective("all_to_all_single"),
    )
    monkeypatch.setattr(
        c10d_functional,
        "register_work",
        lambda tensor, handle: registered.append((tensor, handle)),
    )
    monkeypatch.setattr(c10d_functional, "_wait_tensor", lambda tensor: tensor)
    return calls, registered, process_group, work


def test_collective_packets_expose_default_fx_targets():
    """Expose stable default targets and PyTorch-compatible target names."""
    all_reduce_default = getattr(c10d_functional.all_reduce, "default")
    wait_tensor_default = getattr(c10d_functional.wait_tensor, "default")
    assert all_reduce_default is c10d_functional.all_reduce
    assert str(all_reduce_default) == "_c10d_functional.all_reduce.default"
    assert wait_tensor_default is c10d_functional.wait_tensor


def test_collective_namespace_imports_through_torch_ops_proxy():
    """Resolve the functional namespace using the user-facing torch.ops path."""
    proxy_module = importlib.import_module("torch.ops._c10d_functional")
    assert proxy_module.all_gather_into_tensor is c10d_functional.all_gather_into_tensor
    assert proxy_module.wait_tensor.default is c10d_functional.wait_tensor


def test_group_resolution_falls_back_to_world_name_mapping(monkeypatch):
    """Keep process groups created before registry setup usable by collectives."""
    group = FakeProcessGroup()

    def unresolved_group(_):
        raise RuntimeError("Could not resolve the process group")

    monkeypatch.setattr(
        c10d_functional.c10d,
        "_resolve_process_group",
        unresolved_group,
        raising=False,
    )
    monkeypatch.setitem(
        c10d_functional.c10d._world.pg_names,  # pylint: disable=protected-access
        group,
        "legacy",
    )

    assert c10d_functional._resolve_group("legacy")[0] is group  # pylint: disable=protected-access


def test_all_reduce_preserves_input_and_registers_async_work(dispatch_setup):
    """Clone all-reduce inputs and register the returned work on output storage."""
    calls, registered, process_group, work = dispatch_setup
    input_tensor = FakeTensor((2, 3), dtype="float16")

    output = c10d_functional.all_reduce(input_tensor, "PRODUCT", "dp")

    assert output is not input_tensor
    assert output.shape == input_tensor.shape
    assert calls[0][0] == "all_reduce"
    assert calls[0][1][0] is output
    assert calls[0][2] == {"op": "prod", "group": process_group, "async_op": True}
    assert registered == [(output, work)]


def test_broadcast_validates_source_and_returns_a_clone(dispatch_setup):
    """Validate scalar source ranks and leave caller-owned tensor data intact."""
    calls, _, process_group, _ = dispatch_setup
    input_tensor = FakeTensor((4,))
    output = c10d_functional.broadcast(input_tensor, 0, "dp")

    assert output is not input_tensor
    assert calls[0][2] == {"src": 0, "group": process_group, "async_op": True}
    with pytest.raises(TypeError, match="src must be an integer"):
        c10d_functional.broadcast(input_tensor, True, "dp")


@pytest.mark.parametrize(
    "shape,expected",
    [((2, 3), (4, 3)), ((0, 2, 1), (0, 2, 1)), ((), (2,))],
)
def test_all_gather_output_shape_handles_rank_and_empty_dimensions(dispatch_setup, shape, expected):
    """Cover scalar, zero-size, and multi-dimensional all-gather outputs."""
    calls, _, _, _ = dispatch_setup
    output = c10d_functional.all_gather_into_tensor(FakeTensor(shape), 2, "dp")

    assert output.shape == expected
    assert calls[-1][0] == "all_gather_into_tensor"


@pytest.mark.parametrize(
    "shape,expected",
    [((4, 3), (2, 3)), ((0, 3), (0, 3)), ((2,), (1,))],
)
def test_reduce_scatter_shape_handles_empty_and_singleton_dimensions(dispatch_setup, shape, expected):
    """Cover normal, empty, and one-result reduce-scatter dimensions."""
    calls, _, _, _ = dispatch_setup
    output = c10d_functional.reduce_scatter_tensor(FakeTensor(shape), "sum", 2, "dp")

    assert output.shape == expected
    assert calls[-1][0] == "reduce_scatter_tensor"


@pytest.mark.parametrize("shape", [(), (3, 2)])
@pytest.mark.usefixtures("dispatch_setup")
def test_reduce_scatter_rejects_scalar_and_uneven_first_dimension(shape):
    """Reject shapes PyTorch cannot evenly partition across the group."""
    with pytest.raises(ValueError, match="at least one dimension|must be divisible"):
        c10d_functional.reduce_scatter_tensor(FakeTensor(shape), "sum", 2, "dp")


@pytest.mark.parametrize("group_size", [0, -1, True, 3])
@pytest.mark.usefixtures("dispatch_setup")
def test_group_size_validation_rejects_invalid_or_mismatched_values(group_size):
    """Reject zero, negative, boolean, and mismatched group sizes."""
    with pytest.raises((TypeError, ValueError), match="group_size"):
        c10d_functional.all_gather_into_tensor(FakeTensor((2,)), group_size, "dp")


def test_all_to_all_supports_uneven_and_empty_splits(dispatch_setup):
    """Allocate from explicit uneven split totals and retain trailing dimensions."""
    calls, _, _, _ = dispatch_setup
    input_tensor = FakeTensor((5, 2))
    output = c10d_functional.all_to_all_single(
        input_tensor, output_split_sizes=[1, 4], input_split_sizes=[2, 3], group_name="dp"
    )

    assert output.shape == (5, 2)
    assert calls[-1][2]["output_split_sizes"] == [1, 4]
    assert calls[-1][2]["input_split_sizes"] == [2, 3]


@pytest.mark.parametrize(
    "input_shape,output_splits,input_splits,error",
    [
        ((3,), None, None, "must be divisible"),
        ((2,), [1, 1], None, "both be specified"),
        ((3,), [1], [1], "contain 2 elements"),
        ((3,), [-1, 4], [1, 2], "nonnegative"),
        ((3,), [1, 1], [1, 1], "must sum"),
    ],
)
@pytest.mark.usefixtures("dispatch_setup")
def test_all_to_all_rejects_invalid_split_shapes(
    input_shape, output_splits, input_splits, error
):
    """Reject malformed split arrays before invoking the backend."""
    with pytest.raises((TypeError, ValueError), match=error):
        c10d_functional.all_to_all_single(
            FakeTensor(input_shape), output_splits, input_splits, "dp"
        )


def test_coalesced_collectives_preserve_order_and_empty_lists(dispatch_setup):
    """Return one result per input in order and treat empty input as an empty result."""
    calls, registered, _, _ = dispatch_setup
    inputs = [FakeTensor((2,)), FakeTensor((4,))]
    reduced = c10d_functional.all_reduce_coalesced(inputs, "sum", "dp")
    gathered = c10d_functional.all_gather_into_tensor_coalesced(inputs, 2, "dp")

    assert [tensor.shape for tensor in reduced] == [(2,), (4,)]
    assert [tensor.shape for tensor in gathered] == [(4,), (8,)]
    assert c10d_functional.all_reduce_coalesced([], "sum", "dp") == []
    assert c10d_functional.all_gather_into_tensor_coalesced([], 2, "dp") == []
    assert len(calls) == 4
    assert len(registered) == 4


@pytest.mark.usefixtures("dispatch_setup")
def test_wait_tensor_returns_the_input_tensor():
    """Keep the wait overload identity-preserving for completed and pending work."""
    tensor = FakeTensor((1,))
    assert c10d_functional.wait_tensor(tensor) is tensor
    with pytest.raises(TypeError, match="must be a Tensor"):
        c10d_functional.wait_tensor(object())


def test_wait_tensor_waits_once_for_registered_storage(monkeypatch):
    """Wait on the associated work once and make repeated waits idempotent."""
    monkeypatch.setattr(msadapter, "Tensor", FakeTensorWithStorage)
    tensor = FakeTensorWithStorage((2,))
    work = FakeWork()
    register_work(tensor, work)

    assert c10d_functional.wait_tensor(tensor) is tensor
    assert c10d_functional.wait_tensor(tensor) is tensor
    assert work.wait_count == 1

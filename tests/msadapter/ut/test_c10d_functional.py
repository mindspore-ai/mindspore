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

# pylint: disable=wrong-import-order

import importlib
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from mindspore import msadapter
from mindspore.mint import distributed as mint_dist
from msadapter.distributed import distributed_c10d as c10d
from msadapter.distributed.c10d.process_group import (
    get_work_registry_size,
    process_registry,
    register_work,
)
from msadapter.distributed.distributed_c10d import _get_pg_default_device
from msadapter.ops import _c10d_functional as c10d_functional


class FakeProcessGroup:
    """Process group exposing only the size query used by functional ops."""

    def __init__(self, size=2, name="dp"):
        self._size = size
        self.name = name

    def size(self):
        """Return the configured group size."""
        return self._size


class FakeWork:
    """Collective work object recording wait calls."""

    def __init__(self):
        self.wait_count = 0

    def wait(self):
        """Record one completion wait."""
        self.wait_count += 1


def make_tensor(shape, dtype=None):
    """Allocate a real CPU tensor for dispatch and work-registry tests."""
    return msadapter.empty(
        tuple(shape),
        dtype=msadapter.float32 if dtype is None else dtype,
        device="cpu",
    )


@pytest.fixture(autouse=True)
def clear_work_registry():
    """Keep the process-local work registry isolated between tests."""
    process_registry.registry.clear()
    yield
    process_registry.registry.clear()


@pytest.fixture(name="dispatch_setup")
def _dispatch_setup(monkeypatch):
    """Keep real tensors and storage while mocking communication work."""
    calls = []
    process_group = FakeProcessGroup()
    work = FakeWork()

    def record_collective(name):
        def collective(*args, **kwargs):
            calls.append((name, args, kwargs))
            return work
        return collective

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
    return calls, process_group, work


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


def test_group_resolution_does_not_bypass_registry(monkeypatch):
    """Keep the named registry authoritative even when the world map has a match."""
    group = FakeProcessGroup()

    def unresolved_group(_):
        raise RuntimeError("Could not resolve the process group")

    monkeypatch.setattr(
        c10d_functional.c10d,
        "_resolve_process_group",
        unresolved_group,
    )
    monkeypatch.setitem(
        c10d_functional.c10d._world.pg_names,  # pylint: disable=protected-access
        group,
        "legacy",
    )

    with pytest.raises(RuntimeError, match="Could not resolve"):
        c10d_functional._resolve_group("legacy")  # pylint: disable=protected-access


def test_all_reduce_preserves_input_and_registers_async_work(dispatch_setup):
    """Clone all-reduce inputs and register the returned work on real storage."""
    calls, process_group, work = dispatch_setup
    input_tensor = make_tensor((2, 3), dtype=msadapter.float16)

    output = c10d_functional.all_reduce(input_tensor, "PRODUCT", "dp")

    assert output is not input_tensor
    assert tuple(output.shape) == tuple(input_tensor.shape)
    assert output.dtype == input_tensor.dtype
    assert calls[0][0] == "all_reduce"
    assert calls[0][1][0] is output
    assert calls[0][2] == {"op": "prod", "group": process_group, "async_op": True}
    assert get_work_registry_size() == 1
    assert c10d_functional.wait_tensor(output) is output
    assert work.wait_count == 1
    assert c10d_functional.wait_tensor(output) is output
    assert work.wait_count == 1


@pytest.mark.parametrize("missing", [
    "msadapter._C._get_dispatch_mode",
    "msadapter._C._TorchDispatchModeKey.FUNCTIONAL",
    "msadapter.fx.experimental.proxy_tensor.get_proxy_mode",
])
def test_eager_all_reduce_waits_without_dispatch(dispatch_setup, monkeypatch, missing):
    """Wait exactly once if any tracing query needed for deferred waits is missing."""
    funcol = importlib.import_module("msadapter.distributed._functional_collectives")
    _, group, work = dispatch_setup
    monkeypatch.setattr("msadapter._C._get_dispatch_mode", lambda key: None, raising=False)
    monkeypatch.setattr("msadapter._C._TorchDispatchModeKey", SimpleNamespace(FUNCTIONAL=0), raising=False)
    monkeypatch.setattr("msadapter.fx.experimental.proxy_tensor.get_proxy_mode", lambda: None, raising=False)
    monkeypatch.delattr(missing)
    with patch.object(msadapter.Tensor, "_make_wrapper_subclass", create=True) as wrap:
        output = funcol.all_reduce(make_tensor((2,)), "sum", group.name)
    wrap.assert_not_called()
    assert work.wait_count == 1
    assert funcol.wait_tensor(output) is output
    assert work.wait_count == 1


def test_all_to_all_returns_native_work_for_uneven_lists():
    """Reject strided outputs before launch and return native work for uneven buffers."""
    group = c10d.ProcessGroup(c10d.PrefixStore("experts/", c10d.Store()), rank=0, size=2)
    inputs = [make_tensor((1,)), make_tensor((2,))]
    outputs = [make_tensor((1,)), make_tensor((3,))]
    with patch.object(mint_dist, "all_to_all") as exchange:
        strided = make_tensor((2, 3)).transpose(0, 1)
        with pytest.raises(ValueError, match=r"output_tensors\[1\].*contiguous"):
            c10d.all_to_all([outputs[0], strided], inputs, group=group, async_op=True)
        work = c10d.all_to_all(outputs, inputs, group=group, async_op=True)
    exchange.assert_called_once_with(outputs, inputs, group="experts", async_op=True)
    assert work is exchange.return_value
    work.wait.assert_not_called()


def test_hccl_reduction_uses_local_device(monkeypatch):
    """Use the local NPU for the default HCCL group and explicit NCCL subgroups."""
    store = c10d.Store()
    default = c10d.ProcessGroup(c10d.PrefixStore("world/", store), rank=0, size=2)
    world = SimpleNamespace(default_pg=default, pg_map={default: ("hccl", store)}, group_count=1,
                            pg_names={}, pg_group_ranks={}, tags_to_pg={}, pg_to_tag={})
    monkeypatch.setattr(c10d, "_world", world)
    with patch.object(c10d, "create_group"), patch.object(c10d, "_register_process_group"), \
            patch.object(msadapter.npu, "current_device", return_value=4):
        subgroup = c10d.new_group(ranks=[0], backend="nccl")
        assert c10d.get_backend(subgroup) == "hccl"
        assert _get_pg_default_device() == msadapter.device("npu:4")
        assert _get_pg_default_device(subgroup) == msadapter.device("npu:4")


def test_broadcast_validates_source_and_returns_a_clone(dispatch_setup):
    """Validate scalar source ranks and leave caller-owned tensor data intact."""
    calls, process_group, _ = dispatch_setup
    input_tensor = make_tensor((4,))
    output = c10d_functional.broadcast(input_tensor, 0, "dp")

    assert output is not input_tensor
    assert calls[0][2] == {"group_src": 0, "group": process_group, "async_op": True}
    with pytest.raises(TypeError, match="src must be an integer"):
        c10d_functional.broadcast(input_tensor, True, "dp")


def test_broadcast_passes_group_local_source_to_non_default_group(monkeypatch):
    """Interpret the functional source rank relative to a non-default group."""
    calls = []
    process_group = FakeProcessGroup(size=2, name="dp_subgroup")
    work = FakeWork()

    def record_broadcast(*args, **kwargs):
        calls.append((args, kwargs))
        return work

    monkeypatch.setattr(
        c10d_functional.c10d,
        "_resolve_process_group",
        lambda _: process_group,
    )
    monkeypatch.setattr(c10d_functional.c10d, "broadcast", record_broadcast)
    input_tensor = make_tensor((4,))

    output = c10d_functional.broadcast(input_tensor, 1, "dp_subgroup")

    assert output is not input_tensor
    assert calls == [((output,), {"group_src": 1, "group": process_group, "async_op": True})]
    assert c10d_functional.wait_tensor(output) is output
    assert work.wait_count == 1


@pytest.mark.parametrize(
    "shape,expected",
    [((2, 3), (4, 3)), ((0, 2, 1), (0, 2, 1)), ((), (2,))],
)
def test_all_gather_output_shape_handles_rank_and_empty_dimensions(dispatch_setup, shape, expected):
    """Cover scalar, zero-size, and multi-dimensional all-gather outputs."""
    calls, _, _ = dispatch_setup
    output = c10d_functional.all_gather_into_tensor(make_tensor(shape), 2, "dp")

    assert tuple(output.shape) == expected
    assert calls[-1][0] == "all_gather_into_tensor"


@pytest.mark.parametrize(
    "shape,expected",
    [((4, 3), (2, 3)), ((0, 3), (0, 3)), ((2,), (1,))],
)
def test_reduce_scatter_shape_handles_empty_and_singleton_dimensions(dispatch_setup, shape, expected):
    """Cover normal, empty, and one-result reduce-scatter dimensions."""
    calls, _, _ = dispatch_setup
    output = c10d_functional.reduce_scatter_tensor(make_tensor(shape), "sum", 2, "dp")

    assert tuple(output.shape) == expected
    assert calls[-1][0] == "reduce_scatter_tensor"


@pytest.mark.parametrize("shape", [(), (3, 2)])
@pytest.mark.usefixtures("dispatch_setup")
def test_reduce_scatter_rejects_scalar_and_uneven_first_dimension(shape):
    """Reject shapes PyTorch cannot evenly partition across the group."""
    with pytest.raises(ValueError, match="at least one dimension|must be divisible"):
        c10d_functional.reduce_scatter_tensor(make_tensor(shape), "sum", 2, "dp")


@pytest.mark.parametrize("group_size", [0, -1, True, 3])
@pytest.mark.usefixtures("dispatch_setup")
def test_group_size_validation_rejects_invalid_or_mismatched_values(group_size):
    """Reject zero, negative, boolean, and mismatched group sizes."""
    with pytest.raises((TypeError, ValueError), match="group_size"):
        c10d_functional.all_gather_into_tensor(make_tensor((2,)), group_size, "dp")


def test_all_to_all_supports_uneven_and_empty_splits(dispatch_setup):
    """Allocate from explicit uneven split totals and retain trailing dimensions."""
    calls, _, _ = dispatch_setup
    input_tensor = make_tensor((5, 2))
    output = c10d_functional.all_to_all_single(
        input=input_tensor,
        output_split_sizes=[1, 4],
        input_split_sizes=[2, 3],
        group_name="dp",
    )

    assert tuple(output.shape) == (5, 2)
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
            make_tensor(input_shape), output_splits, input_splits, "dp"
        )


def test_coalesced_collectives_preserve_order_and_empty_lists(dispatch_setup):
    """Return one result per input in order and treat empty input as an empty result."""
    calls, _, work = dispatch_setup
    inputs = [make_tensor((2,)), make_tensor((4,))]
    reduced = c10d_functional.all_reduce_coalesced(inputs, "sum", "dp")
    gathered = c10d_functional.all_gather_into_tensor_coalesced(inputs, 2, "dp")

    assert [tuple(tensor.shape) for tensor in reduced] == [(2,), (4,)]
    assert [tuple(tensor.shape) for tensor in gathered] == [(4,), (8,)]
    assert c10d_functional.all_reduce_coalesced([], "sum", "dp") == []
    assert c10d_functional.all_gather_into_tensor_coalesced([], 2, "dp") == []
    assert len(calls) == 4
    assert get_work_registry_size() == 4
    for tensor in reduced + gathered:
        assert c10d_functional.wait_tensor(tensor) is tensor
    assert work.wait_count == 4


@pytest.mark.parametrize(
    "bad_shape,error",
    [((), "at least one dimension"), ((3,), "must be divisible")],
)
def test_reduce_scatter_coalesced_validates_before_dispatch(dispatch_setup, bad_shape, error):
    """Validate every coalesced input before launching any asynchronous work."""
    calls, _, _ = dispatch_setup
    with pytest.raises(ValueError, match=error):
        c10d_functional.reduce_scatter_tensor_coalesced(
            [make_tensor((4,)), make_tensor(bad_shape)], "sum", 2, "dp"
        )
    assert calls == []
    assert get_work_registry_size() == 0


@pytest.mark.usefixtures("dispatch_setup")
def test_wait_tensor_returns_the_input_tensor():
    """Keep the wait overload identity-preserving for completed and pending work."""
    tensor = make_tensor((1,))
    assert c10d_functional.wait_tensor(tensor) is tensor
    with pytest.raises(TypeError, match="must be a Tensor"):
        c10d_functional.wait_tensor(object())


def test_wait_tensor_waits_once_for_registered_real_storage():
    """Wait on the associated work once and make repeated waits idempotent."""
    tensor = make_tensor((2,))
    work = FakeWork()
    register_work(tensor, work)

    assert c10d_functional.wait_tensor(tensor) is tensor
    assert c10d_functional.wait_tensor(tensor) is tensor
    assert work.wait_count == 1
    assert get_work_registry_size() == 0


def test_wait_tensor_waits_view_sharing_real_storage():
    """Resolve registered work through a view whose storage points at the same memory."""
    tensor = make_tensor((2, 2))
    view = tensor.reshape((4,))
    work = FakeWork()
    assert view.storage().data_ptr() == tensor.storage().data_ptr()
    register_work(tensor, work)

    assert c10d_functional.wait_tensor(view) is view
    assert work.wait_count == 1
    assert get_work_registry_size() == 0


@pytest.mark.parametrize("dim, expected_shape", [(0, (4, 3)), (1, (2, 6))])
def test_functional_all_gather_waits_before_using_output(dispatch_setup, monkeypatch, dim, expected_shape):
    """Finish pending work before returning or reshaping the gathered tensor without a wrapper subclass."""
    funcol = importlib.import_module("msadapter.distributed._functional_collectives")
    calls, group, work = dispatch_setup
    monkeypatch.setattr(funcol.c10d, "_get_group_size_by_name", lambda name: group.size())
    original_chunk = msadapter.chunk

    def checked_chunk(*args, **kwargs):
        assert work.wait_count == 1
        return original_chunk(*args, **kwargs)

    monkeypatch.setattr(msadapter, "chunk", checked_chunk)
    output = funcol.all_gather_tensor(make_tensor((2, 3)), dim, group.name)
    assert tuple(output.shape) == expected_shape
    assert len(calls) == 1
    assert calls[0][0] == "all_gather_into_tensor"
    assert work.wait_count == 1
    assert funcol.wait_tensor(output) is output
    assert work.wait_count == 1
    assert get_work_registry_size() == 0


def test_functional_collective_wait_error_is_not_silenced(dispatch_setup, monkeypatch):
    """A failed collective must not return an unreadable tensor."""
    funcol = importlib.import_module("msadapter.distributed._functional_collectives")
    _, group, work = dispatch_setup
    monkeypatch.setattr(funcol.c10d, "_get_group_size_by_name", lambda name: group.size())

    def fail_wait():
        raise RuntimeError("collective failed")

    monkeypatch.setattr(work, "wait", fail_wait)
    with pytest.raises(RuntimeError, match="collective failed"):
        funcol.all_gather_tensor(make_tensor((2, 3)), 1, group.name)

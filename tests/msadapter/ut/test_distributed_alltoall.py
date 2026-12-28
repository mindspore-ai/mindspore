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
"""Contract tests for ``ProcessGroup.alltoall`` and c10d default-device helpers."""

# Import order intentionally installs the MSAdapter Torch proxy first.
# pylint: disable=wrong-import-order,protected-access

from datetime import timedelta
from unittest.mock import patch
import warnings

import pytest

from mindspore import msadapter as msa
from msadapter.distributed import distributed_c10d
from msadapter.distributed.c10d import types as c10d_types
from msadapter.distributed.c10d.process_group import ProcessGroup


def _new_pg(size=2, name="pg0"):
    pg = ProcessGroup.__new__(ProcessGroup)
    pg._name = name
    pg._rank = 0
    pg._size = size
    pg.device_types = set()
    pg.device_type_to_backend = {}
    pg.backend_type_to_backend = {}
    return pg


class _FakeWork:
    def __init__(self, result=None):
        self.result = result
        self.wait_calls = []

    def wait(self, *args, **kwargs):
        self.wait_calls.append((args, kwargs))
        return self.result


class _RecordingGroup(ProcessGroup):
    """ProcessGroup stub recording public all_to_all options."""

    def __init__(self, work):
        self._work = work
        self.calls = []

    def alltoall(self, output_tensors, input_tensors, opts):
        self.calls.append((output_tensors, input_tensors, opts))
        return self._work


def _fake_alltoall_op(recorded, fill_value=None):
    """Create a fake low-level all-to-all op that records arguments and fills outputs."""
    def _op(output_tensors, send_flatten, group_name, send_numels, recv_numels, size, async_op):
        recorded.append({
            "output_tensors": list(output_tensors),
            "send_flatten": send_flatten,
            "group_name": group_name,
            "send_numels": send_numels,
            "recv_numels": recv_numels,
            "size": size,
            "async_op": async_op,
        })
        if fill_value is not None:
            for output in output_tensors:
                output.fill_(fill_value)
        return None, _FakeWork(result="work-result")

    return _op


def test_all_to_all_options_defaults():
    """
    Feature: AllToAllOptions public defaults.
    Description: Construct options and inspect timeout/asyncOp attributes.
    Expectation: asyncOp defaults to True and timeout matches the unset sentinel.
    """
    opts = c10d_types.AllToAllOptions()
    assert opts.asyncOp is True
    assert opts.timeout == timedelta(milliseconds=-1)


def test_process_group_alltoall_forwards_tensors_and_options():
    """
    Feature: ProcessGroup.alltoall forwarding.
    Description: Call alltoall with uneven shape lists and explicit/omitted options.
    Expectation: Inputs are flattened in order and op metadata/async flag are forwarded.
    """
    pg = _new_pg(size=2, name="group-a")
    inputs = [msa.tensor([1, 2], dtype=msa.int64), msa.tensor([3, 4, 5], dtype=msa.int64)]
    outputs = [msa.tensor([0, 0], dtype=msa.int64), msa.tensor([0, 0, 0], dtype=msa.int64)]
    recorded = []
    with patch("msadapter.distributed.c10d.process_group.dist_comm_all_to_all_v_op",
               side_effect=_fake_alltoall_op(recorded)):
        handle = pg.alltoall(outputs, inputs)
        assert isinstance(handle, _FakeWork)
        assert len(recorded) == 1
        info = recorded[0]
        assert info["send_flatten"].tolist() == [1, 2, 3, 4, 5]
        assert info["send_numels"] == [2, 3]
        assert info["recv_numels"] == [2, 3]
        assert info["group_name"] == "group-a"
        assert info["size"] == 2
        assert info["async_op"] is True
        assert info["output_tensors"][0] is outputs[0]
        assert info["output_tensors"][1] is outputs[1]

        opts = c10d_types.AllToAllOptions()
        opts.asyncOp = False
        info2 = None
        with patch("msadapter.distributed.c10d.process_group.dist_comm_all_to_all_v_op",
                   side_effect=_fake_alltoall_op(recorded)):
            pg.alltoall(tuple(outputs), tuple(inputs), opts)
            info2 = recorded[-1]
        assert info2["async_op"] is False
    with pytest.raises(TypeError, match="AllToAllOptions"):
        pg.alltoall(outputs, inputs, None)
    with pytest.raises(TypeError, match="AllToAllOptions"):
        pg.alltoall(outputs, inputs, object())


def test_process_group_alltoall_copyback_for_noncontiguous_output():
    """
    Feature: Non-contiguous output support.
    Description: Pass a non-contiguous output tensor and wait on the returned work handle.
    Expectation: The op receives a contiguous temporary and waiting copies data back into output.
    """
    pg = _new_pg(size=1)
    base = msa.tensor([[0.0, 0.0], [0.0, 0.0]])
    noncontiguous = base.t()
    assert not noncontiguous.is_contiguous()
    outputs = [noncontiguous]
    inputs = [msa.tensor([[1.0, 2.0], [3.0, 4.0]]).t()]
    recorded = []
    with patch("msadapter.distributed.c10d.process_group.dist_comm_all_to_all_v_op",
               side_effect=_fake_alltoall_op(recorded, fill_value=7.0)):
        handle = pg.alltoall(outputs, inputs)
    assert len(recorded) == 1
    op_output = recorded[0]["output_tensors"][0]
    assert op_output is not noncontiguous
    assert op_output.is_contiguous()
    assert handle.wait() == "work-result"
    assert noncontiguous.tolist() == [[7.0, 7.0], [7.0, 7.0]]
    assert base.t().tolist() == [[7.0, 7.0], [7.0, 7.0]]
    assert handle.wait() == "work-result"
    assert handle._handle.wait_calls == [((), {}), ((), {})]


def test_process_group_alltoall_sync_copyback_and_graph_registration():
    """
    Feature: Sync non-contiguous copyback and in-flight graph registration.
    Description: Call alltoall with asyncOp=False and with graph-input registration enabled.
    Expectation: Sync output updates before return and original outputs register with returned work.
    """
    pg = _new_pg(size=1)
    base = msa.tensor([[0.0, 0.0], [0.0, 0.0]])
    noncontiguous = base.t()
    inputs = [msa.tensor([[1.0, 2.0], [3.0, 4.0]]).t()]
    recorded = []
    opts = c10d_types.AllToAllOptions()
    opts.asyncOp = False
    with patch("msadapter.distributed.c10d.process_group.dist_comm_all_to_all_v_op",
               side_effect=_fake_alltoall_op(recorded, fill_value=4.0)):
        handle = pg.alltoall([noncontiguous], inputs, opts)
    assert isinstance(handle, _FakeWork)
    assert len(handle.wait_calls) == 1
    assert noncontiguous.tolist() == [[4.0, 4.0], [4.0, 4.0]]

    pg2 = _new_pg(size=2)
    outputs = [msa.tensor([0, 0], dtype=msa.int64), msa.tensor([0, 0], dtype=msa.int64)]
    inputs2 = [msa.tensor([1, 2], dtype=msa.int64), msa.tensor([3, 4], dtype=msa.int64)]
    registered = []
    with patch("msadapter.distributed.c10d.process_group.dist_comm_all_to_all_v_op",
               side_effect=_fake_alltoall_op([])), \
            patch("msadapter.distributed.c10d.process_group.allow_inflight_collective_as_graph_input",
                  return_value=True), \
            patch("msadapter.distributed.c10d.process_group.register_work",
                  side_effect=lambda tensor, work: registered.append((tensor, work))):
        work = pg2.alltoall(outputs, inputs2)
    assert [(tensor is output, registered_work is work) for (tensor, registered_work), output in
            zip(registered, outputs)] == [(True, True), (True, True)]
    assert len(registered) == 2


def test_process_group_alltoall_validation():
    """
    Feature: ProcessGroup.alltoall argument validation.
    Description: Pass invalid container, element, length, dtype and device arguments.
    Expectation: PyTorch-compatible TypeError/ValueError messages are raised before dispatch.
    """
    pg = _new_pg(size=2)
    t = msa.tensor([1, 2], dtype=msa.int64)
    opts = c10d_types.AllToAllOptions()
    with pytest.raises(TypeError, match="Sequence"):
        pg.alltoall(t, [t, t], opts)
    with pytest.raises(TypeError, match="Sequence"):
        pg.alltoall([t, 1], [t, t], opts)
    with pytest.raises(RuntimeError, match="output tensor list size"):
        pg.alltoall([t], [t, t], opts)
    with pytest.raises(RuntimeError, match="input tensor list size"):
        pg.alltoall([t, t], [t], opts)
    with pytest.raises(RuntimeError, match="different dtypes"):
        pg.alltoall([t, t], [t, msa.tensor([1.0, 2.0])], opts)
    with pytest.raises(RuntimeError, match="different dtypes"):
        pg.alltoall([t, msa.tensor([1.0, 2.0])], [t, t], opts)
    with pytest.raises(RuntimeError, match="same type"):
        pg.alltoall([t, t], [msa.tensor([1.0, 2.0]), msa.tensor([1.0, 2.0])], opts)
    with pytest.raises(RuntimeError, match="same device"):
        pg.alltoall([t, t], [t, msa.tensor([1, 2], dtype=msa.int64, device="meta")], opts)
    empty_pg = _new_pg(size=0)
    with pytest.raises(RuntimeError, match="must not be empty"):
        empty_pg.alltoall([], [], opts)


def test_get_pg_default_device_selection_and_warnings():
    """
    Feature: ``_get_pg_default_device`` selection rules.
    Description: Query single-device, empty, multi-device and non-ProcessGroup inputs.
    Expectation: Selection follows PyTorch and emits the expected deprecation/conflict warnings.
    """
    single = ProcessGroup.__new__(ProcessGroup)
    single.device_types = {msa.device("npu:1")}
    with pytest.warns(UserWarning, match="_get_pg_default_device"):
        device = distributed_c10d._get_pg_default_device(single)
    assert str(device) == "npu:1"

    empty = ProcessGroup.__new__(ProcessGroup)
    empty.device_types = set()
    with pytest.warns(UserWarning, match="_get_pg_default_device"):
        with pytest.raises(RuntimeError, match="Default device not found"):
            distributed_c10d._get_pg_default_device(empty)

    multi = ProcessGroup.__new__(ProcessGroup)
    multi.get_device_types = lambda: [msa.device("npu"), msa.device("cpu")]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        selected = distributed_c10d._get_pg_default_device(multi)
    assert str(selected) == "cpu"
    messages = [str(item.message) for item in caught]
    assert any("will be deprecated" in mem for mem in messages)
    assert any("Multiple backends" in mem and "cpu" in mem for mem in messages)

    multi_no_cpu = ProcessGroup.__new__(ProcessGroup)
    multi_no_cpu.get_device_types = lambda: [msa.device("npu:0"), msa.device("npu:1")]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        selected = distributed_c10d._get_pg_default_device(multi_no_cpu)
    assert str(selected) == "npu:0"
    assert any("Multiple backends" in str(item.message) for item in caught)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        backend_device = distributed_c10d._get_pg_default_device(object())
    assert str(backend_device) == "cpu"
    assert any(issubclass(item.category, FutureWarning) for item in caught)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with patch("msadapter.distributed.distributed_c10d._get_default_group", return_value=single):
            selected = distributed_c10d._get_pg_default_device()
    assert str(selected) == "npu:1"
    assert any("will be deprecated" in str(item.message) for item in caught)


def test_public_all_to_all_option_and_sync_behavior():
    """
    Feature: Public ``all_to_all`` async option and wait behavior.
    Description: Invoke public all_to_all with async_op True/False using a recording group.
    Expectation: ``opts.asyncOp`` is set and sync calls wait while async returns the work handle.
    """
    work = _FakeWork(result=None)
    group = _RecordingGroup(work)
    outputs = [msa.tensor([0, 0]), msa.tensor([0, 0])]
    inputs = [msa.tensor([1, 2]), msa.tensor([3, 4])]
    with patch.object(distributed_c10d, "_rank_not_in_group", return_value=False):
        returned = distributed_c10d.all_to_all(outputs, inputs, group=group, async_op=True)
    assert returned is work
    assert group.calls[-1][2].asyncOp is True
    assert not work.wait_calls

    with patch.object(distributed_c10d, "_rank_not_in_group", return_value=False):
        returned = distributed_c10d.all_to_all(outputs, inputs, group=group, async_op=False)
    assert returned is None
    assert group.calls[-1][2].asyncOp is False
    assert len(work.wait_calls) == 1
    none_group = _RecordingGroup(None)
    with patch.object(distributed_c10d, "_rank_not_in_group", return_value=False):
        assert distributed_c10d.all_to_all(outputs, inputs, group=none_group, async_op=False) is None


def test_distributed_imports_expose_new_api():
    """
    Feature: Public import compatibility.
    Description: Resolve ProcessGroup and AllToAllOptions through public distributed namespace.
    Expectation: The new methods/attributes are visible on the exported classes.
    """
    assert hasattr(msa.distributed, "ProcessGroup")
    assert msa.distributed.ProcessGroup is ProcessGroup
    assert hasattr(ProcessGroup, "alltoall")
    assert msa.distributed.AllToAllOptions is c10d_types.AllToAllOptions
    assert hasattr(distributed_c10d, "_get_pg_default_device")

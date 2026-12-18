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
"""Object collective placement contracts without CPU tensor operations or communication."""
# Internal serialization and group helpers are the contracts under test.
# pylint: disable=protected-access

from unittest.mock import MagicMock, call, patch

import pytest
from mindspore import msadapter as msa
from mindspore.msadapter.distributed import distributed_c10d as c10d


class _Size(int):
    """Represent gathered sizes without executing any tensor operation."""

    def unsqueeze(self, dim):
        """Keep the mock scalar when its size view is requested."""
        assert dim == 0
        return self

    def item(self):
        """Expose the host integer used by the allocation code."""
        return int(self)


@pytest.mark.parametrize('device', [None, 'cpu', 'npu:4'])
def test_object_serialization_device(device):
    """
    Feature: Object serialization placement.
    Description: Serialize an object with an explicit device or the legacy None argument using mocks.
    Expectation: Both bytes and length move to the selected device; None preserves existing behavior.
    """
    data, size = MagicMock(), MagicMock()
    data.numel.return_value = 7
    with patch.object(msa, 'Tensor', side_effect=[data, size]) as factory:
        result = c10d._object_to_tensor({'value': 1}, device, None)
    assert factory.call_args_list[1] == call([7], dtype=msa.int32)
    if device is None:
        data.to.assert_not_called()
        size.to.assert_not_called()
        assert result == (data, size)
    else:
        data.to.assert_called_once_with(device)
        size.to.assert_called_once_with(device)
        assert result == (data.to.return_value, size.to.return_value)


@pytest.mark.parametrize('device_types,expected', [(['npu'], 'npu'), (['cpu'], 'cpu'),
                                                 (['npu', 'cpu'], 'cpu'), ([], 'cpu')])
def test_object_collective_backend_selection(device_types, expected):
    """
    Feature: Backend-dependent object communication device.
    Description: Use mocked process groups with NPU, CPU, mixed or uninitialized backends.
    Expectation: The existing selector chooses the supported device and prefers CPU for mixed groups.
    """
    group = MagicMock(spec=c10d.ProcessGroup)
    group._device_types = [msa.device(device) for device in device_types]
    assert c10d._get_object_coll_device(group) == expected


@pytest.mark.parametrize('device', ['cpu', 'npu:4'])
@pytest.mark.parametrize('padding_size', [0, 3])
def test_all_gather_object_buffer_placement(device, padding_size):
    """
    Feature: Consistent object collective buffers.
    Description: Mock equal or unequal object lengths on CPU and NPU backend selections.
    Expectation: Serialization, size buffers, optional padding and byte outputs use the selected device.
    """
    group = MagicMock()
    data, size, sizes, padding, output = [MagicMock() for _ in range(5)]
    data.shape, data.dtype = (3,), msa.uint8
    sizes.__getitem__.side_effect = [_Size(3), _Size(3 + padding_size)]
    gathered = [None, None]
    with patch.multiple(c10d, _rank_not_in_group=MagicMock(return_value=False),
                        _get_object_coll_device=MagicMock(return_value=device),
                        _object_to_tensor=MagicMock(return_value=(data, size)),
                        get_world_size=MagicMock(return_value=2), all_gather=MagicMock(),
                        _tensor_to_object=MagicMock(side_effect=['first', 'second'])), \
            patch.object(msa, 'zeros', side_effect=[sizes, padding]) as zeros, \
            patch.object(msa, 'concat', return_value=data) as concat, \
            patch.object(msa, 'empty', return_value=output) as empty:
        assert c10d.all_gather_object(gathered, {'input': True}, group) is None
        c10d._object_to_tensor.assert_called_once_with({'input': True}, device, group)
        assert c10d.all_gather.call_count == 2
        assert c10d.all_gather.call_args_list[0] == call([3, 3 + padding_size], size, group=group)
        assert zeros.call_args_list[0] == call(2, dtype=msa.int32, device=device)
        if padding_size:
            assert zeros.call_args_list[1] == call(padding_size, dtype=msa.uint8, device=device)
            concat.assert_called_once_with([data, padding])
        else:
            assert zeros.call_count == 1
            concat.assert_not_called()
        empty.assert_called_once_with((3 + padding_size) * 2, dtype=msa.uint8, device=device)
    assert gathered == ['first', 'second']


def test_all_gather_object_nonmember():
    """
    Feature: Nonmember object collective behavior.
    Description: Call all_gather_object from a rank outside the group.
    Expectation: The output remains untouched and no serialization or collective is executed.
    """
    output = ['unchanged']
    with patch.object(c10d, '_rank_not_in_group', return_value=True), \
            patch.object(c10d, '_warn_not_in_group'), \
            patch.object(c10d, '_object_to_tensor') as serialize, \
            patch.object(c10d, 'all_gather') as gather:
        assert c10d.all_gather_object(output, None, MagicMock()) is None
        serialize.assert_not_called()
        gather.assert_not_called()
    assert output == ['unchanged']


@pytest.mark.parametrize('device', ['cpu', 'npu:4'])
def test_recv_object_list_buffer_contract(device):
    """
    Feature: Object point-to-point buffer compatibility.
    Description: Receive mocked serialized objects on the selected communication device.
    Expectation: Size and byte buffers match the serializer's int32 and uint8 wire types.
    """
    sizes, data = MagicMock(), MagicMock()
    sizes.__iter__.return_value = iter([_Size(3), _Size(4)])
    objects = [None, None]
    with patch.multiple(c10d, _rank_not_in_group=MagicMock(return_value=False),
                        _get_object_coll_device=MagicMock(return_value=device),
                        recv=MagicMock(return_value=1),
                        _tensor_to_object=MagicMock(side_effect=['first', 'second'])), \
            patch.object(msa, 'empty', side_effect=[sizes, data]) as empty, \
            patch.object(msa, 'sum') as total:
        total.return_value.item.return_value = 7
        assert c10d.recv_object_list(objects, src=1) == 1
        assert empty.call_args_list == [call(2, dtype=msa.int32, device=device),
                                       call(7, dtype=msa.uint8, device=device)]
        assert c10d.recv.call_args_list == [call(sizes, src=1, group=None, group_src=None),
                                          call(data, src=1, group=None, group_src=None)]
    assert objects == ['first', 'second']

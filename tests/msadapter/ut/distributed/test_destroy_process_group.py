"""Check Adapter state transitions without initializing a communication backend."""
from unittest.mock import Mock

import pytest
from mindspore.msadapter.distributed import distributed_c10d as c10d
from mindspore.msadapter.distributed.distributed_c10d import _World
from tests.mark_utils import arg_mark


@pytest.fixture(name='initialized_group')
def setup_initialized_group(monkeypatch):
    """Isolate the world instance and the module-level maps backing its properties."""
    world = _World()
    monkeypatch.setattr(c10d, '_world', world)
    monkeypatch.setattr(c10d, '_group_count', 2)
    default = Mock(spec=c10d.ProcessGroup)
    default.name.return_value = c10d.GlobalComm.WORLD_COMM_GROUP
    world.default_pg = default
    for field in ('_pg_map', '_pg_names', '_pg_group_ranks', '_pg_backend_config', '_pg_to_tag', '_tags_to_pg'):
        monkeypatch.setattr(c10d, field, {default: 'registered'})
    world.pg_coalesce_state[default] = []
    caches = (world.pg_map, world.pg_names, world.pg_group_ranks, world.pg_backend_config,
              world.pg_to_tag, world.tags_to_pg, world.pg_coalesce_state)
    native = Mock()
    monkeypatch.setattr(c10d.mindspore.mint.distributed, 'destroy_process_group', native)
    assert c10d.is_initialized()
    return default, caches, native


@pytest.mark.parametrize('argument', ['implicit', 'name', 'object'])
@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
def test_destroy_default_group(initialized_group, argument):
    """
    Feature: Default process group destruction.
    Description: Destroy the default group implicitly, by name, or by process group object.
    Expectation: WORLD, cached registrations and the group count are reset after native destruction.
    """
    default, caches, native = initialized_group
    if argument == 'implicit':
        c10d.destroy_process_group()
    else:
        c10d.destroy_process_group(default if argument == 'object' else default.name())
    native.assert_called_once_with(None if argument == 'implicit' else default.name())
    assert not c10d.is_initialized()
    assert c10d.GroupMember.WORLD is None
    assert not any(caches)
    assert c10d.get_pg_count() == 0


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
def test_destroy_subgroup_preserves_world(initialized_group):
    """
    Feature: Subgroup destruction.
    Description: Destroy a subgroup while the default process group is initialized.
    Expectation: The default group, its registrations and the group count are preserved.
    """
    default, caches, native = initialized_group
    subgroup = Mock(spec=c10d.ProcessGroup)
    subgroup.name.return_value = 'subgroup'
    c10d.destroy_process_group(subgroup)
    native.assert_called_once_with('subgroup')
    assert c10d.GroupMember.WORLD is default
    assert all(default in cache for cache in caches)
    assert c10d.get_pg_count() == 2


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
def test_failed_destroy_preserves_world(initialized_group):
    """
    Feature: Default process group destruction failure.
    Description: Simulate a native error when destroying the default group.
    Expectation: The error propagates and the default group, registrations and count are preserved.
    """
    default, caches, native = initialized_group
    native.side_effect = RuntimeError('native failure')
    with pytest.raises(RuntimeError, match='native failure'):
        c10d.destroy_process_group()
    assert c10d.GroupMember.WORLD is default
    assert all(default in cache for cache in caches)
    assert c10d.get_pg_count() == 2

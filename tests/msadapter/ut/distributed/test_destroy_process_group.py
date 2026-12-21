"""Check Adapter state transitions without initializing a communication backend."""
from unittest.mock import Mock

import pytest
from mindspore.msadapter.distributed import distributed_c10d as c10d
from mindspore.msadapter.distributed.distributed_c10d import _World, _find_pg_by_ranks_and_tag
from tests.mark_utils import arg_mark


def _register_group(world, name, ranks, tag=None):
    """Model per-group caches and the generated and user tag registration paths."""
    process_group = Mock(spec=c10d.ProcessGroup)
    process_group.name.return_value = name
    process_group.size.return_value = len(ranks)
    world.pg_map[process_group] = ('hccl', None)
    world.pg_names[process_group] = name
    world.pg_group_ranks[process_group] = {rank: index for index, rank in enumerate(ranks)}
    world.pg_backend_config[process_group] = 'hccl'
    world.pg_coalesce_state[process_group] = []
    if tag is None:
        tag = f'ptd:{name}'
        world.tags_to_pg.setdefault('', []).append(process_group)
    world.pg_to_tag[process_group] = tag
    world.tags_to_pg.setdefault(tag, []).append(process_group)
    return process_group


def _group_caches(world):
    """Return the maps keyed by process group, excluding the reverse tag index."""
    return (world.pg_map, world.pg_names, world.pg_group_ranks, world.pg_backend_config,
            world.pg_to_tag, world.pg_coalesce_state)


@pytest.fixture(name='initialized_group')
def setup_initialized_group(monkeypatch):
    """Isolate the world instance and the module-level maps backing its properties."""
    world = _World()
    monkeypatch.setattr(c10d, '_world', world)
    monkeypatch.setattr(c10d, '_group_count', 2)
    for field in ('_pg_map', '_pg_names', '_pg_group_ranks', '_pg_backend_config', '_pg_to_tag', '_tags_to_pg'):
        monkeypatch.setattr(c10d, field, {})
    world.default_pg = _register_group(world, c10d.GlobalComm.WORLD_COMM_GROUP, [0, 1])
    native = Mock()
    monkeypatch.setattr(c10d.mindspore.mint.distributed, 'destroy_process_group', native)
    assert c10d.is_initialized()
    return world, native


@pytest.mark.parametrize('argument', ['implicit', 'name', 'object'])
@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
def test_destroy_default_group(initialized_group, argument):
    """
    Feature: Default process group destruction.
    Description: Destroy the default group implicitly, by name, or by process group object.
    Expectation: WORLD, cached registrations and the group count are reset after native destruction.
    """
    world, native = initialized_group
    default = world.default_pg
    if argument == 'implicit':
        c10d.destroy_process_group()
    else:
        c10d.destroy_process_group(default if argument == 'object' else default.name())
    native.assert_called_once_with(None if argument == 'implicit' else default.name())
    assert not c10d.is_initialized()
    assert c10d.GroupMember.WORLD is None
    assert not any(_group_caches(world))
    assert not world.tags_to_pg
    assert c10d.get_pg_count() == 0


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
def test_destroy_stale_default_group(initialized_group):
    """
    Feature: Default process group reinitialization.
    Description: Register a new default group under the previous name and destroy the old handle.
    Expectation: Reject the stale handle before native destruction and leave the new group intact.
    """
    world, native = initialized_group
    previous = world.default_pg
    c10d.destroy_process_group(previous)
    native.reset_mock()
    current = _register_group(world, previous.name(), [0, 1])
    world.default_pg = current
    with pytest.raises(ValueError, match='Invalid process group'):
        c10d.destroy_process_group(previous)
    native.assert_not_called()
    assert c10d.GroupMember.WORLD is current
    assert all(current in cache for cache in _group_caches(world))
    assert _find_pg_by_ranks_and_tag('', [0, 1]) is current


@pytest.mark.parametrize('by_name', [False, True])
@pytest.mark.parametrize('tag', [None, 'user:shared'])
@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
def test_destroy_subgroup_preserves_world(initialized_group, by_name, tag):
    """
    Feature: Subgroup destruction.
    Description: Destroy a subgroup by name or object with a generated or shared tag.
    Expectation: Only the destroyed group disappears from the caches and rank/tag lookup.
    """
    world, native = initialized_group
    default = world.default_pg
    subgroup = _register_group(world, 'subgroup', [0], tag)
    other = _register_group(world, 'other', [1], tag)
    assert _find_pg_by_ranks_and_tag(tag or '', [0]) is subgroup
    c10d.destroy_process_group(subgroup.name() if by_name else subgroup)
    native.assert_called_once_with('subgroup')
    assert c10d.GroupMember.WORLD is default
    assert all(set(cache) == {default, other} for cache in _group_caches(world))
    assert _find_pg_by_ranks_and_tag(tag or '', [0]) is None
    assert _find_pg_by_ranks_and_tag(tag or '', [1]) is other
    assert 'ptd:subgroup' not in world.tags_to_pg
    assert _find_pg_by_ranks_and_tag('', [0, 1]) is default
    assert c10d.get_pg_count() == 2
    with pytest.raises(ValueError, match='Invalid process group'):
        c10d.destroy_process_group(subgroup)
    native.assert_called_once_with('subgroup')


@pytest.mark.parametrize('is_subgroup', [False, True])
@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
def test_failed_destroy_preserves_world(initialized_group, is_subgroup):
    """
    Feature: Default process group destruction failure.
    Description: Simulate a native error when destroying the default group or a subgroup.
    Expectation: The error propagates and both groups, their registrations and count are preserved.
    """
    world, native = initialized_group
    default = world.default_pg
    subgroup = _register_group(world, 'subgroup', [0])
    native.side_effect = RuntimeError('native failure')
    with pytest.raises(RuntimeError, match='native failure'):
        c10d.destroy_process_group(subgroup if is_subgroup else None)
    native.assert_called_once_with('subgroup' if is_subgroup else None)
    assert c10d.GroupMember.WORLD is default
    assert all(set(cache) == {default, subgroup} for cache in _group_caches(world))
    assert _find_pg_by_ranks_and_tag('', [0]) is subgroup
    assert _find_pg_by_ranks_and_tag('', [0, 1]) is default
    assert c10d.get_pg_count() == 2

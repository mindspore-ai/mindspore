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
"""Tests for named distributed process-group registration."""

# These tests intentionally exercise private native-boundary helpers.
# pylint: disable=protected-access,unused-import,wrong-import-order

import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from unittest.mock import Mock

import pytest

from mindspore import msadapter
from msadapter.distributed import _functional_collectives
from msadapter.distributed import distributed_c10d as c10d
from msadapter.distributed.c10d import FileStore, PrefixStore


@pytest.fixture(autouse=True)
def clear_process_group_names():
    """Keep the process-local name registry isolated between tests."""
    c10d._unregister_all_process_groups()
    yield
    c10d._unregister_all_process_groups()


def _make_process_group(tmp_path):
    """Build a local process-group object without initializing communication."""
    store = FileStore(str(tmp_path / f"process_group_store_{uuid.uuid4().hex}"), 1)
    prefixed_store = PrefixStore(f"test_{uuid.uuid4().hex}/", store)
    return c10d.ProcessGroup(prefixed_store, 0, 1)


def test_register_and_resolve_process_group_preserves_identity(tmp_path):
    """Resolve the exact group object registered for a nonempty name."""
    group = _make_process_group(tmp_path)
    c10d._register_process_group("dp", group)
    assert c10d._resolve_process_group("dp") is group
    assert c10d._get_group_size_by_name("dp") == 1


def test_register_process_group_accepts_empty_name(tmp_path):
    """Match PyTorch's name registry behavior for the empty string."""
    group = _make_process_group(tmp_path)
    c10d._register_process_group("", group)
    assert c10d._resolve_process_group("") is group


def test_register_process_group_rejects_duplicate_name(tmp_path):
    """Reject duplicate names without replacing the original group."""
    group = _make_process_group(tmp_path)
    c10d._register_process_group("dp", group)
    with pytest.raises(RuntimeError, match="already registered"):
        c10d._register_process_group("dp", _make_process_group(tmp_path))
    assert c10d._resolve_process_group("dp") is group


def test_resolve_unknown_process_group_raises_runtime_error():
    """Report unknown names using the same exception class as PyTorch."""
    with pytest.raises(RuntimeError, match="Could not resolve"):
        c10d._resolve_process_group("missing")


def test_resolve_process_group_does_not_bypass_registry(tmp_path, monkeypatch):
    """Do not resolve a group after its stable name was never registered."""
    group = _make_process_group(tmp_path)
    monkeypatch.setitem(c10d._world.pg_names, group, "dp")

    with pytest.raises(RuntimeError, match="Could not resolve"):
        c10d._resolve_process_group("dp")


def test_unregister_process_group_is_idempotent(tmp_path, monkeypatch):
    """Keep a removed name unavailable even when the world still holds the group."""
    c10d._unregister_process_group("missing")
    group = _make_process_group(tmp_path)
    monkeypatch.setitem(c10d._world.pg_names, group, "dp")
    c10d._register_process_group("dp", group)
    c10d._unregister_process_group("dp")
    c10d._unregister_process_group("dp")
    with pytest.raises(RuntimeError, match="Could not resolve"):
        c10d._resolve_process_group("dp")


@pytest.mark.parametrize("name", [None, 1, [], object()])
def test_process_group_registry_rejects_non_string_names(name, tmp_path):
    """Reject invalid key types before mutating the registry."""
    with pytest.raises(TypeError, match="group_name must be str"):
        c10d._register_process_group(name, _make_process_group(tmp_path))


def test_process_group_registry_rejects_invalid_group_type():
    """Reject values that cannot be used by distributed callers."""
    with pytest.raises(TypeError, match="group must be ProcessGroup"):
        c10d._register_process_group("dp", object())


def test_unregister_all_process_groups_clears_registry(tmp_path):
    """Clear all names together, matching default-group teardown semantics."""
    c10d._register_process_group("dp", _make_process_group(tmp_path))
    c10d._register_process_group("tp", _make_process_group(tmp_path))
    c10d._unregister_all_process_groups()
    with pytest.raises(RuntimeError, match="Could not resolve"):
        c10d._resolve_process_group("dp")
    with pytest.raises(RuntimeError, match="Could not resolve"):
        c10d._resolve_process_group("tp")


def test_process_group_registry_supports_concurrent_distinct_names(tmp_path):
    """Keep concurrent registration and lookup operations race-free."""
    groups = [
        (f"group_{index}", _make_process_group(tmp_path))
        for index in range(16)
    ]
    with ThreadPoolExecutor(max_workers=8) as executor:
        register_tasks = [
            executor.submit(c10d._register_process_group, name, group)
            for name, group in groups
        ]
        for task in register_tasks:
            task.result()
        resolve_tasks = [
            executor.submit(c10d._resolve_process_group, name)
            for name, _ in groups
        ]
        resolved = [task.result() for task in resolve_tasks]
    assert resolved == [group for _, group in groups]


def _bind_world_with_group(monkeypatch, group, name):
    """Install an isolated world and registry entry for lifecycle tests."""
    world = c10d._World()
    monkeypatch.setattr(c10d, "_world", world)
    monkeypatch.setattr(c10d, "_group_count", 1)
    for field in ("_pg_map", "_pg_names", "_pg_group_ranks", "_pg_backend_config",
                  "_pg_to_tag", "_tags_to_pg"):
        monkeypatch.setattr(c10d, field, {})
    world.pg_map[group] = ("gloo", None)
    world.pg_names[group] = name
    world.pg_group_ranks[group] = {0: 0}
    world.pg_backend_config[group] = "gloo"
    world.pg_to_tag[group] = f"ptd:{name}"
    world.tags_to_pg[f"ptd:{name}"] = [group]
    world.tags_to_pg[""] = [group]
    monkeypatch.setattr(c10d.mindspore.mint.distributed, "destroy_process_group", Mock())
    c10d._register_process_group(name, group)
    return world


def test_destroy_process_group_clears_named_registry(tmp_path, monkeypatch):
    """Unregister subset names on subgroup destruction and all names on world teardown."""
    subgroup = _make_process_group(tmp_path)
    world = _bind_world_with_group(monkeypatch, subgroup, "dp")
    default = _make_process_group(tmp_path)
    c10d._register_process_group(c10d.GlobalComm.WORLD_COMM_GROUP, default)

    c10d.destroy_process_group(subgroup)
    with pytest.raises(RuntimeError, match="Could not resolve"):
        c10d._resolve_process_group("dp")
    assert c10d._resolve_process_group(c10d.GlobalComm.WORLD_COMM_GROUP) is default

    c10d._register_process_group("dp", subgroup)
    world.default_pg = default
    c10d.destroy_process_group()
    with pytest.raises(RuntimeError, match="Could not resolve"):
        c10d._resolve_process_group(c10d.GlobalComm.WORLD_COMM_GROUP)

def _make_hccl_process_group(tmp_path, name):
    """Build a real ProcessGroup backed by the HCCL backend shim."""
    store = FileStore(str(tmp_path / f"process_group_store_{uuid.uuid4().hex}"), 1)
    prefixed_store = PrefixStore(f"{name}/", store)
    group = c10d.ProcessGroup(prefixed_store, 0, 1)
    group.set_backend(
        msadapter.device("npu"),
        c10d.ProcessGroup.BackendType.CUSTOM,
        c10d.ProcessGroupHCCL(name),
    )
    return group


def test_hccl_process_group_name_matches_registered_name(tmp_path):
    """Resolve a functional group name without backend-specific uid methods."""
    group = _make_hccl_process_group(tmp_path, "dp_subgroup")
    group.set_group_name("dp_subgroup")
    c10d._register_process_group("dp_subgroup", group)

    assert group.get_group_name() == "dp_subgroup"
    assert group.group_name == "dp_subgroup"
    assert c10d._resolve_process_group("dp_subgroup") is group
    assert _functional_collectives._resolve_group_name(group) == "dp_subgroup"


def _isolate_world(monkeypatch):
    """Install an isolated world and module-level process-group maps."""
    world = c10d._World()
    monkeypatch.setattr(c10d, "_world", world)
    monkeypatch.setattr(c10d, "_group_count", 1)
    for field in ("_pg_map", "_pg_names", "_pg_group_ranks", "_pg_backend_config",
                  "_pg_to_tag", "_tags_to_pg"):
        monkeypatch.setattr(c10d, field, {})
    return world


def test_new_process_group_helper_registers_consistent_name(tmp_path, monkeypatch):
    """Use the same name for native creation, world state, and functional lookup."""
    world = _isolate_world(monkeypatch)
    default_group = Mock()
    default_group.rank.return_value = 0
    monkeypatch.setattr(c10d, "_get_default_group", lambda: default_group)
    created_groups = []
    monkeypatch.setattr(
        c10d,
        "create_group",
        lambda name, ranks: created_groups.append((name, ranks)),
    )
    store = FileStore(str(tmp_path / "new_group_store"), 1)

    group, prefix_store = c10d._new_process_group_helper(
        group_size=1,
        group_rank=0,
        global_ranks_in_group=[0],
        backend="hccl",
        store=store,
        group_name="dp_subgroup",
        timeout=timedelta(seconds=30),
    )

    assert created_groups == [("dp_subgroup", [0])]
    assert group.group_name == "dp_subgroup"
    assert world.pg_names[group] == "dp_subgroup"
    assert world.pg_map[group] == ("hccl", prefix_store)
    assert c10d._resolve_process_group("dp_subgroup") is group
    assert _functional_collectives._resolve_group_name(group) == "dp_subgroup"


def test_new_process_group_helper_keeps_registries_clean_on_create_failure(tmp_path, monkeypatch):
    """Leave no stale world or name registration when native creation fails."""
    world = _isolate_world(monkeypatch)
    default_group = Mock()
    default_group.rank.return_value = 0
    monkeypatch.setattr(c10d, "_get_default_group", lambda: default_group)

    def fail_create_group(group_name, ranks):
        raise RuntimeError(f"native create_group failed for {group_name} on {ranks}")

    monkeypatch.setattr(c10d, "create_group", fail_create_group)
    store = FileStore(str(tmp_path / "failed_group_store"), 1)

    with pytest.raises(RuntimeError, match="native create_group failed"):
        c10d._new_process_group_helper(
            group_size=1,
            group_rank=0,
            global_ranks_in_group=[0],
            backend="hccl",
            store=store,
            group_name="failed_group",
            timeout=timedelta(seconds=30),
        )

    assert world.pg_map == {}
    assert world.pg_names == {}
    with pytest.raises(RuntimeError, match="Could not resolve"):
        c10d._resolve_process_group("failed_group")

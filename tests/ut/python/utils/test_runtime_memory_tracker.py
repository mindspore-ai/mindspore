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
"""Test the MemoryTracker Python API without initializing a device."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import pytest

from mindspore import runtime
from mindspore.graph.api import _pynative_executor
from mindspore.runtime import executor, memory


@pytest.fixture(name="native")
def mock_tracker(monkeypatch):
    """Isolate the process-wide session and replace the four native bindings."""
    tracker = Mock()
    tracker.enabled.return_value = False
    monkeypatch.setattr(memory, "_tracker_session", (None, None))
    monkeypatch.setattr(_pynative_executor, "sync", tracker.sync)
    monkeypatch.setattr(memory, "RuntimeConf", tracker.runtime_conf)
    monkeypatch.setattr(executor, "RuntimeConf", tracker.runtime_conf)
    conf = tracker.runtime_conf.get_instance.return_value
    conf.get_host_blocking.return_value = False
    conf.get_launch_blocking.return_value = False
    conf.set_host_blocking.side_effect = lambda value: setattr(conf.get_host_blocking, "return_value", value)
    conf.set_launch_blocking.side_effect = lambda value: setattr(conf.get_launch_blocking, "return_value", value)
    monkeypatch.setattr(memory, "_memory_tracker_rank", lambda: 3)
    monkeypatch.setattr(memory, "_is_memory_tracker_enabled", tracker.enabled)
    monkeypatch.setattr(memory, "_start_memory_tracker", tracker.start)
    monkeypatch.setattr(memory, "_stop_memory_tracker", tracker.stop)
    return tracker


def test_publish_reports(tmp_path, native):
    """Publish each staging directory under its rank without overwriting prior reports."""
    reports = []
    for index in range(2):
        assert runtime.start_memory_tracker(tmp_path) is None
        staging = Path(native.start.call_args[0][0])
        assert staging.parent == tmp_path / "rank_3"
        assert staging.name.startswith(".session_")
        (staging / "task.csv").write_text(str(index), encoding="utf-8")
        report = Path(runtime.stop_memory_tracker())
        native.stop.assert_called_with(True)
        assert not staging.exists()
        assert report == staging.with_name(staging.name[1:])
        reports.append(report)
    assert [(p / "task.csv").read_text(encoding="utf-8") for p in reports] == ["0", "1"]


def test_discard_and_idle_stop(tmp_path, native):
    """Discard an active window and ignore subsequent stops."""
    runtime.start_memory_tracker(str(tmp_path))
    assert runtime.stop_memory_tracker(dump=False) is None
    assert not list((tmp_path / "rank_3").iterdir())
    assert runtime.stop_memory_tracker() is None
    native.stop.assert_called_once_with(False)


def test_external_tracker(tmp_path, native):
    """Respect a tracker already enabled by MS_ALLOC_CONF."""
    native.enabled.return_value = True
    assert runtime.is_memory_tracker_enabled()
    with pytest.raises(RuntimeError, match="already active"):
        runtime.start_memory_tracker(tmp_path)
    with pytest.raises(RuntimeError, match="MS_ALLOC_CONF"):
        runtime.stop_memory_tracker()
    native.start.assert_not_called()
    native.stop.assert_not_called()


def test_invalid_arguments(native):
    """Reject invalid arguments before calling native code."""
    with pytest.raises(TypeError):
        runtime.start_memory_tracker(b"path")
    for path in ("   ", "bad\x00path"):
        with pytest.raises(ValueError):
            runtime.start_memory_tracker(path)
    with pytest.raises(TypeError):
        runtime.stop_memory_tracker(dump=1)
    native.start.assert_not_called()
    native.stop.assert_not_called()


def test_thread_and_reentrant_switches(tmp_path, native):
    """Reject worker-thread calls and nested switches without leaking the lock."""
    with ThreadPoolExecutor(max_workers=1) as worker:
        with pytest.raises(RuntimeError, match="main thread"):
            worker.submit(runtime.start_memory_tracker, tmp_path).result(timeout=10)
    native.start.assert_not_called()
    native.start.side_effect = lambda _: runtime.stop_memory_tracker()
    with pytest.raises(RuntimeError, match="switching state"):
        runtime.start_memory_tracker(tmp_path)
    assert not list((tmp_path / "rank_3").iterdir())
    conf = native.runtime_conf.get_instance()
    assert not conf.get_host_blocking() and not conf.get_launch_blocking()
    native.start.side_effect = None
    runtime.start_memory_tracker(tmp_path)
    runtime.stop_memory_tracker(dump=False)
    native.stop.assert_called_once_with(False)


@pytest.mark.parametrize("partial_report", [False, True])
def test_failed_stop(tmp_path, native, partial_report):
    """Drop empty directories, retain partial reports and propagate the original error."""
    runtime.start_memory_tracker(tmp_path)
    staging = Path(native.start.call_args[0][0])
    if partial_report:
        (staging / "task.csv").touch()
    native.stop.side_effect = RuntimeError("failed to stop")
    with pytest.raises(RuntimeError, match="failed to stop"):
        runtime.stop_memory_tracker()
    conf = native.runtime_conf.get_instance()
    assert not conf.get_host_blocking() and not conf.get_launch_blocking()
    assert staging.exists() == partial_report
    assert runtime.stop_memory_tracker() is None
    native.stop.assert_called_once_with(True)


@pytest.mark.parametrize("host, launch", [(False, False), (False, True), (True, False), (True, True)])
def test_tracker_blocking_window(tmp_path, native, host, launch):
    """Each boundary drains once and only the settings changed by the window are restored."""
    conf = native.runtime_conf.get_instance()
    conf.get_host_blocking.return_value = host
    conf.get_launch_blocking.return_value = launch
    events = []
    native.sync.side_effect = lambda: events.append("sync")
    native.start.side_effect = lambda _: events.append("start")
    native.stop.side_effect = events.append
    for dump in (True, False):
        events.clear()
        runtime.start_memory_tracker(tmp_path)
        assert conf.get_host_blocking() and conf.get_launch_blocking()
        runtime.stop_memory_tracker(dump=dump)
        assert events == ["sync", "start", "sync", dump]
        assert conf.get_host_blocking() == host
        assert conf.get_launch_blocking() == launch
    if host:
        conf.set_host_blocking.assert_not_called()
    if launch:
        conf.set_launch_blocking.assert_not_called()


def test_tracker_sync_failure(tmp_path, native):
    """A failed wait prevents start or aborts the window and restores asynchronous execution."""
    conf = native.runtime_conf.get_instance()
    native.sync.side_effect = RuntimeError("sync failed")
    with pytest.raises(RuntimeError, match="sync failed"):
        runtime.start_memory_tracker(tmp_path)
    native.start.assert_not_called()
    native.sync.side_effect = None
    runtime.start_memory_tracker(tmp_path)
    native.sync.side_effect = RuntimeError("sync failed")
    with pytest.raises(RuntimeError, match="sync failed"):
        runtime.stop_memory_tracker()
    native.stop.assert_called_once_with(False)
    assert not conf.get_host_blocking() and not conf.get_launch_blocking()
    assert not list(tmp_path.rglob(".session_*"))
    assert runtime.stop_memory_tracker() is None

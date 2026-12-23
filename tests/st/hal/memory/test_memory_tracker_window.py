"""Ascend regression tests for dynamic MemoryTracker windows."""

import contextlib
import csv
from concurrent.futures import ThreadPoolExecutor
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mindspore as ms
from mindspore._c_expression import RuntimeConf


def rows(directory, name):
    with (directory / name).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class TestMemoryTrackerWindow(unittest.TestCase):
    """Check process-wide tracing in Ascend PyNative mode."""

    @classmethod
    def setUpClass(cls):
        ms.set_device("Ascend", int(os.getenv("DEVICE_ID", "0")))
        ms.set_context(mode=ms.PYNATIVE_MODE)

    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.tmp_dir = stack.enter_context(tempfile.TemporaryDirectory())
        stack.callback(ms.runtime.stop_memory_tracker, dump=False)

    def test_repeated_windows(self):
        """Keep reports separate and include live outputs from earlier windows."""
        x = ms.ops.ones((128, 128), ms.float32)
        warmup = ms.ops.sin(x)
        self.assertFalse(ms.runtime.is_memory_tracker_enabled())
        ms.runtime.start_memory_tracker(Path(self.tmp_dir))
        self.assertTrue(ms.runtime.is_memory_tracker_enabled())
        with self.assertRaises(RuntimeError):
            ms.runtime.start_memory_tracker(self.tmp_dir)
        y = ms.ops.cos(warmup)
        first = Path(ms.runtime.stop_memory_tracker())
        self.assertFalse(ms.runtime.is_memory_tracker_enabled())
        self.assertIsNone(ms.runtime.stop_memory_tracker())
        first_tasks = (first / "task.csv").read_bytes()
        gap = ms.ops.sin(y)
        ms.runtime.start_memory_tracker(self.tmp_dir)
        z = ms.ops.exp(y)
        second = Path(ms.runtime.stop_memory_tracker())
        self.assertNotEqual(first, second)
        self.assertEqual(first_tasks, (first / "task.csv").read_bytes())
        self.assertEqual(z.shape, gap.shape)
        for directory, included, excluded in [(first, "cos", "exp"), (second, "exp", "cos")]:
            names = [r["node_name"].lower() for r in rows(directory, "task.csv")]
            self.assertTrue(any(included in n for n in names), names)
            self.assertFalse(any(excluded in n or "sin" in n for n in names), names)
            producers = [r["node_name"].lower() for r in rows(directory, "memory_block.csv")]
            self.assertTrue(any(included in name for name in producers), producers)
            self.assertTrue(rows(directory, "live_at_start.csv"))
        live = {r["device_addr"] for r in rows(second, "live_at_start.csv")}
        self.assertTrue(any(r["device_addr"] in live for r in rows(first, "memory_block.csv")))

    def test_window_python_stacks(self):
        """Warm up async dispatch, then capture real Python frames in successive windows."""
        def run_sin(x):
            return ms.ops.sin(x)

        def run_exp(x):
            return ms.ops.exp(x)

        x = ms.ops.ones((16,), ms.float32)
        conf = RuntimeConf.get_instance()
        original = (conf.get_host_blocking(), conf.get_launch_blocking())
        for fn, name in ((run_sin, "sin"), (run_exp, "exp")):
            x = fn(x)
            ms.runtime.start_memory_tracker(self.tmp_dir)
            self.assertTrue(conf.get_host_blocking() and conf.get_launch_blocking())
            x = fn(x)
            report = Path(ms.runtime.stop_memory_tracker())
            self.assertEqual((conf.get_host_blocking(), conf.get_launch_blocking()), original)
            tasks = [row for row in rows(report, "task.csv") if row["node_name"].lower() == name]
            self.assertEqual(len(tasks), 1)
            frame = f"{Path(__file__).name};Line:{fn.__code__.co_firstlineno + 1};Function:{fn.__name__}|"
            self.assertIn(frame, tasks[0]["python_stack"])
            outputs = [row for row in rows(report, "memory_block.csv")
                       if row["producer_task"] == tasks[0]["time_stamp"]]
            self.assertTrue(outputs)
            self.assertTrue(all(frame in row["python_stack"] for row in outputs))

    def test_preallocated_outputs(self):
        """Match each preallocated output to its producer task."""
        x = ms.ops.ones((128, 128), ms.float32)
        ms.runtime.start_memory_tracker(self.tmp_dir)
        y = ms.ops.sin(x)
        z = ms.ops.exp(y)
        directory = Path(ms.runtime.stop_memory_tracker())
        self.assertEqual(z.shape, x.shape)
        tasks = rows(directory, "task.csv")
        outputs = [r for r in rows(directory, "memory_block.csv") if r["type"] == "PyNativeOutput"]
        self.assertEqual([r["node_name"].lower() for r in outputs], ["sin", "exp"])
        self.assertEqual([r["producer_task"] for r in outputs], [r["time_stamp"] for r in tasks])

    def test_main_thread_only(self):
        """Only main-thread transitions are allowed, even when the switch lock is free."""
        with ThreadPoolExecutor(max_workers=1) as executor:
            with self.assertRaisesRegex(RuntimeError, "main thread"):
                executor.submit(ms.runtime.start_memory_tracker, self.tmp_dir).result(timeout=10)
            self.assertFalse(ms.runtime.is_memory_tracker_enabled())
            self.assertFalse(list(Path(self.tmp_dir).iterdir()))
            ms.runtime.start_memory_tracker(self.tmp_dir)
            for dump in (True, False):
                with self.assertRaisesRegex(RuntimeError, "main thread"):
                    executor.submit(ms.runtime.stop_memory_tracker, dump=dump).result(timeout=10)
                self.assertTrue(executor.submit(ms.runtime.is_memory_tracker_enabled).result(timeout=10))
        self.assertIsNone(ms.runtime.stop_memory_tracker(dump=False))

    def test_first_input_binding(self):
        """A new host input can be allocated before the first PyBoost task is registered."""
        x = ms.Tensor([1.0], ms.float32)
        ms.runtime.start_memory_tracker(self.tmp_dir)
        y = ms.ops.exp(x)
        directory = Path(ms.runtime.stop_memory_tracker())
        inputs = [r for r in rows(directory, "memory_block.csv") if r["type"] == "PyNativeInput"]
        self.assertEqual(len(inputs), 1)
        self.assertEqual(inputs[0]["producer_task"], "")
        task = next(r for r in rows(directory, "task.csv") if r["node_name"].lower() == "exp")
        self.assertEqual(inputs[0]["last_user_task"], task["time_stamp"])
        self.assertEqual(y.shape, x.shape)

    def test_discard_backward_and_restart(self):
        """Discard pending gradient work and start a fresh window immediately."""
        x = ms.Tensor([2.0, 3.0], ms.float32)
        grad = ms.grad(lambda t: ms.ops.sum(t * t))
        ms.runtime.start_memory_tracker(self.tmp_dir)
        dx = grad(x)
        self.assertIsNone(ms.runtime.stop_memory_tracker(dump=False))
        self.assertFalse(list(Path(self.tmp_dir).rglob(".session_*")))
        ms.runtime.start_memory_tracker(self.tmp_dir)
        y = ms.ops.exp(dx)
        directory = Path(ms.runtime.stop_memory_tracker())
        self.assertEqual(dx.asnumpy().tolist(), [4.0, 6.0])
        self.assertEqual(y.shape, x.shape)
        names = [r["node_name"].lower() for r in rows(directory, "task.csv")]
        self.assertIn("exp", names)
        self.assertFalse(any("mul" in n or "reducesum" in n for n in names), names)
        self.assertEqual(list(Path(self.tmp_dir).rglob("session_*")), [directory])

    def test_failed_stop_cleanup(self):
        """Propagate a native failure, release the switch lock and drop empty staging directories."""
        from mindspore.runtime import memory
        from mindspore._c_expression import _stop_memory_tracker as native_stop

        def fail_stop(dump):
            native_stop(False)
            raise RuntimeError(f"host wait failed, dump={dump}")

        for dump in (True, False):
            ms.runtime.start_memory_tracker(self.tmp_dir)
            with patch.object(memory, "_stop_memory_tracker", fail_stop):
                with self.assertRaisesRegex(RuntimeError, "host wait failed"):
                    ms.runtime.stop_memory_tracker(dump=dump)
            self.assertFalse(ms.runtime.is_memory_tracker_enabled())
            self.assertFalse(list(Path(self.tmp_dir).rglob(".session_*")))

    def test_abort(self):
        """Reject invalid arguments and discard a window without writing reports."""
        with self.assertRaises(TypeError):
            ms.runtime.stop_memory_tracker(dump=1)
        with self.assertRaises(ValueError):
            ms.runtime.start_memory_tracker("")
        ms.runtime.start_memory_tracker(self.tmp_dir)
        ms.ops.ones((16,), ms.float32)
        ms.runtime.stop_memory_tracker(dump=False)
        self.assertFalse(ms.runtime.is_memory_tracker_enabled())
        self.assertFalse(list(Path(self.tmp_dir).rglob("*.csv")))


if __name__ == "__main__":
    unittest.main()

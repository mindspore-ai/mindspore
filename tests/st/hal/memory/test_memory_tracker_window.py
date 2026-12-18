"""Ascend regression tests for dynamic MemoryTracker windows."""

import contextlib
import csv
import os
import tempfile
import unittest
from pathlib import Path

import mindspore as ms


def rows(directory, name):
    with (directory / name).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class TestMemoryTrackerWindow(unittest.TestCase):
    """Check dynamic memory tracking across Ascend PyNative operations."""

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

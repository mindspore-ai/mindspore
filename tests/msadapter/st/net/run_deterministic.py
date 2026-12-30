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
"""Seed each msrun worker before entering the unmodified MindSpeed training script."""
import argparse
from pathlib import Path
import random
import runpy
import sys

import numpy as np
import torch
import torch_npu


def _check_checkpoints():
    """Prevent a missing Megatron tracker from silently selecting random initial weights."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--load", "--load-base-model", action="append", type=Path, default=[])
    args, _ = parser.parse_known_args()
    for root in args.load:
        tracker = root / "latest_checkpointed_iteration.txt"
        value = tracker.read_text(encoding="utf-8").strip()
        if value == "release":
            directory = root / value
        elif value.isdecimal() and int(value) > 0:
            directory = root / f"iter_{int(value):07d}"
        else:
            raise ValueError(f"Invalid checkpoint iteration {value!r} in {tracker}")
        if not directory.is_dir():
            raise FileNotFoundError(f"Missing checkpoint directory {directory} referenced by {tracker}")


if __name__ == "__main__":
    entry = sys.argv.pop(1)
    _check_checkpoints()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    torch_npu.npu.manual_seed_all(42)
    torch_npu.npu.manual_seed(42)
    try:
        runpy.run_path(entry, run_name="__main__")
    except SystemExit as exc:
        # Some Megatron checkpoint loaders call sys.exit() inside their exception handler.
        if exc.code in (None, 0) and exc.__context__ is not None:
            raise RuntimeError("Training exited while handling an exception") from exc.__context__
        raise

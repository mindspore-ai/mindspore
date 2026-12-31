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
"""First-step diagnostics for the private Qwen2.5-VL training entry."""
import faulthandler
from functools import wraps
import os

from megatron.core import mpu
from megatron.core.pipeline_parallel import p2p_communication


_REPORTED = set()


def mark(event):
    """Flush each milestone once per training process, without synchronizing the NPU."""
    if event not in _REPORTED:
        _REPORTED.add(event)
        print(f"[VL first step] rank={os.getenv('RANK_ID', 'unknown')} {event}", flush=True)


def trace_first_send():
    """Trace the first pipeline warmup send, leaving the other stages untouched."""
    if "forward start" in _REPORTED or mpu.is_pipeline_last_stage():
        return
    send = p2p_communication.send_forward

    @wraps(send)
    def send_once(*args, **kwargs):
        p2p_communication.send_forward = send
        mark("send_forward start")
        result = send(*args, **kwargs)
        mark("send_forward returned")
        return result

    p2p_communication.send_forward = send_once


def first_forward(model, batch):
    """Capture a stalled first forward before msrun removes the worker."""
    if "forward start" in _REPORTED:
        return model(**batch)
    mark("forward start")
    faulthandler.dump_traceback_later(20)
    try:
        output = model(**batch)
    finally:
        faulthandler.cancel_dump_traceback_later()
    mark("forward returned")
    return output

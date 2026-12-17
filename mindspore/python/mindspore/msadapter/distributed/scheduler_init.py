#!/usr/bin/env python3
# encoding: utf-8
# Copyright 2025 Huawei Technologies Co., Ltd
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

"""Initialize the standalone MindSpore scheduler for distributed workers."""

import argparse
import os

import mindspore as ms


def _get_host_and_ip(distributed_init_method):
    """Use the rendezvous URL or fall back to the master environment variables."""
    try:
        _, ip_str, port_str = distributed_init_method.split(":")
        ip = ip_str.split("/")[-1]
        port = int(port_str)
    except (AttributeError, TypeError, ValueError):
        # A standalone scheduler needs the embedded Adapter only for the environment fallback.
        from mindspore.msadapter.distributed.distributed_c10d import _get_env_or_raise  # pylint: disable=C0415

        ip = _get_env_or_raise("MASTER_ADDR")
        port = int(_get_env_or_raise("MASTER_PORT"))

    return ip, port


def init_ms_distributed(rank_id, rank_size, distributed_init_method):
    """Configure and start the MindSpore scheduler."""
    comm_addr, comm_port = _get_host_and_ip(distributed_init_method)

    os.environ["MS_WORKER_NUM"] = str(rank_size)
    os.environ["MS_ROLE"] = "MS_SCHED"
    os.environ["MS_NODE_ID"] = str(rank_id)
    os.environ["MS_SCHED_HOST"] = str(comm_addr)
    os.environ["MS_SCHED_PORT"] = str(comm_port)
    os.environ["DEVICE_ID"] = str(rank_id)
    ms.communication.init()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--rank_id", type=int, default=None, help="")
    parser.add_argument("--rank_size", type=int, default=None, help="")
    parser.add_argument("--distributed_init_method", type=str, default=None, help="")

    args = parser.parse_args()
    init_ms_distributed(args.rank_id, args.rank_size, args.distributed_init_method)

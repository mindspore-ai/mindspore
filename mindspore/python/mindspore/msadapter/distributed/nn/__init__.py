"""Distributed neural network helpers with explicit RPC dependency initialization."""

import msadapter.distributed.rpc as _rpc

from .functional import *  # noqa: F403


if _rpc.is_available():
    from .api.remote_module import RemoteModule

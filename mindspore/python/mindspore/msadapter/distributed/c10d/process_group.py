"""Adapter process groups and native collective work tracking."""

import logging
from enum import Enum
from typing import List, Optional, Any

import msadapter
from msadapter import Tensor
from msadapter.autograd.grad_mode import no_grad
from mindspore.communication.comm_func import reduce, _is_split_sizes_empty
from mindspore.mint import distributed as mint_dist
from mindspore.mint.distributed.distributed import _get_all_to_all_single_numel_list
from mindspore.communication import get_group_size
from .types import _reduce_op_to_native
try:
    from mindspore.ops.auto_generate.gen_ops_prim import (dist_comm_all_reduce_op, dist_comm_all_gather_op,
                                                        dist_comm_all_gather_into_tensor_op,
                                                        dist_comm_reduce_scatter_op,
                                                        dist_comm_reduce_scatter_tensor_op, dist_comm_barrier_op,
                                                        dist_comm_scatter_op, dist_comm_gather_op,
                                                        dist_comm_irecv_op, dist_comm_broadcast_op,
                                                        dist_comm_isend_op, dist_comm_all_to_all_v_single_op)
except ImportError as err:
    logging.warning("%s, some modules may be unavailable", err)


class BackendType(Enum):
    UNDEFINED = 0
    GLOO = 1
    NCCL = 2
    UCC = 3
    MPI = 4
    XCCL = 5
    CUSTOM = 6


def backend_type_to_string(backend_type: BackendType) -> str:
    """Return the public name of a process-group backend."""
    if backend_type == BackendType.GLOO:
        return "gloo"
    if backend_type == BackendType.NCCL:
        return "nccl"
    if backend_type == BackendType.XCCL:
        return "xccl"
    if backend_type == BackendType.UCC:
        return "ucc"
    if backend_type == BackendType.MPI:
        return "mpi"
    if backend_type == BackendType.UNDEFINED:
        return "undefined"
    if backend_type == BackendType.CUSTOM:
        return "custom"
    raise ValueError("Unknown backend type!")


def str_to_backend_type(backend: str) -> BackendType:
    """Resolve a backend name, preserving custom backend support."""
    if backend == "undefined":
        return BackendType.UNDEFINED
    if backend == "gloo":
        return BackendType.GLOO
    if backend == "nccl":
        return BackendType.NCCL
    if backend == "xccl":
        return BackendType.XCCL
    if backend == "ucc":
        return BackendType.UCC
    if backend == "mpi":
        return BackendType.MPI
    return BackendType.CUSTOM


class ProcessGroup:
    """Adapt collective calls and backend metadata to MindSpore."""

    class Options:
        def __init__(self, backend: str, timeout = None):
            pass

    class BackendType(Enum):
        UNDEFINED = 0
        GLOO = 1
        NCCL = 2
        UCC = 3
        MPI = 4
        XCCL = 5
        CUSTOM = 6

    def __init__(self, store: Optional[Any] = None, rank: int = 0, size: int = 0, options: Options = None):
        self.store = store
        self._name = self.store.prefix_[:-1]
        self._rank = rank
        self._size = size
        self.backend_type = BackendType.UNDEFINED
        self.device_type_to_backend = {}
        self.backend_type_to_backend = {}
        self.device_types = set()
        self.pg_desc = ""
        self.dist_debug_level = "Off"

    def name(self):
        return self._name

    def rank(self):
        return self._rank

    def size(self):
        return self._size

    def get_rank(self) -> int:
        return self._rank

    def get_size(self) -> int:
        return self._size

    def get_backend_name(self) -> str:
        return backend_type_to_string(self.backend_type)

    def _set_default_backend(self, backend_type):
        """Set the backend type used as the default for this process group."""
        if not isinstance(backend_type, self.BackendType):
            raise TypeError("backend_type must be a ProcessGroup.BackendType")
        self.backend_type = BackendType[backend_type.name]

    def set_backend(self, device_type, backend_type: BackendType, backend: Optional[Any] = None):
        """Associate a device type with its backend instance."""
        self.device_type_to_backend[device_type] = backend_type
        self.device_types.add(device_type)

        if backend_type in self.backend_type_to_backend:
            existing_backend = self.backend_type_to_backend[backend_type]
            self.device_type_to_backend[device_type] = existing_backend
        else:
            if backend:
                self.device_type_to_backend[device_type] = backend
                self.backend_type_to_backend[backend_type] = backend

    def get_backend(self, device_type) -> Any:
        if device_type in self.device_type_to_backend:
            return self.device_type_to_backend[device_type]
        raise ValueError(f"No backend found for device type {device_type}")

    def _get_backend(self, device_type) -> Any:
        return self.get_backend(device_type)

    def _get_single_gloo_backend(self) -> Any:
        device_type = msadapter.device('cpu')
        if len(self.device_type_to_backend) == 1 and device_type in self.device_type_to_backend:
            return self.device_type_to_backend[device_type]
        return None

    def start_coalescing(self, device_type):
        backend = self.get_backend(device_type)
        backend.start_coalescing()

    def end_coalescing(self, device_type):
        backend = self.get_backend(device_type)
        return backend.end_coalescing()

    def broadcast(self, tensors: List[Tensor], opts: Any) -> Any:
        tensor = tensors[0]
        _, work = dist_comm_broadcast_op(tensor, opts.rootRank, self._rank, self._name)

        return work

    def allreduce(self, tensors: List[Tensor], opts: Any) -> Any:
        tensor = tensors[0]
        with no_grad():
            _, handle = dist_comm_all_reduce_op(tensor, _reduce_op_to_native(opts.reduceOp), self._name)
        return handle

    def _allgather_base(self, output_tensor: Tensor, input_tensor: Tensor, opts: Any=None):
        input_size = (-1,)
        output_rank = output_tensor.ndim - 1
        if output_rank > 0:
            input_size = input_size + input_tensor.shape[input_tensor.ndim - output_rank:]
        _, handle = dist_comm_all_gather_into_tensor_op(
            output_tensor, input_tensor.view(input_size), self._size, self._name)
        return handle

    def allgather(self, output_tensors: List[List[Tensor]], input_tensors: List[Tensor], opts: Any=None) -> Any:
        """Gather one tensor per rank into the caller's output buffers."""
        tensor_list = output_tensors[0]
        tensor = input_tensors[0]
        # Native CPU work is queued even for a blocking call. Report invalid outputs at the call site.
        if tensor.is_cpu:
            if len(tensor_list) != self._size:
                raise ValueError("For 'all_gather' on CPU, tensor_list length must equal group size "
                                 f"{self._size}, but got {len(tensor_list)}.")
            input_shape = tensor.shape
            for index, output in enumerate(tensor_list):
                if output.shape != input_shape:
                    raise ValueError(f"For 'all_gather' on CPU, tensor_list[{index}] must have the same shape "
                                     f"as input {input_shape}, but got {output.shape}.")
                if not output.is_contiguous():
                    raise ValueError(f"For 'all_gather' on CPU, tensor_list[{index}] must be contiguous.")
        _, handle = dist_comm_all_gather_op(tensor_list, tensor, self._size, self._name)
        return handle

    def reduce(self, tensors: List[Tensor], opts: Any) -> Any:
        out = reduce(tensors[0], opts.rootRank, _reduce_op_to_native(opts.reduceOp), self._name)
        return out

    def gather(self, output_tensors, input_tensors, opts):
        # # do not use mindspore.communication.gather because not support uint8
        tensor = input_tensors[0]
        gather_list = output_tensors[0]

        _, work = dist_comm_gather_op(tensor, gather_list, self._size, opts.groupRank, self._rank, self._name)
        return work

    def scatter(self, output_tensors: List[Tensor], input_tensors: List[List[Tensor]], opts: Any) -> Any:
        tensor = output_tensors[0]
        scatter_list = input_tensors[0]
        _, work = dist_comm_scatter_op(tensor, scatter_list, self._size, opts.groupRank, self._rank, self._name)
        return work

    def reduce_scatter(self, output_tensors: List[Tensor], input_tensors: List[List[Tensor]], opts: Any) -> Any:
        output = output_tensors[0]
        input_list = input_tensors[0]
        _, work = dist_comm_reduce_scatter_op(output, input_list, self._size,
                                            _reduce_op_to_native(opts.reduceOp), self._name)
        if allow_inflight_collective_as_graph_input():
            for tensor in output_tensors:
                register_work(tensor, work)
        return work

    def _reduce_scatter_base(self, output_tensor, input_tensor, opts: Any):
        _, work = dist_comm_reduce_scatter_tensor_op(output_tensor, input_tensor, self._size,
                                                   _reduce_op_to_native(opts.reduceOp), self._name)
        return work

    def barrier(self, opts: Any) -> Any:
        _, work = dist_comm_barrier_op(self._name)
        return work

    def recv(self, tensors, srcRank, tag):
        tensor = tensors[0]
        _, work = dist_comm_irecv_op(tensor, tag, srcRank, self._name)
        return work

    def send(self, tensors: List[Tensor], dstRank: int, tag: int):
        tensor = tensors[0]
        _, handle = dist_comm_isend_op(tensor, dstRank, self._name, tag)
        return handle

    def alltoall(self, output_tensors: List[Tensor], input_tensors: List[Tensor], opts=None):
        """Exchange variable-size tensors into contiguous outputs and return the native handle."""
        del opts  # The public all_to_all call owns the wait policy.
        if len(input_tensors) != self._size or len(output_tensors) != self._size:
            raise ValueError(
                f"For 'all_to_all', both tensor lists must match group size {self._size}, "
                f"but got {len(input_tensors)} inputs and {len(output_tensors)} outputs."
            )
        # The native kernel checks output addresses only after launching the exchange.
        for index, tensor in enumerate(output_tensors):
            if not tensor.is_contiguous() and tensor.numel() != 0:
                raise ValueError(f"For 'all_to_all', output_tensors[{index}] must be contiguous.")
        with no_grad():
            return mint_dist.all_to_all(
                output_tensors, input_tensors, group=self._name, async_op=True
            )

    def alltoall_base(self, output, input, output_split_sizes, input_split_sizes, opts):
        split_sizes_empty = _is_split_sizes_empty(output_split_sizes) and _is_split_sizes_empty(input_split_sizes)
        send_numel_list, recv_numel_list, _ = \
            _get_all_to_all_single_numel_list(input, output, output_split_sizes, input_split_sizes, self._name)
        _input = input.reshape(-1)
        rank_size = get_group_size(self._name)
        _, handle = dist_comm_all_to_all_v_single_op(output, _input, self._name, send_numel_list,
                                                     recv_numel_list, rank_size, split_sizes_empty)
        return handle

    def get_device_types(self) -> List[Any]:
        return list(self.device_types)

    @property
    def _device_types(self) -> List[Any]:
        return self.get_device_types()

    def _set_group_name(self, name: str):
        self._name = name
        for backend in self.device_type_to_backend.values():
            set_group_uid = getattr(backend, "set_group_uid", None)
            if callable(set_group_uid):
                set_group_uid(name)

    def set_group_name(self, name: str):
        self._set_group_name(name)

    def get_group_name(self) -> str:
        return self._name

    @property
    def group_name(self) -> str:
        return self.get_group_name()

    def set_group_desc(self, desc: str):
        self.pg_desc = desc
        for backend in self.device_type_to_backend.values():
            backend.set_group_desc(desc)

    def enable_collectives_timing(self):
        for backend in self.device_type_to_backend.values():
            backend.enable_collectives_timing()

    def release_resources(self):
        self.device_type_to_backend.clear()
        self.backend_type_to_backend.clear()
        self.store = None

    def _register_backend(self, device, backend_type, backend):
        self.set_backend(device, backend_type, backend)

class WorkRegistry:
    """Track outstanding work by tensor storage and graph-input policy."""

    def __init__(self):
        self.registry = {}
        self._allow_inflight_collective_as_graph_input = False

    @staticmethod
    def _get_storage_key(tensor: Tensor):
        """Return a stable storage key for tensors that own real storage."""
        has_storage = getattr(tensor, "has_storage", None)
        if callable(has_storage) and not has_storage():
            return None
        if getattr(tensor, "is_meta", False):
            return None
        try:
            storage = tensor.storage()
        except (AttributeError, RuntimeError):
            return None
        get_weak_storage_impl = getattr(storage, "getWeakStorageImpl", None)
        if callable(get_weak_storage_impl):
            return get_weak_storage_impl()
        data_ptr = getattr(storage, "data_ptr", None)
        if callable(data_ptr):
            return data_ptr()
        return None

    def register_work(self, tensor: Tensor, work: Any):
        storage = self._get_storage_key(tensor)
        if storage is None:
            print(f"Warning: Tensor {tensor} has no storage!")
            return
        if storage not in self.registry:
            self.registry[storage] = [work]
        else:
            if work not in self.registry[storage]:
                self.registry[storage].append(work)

    def pop_works(self, tensor: Tensor):
        storage = self._get_storage_key(tensor)
        if storage is not None and storage in self.registry:
            works = self.registry.pop(storage)
            return works
        return []

    def unregister_work(self, work: Any):
        for storage, works in list(self.registry.items()):
            self.registry[storage] = [w for w in works if w != work]
            if not self.registry[storage]:
                del self.registry[storage]

    def get_work_registry_size(self):
        return sum(len(works) for works in self.registry.values())

    def set_allow_inflight_collective_as_graph_input(self, value: bool):
        self._allow_inflight_collective_as_graph_input = value

    def allow_inflight_collective_as_graph_input(self) -> bool:
        return self._allow_inflight_collective_as_graph_input

    def __del__(self):
        if self.get_work_registry_size() > 0:
            print("Warning: Some work objects were not awaited!")


# Global WorkRegistry
process_registry = WorkRegistry()

# Helper functions
def register_work(tensor: Tensor, work: Any):
    process_registry.register_work(tensor, work)


def wait_tensor(tensor: Tensor) -> Tensor:
    works = process_registry.pop_works(tensor)
    for work in works:
        work.wait()
    return tensor


def unregister_work(work: Any):
    process_registry.unregister_work(work)


def get_work_registry_size() -> int:
    return process_registry.get_work_registry_size()


def set_allow_inflight_collective_as_graph_input(value: bool):
    process_registry.set_allow_inflight_collective_as_graph_input(value)


def allow_inflight_collective_as_graph_input() -> bool:
    return process_registry.allow_inflight_collective_as_graph_input()


def create_tensor(device: Optional[Any] = None) -> Tensor:
    # Placeholder function for tensor creation
    if device:
        return msadapter.empty([1], device=device)
    return msadapter.empty([1])


def get_backend_op(name: str):
    # Placeholder for fetching backend operation
    # Would need to map to actual dispatcher
    pass

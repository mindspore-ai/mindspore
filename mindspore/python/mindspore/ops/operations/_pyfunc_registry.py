# Copyright 2021-2026 Huawei Technologies Co., Ltd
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

"""Register pyfunc for py_func_cpu_kernel"""

from __future__ import absolute_import
import threading
import weakref
from mindspore.ops._register_for_op import PyFuncRegistry

# Must stay in sync with g_export_attr_blacklist in mindspore/ccsrc/utils/ir_dump/dump_proto.h.
PYFUNC_HANDLE_ATTR = "_pyfunc_handle"
PYFUNC_INFER_HANDLE_ATTR = "_pyfunc_infer_handle"


class _PyFuncHandle:
    """
    Lifecycle handle owning a registered Python callback.

    Stored as a C++ Primitive attribute (skipped by MindIR export blacklist) so
    the callback stays alive across Primitive copies, compiled graphs, and
    kernels, and is automatically evicted from CustomPyFuncRegistry once the
    last owner is destroyed.
    """

    __slots__ = ("_fn_id", "_fn", "__weakref__")

    def __init__(self, fn_id, fn):
        self._fn_id = fn_id
        self._fn = fn

    @property
    def fn_id(self):
        """Get registered function id."""
        return self._fn_id

    @property
    def fn(self):
        """Get registered Python callable."""
        return self._fn

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __eq__(self, other):
        return isinstance(other, _PyFuncHandle) and self._fn_id == other._fn_id

    def __hash__(self):
        return hash(self._fn_id)

    def __repr__(self):
        return f"_PyFuncHandle(fn_id={self._fn_id})"


class CustomPyFuncRegistry:
    """
    Registry class for custom pyfunc function.
    Key: func id
    Value : pyfunc
    """

    _instance_lock = threading.Lock()

    def __init__(self):
        self._lock = threading.RLock()
        self._func_dict = PyFuncRegistry()
        self._handles = {}
        self._obj_to_handle = {}
        self._next_id = 1

    @classmethod
    def instance(cls):
        """
        Get singleton of CustomPyFuncRegistry.

        Returns:
            An instance of CustomPyFuncRegistry.
        """
        if not hasattr(CustomPyFuncRegistry, "_instance"):
            with cls._instance_lock:
                if not hasattr(CustomPyFuncRegistry, "_instance"):
                    CustomPyFuncRegistry._instance = CustomPyFuncRegistry()
        return CustomPyFuncRegistry._instance

    def register_managed(self, fn):
        """Register a pyfunc with lifecycle tied to the returned handle."""
        fn_obj_id = id(fn)
        with self._lock:
            existing_ref = self._obj_to_handle.get(fn_obj_id)
            if existing_ref is not None:
                existing_handle = existing_ref()
                if existing_handle is not None and existing_handle.fn is fn:
                    return existing_handle.fn_id, existing_handle

            while self._next_id in self._handles or self._next_id in self._func_dict:
                self._next_id += 1
            fn_id = self._next_id
            self._next_id += 1

            handle = _PyFuncHandle(fn_id, fn)

            def _cleanup(dead_ref, _fn_id=fn_id, _fn_obj_id=fn_obj_id):
                with self._lock:
                    if self._handles.get(_fn_id) is dead_ref:
                        del self._handles[_fn_id]
                    if self._obj_to_handle.get(_fn_obj_id) is dead_ref:
                        del self._obj_to_handle[_fn_obj_id]

            handle_ref = weakref.ref(handle, _cleanup)
            self._handles[fn_id] = handle_ref
            self._obj_to_handle[fn_obj_id] = handle_ref
            return fn_id, handle

    def register(self, fn_id, fn):
        """register id, pyfunc to dict"""
        with self._lock:
            handle_ref = self._handles.get(fn_id)
            if handle_ref is not None:
                if handle_ref() is not None:
                    raise ValueError(f"Python function key {fn_id} is already in use by a managed pyfunc.")
                del self._handles[fn_id]
            self._func_dict.register(fn_id, fn)

    def unregister(self, fn_id):
        """unregister pyfunc by id"""
        with self._lock:
            handle_ref = self._handles.pop(fn_id, None)
            if handle_ref is not None:
                handle = handle_ref()
                if handle is not None:
                    fn = handle.fn
                    if self._obj_to_handle.get(id(fn)) is handle_ref:
                        del self._obj_to_handle[id(fn)]
                    return fn
            return self._func_dict.unregister(fn_id)

    def get(self, fn_id):
        """get pyfunc function by id"""
        with self._lock:
            handle_ref = self._handles.get(fn_id)
            if handle_ref is not None:
                handle = handle_ref()
                if handle is not None:
                    return handle.fn
            return self._func_dict.get(fn_id)


def register_pyfunc(fn):
    """Register pyfunc and return (fn_id, lifecycle_handle)."""
    return CustomPyFuncRegistry.instance().register_managed(fn)


def add_pyfunc(fn_id, fn):
    CustomPyFuncRegistry.instance().register(fn_id, fn)


def remove_pyfunc(fn_id):
    return CustomPyFuncRegistry.instance().unregister(fn_id)


def get_pyfunc(fn_id):
    return CustomPyFuncRegistry.instance().get(fn_id)

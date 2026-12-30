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
"""Allowlisted checkpoint globals for MSAdapter's weights-only pickle reader."""

import codecs
import contextlib
import pickle
from collections import Counter, OrderedDict
from contextvars import ContextVar


_REGISTERED = {}
_SCOPED = ContextVar("msadapter_safe_globals", default=())
_DEFAULTS = {
    "collections.OrderedDict": OrderedDict,
    "collections.Counter": Counter,
    "builtins.set": set,
    "__builtin__.set": set,
    "builtins.complex": complex,
    "__builtin__.complex": complex,
    "builtins.bytearray": bytearray,
    "__builtin__.bytearray": bytearray,
    "_codecs.encode": codecs.encode,
}


def _entry(item):
    """Resolve a trusted callable or (callable, checkpoint path) without imports."""
    if isinstance(item, tuple):
        if len(item) != 2 or not isinstance(item[1], str) or not item[1]:
            raise ValueError("Expected (callable, full_path) for a safe global")
        obj, path = item
    else:
        obj, path = item, None
    if not callable(obj):
        raise TypeError("A safe global must be a class or function")
    return path or f"{obj.__module__}.{obj.__qualname__}"


def add_safe_globals(safe_globals):
    """Register trusted classes and functions for subsequent weights-only loads."""
    _REGISTERED.update({_entry(item): item for item in safe_globals})


def clear_safe_globals():
    """Clear persistent user registrations without changing the built-in tensor types."""
    _REGISTERED.clear()


def _entries():
    entries = _REGISTERED.copy()
    for scope in _SCOPED.get():
        entries.update(scope)
    return entries


def get_safe_globals():
    """Return a snapshot of user registrations visible in the current context."""
    return list(_entries().values())


@contextlib.contextmanager
def scoped_globals(safe_globals):
    """Temporarily allow additional globals, restoring outer scopes even on error."""
    scoped = {_entry(item): item for item in safe_globals}
    token = _SCOPED.set((*_SCOPED.get(), scoped))
    try:
        yield
    finally:
        _SCOPED.reset(token)


class Unpickler(pickle._Unpickler):  # pylint: disable=protected-access
    """Use pickle's data readers, resolving globals only from an explicit table."""

    def __init__(self, file, *, tensor_globals=None, **kwargs):
        super().__init__(file, **kwargs)
        self._allowed = {key: item[0] if isinstance(item, tuple) else item for key, item in _entries().items()}
        self._allowed.update(_DEFAULTS)
        if tensor_globals:
            self._allowed.update(tensor_globals)

    def find_class(self, module, name):
        path = f"{module}.{name}"
        if module not in ("os", "sys", "posix", "nt") and path in self._allowed:
            return self._allowed[path]
        raise pickle.UnpicklingError(f"Unsupported global {path} in weights-only checkpoint")

    def _check_callable(self, obj):
        if not callable(obj) or not any(obj is item for item in self._allowed.values()):
            raise pickle.UnpicklingError("Unregistered checkpoint constructor")

    def load_reduce(self):
        self._check_callable(self.stack[-2])
        super().load_reduce()

    def load_newobj(self):
        self._check_callable(self.stack[-2])
        super().load_newobj()

    def load_build(self):
        self._check_callable(type(self.stack[-2]))
        super().load_build()

    def _unsupported(self):
        raise pickle.UnpicklingError("Unsupported operation in weights-only checkpoint")

    # The pure Python unpickler dispatches unbound handlers. Keep its opcode
    # overrides local, and do not consult pickle's global extension cache.
    dispatch = pickle._Unpickler.dispatch.copy()  # pylint: disable=protected-access
    dispatch[pickle.REDUCE[0]] = load_reduce
    dispatch[pickle.NEWOBJ[0]] = load_newobj
    dispatch[pickle.BUILD[0]] = load_build
    for opcode in (pickle.INST, pickle.OBJ, pickle.EXT1, pickle.EXT2, pickle.EXT4, pickle.NEWOBJ_EX, pickle.PERSID):
        dispatch[opcode[0]] = _unsupported


def load(file, **kwargs):
    """Read a legacy checkpoint header or storage table with the same restrictions."""
    return Unpickler(file, **kwargs).load()

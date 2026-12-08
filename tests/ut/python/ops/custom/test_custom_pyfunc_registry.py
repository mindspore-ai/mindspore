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
"""Unit tests for Custom/PyFunc callback registry lifecycle management."""

import copy
import gc
import weakref
import numpy as np
import pytest

import mindspore as ms
from mindspore import Tensor, context, nn, ops
from mindspore.graph.api import _cell_graph_executor
from mindspore.ops.operations._pyfunc_registry import (
    CustomPyFuncRegistry,
    PYFUNC_HANDLE_ATTR,
    add_pyfunc,
    get_pyfunc,
    register_pyfunc,
    remove_pyfunc,
)


class _Payload:
    """Helper object tracked by weakref to verify closure garbage collection."""

    def __init__(self, tag):
        self.tag = tag


def _make_closure(payload):
    """Create a fresh closure capturing payload."""
    def _fn(x1, x2):
        return x1 + x2 + payload.tag
    return _fn


def test_pyfunc_registry_lifecycle_and_compat():
    """
    Feature: CustomPyFuncRegistry managed lifecycle and backward compatibility.
    Description: Test multi-closure eviction, shared handle reuse, monotonic IDs,
                 and legacy add_pyfunc / remove_pyfunc APIs.
    Expectation: Managed entries are evicted after last handle drop; legacy API remains compatible.
    """
    registry = CustomPyFuncRegistry.instance()
    payload_refs, fn_ids, handles = [], [], []
    for i in range(8):
        payload = _Payload(i)
        payload_refs.append(weakref.ref(payload))
        closure = _make_closure(payload)
        fn_id, handle = register_pyfunc(closure)
        fn_ids.append(fn_id)
        handles.append(handle)
        assert get_pyfunc(fn_id) is closure
        del closure, payload, handle

    handles.clear()
    gc.collect()
    assert all(ref() is None for ref in payload_refs)
    for fn_id in fn_ids:
        with pytest.raises(ValueError):
            get_pyfunc(fn_id)
        assert fn_id not in registry._handles  # pylint: disable=protected-access

    # Shared registration reuse, deepcopy, and monotonic ID after eviction.
    payload = _Payload(100)
    payload_ref = weakref.ref(payload)
    closure = _make_closure(payload)
    id1, h1 = register_pyfunc(closure)
    id2, h2 = register_pyfunc(closure)
    assert id1 == id2 and h1 is h2 and copy.deepcopy(h1) is h1
    del closure, payload, h1
    gc.collect()
    assert payload_ref() is not None
    del h2
    gc.collect()
    assert payload_ref() is None

    next_id, next_handle = register_pyfunc(lambda x: x)
    assert next_id > id1
    del next_handle
    gc.collect()


def test_pyfunc_registry_id_conflict_and_remove():
    """
    Feature: CustomPyFuncRegistry bidirectional ID conflict check and remove_pyfunc.
    Description: Verify add_pyfunc rejects active managed fn_id, register_pyfunc skips legacy keys,
                 and remove_pyfunc removes both managed and legacy entries.
    Expectation: Conflicting add_pyfunc raises ValueError; remove_pyfunc evicts both entry types.
    """
    def _legacy_fn(x):
        return x

    def _other_fn(x):
        return x + 1

    managed_id, managed_handle = register_pyfunc(_legacy_fn)
    with pytest.raises(ValueError):
        add_pyfunc(managed_id, _other_fn)
    assert get_pyfunc(managed_id) is _legacy_fn
    assert remove_pyfunc(managed_id) is _legacy_fn
    with pytest.raises(ValueError):
        get_pyfunc(managed_id)
    del managed_handle
    gc.collect()

    legacy_key = CustomPyFuncRegistry.instance()._next_id  # pylint: disable=protected-access
    add_pyfunc(legacy_key, _legacy_fn)
    try:
        assert get_pyfunc(legacy_key) is _legacy_fn
        next_managed_id, next_managed_handle = register_pyfunc(_other_fn)
        assert next_managed_id != legacy_key
        assert get_pyfunc(next_managed_id) is _other_fn
        del next_managed_handle
        gc.collect()
    finally:
        assert remove_pyfunc(legacy_key) is _legacy_fn
    with pytest.raises(ValueError):
        get_pyfunc(legacy_key)


def test_custom_pyfunc_lifecycle():
    """
    Feature: Custom(func_type='pyfunc') callback lifecycle management.
    Description: Verify eviction of distinct closures, shared callback across ops,
                 and no leak on failed Custom.__init__.
    Expectation: Registry entries and captured payloads are reclaimed in all scenarios.
    """
    payload_refs, fn_ids, custom_ops = [], [], []
    for i in range(8):
        payload = _Payload(i)
        payload_refs.append(weakref.ref(payload))
        closure = _make_closure(payload)
        op = ops.Custom(closure, lambda x, _: x, lambda x, _: x, "pyfunc")
        assert PYFUNC_HANDLE_ATTR not in op.attrs
        assert PYFUNC_HANDLE_ATTR in op.get_attr_dict()
        fn_ids.append(op.fn_id)
        custom_ops.append(op)
        assert get_pyfunc(op.fn_id) is closure
        del closure, payload, op

    custom_ops.clear()
    gc.collect()
    assert all(ref() is None for ref in payload_refs)
    for fn_id in fn_ids:
        with pytest.raises(ValueError):
            get_pyfunc(fn_id)

    # Shared callback across two Custom instances.
    shared_payload = _Payload(10)
    shared_ref = weakref.ref(shared_payload)
    shared_closure = _make_closure(shared_payload)
    op1 = ops.Custom(shared_closure, lambda x, _: x, lambda x, _: x, "pyfunc")
    op2 = ops.Custom(shared_closure, lambda x, _: x, lambda x, _: x, "pyfunc")
    shared_id = op1.fn_id
    assert op2.fn_id == shared_id
    del shared_closure, shared_payload, op1
    gc.collect()
    assert shared_ref() is not None and get_pyfunc(shared_id) is not None
    del op2
    gc.collect()
    assert shared_ref() is None
    with pytest.raises(ValueError):
        get_pyfunc(shared_id)

    # Init failure after pyfunc registration must not leak.
    err_payload = _Payload(99)
    err_ref = weakref.ref(err_payload)
    err_closure = _make_closure(err_payload)
    next_id_before = CustomPyFuncRegistry.instance()._next_id  # pylint: disable=protected-access
    with pytest.raises((AttributeError, ValueError)):
        ops.Custom(err_closure, lambda x, _: x, lambda x, _: x, "pyfunc", reg_info="invalid_reg_info")
    del err_closure, err_payload
    gc.collect()
    assert CustomPyFuncRegistry.instance()._next_id > next_id_before  # pylint: disable=protected-access
    assert err_ref() is None
    with pytest.raises(ValueError):
        get_pyfunc(next_id_before)


def test_pyfunc_op_lifecycle():
    """
    Feature: PyFunc operator callback lifecycle.
    Description: Create/destroy PyFunc and trigger validation failure in PyFunc.__init__.
    Expectation: Callback and captured payload are reclaimed in both normal and error paths.
    """
    payload = _Payload(42)
    payload_ref = weakref.ref(payload)
    closure = _make_closure(payload)
    op = ops.PyFunc(closure, [ms.float32, ms.float32], [(2,), (2,)], [ms.float32], [(2,)])
    fn_id = op.fn_id
    assert get_pyfunc(fn_id) is closure
    del closure, payload, op
    gc.collect()
    assert payload_ref() is None
    with pytest.raises(ValueError):
        get_pyfunc(fn_id)

    err_payload = _Payload(43)
    err_ref = weakref.ref(err_payload)
    err_closure = _make_closure(err_payload)
    with pytest.raises(ValueError):
        ops.PyFunc(err_closure, [ms.float32], [(2,), (2,)], [ms.float32], [(2,)])
    del err_closure, err_payload
    gc.collect()
    assert err_ref() is None


def test_custom_pyfunc_compiled_graph_keeps_callback_alive():
    """
    Feature: Compiled graph keeps pyfunc alive via Primitive handle attribute.
    Description: Compile a Cell containing Custom(pyfunc), drop Python net/op/closure,
                 verify callback stays alive while graph exists, then release graph via del_net_res.
    Expectation: Callback remains registered while compiled graph lives and is reclaimed after del_net_res.
    """
    old_mode = context.get_context("mode")
    compiled_phases = set()
    try:
        context.set_context(mode=context.GRAPH_MODE)
        x1 = Tensor(np.array([1.0, 2.0, 3.0], dtype=np.float32))
        x2 = Tensor(np.array([4.0, 5.0, 6.0], dtype=np.float32))

        class _Net(nn.Cell):
            def __init__(self, op):
                super().__init__()
                self.op = op

            def construct(self, a, b):
                return self.op(a, b)

        payload = _Payload(5.0)
        payload_ref = weakref.ref(payload)
        closure = _make_closure(payload)
        op = ops.Custom(closure, x1.shape, ms.float32, "pyfunc")
        fn_id = op.fn_id
        op_ref = weakref.ref(op)
        net = _Net(op)
        net_ref = weakref.ref(net)

        net.compile(x1, x2)
        compiled_phases = set(net.compile_cache)
        assert len(compiled_phases) == 1

        net.compile_cache.clear()
        del net, op, closure, payload
        gc.collect()
        assert net_ref() is None
        assert get_pyfunc(fn_id) is not None
    finally:
        if compiled_phases:
            _cell_graph_executor.del_net_res(None, compiled_phases)
        context.set_context(mode=old_mode)

    gc.collect()
    assert op_ref() is None
    assert payload_ref() is None
    with pytest.raises(ValueError):
        get_pyfunc(fn_id)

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
"""Check that Adapter exports the actual native version-counter context."""

# This regression intentionally checks a private compatibility export.
# pylint: disable=protected-access
import numpy as np
import pytest

from mindspore import msadapter as msa
from mindspore._c_expression import _unsafe_set_version_counter
from mindspore.graph.api import _unsafe_preserve_version_counter


def test_version_counter_export_uses_native_context():
    """
    Feature: Adapter autograd version protection.
    Description: Resolve the Adapter entry and enter it with an empty tuple without device execution.
    Expectation: The export is the native context, not an empty compatibility guard.
    """
    assert msa.autograd._unsafe_preserve_version_counter is _unsafe_preserve_version_counter
    with msa.autograd._unsafe_preserve_version_counter(()):
        pass


@pytest.mark.parametrize("as_tuple", [False, True])
@pytest.mark.parametrize("raise_error", [False, True])
def test_version_counter_restores_real_tensor_without_device_ops(as_tuple, raise_error):
    """
    Feature: Adapter autograd version protection without device execution.
    Description: Change a real tensor's native version counter and exit normally or with an exception.
    Expectation: Single-tensor and tuple inputs restore the entry version and propagate the same exception.
    """
    value = msa.Tensor(np.array([1.0, 2.0], dtype=np.float32))
    initial_version = value._version
    argument = (value,) if as_tuple else value
    failure = ValueError("version protection probe")

    def change_version():
        with msa.autograd._unsafe_preserve_version_counter(argument):
            # Exercise the real C++ counter without depending on an in-place device kernel.
            _unsafe_set_version_counter([value], [initial_version + 1])
            assert value._version == initial_version + 1
            if raise_error:
                raise failure

    if raise_error:
        with pytest.raises(ValueError, match="version protection probe") as caught:
            change_version()
        assert caught.value is failure
    else:
        change_version()
    assert value._version == initial_version


def test_grad_override_preserves_call_arguments():
    """
    Feature: Adapter autograd override dispatch.
    Description: Call grad with a tensor-like override and explicit gradient options.
    Expectation: The override receives the original grad function, grouped inputs, and options.
    """
    calls = []
    sentinel = object()

    class OverrideTensor:
        """Tensor-like object that intercepts autograd without device execution."""

        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            calls.append((func, types, args, kwargs))
            return sentinel

    output, value = OverrideTensor(), OverrideTensor()
    result = msa.autograd.grad(output, value, grad_outputs=sentinel,
                               retain_graph=True, create_graph=True, allow_unused=True)
    assert result is sentinel
    assert calls == [(msa.autograd.grad, (OverrideTensor,), ((output,), (value,)),
                      {"grad_outputs": sentinel, "retain_graph": True, "create_graph": True,
                       "only_inputs": True, "allow_unused": True,
                       "is_grads_batched": False, "materialize_grads": False})]


@pytest.mark.parametrize("subclass", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_grad_override_candidate_order(subclass, reverse):
    """
    Feature: Autograd override candidate ordering and fallback.
    Description: Use distinct output/input types, optionally related, with the first candidate declining.
    Expectation: Subclasses precede bases, unrelated types follow argument order, and fallback succeeds.
    """
    calls = []
    sentinel = object()

    class First:
        """Record dispatch and decline the first attempt."""

        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            calls.append((cls, func, types, args, kwargs))
            return NotImplemented if len(calls) == 1 else sentinel

    second_base = First if subclass else object

    class Second(second_base):
        """A second candidate, optionally a subclass of the first."""

        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            calls.append((cls, func, types, args, kwargs))
            return NotImplemented if len(calls) == 1 else sentinel

    output, value = (Second(), First()) if reverse else (First(), Second())
    expected = (Second, First) if subclass or reverse else (First, Second)
    assert msa.autograd.grad(output, value) is sentinel
    assert tuple(call[0] for call in calls) == expected
    assert all(call[1] is msa.autograd.grad and call[2] == expected for call in calls)
    assert all(call[3] == ((output,), (value,)) for call in calls)


@pytest.mark.parametrize("distinct_types", [False, True])
def test_grad_override_all_candidates_decline(distinct_types):
    """
    Feature: Autograd override rejection.
    Description: Have one or two distinct override types reject grad with NotImplemented.
    Expectation: Each type is called once and TypeError is raised instead of returning NotImplemented.
    """
    calls = []

    class Declining:
        """Tensor-like override that cannot implement grad."""

        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            calls.append((cls, func, types, args, kwargs))
            return NotImplemented

    class Other(Declining):
        """A distinct declining candidate."""

    output = Declining()
    value = Other() if distinct_types else Declining()
    with pytest.raises(TypeError, match="no implementation found"):
        msa.autograd.grad(output, value)
    expected = (Other, Declining) if distinct_types else (Declining,)
    assert tuple(call[0] for call in calls) == expected
    assert all(call[1] is msa.autograd.grad and call[2] == expected for call in calls)
    assert all(call[3] == ((output,), (value,)) for call in calls)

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
"""Contract tests for the torch._subclasses name parity layer of MSAdapter.

MindSpore has no fake-tensor subsystem and this layer does not fake one: the contract is
that the imports ``torch``-written code performs succeed, ``is_fake`` stays honest and
non-raising, and every attempt to construct a fake tensor or fake mode fails loudly.
"""
# pylint: disable=wrong-import-order

# ``_subclasses`` mirrors a private torch package on purpose, so asserting on it is the contract.
# pylint: disable=protected-access

import mindspore
import pytest

from mindspore import msadapter  # noqa: F401  # pylint: disable=unused-import  registers the top-level alias

import msadapter as msa  # noqa: F401  # must precede torch: msadapter bootstraps the torch proxy
import msadapter._subclasses.fake_tensor as msa_fake_tensor
import msadapter._subclasses.functional_tensor as msa_functional_tensor
import torch

from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode, is_fake, unset_fake_temporarily
from torch._subclasses import FakeTensor as PackageFakeTensor
from torch._subclasses import FakeTensorMode as PackageFakeTensorMode
from torch._subclasses.functional_tensor import FunctionalTensor


def _make_meta_tensor():
    """Create a MindSpore meta tensor; a broken meta path must fail the test, not skip it."""
    with mindspore.DeviceCtx("meta"):
        return mindspore.mint.empty((2,))


def test_import_forms_used_by_hyperparallel():
    """
    Feature: The three import forms HyperParallel uses resolve through the torch proxy.
    Description: Imports from the submodule, from the package re-export, and through the
        functional_tensor attribute chain, then compares them to the canonical msadapter objects.
    Expectation: Every import succeeds and yields the identical object, so isinstance checks
        cannot be split by the proxy.
    """
    assert PackageFakeTensor is FakeTensor is msa_fake_tensor.FakeTensor
    assert PackageFakeTensorMode is FakeTensorMode is msa_fake_tensor.FakeTensorMode
    assert is_fake is msa_fake_tensor.is_fake
    assert unset_fake_temporarily is msa_fake_tensor.unset_fake_temporarily
    assert torch._subclasses.functional_tensor.FunctionalTensor is FunctionalTensor
    assert msa._subclasses.FakeTensor is FakeTensor


def test_is_fake_is_false_for_tensors():
    """
    Feature: is_fake on real and meta tensors.
    Description: Calls is_fake on a CPU tensor and on a MindSpore meta tensor.
    Expectation: False and a plain bool for both, because a meta tensor is not a fake tensor.
    """
    assert is_fake(msa.ones(2, 3)) is False
    meta_tensor = _make_meta_tensor()
    assert meta_tensor.device.type == "meta"
    assert is_fake(meta_tensor) is False


@pytest.mark.parametrize("value", [None, 7, 1.5, "fake", [1, 2], {"a": 1}, object(), FakeTensor, is_fake],
                         ids=["none", "int", "float", "str", "list", "dict", "object", "type", "callable"])
def test_is_fake_is_false_for_non_tensors(value):
    """
    Feature: is_fake never raises for ordinary inputs.
    Description: Calls is_fake on non-tensor objects of several kinds, including a class.
    Expectation: False without an exception.
    """
    assert is_fake(value) is False


def test_isinstance_against_fake_tensor_is_false():
    """
    Feature: isinstance checks against the placeholder FakeTensor.
    Description: Uses FakeTensor as the second argument for a real tensor and for non-tensors.
    Expectation: Always False, since no FakeTensor instance can exist.
    """
    assert isinstance(msa.ones(2, 3), FakeTensor) is False
    assert isinstance("fake", FakeTensor) is False


def test_construction_is_refused():
    """
    Feature: FakeTensor, FakeTensorMode and FunctionalTensor refuse construction.
    Description: Constructs each name, including FakeTensorMode with HyperParallel's tracer
        arguments (allow_non_fake_inputs/shape_env/static_shapes).
    Expectation: NotImplementedError naming the missing subsystem, never a silent real tensor
        or a no-op fake mode that would let real kernels run.
    """
    for factory in (FakeTensor, lambda: FakeTensor((2, 3)), FakeTensorMode, FunctionalTensor,
                    lambda: FakeTensorMode(allow_non_fake_inputs=True, shape_env=object(),
                                           static_shapes=True)):
        with pytest.raises(NotImplementedError, match="no fake-tensor subsystem"):
            factory()


def test_fake_tensor_is_not_a_tensor_subclass():
    """
    Feature: FakeTensor stays a placeholder rather than a Tensor.
    Description: Checks the base classes of FakeTensor.
    Expectation: Not a subclass of msadapter.Tensor, so construction cannot allocate storage.
    """
    assert not issubclass(FakeTensor, msa.Tensor)


def test_functional_tensor_metadata_fns_is_empty():
    """
    Feature: FunctionalTensor.metadata_fns supports module-level ``set(...)`` as HyperParallel does.
    Description: Converts metadata_fns to a set and iterates it.
    Expectation: Empty and iterable, because MSAdapter has no functionalization functions.
    """
    assert set(FunctionalTensor.metadata_fns) == set()
    assert not list(FunctionalTensor.metadata_fns)


def test_public_exports():
    """
    Feature: Public export lists of the parity modules.
    Description: Reads __all__ of fake_tensor.py, functional_tensor.py and the package.
    Expectation: Each __all__ lists exactly the promised names, and the package binds them all.
    """
    assert msa_fake_tensor.__all__ == ["FakeTensor", "FakeTensorMode", "is_fake", "unset_fake_temporarily"]
    assert msa_functional_tensor.__all__ == ["FunctionalTensor"]
    assert msa._subclasses.__all__ == ["FakeTensor", "FakeTensorMode", "FunctionalTensor"]
    for name in msa._subclasses.__all__:
        assert hasattr(msa._subclasses, name)


def test_unset_fake_temporarily_is_a_reentrant_noop():
    """
    Feature: unset_fake_temporarily import-compatible context manager.
    Description: Enter nested contexts, propagate an exception, and use it as a decorator.
    Expectation: Yields None, leaves no fake mode state, and always restores cleanly.
    """
    with unset_fake_temporarily() as first:
        assert first is None
        with unset_fake_temporarily() as second:
            assert second is None
    with pytest.raises(ValueError, match="sentinel"):
        with unset_fake_temporarily() as value:
            assert value is None
            raise ValueError("sentinel")

    @unset_fake_temporarily()
    def decorated(value):
        return value + 1

    assert decorated(1) == 2
    assert unset_fake_temporarily() is not None

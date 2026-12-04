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
"""Regression tests for independent Parameter autograd state and shared data."""

import gc
import weakref

import numpy as np
import pytest

from mindspore import msadapter as msa


@pytest.mark.parametrize("source_requires_grad", [False, True])
@pytest.mark.parametrize("parameter_requires_grad", [False, True])
@pytest.mark.parametrize("source_is_parameter", [False, True])
def test_parameter_keeps_source_gradient_flag(source_requires_grad, parameter_requires_grad, source_is_parameter):
    """
    Feature: Parameter construction.
    Description: Wrap a Tensor or Parameter with an independently requested gradient flag.
    Expectation: The source flag is unchanged, the result is a leaf and storage remains shared.
    """
    source = msa.arange(1, 3, dtype=msa.float32).requires_grad_(source_requires_grad)
    if source_is_parameter:
        source = msa.nn.Parameter(source, requires_grad=source_requires_grad)
    with msa.no_grad():
        parameter = msa.nn.Parameter(source, requires_grad=parameter_requires_grad)
    assert parameter is not source
    assert source.requires_grad == source_requires_grad
    assert parameter.requires_grad == parameter_requires_grad
    assert parameter.is_leaf
    assert parameter.data_ptr() == source.data_ptr()


@pytest.mark.parametrize("source_kind", ["no_grad_leaf", "grad_leaf", "nonleaf"])
@pytest.mark.parametrize("release_source", [False, True])
def test_parameter_gradient_lifetime_and_registration(source_kind, release_source):
    """
    Feature: Parameter autograd independence.
    Description: Register a parameter from a leaf or nonleaf source, optionally release it, and backpropagate.
    Expectation: Identity, analytical gradients, accumulation and clearing survive without source gradients.
    """
    source = msa.full((2, 2), 0.25, dtype=msa.float32).requires_grad_(source_kind != "no_grad_leaf")
    base = None
    if source_kind == "nonleaf":
        base = source
        source = base * 1.0
    source_flag = source.requires_grad
    source_ref = weakref.ref(source)
    parameter = msa.nn.Parameter(source)
    assert source.requires_grad == source_flag
    assert parameter.is_leaf and parameter.requires_grad
    module = msa.nn.Module()
    module.register_parameter("weight", parameter)
    assert dict(module.named_parameters())["weight"] is parameter
    if release_source:
        del source
        base = None
        gc.collect()
        assert source_ref() is None, "The lifetime check must actually release the source"
    for step, expected in enumerate((0.5, 1.0, 0.5)):
        if step == 2:
            parameter.grad = None
        (module.weight * module.weight).sum().backward()
        assert parameter.grad is not None
        np.testing.assert_array_equal(parameter.grad.asnumpy(), np.full((2, 2), expected))
    if not release_source:
        assert source.requires_grad == source_flag
        if base is not None:
            assert base.grad is None
        else:
            assert source.grad is None

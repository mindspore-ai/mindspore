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
"""Foreach multiplication aliases, fused boundaries and saved-input gradients."""
import numpy as np
import pytest
import mindspore as ms
from mindspore import Tensor, mint
from mindspore.mint import _foreach_mul_
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
@pytest.mark.parametrize('dtype', [ms.float16, ms.float32, ms.float64, ms.bfloat16, ms.int32])
@pytest.mark.parametrize('kind', ['scalar', 'scalars'])
@pytest.mark.parametrize('container', [list, tuple])
def test_foreach_mul_inplace_complex_real_input_rejected(dtype, kind, container):
    """
    Feature: mint._foreach_mul_ complex argument rejection.
    Description: Multiply real input lists by complex scalars with zero or nonzero imaginary parts.
    Expectation: Scalar and ScalarList slow paths report RuntimeError without a complex32 promotion error.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    for scalar in (1 + 2j, 2 + 0j):
        values = container([Tensor([1., 2.], dtype), Tensor([3., 4.], dtype)])
        kwargs = {'scalar': scalar} if kind == 'scalar' else {'scalars': container([scalar, scalar])}
        with pytest.raises(RuntimeError):
            _foreach_mul_(values, **kwargs)
            ms.runtime.synchronize()


def apply(values, kind, other=None):
    """Use the four distinct public overloads without a custom API parser."""
    if kind == 'scalar':
        return _foreach_mul_(self=values, scalar=2.)
    if kind == 'scalars':
        return _foreach_mul_(self=values, scalars=[2.] * len(values))
    if kind == 'list':
        multipliers = [Tensor([2., 2.], values[0].dtype) for _ in values] if other is None else other
        return _foreach_mul_(values, other=multipliers)
    return _foreach_mul_(values, other=Tensor(2., values[0].dtype) if other is None else other)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
@pytest.mark.parametrize('kind', ['scalar', 'scalars', 'list', 'tensor'])
@pytest.mark.parametrize('count', [1, 24, 25, 48, 49])
def test_foreach_mul_inplace_chunks(kind, count):
    """
    Feature: mint._foreach_mul_.
    Description: Exercise every overload around scalar-list24 and scalar/list48 chunks, then repeat with new values.
    Expectation: The original container and tensors retain their storage and expected products on both calls.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    values = [Tensor([float(i), 2.], ms.float32) for i in range(count)]
    originals = list(values)
    for step in (1, 2):
        assert apply(values, kind) is values
        for index, value in enumerate(values):
            assert value is originals[index]
            np.testing.assert_allclose(value.asnumpy(), np.array([index, 2.]) * 2. ** step)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
@pytest.mark.parametrize('kind', ['scalar', 'scalars', 'list', 'tensor'])
@pytest.mark.parametrize('dtype', [ms.float16, ms.float32, ms.bfloat16, ms.int32])
def test_foreach_mul_inplace_dtype(kind, dtype):
    """
    Feature: Foreach inplace result types.
    Description: Multiply homogeneous inputs through all overloads with integer-compatible scalar values.
    Expectation: Destination dtypes are retained and every element is multiplied by two.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    values = [Tensor([1, 2], dtype), Tensor([3, 4], dtype)]
    if kind == 'scalar':
        _foreach_mul_(values, scalar=2)
    elif kind == 'scalars':
        _foreach_mul_(values, scalars=[2, 2] if dtype == ms.int32 else [2., 2.])
    else:
        apply(values, kind)
    for actual, expected in zip(values, ([2, 4], [6, 8])):
        assert actual.dtype == dtype
        np.testing.assert_allclose(actual.float().asnumpy(), expected)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
@pytest.mark.parametrize('container', [list, tuple])
def test_foreach_mul_inplace_alias_versions(container):
    """
    Feature: TensorList mutation versions.
    Description: Mutate all three original tensors through a list or tuple.
    Expectation: The container is returned and every tensor version increases exactly once.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    values = container(Tensor([1., 2.], ms.float32) for _ in range(3))
    versions = [getattr(value, '_version') for value in values]
    assert apply(values, 'scalars') is values
    ms.runtime.synchronize()
    assert [getattr(value, '_version') for value in values] == [version + 1 for version in versions]


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
def test_foreach_mul_inplace_layout_broadcast():
    """
    Feature: Foreach inplace multiplication slow paths.
    Description: Mutate a strided view using broadcast and heterogeneous destinations using per-item scalars.
    Expectation: Logical destination elements, base storage and dtypes match the products.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    base = Tensor(np.arange(12, dtype=np.float32).reshape(3, 4))
    _foreach_mul_([base[:, ::2]], other=[Tensor([2., 3.], ms.float32)])
    expected = np.arange(12, dtype=np.float32).reshape(3, 4)
    expected[:, ::2] *= np.array([2., 3.])
    np.testing.assert_allclose(base.asnumpy(), expected)
    values = [Tensor([1., 2.], ms.float16), Tensor([3., 4.], ms.float32)]
    _foreach_mul_(values, scalars=[0.5, 1.5])
    for value, expected in zip(values, ([0.5, 1.], [4.5, 6.])):
        np.testing.assert_allclose(value.asnumpy(), expected)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
@pytest.mark.parametrize('kind', ['scalar', 'scalars', 'list', 'tensor'])
def test_foreach_mul_inplace_grad(kind):
    """
    Feature: Foreach multiplication backward.
    Description: Differentiate nonleaf destinations and a shared tensor multiplier.
    Expectation: Other gradients use saved original destinations, not already multiplied values.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)

    def function(first, second, other):
        values = [first * 2., second * 3.]
        if kind == 'list':
            apply(values, kind, [other, other + 1.])
        elif kind == 'tensor':
            apply(values, kind, other)
        else:
            apply(values, kind)
        return values[0].sum() + values[1].sum()

    grads = ms.grad(function, (0, 1, 2))(Tensor([1., 2.], ms.float32),
                                        Tensor([3., 4.], ms.float32), Tensor(2., ms.float32))
    expected = (([4., 4.], [9., 9.] if kind == 'list' else [6., 6.], 27.)
                if kind in ('list', 'tensor') else ([4., 4.], [6., 6.], 0.))
    for value, target in zip(grads, expected):
        np.testing.assert_allclose(value.asnumpy(), target)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
@pytest.mark.parametrize('kind', ['list', 'tensor'])
def test_foreach_mul_inplace_other_only_and_second(kind):
    """
    Feature: Conditional saved-input cloning and higher derivatives.
    Description: Differentiate only other for constant self, then a mixed derivative for a nonleaf self.
    Expectation: Original values produce gradient six and mixed derivative four.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)

    def other_only(other):
        values = [Tensor([1., 2.], ms.float32), Tensor([3.], ms.float32)]
        _foreach_mul_(values, other=[other, other] if kind == 'list' else other)
        return values[0].sum() + values[1].sum()

    np.testing.assert_allclose(ms.grad(other_only)(Tensor(2., ms.float32)).asnumpy(), 6.)

    def function(first, other):
        values = [first * 2.]
        _foreach_mul_(values, other=[other] if kind == 'list' else other)
        return values[0].sum()

    mixed = ms.grad(lambda first, other: ms.grad(function, 0)(first, other).sum(), 1)
    np.testing.assert_allclose(mixed(Tensor([1., 2.], ms.float32), Tensor(2., ms.float32)).asnumpy(), 4.)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
def test_foreach_mul_inplace_view_grad():
    """
    Feature: Foreach inplace view derivatives with multiplication.
    Description: Mutate two independent strided views and keep loss contributions outside the views.
    Expectation: Only mutated positions gain the multipliers in each original leaf gradient.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)

    def function(first, second):
        a, b = first * 2., second * 3.
        _foreach_mul_([a[1:3], b[::2]], scalars=[2., 3.])
        return a.sum() + b.sum()

    grads = ms.grad(function, (0, 1))(Tensor([1., 2., 3., 4.], ms.float32), Tensor([1., 2., 3., 4.], ms.float32))
    for value, expected in zip(grads, ([2., 4., 4., 2.], [9., 3., 9., 3.])):
        np.testing.assert_allclose(value.asnumpy(), expected)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
def test_foreach_mul_inplace_invalid():
    """
    Feature: Foreach inplace invalid input rules.
    Description: Supply empty/mismatched lists, non-scalar Tensor other, alpha and a differentiated leaf.
    Expectation: Unsupported inputs are rejected with the appropriate public exception category.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    value = Tensor([1., 2.], ms.float32)
    for args, kwargs in [(([],), {'scalar': 2}), (([value],), {'scalars': [2., 3.]}),
                         (([value],), {'other': []}), (([value],), {'other': Tensor([2.], ms.float32)})]:
        with pytest.raises(RuntimeError):
            _foreach_mul_(*args, **kwargs)
            ms.runtime.synchronize()
    with pytest.raises(TypeError):
        _foreach_mul_([value], scalar=2., alpha=2.)

    def function(first):
        _foreach_mul_([first], scalar=2.)
        return mint.sum(first)

    with pytest.raises(RuntimeError):
        ms.grad(function)(value)
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
@pytest.mark.parametrize('kind', ['list', 'tensor'])
def test_foreach_mul_inplace_self_only(kind):
    """
    Feature: Foreach mul self-only gradient and saved-input selection.
    Description: Differentiate only self with constant other, then differentiate sensitivity for two mutated inputs.
    Expectation: No saved-version error; gradients equal the fixed PTA reference for both overloads.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)

    def function(value, scale):
        other = Tensor(2., ms.float32)
        values = [value * 2., value * 3.]
        _foreach_mul_(values, other=[other, other + 1.] if kind == 'list' else other)
        return (values[0].sum() + values[1].sum()) * scale

    value, scale = Tensor([1., 2.], ms.float32), Tensor(3., ms.float32)
    first = ms.grad(function, 0)(value, scale)
    np.testing.assert_allclose(first.asnumpy(), [39., 39.] if kind == 'list' else [30., 30.])
    second = ms.grad(lambda x, sensitivity: ms.grad(function, 0)(x, sensitivity).sum(), 1)(value, scale)
    np.testing.assert_allclose(second.asnumpy(), 26. if kind == 'list' else 20.)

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
"""Ascend PyNative contracts and TensorList inplace integration checks."""
import numpy as np
import pytest
import mindspore as ms
from mindspore import Tensor, mint
from mindspore.mint import _foreach_add_
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
@pytest.mark.parametrize('dtype', [ms.float16, ms.float32, ms.float64, ms.bfloat16, ms.int32])
@pytest.mark.parametrize('kind', ['scalar', 'scalars', 'list', 'tensor'])
@pytest.mark.parametrize('container', [list, tuple])
def test_foreach_add_inplace_complex_real_input_rejected(dtype, kind, container):
    """
    Feature: mint._foreach_add_ complex argument rejection.
    Description: Use complex scalars or alpha, including zero imaginary parts, with real input lists.
    Expectation: Every overload reports RuntimeError instead of a complex32 promotion error or lost imaginary values.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    for scalar in (1 + 2j, 2 + 0j):
        values = container([Tensor([1., 2.], dtype), Tensor([3., 4.], dtype)])
        if kind == 'scalar':
            kwargs = {'scalar': scalar}
        elif kind == 'scalars':
            kwargs = {'scalars': container([scalar, scalar])}
        else:
            other = container([Tensor([1., 1.], dtype), Tensor([1., 1.], dtype)])
            kwargs = {'other': other if kind == 'list' else Tensor(1., dtype), 'alpha': scalar}
        with pytest.raises(RuntimeError):
            _foreach_add_(values, **kwargs)
            ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
@pytest.mark.parametrize('kind', ['scalar', 'scalars', 'list', 'tensor'])
@pytest.mark.parametrize('count', [1, 24, 25, 48, 49])
def test_foreach_add_inplace_chunks(kind, count):
    """
    Feature: mint._foreach_add_.
    Description: Exercise every overload across the List24 and Scalar48 limits.
    Expectation: All original tensors hold the expected sums and the container is returned unchanged.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    values = [Tensor([float(i), 2.], ms.float32) for i in range(count)]
    originals = list(values)
    if kind == 'scalar':
        output = _foreach_add_(self=values, scalar=2.)
    elif kind == 'scalars':
        output = _foreach_add_(self=values, scalars=[2.] * count)
    elif kind == 'list':
        output = _foreach_add_(values, other=[Tensor([1., 1.], ms.float32) for _ in values], alpha=2.)
    else:
        output = _foreach_add_(values, other=Tensor(1., ms.float32), alpha=2.)
    assert output is values
    for index, result in enumerate(output):
        assert result is originals[index]
        np.testing.assert_allclose(result.asnumpy(), [float(index) + 2., 4.])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
@pytest.mark.parametrize('container', [list, tuple])
def test_foreach_add_inplace_alias_and_versions(container):
    """
    Feature: TensorList inplace alias and version handling.
    Description: Mutate every list element without gradients, retaining the original Python container.
    Expectation: Every tensor version increases once, including elements after the first one.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    values = container(Tensor([float(i)], ms.float32) for i in range(3))
    versions = [getattr(item, '_version') for item in values]
    output = _foreach_add_(values, scalars=[1., 2., 3.])
    ms.runtime.synchronize()
    assert output is values
    assert [getattr(item, '_version') for item in values] == [version + 1 for version in versions]
    for index, value in enumerate(values):
        np.testing.assert_allclose(value.asnumpy(), [2. * index + 1.])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
def test_foreach_add_inplace_slow_layout_and_dtype():
    """
    Feature: mint._foreach_add_ slow routes.
    Description: Broadcast other tensors, mutate a non-dense destination and mix input dtypes.
    Expectation: Destination shapes and dtypes are retained while the logical elements are updated.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    base = Tensor(np.arange(12, dtype=np.float32).reshape(3, 4))
    target = base[:, ::2]
    other = Tensor([1., 2.], ms.float32)
    _foreach_add_([target], other=[other], alpha=2.)
    expected = np.arange(12, dtype=np.float32).reshape(3, 4)
    expected[:, ::2] += np.array([2., 4.])
    np.testing.assert_allclose(base.asnumpy(), expected)
    values = [Tensor([1., 2.], ms.float16), Tensor([3., 4.], ms.float32)]
    output = _foreach_add_(values, scalars=[0.5, 1.5])
    for item, dtype, expected_value in zip(output, (ms.float16, ms.float32), ([1.5, 2.5], [4.5, 5.5])):
        assert item.dtype == dtype
        np.testing.assert_allclose(item.asnumpy(), expected_value)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
@pytest.mark.parametrize('kind', ['scalar', 'scalars', 'list', 'tensor'])
def test_foreach_add_inplace_grad(kind):
    """
    Feature: mint._foreach_add_ reverse mode.
    Description: Differentiate mutated non-leaves and accumulate contributions to a shared scalar tensor.
    Expectation: Gradients match the original input multipliers and broadcast reduction.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)

    def function(first, second, other):
        values = [mint.mul(first, 2.), mint.mul(second, 3.)]
        if kind == 'scalar':
            _foreach_add_(values, scalar=2.)
        elif kind == 'scalars':
            _foreach_add_(values, scalars=[2., 3.])
        elif kind == 'list':
            _foreach_add_(values, other=[other, mint.add(other, 1.)], alpha=0.5)
        else:
            _foreach_add_(values, other=other, alpha=0.5)
        return mint.sum(values[0]) + mint.sum(values[1])

    gradients = ms.grad(function, (0, 1, 2))(Tensor([1., 2.], ms.float32),
                                            Tensor([3., 4.], ms.float32), Tensor(2., ms.float32))
    for actual, expected in zip(gradients, ([2., 2.], [3., 3.], 0. if kind in ('scalar', 'scalars') else 2.)):
        np.testing.assert_allclose(actual.asnumpy(), expected)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
@pytest.mark.parametrize('view_first', [False, True])
@pytest.mark.parametrize('reverse_loss', [False, True])
@pytest.mark.parametrize('synchronous', [False, True])
def test_foreach_add_inplace_mixed_views(view_first, reverse_loss, synchronous):
    """
    Feature: TensorList inplace view autograd.
    Description: Mutate an ordinary tensor and two independent views, varying list and loss order.
    Expectation: Every original leaf has the correct gradient with both synchronous and asynchronous execution.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE, pynative_synchronize=synchronous)

    def function(first, second, third):
        ordinary = mint.mul(first, 2.)
        base_a = mint.mul(second, 3.)
        base_b = mint.mul(third, 4.)
        values = [base_a[1:3], ordinary, base_b[::2]] if view_first else [ordinary, base_a[1:3], base_b[::2]]
        _foreach_add_(values, scalar=2.)
        losses = [mint.sum(ordinary) * 2., mint.sum(base_a) * 3., mint.sum(base_b) * 5.]
        if reverse_loss:
            losses.reverse()
        return losses[0] + losses[1] + losses[2]

    try:
        gradients = ms.grad(function, (0, 1, 2))(Tensor([1., 2.], ms.float32),
                                                Tensor([1., 2., 3., 4.], ms.float32),
                                                Tensor([1., 2., 3., 4.], ms.float32))
        for actual, expected in zip(gradients, ([4., 4.], [9.] * 4, [20.] * 4)):
            np.testing.assert_allclose(actual.asnumpy(), expected)
    finally:
        ms.set_context(pynative_synchronize=False)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
def test_foreach_add_inplace_leaf_rejected():
    """
    Feature: TensorList inplace leaf checks.
    Description: Mutate a leaf that is being differentiated.
    Expectation: The same invalid in-place leaf usage is rejected before backward.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)

    def function(value):
        _foreach_add_([value], scalar=1.)
        return mint.sum(value)

    with pytest.raises(RuntimeError):
        ms.grad(function)(Tensor([1., 2.], ms.float32))
        ms.runtime.synchronize()

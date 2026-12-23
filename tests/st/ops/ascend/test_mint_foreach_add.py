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
"""Ascend PyNative contracts for out-of-place foreach add."""
import numpy as np
import pytest
import mindspore as ms
from mindspore import mint, Tensor
from mindspore.mint import _foreach_add
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
@pytest.mark.parametrize('kind', ['list', 'tensor'])
@pytest.mark.parametrize('container', [list, tuple])
def test_foreach_add_float16_complex_alpha_rejected(kind, container):
    """
    Feature: mint._foreach_add complex alpha rejection.
    Description: Use both nonzero and zero imaginary alpha with float16 tensor operands.
    Expectation: The slow add path reports RuntimeError for incompatible complex alpha.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    for alpha in (1 + 2j, 2 + 0j):
        values = container([Tensor([1., 2.], ms.float16)])
        other = container([Tensor([1., 1.], ms.float16)]) if kind == 'list' else Tensor(1., ms.float16)
        with pytest.raises(RuntimeError):
            _foreach_add(values, other=other, alpha=alpha)
            ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
@pytest.mark.parametrize('dtype', ['float32', 'float64', 'bfloat16', 'int32', 'bool_'])
@pytest.mark.parametrize('kind', ['scalar', 'scalars'])
@pytest.mark.parametrize('container', [list, tuple])
def test_foreach_add_complex_scalar_promotion_and_cache(dtype, kind, container):
    """
    Feature: mint._foreach_add complex Scalar and ScalarList.
    Description: Vary complex values across both container types with the default cache enabled.
    Expectation: Real inputs promote correctly, preserve complex precision and retain their original values.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    source = np.array([1., 2.], dtype='float32' if dtype == 'bfloat16' else dtype.rstrip('_'))
    values = container(Tensor(source, getattr(ms, dtype)) for _ in range(2))
    output_dtype = ms.complex128 if dtype == 'float64' else ms.complex64
    numpy_dtype = np.complex128 if dtype == 'float64' else np.complex64
    for scalar in (1 + 2j, 1 - 3j, complex(1 + 2 ** -30, 2 + 2 ** -29), 1 + 2j):
        kwargs = {'scalar': scalar} if kind == 'scalar' else {'scalars': container([scalar, -scalar])}
        outputs = _foreach_add(values, **kwargs)
        for index, output in enumerate(outputs):
            value = -scalar if kind == 'scalars' and index else scalar
            assert output.dtype == output_dtype
            assert output is not values[index]
            np.testing.assert_array_equal(output.asnumpy(), source.astype(numpy_dtype) + numpy_dtype(value))
            original = values[index].float().asnumpy() if dtype == 'bfloat16' else values[index].asnumpy()
            np.testing.assert_array_equal(original, source)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
@pytest.mark.parametrize('kind', ['scalar', 'scalars', 'list', 'tensor'])
@pytest.mark.parametrize('count', [1, 16, 17, 24, 25, 48, 49])
def test_foreach_add_chunks_and_input_preservation(kind, count):
    """
    Feature: mint._foreach_add.
    Description: Exercise every overload across both fused chunk limits without input mutation.
    Expectation: New tuple outputs have the expected values and every original input retains its value.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    values = [Tensor([float(i), 2.], ms.float32) for i in range(count)]
    if kind == 'scalar':
        output = _foreach_add(self=values, scalar=2.)
    elif kind == 'scalars':
        output = _foreach_add(values, scalars=[2.] * count)
    elif kind == 'list':
        output = _foreach_add(values, other=[Tensor([1., 1.], ms.float32) for _ in values], alpha=2.)
    else:
        output = _foreach_add(values, other=Tensor(1., ms.float32), alpha=2.)
    assert isinstance(output, tuple) and len(output) == count
    for index, (original, actual) in enumerate(zip(values, output)):
        assert actual is not original
        np.testing.assert_allclose(actual.asnumpy(), [float(index) + 2., 4.])
        np.testing.assert_allclose(original.asnumpy(), [float(index), 2.])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
@pytest.mark.parametrize('dtype', [ms.float16, ms.float32, ms.bfloat16, ms.int32])
@pytest.mark.parametrize('kind', ['scalar', 'scalars', 'list', 'tensor'])
def test_foreach_add_dtypes_and_tuple(kind, dtype):
    """
    Feature: mint._foreach_add dtype and tuple inputs.
    Description: Run all four overloads with supported homogeneous dtypes.
    Expectation: The output keeps the input dtype when no category promotion is required.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    values = (Tensor([1, 2], dtype), Tensor([3, 4], dtype))
    if kind == 'scalar':
        output = _foreach_add(values, scalar=2)
    elif kind == 'scalars':
        output = _foreach_add(values, scalars=(2, 2) if dtype == ms.int32 else (2., 2.))
    elif kind == 'list':
        output = _foreach_add(values, other=(Tensor([1, 1], dtype), Tensor([1, 1], dtype)), alpha=2)
    else:
        output = _foreach_add(values, other=Tensor(1, dtype), alpha=2)
    for actual, expected in zip(output, ([3., 4.], [5., 6.])):
        assert actual.dtype == dtype
        np.testing.assert_allclose(actual.float().asnumpy(), expected)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
def test_foreach_add_layout_broadcast_and_promotion():
    """
    Feature: mint._foreach_add fallback and result type.
    Description: Add to strided input with broadcasting and mix tensor/scalar dtypes.
    Expectation: Broadcast shapes and output dtypes match tensor and weak Python scalar promotion.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    source = Tensor(np.arange(12, dtype=np.float32).reshape(3, 4))
    output = _foreach_add([source[:, ::2]], other=[Tensor([1., 2.], ms.float32)], alpha=2.)
    np.testing.assert_allclose(output[0].asnumpy(), np.arange(12).reshape(3, 4)[:, ::2] + [2., 4.])
    mixed = _foreach_add([Tensor([1., 2.], ms.float16)], other=[Tensor([0.5, 1.5], ms.float32)])
    assert mixed[0].dtype == ms.float32
    np.testing.assert_allclose(mixed[0].asnumpy(), [1.5, 3.5])
    for kwargs in ({'scalar': 0.5}, {'scalars': [0.5]}):
        promoted = _foreach_add([Tensor([1, 2], ms.int32)], **kwargs)
        assert promoted[0].dtype == ms.float32
        np.testing.assert_allclose(promoted[0].asnumpy(), [1.5, 2.5])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
@pytest.mark.parametrize('kind', ['scalar', 'scalars', 'list', 'tensor'])
def test_foreach_add_grad(kind):
    """
    Feature: mint._foreach_add reverse mode.
    Description: Differentiate each list element and a reused zero-dimensional other tensor.
    Expectation: Input gradients retain their factors and shared other receives summed reduced gradients.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)

    def function(first, second, other):
        values = [first * 2., second * 3.]
        if kind == 'scalar':
            output = _foreach_add(values, scalar=2.)
        elif kind == 'scalars':
            output = _foreach_add(values, scalars=[2., 3.])
        elif kind == 'list':
            output = _foreach_add(values, other=[other, other + 1.], alpha=0.5)
        else:
            output = _foreach_add(values, other=other, alpha=0.5)
        return mint.sum(output[0]) + mint.sum(output[1])

    gradients = ms.grad(function, (0, 1, 2))(Tensor([1., 2.], ms.float32), Tensor([3., 4.], ms.float32),
                                            Tensor(2., ms.float32))
    for actual, expected in zip(gradients, ([2., 2.], [3., 3.], 0. if kind in ('scalar', 'scalars') else 2.)):
        np.testing.assert_allclose(actual.asnumpy(), expected)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
def test_foreach_add_gradient_dtype():
    """
    Feature: mint._foreach_add mixed dtype backward.
    Description: Broadcast a float32 other against a float16 input.
    Expectation: Gradients reduce to each input shape and restore each input dtype.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)

    def function(first, second):
        return mint.sum(_foreach_add([first], other=[second], alpha=0.5)[0])

    gradients = ms.grad(function, (0, 1))(Tensor([[1., 2.], [3., 4.]], ms.float16),
                                         Tensor([1., 2.], ms.float32))
    assert gradients[0].dtype == ms.float16 and gradients[1].dtype == ms.float32
    np.testing.assert_allclose(gradients[0].asnumpy(), np.ones((2, 2)))
    np.testing.assert_allclose(gradients[1].asnumpy(), [1., 1.])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=2048.0)
@pytest.mark.parametrize('kind', ['empty', 'length', 'tensor_dim', 'scalar_alpha'])
def test_foreach_add_errors(kind):
    """
    Feature: mint._foreach_add invalid public calls.
    Description: Pass an empty list, mismatched sequences, non-scalar tensor other, or scalar alpha.
    Expectation: The target error class is raised inside the synchronized exception boundary.
    """
    ms.set_context(mode=ms.PYNATIVE_MODE)
    values = [Tensor([1., 2.], ms.float32)]
    with pytest.raises(TypeError if kind == 'scalar_alpha' else RuntimeError):
        if kind == 'empty':
            _foreach_add([], scalar=2.)
        elif kind == 'length':
            _foreach_add(values, scalars=[1., 2.])
        elif kind == 'tensor_dim':
            _foreach_add(values, other=Tensor([1.], ms.float32))
        else:
            _foreach_add(values, scalar=2., alpha=2.)
        ms.runtime.synchronize()

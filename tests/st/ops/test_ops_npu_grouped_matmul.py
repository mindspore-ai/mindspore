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
"""Public Ascend PyNative tests for mint.npu.npu_grouped_matmul."""

import numpy as np
import pytest

import mindspore as ms
from mindspore import Tensor, mint
from mindspore.mint.npu import npu_grouped_matmul
from mindspore._c_expression import MSContext

from tests.mark_utils import arg_mark


def _skip_on_a2(reason):
    """Skip variants unsupported by the Ascend 910B/910_93 (A2) CANN constraint."""
    soc = MSContext.get_instance().get_ascend_soc_version().lower()
    if "ascend950" not in soc:
        pytest.skip(reason)


def _configure():
    """Select the execution mode implemented by this interface."""
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")


def _values(shape, phase=0):
    """Return small binary fractions representable by all tested floating dtypes."""
    indices = np.arange(np.prod(shape), dtype=np.int32).reshape(shape)
    return ((indices + phase) % 17 - 8).astype(np.float32) / 32


def _compare(outputs, expected, dtype):
    """Check public output structure, metadata and values against NumPy."""
    assert isinstance(outputs, list)
    assert len(outputs) == len(expected)
    tolerance = 1e-2 if dtype == ms.bfloat16 else 1e-3
    for actual, reference in zip(outputs, expected):
        assert actual.dtype == dtype
        assert actual.shape == reference.shape
        values = actual.astype(ms.float32).asnumpy()
        assert np.isfinite(values).all()
        np.testing.assert_allclose(values, reference, rtol=tolerance, atol=tolerance)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=8.0)
@pytest.mark.parametrize('dtype', [ms.float16, ms.bfloat16, ms.float32])
@pytest.mark.parametrize('split_item', [0, 2])
def test_npu_grouped_matmul_independent(dtype, split_item):
    """
    Feature: mint.npu.npu_grouped_matmul.
    Description: Compare independent products and their combined output with bias.
    Expectation: The public aliases match and output values, shapes and dtypes agree with NumPy.
    """
    _configure()
    if dtype == ms.float32:
        _skip_on_a2("float32 non-quant grouped_matmul is not supported on Ascend910B (A2).")
    assert npu_grouped_matmul is mint.npu.npu_grouped_matmul
    x_values = [_values((16, 64)), _values((32, 64), 3)]
    weights = [_values((64, 32), 5), _values((64, 32), 7)]
    biases = [_values((32,), 1), _values((32,), 2)]
    bias_dtype = ms.float32 if dtype == ms.bfloat16 else dtype
    outputs = npu_grouped_matmul(
        [Tensor(value, dtype) for value in x_values], [Tensor(value, dtype) for value in weights],
        bias=[Tensor(value, bias_dtype) for value in biases], group_list=[], split_item=split_item)
    expected = [value @ weight + bias for value, weight, bias in zip(x_values, weights, biases)]
    if split_item == 2:
        expected = [np.concatenate(expected)]
    _compare(outputs, expected, dtype)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=8.0)
@pytest.mark.parametrize('tensor_metadata, split_item', [(False, 1), (False, 3), (True, 2), (True, 3)])
def test_npu_grouped_matmul_m_groups(tensor_metadata, split_item):
    """
    Feature: mint.npu.npu_grouped_matmul.
    Description: Use cumulative row-group ends with each overload's supported output split modes.
    Expectation: Integer-list separate/combined and Tensor combined outputs match NumPy products.
    """
    _configure()
    x_values = _values((48, 64))
    weights = [_values((64, 32), 2), _values((64, 32), 4)]
    metadata = Tensor([16, 48], ms.int64) if tensor_metadata else [16, 48]
    outputs = npu_grouped_matmul(
        [Tensor(x_values, ms.float16)], [Tensor(value, ms.float16) for value in weights],
        group_list=metadata, split_item=split_item, group_type=0 if tensor_metadata else None)
    expected = [x_values[:16] @ weights[0], x_values[16:] @ weights[1]]
    if split_item in (2, 3):
        expected = [np.concatenate(expected)]
    _compare(outputs, expected, ms.float16)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=8.0)
@pytest.mark.parametrize('group_list_type', [0, 1])
def test_npu_grouped_matmul_stacked_weight(group_list_type):
    """
    Feature: mint.npu.npu_grouped_matmul.
    Description: Use one stacked weight tensor with cumulative ends or explicit group sizes.
    Expectation: Both metadata encodings produce the same combined row-group products.
    """
    _configure()
    x_values = _values((48, 64))
    weight_values = _values((2, 64, 32), 3)
    metadata = [16, 48] if group_list_type == 0 else [16, 32]
    outputs = npu_grouped_matmul(
        [Tensor(x_values, ms.float16)], [Tensor(weight_values, ms.float16)],
        group_list=Tensor(metadata, ms.int64), split_item=3, group_type=0,
        group_list_type=group_list_type)
    expected = np.concatenate([x_values[:16] @ weight_values[0], x_values[16:] @ weight_values[1]])
    _compare(outputs, [expected], ms.float16)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=8.0)
def test_npu_grouped_matmul_k_groups():
    """
    Feature: mint.npu.npu_grouped_matmul.
    Description: Group the reduction dimension while preserving a transposed input view.
    Expectation: The one-element output list contains one matrix per reduction group.
    """
    _configure()
    x_storage = _values((128, 32))
    weight_values = _values((128, 64), 2)
    x_view = Tensor(x_storage, ms.float16).transpose(1, 0)
    outputs = npu_grouped_matmul(
        [x_view], [Tensor(weight_values, ms.float16)], group_list=Tensor([64, 128], ms.int64),
        split_item=3, group_type=2)
    expected = np.stack([x_storage[:64].T @ weight_values[:64], x_storage[64:].T @ weight_values[64:]])
    _compare(outputs, [expected], ms.float16)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=8.0)
def test_npu_grouped_matmul_transposed_weight():
    """
    Feature: mint.npu.npu_grouped_matmul.
    Description: Pass a weight view whose last two dimensions are transposed.
    Expectation: Output columns follow the logical weight shape and values match NumPy.
    """
    _skip_on_a2("transposeWeight is not supported for separated V1 grouped_matmul on Ascend910B (A2).")
    _configure()
    x_values = _values((32, 64))
    weight_storage = _values((128, 64), 3)
    weight_view = Tensor(weight_storage, ms.float16).transpose(1, 0)
    outputs = npu_grouped_matmul([Tensor(x_values, ms.float16)], [weight_view], group_list=[])
    _compare(outputs, [x_values @ weight_storage.T], ms.float16)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=8.0)
def test_npu_grouped_matmul_independent_batch_matrices():
    """
    Feature: mint.npu.npu_grouped_matmul.
    Description: Represent all batch matrices as independent 2D inputs in split mode zero.
    Expectation: Every output agrees with its NumPy batched-matmul reference slice.
    """
    _configure()
    x_values = _values((2, 3, 16, 64))
    weight_values = _values((64, 32), 5)
    matrix_values = x_values.reshape(-1, 16, 64)
    outputs = npu_grouped_matmul(
        [Tensor(value, ms.float16) for value in matrix_values],
        [Tensor(weight_values, ms.float16) for _ in matrix_values], group_list=[], split_item=0)
    expected = (x_values @ weight_values).reshape(-1, 16, 32)
    _compare(outputs, list(expected), ms.float16)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=8.0)
def test_npu_grouped_matmul_quantized_output_dtype():
    """
    Feature: mint.npu.npu_grouped_matmul.
    Description: Apply stacked float32 per-channel scales to stacked INT8 weights and request float16 output.
    Expectation: Scaled grouped products and output dtype match the independent NumPy calculation.
    """
    _configure()
    x_values = (np.arange(48 * 64).reshape(48, 64) % 7 - 3).astype(np.int8)
    weight_values = (np.arange(2 * 64 * 32).reshape(2, 64, 32) % 5 - 2).astype(np.int8)
    scales = np.full((2, 32), 0.125, np.float32)
    outputs = npu_grouped_matmul(
        [Tensor(x_values, ms.int8)], [Tensor(weight_values, ms.int8)],
        scale=[Tensor(scales, ms.float32)], group_list=Tensor([16, 48], ms.int64),
        split_item=3, group_type=0, output_dtype=ms.float16)
    x_int = x_values.astype(np.int32)
    weight_int = weight_values.astype(np.int32)
    expected = np.concatenate([x_int[:16] @ weight_int[0] * scales[0],
                               x_int[16:] @ weight_int[1] * scales[1]])
    _compare(outputs, [expected], ms.float16)


def _int4_inputs(weight_view):
    """Create signed INT4 storage and distinguish the selected backing group."""
    logical = ((np.arange(2 * 256 * 128).reshape(2, 256, 128) * 3 + 1) % 15 - 7).astype(np.int8)
    logical[0] = ((np.arange(256 * 128).reshape(256, 128) * 5 + 2) % 13 - 6).astype(np.int8)
    low = logical[..., 0::2].astype(np.uint8) & 15
    high = (logical[..., 1::2].astype(np.uint8) & 15) << 4
    packed = (low | high).view(np.int8)
    if weight_view == 'base':
        weight = Tensor(packed[1:2].copy(), ms.qint4x2)
    elif weight_view == 'reshape':
        weight = Tensor(packed[1].copy(), ms.qint4x2).reshape((1, 256, 64))
    else:
        weight = Tensor(packed, ms.qint4x2)[1:2]
    return logical[1], weight


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=8.0)
@pytest.mark.parametrize('weight_view', ['base', 'reshape', 'offset'])
def test_npu_grouped_matmul_int4_contiguous_weight(weight_view):
    """
    Feature: mint.npu.npu_grouped_matmul.
    Description: Use native packed INT4 base, reshape and offset views without changing their metadata.
    Expectation: All output columns match the logical INT4 reference and input metadata remains unchanged.
    """
    _configure()
    logical, weight = _int4_inputs(weight_view)
    assert weight.is_contiguous()
    before = (weight.shape, weight.stride(), weight.storage_offset())
    assert weight.storage_offset() == (16384 if weight_view == 'offset' else 0)
    x_values = _values((32, 256), 3)
    scales = np.full((1, 128), 0.125, np.float16)
    outputs = npu_grouped_matmul(
        [Tensor(x_values, ms.float16)], [weight], antiquant_scale=[Tensor(scales)],
        group_list=Tensor([32], ms.int64), split_item=3, group_type=0)
    expected = x_values @ (logical.astype(np.float32) * scales[0])
    _compare(outputs, [expected], ms.float16)
    assert (weight.shape, weight.stride(), weight.storage_offset()) == before


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=8.0)
def test_npu_grouped_matmul_int4_noncontiguous_weight():
    """
    Feature: mint.npu.npu_grouped_matmul.
    Description: Reject a native packed INT4 weight view with a noncontiguous reduction dimension.
    Expectation: The documented noncontiguous INT4 restriction raises ValueError before ACLNN execution.
    """
    _configure()
    logical, packed_weight = _int4_inputs('offset')
    weight = packed_weight[:, ::2, :]
    assert not weight.is_contiguous()
    x_values = Tensor(_values((32, logical.shape[0] // 2)), ms.float16)
    scale = Tensor(np.full((1, 128), 0.125, np.float16))
    metadata = Tensor([32], ms.int64)
    ms.runtime.synchronize()
    with pytest.raises(ValueError, match='noncontiguous native int4 weight'):
        npu_grouped_matmul([x_values], [weight], antiquant_scale=[scale],
                           group_list=metadata, split_item=3, group_type=0)
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=8.0)
def test_npu_grouped_matmul_keyword_only_parameters():
    """
    Feature: mint.npu.npu_grouped_matmul.
    Description: Pass bias positionally and an unknown keyword to the public generated parser.
    Expectation: Both calls are rejected as argument-type errors before execution.
    """
    _configure()
    x_values = [Tensor(_values((16, 64)), ms.float16)]
    weights = [Tensor(_values((64, 32)), ms.float16)]
    ms.runtime.synchronize()
    with pytest.raises(TypeError):
        npu_grouped_matmul(x_values, weights, None)
        ms.runtime.synchronize()
    ms.runtime.synchronize()
    with pytest.raises(TypeError):
        npu_grouped_matmul(x_values, weights, unknown_parameter=1)
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=8.0)
@pytest.mark.parametrize('group_type', [None, 1, 3])
def test_npu_grouped_matmul_invalid_tensor_group_type(group_type):
    """
    Feature: mint.npu.npu_grouped_matmul.
    Description: Exercise the Tensor overload with missing or invalid group_type.
    Expectation: A value error reports the required grouping-axis contract.
    """
    _configure()
    x_values = [Tensor(_values((32, 64)), ms.float16)]
    weights = [Tensor(_values((2, 64, 32)), ms.float16)]
    metadata = Tensor([16, 32], ms.int64)
    ms.runtime.synchronize()
    with pytest.raises(ValueError, match='group_type'):
        npu_grouped_matmul(x_values, weights, group_list=metadata,
                           split_item=3, group_type=group_type)
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=8.0)
def test_npu_grouped_matmul_list_overload_output_dtype():
    """
    Feature: mint.npu.npu_grouped_matmul.
    Description: Select the integer-list group_list overload and pass the ScalarType output_dtype.
    Expectation: The list overload is chosen (group_list=[...]) and output_dtype is not dropped.
    """
    _configure()
    x_values = _values((48, 64))
    weights = [_values((64, 32), 2), _values((64, 32), 4)]
    outputs = npu_grouped_matmul(
        [Tensor(x_values, ms.float16)], [Tensor(value, ms.float16) for value in weights],
        group_list=[16, 48], split_item=3, group_type=0, output_dtype=ms.float16)
    expected = np.concatenate([x_values[:16] @ weights[0], x_values[16:] @ weights[1]])
    _compare(outputs, [expected], ms.float16)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=8.0)
def test_npu_grouped_matmul_regular_overload_scale_dtype():
    """
    Feature: mint.npu.npu_grouped_matmul.
    Description: Select the Tensor group_list overload and pass the scale_dtype (*_dtype) keyword.
    Expectation: The Tensor overload is chosen and scale_dtype is accepted without changing values.
    """
    _configure()
    x_values = (np.arange(48 * 64).reshape(48, 64) % 7 - 3).astype(np.int8)
    weight_values = (np.arange(2 * 64 * 32).reshape(2, 64, 32) % 5 - 2).astype(np.int8)
    scales = np.full((2, 32), 0.125, np.float32)
    outputs = npu_grouped_matmul(
        [Tensor(x_values, ms.int8)], [Tensor(weight_values, ms.int8)],
        scale=[Tensor(scales, ms.float32)], group_list=Tensor([16, 48], ms.int64),
        split_item=3, group_type=0, output_dtype=ms.float16, scale_dtype=ms.float32)
    x_int = x_values.astype(np.int32)
    weight_int = weight_values.astype(np.int32)
    expected = np.concatenate([x_int[:16] @ weight_int[0] * scales[0],
                               x_int[16:] @ weight_int[1] * scales[1]])
    _compare(outputs, [expected], ms.float16)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=8.0)
def test_npu_grouped_matmul_group_list_none_independent():
    """
    Feature: mint.npu.npu_grouped_matmul Tensor overload with group_list=None.
    Description: Pass group_type=-1 and no group_list for independent per-pair products.
    Expectation: Separate outputs match NumPy products instead of failing on the CANN version.
    """
    _configure()
    x_values = [_values((16, 64)), _values((32, 64), 3)]
    weights = [_values((64, 32), 5), _values((64, 32), 7)]
    outputs = npu_grouped_matmul(
        [Tensor(value, ms.float16) for value in x_values],
        [Tensor(value, ms.float16) for value in weights],
        group_list=None, group_type=-1, split_item=0)
    expected = [value @ weight for value, weight in zip(x_values, weights)]
    _compare(outputs, expected, ms.float16)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=8.0)
def test_npu_grouped_matmul_list_weight_rank_rejected():
    """
    Feature: mint.npu.npu_grouped_matmul integer-list overload weight rank.
    Description: Pass a 3-D weight tensor to the List overload.
    Expectation: Infer rejects it because list-overload weights must be 2-D.
    """
    _configure()
    x_values = [Tensor(_values((32, 64)), ms.float16)]
    weight_values = [Tensor(_values((2, 64, 32)), ms.float16)]
    ms.runtime.synchronize()
    with pytest.raises(ValueError, match='2 dimensional'):
        npu_grouped_matmul(x_values, weight_values, group_list=[16, 32], split_item=0)
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=8.0)
@pytest.mark.parametrize('split_item', [2, 3])
def test_npu_grouped_matmul_group_list_none_multi_combined(split_item):
    """
    Feature: mint.npu.npu_grouped_matmul Tensor overload combined output.
    Description: Pass multiple x, weight and bias matrices with group_type=0 and no group_list.
    Expectation: The combined output contains the concatenated independent products.
    """
    _configure()
    x_values = [_values((16, 64)), _values((32, 64), 3), _values((8, 64), 5)]
    weights = [_values((64, 32), 7), _values((64, 32), 11), _values((64, 32), 13)]
    biases = [_values((32,), 1), _values((32,), 2), _values((32,), 3)]
    outputs = npu_grouped_matmul(
        [Tensor(value, ms.float16) for value in x_values],
        [Tensor(value, ms.float16) for value in weights],
        bias=[Tensor(value, ms.float16) for value in biases],
        group_list=None, group_type=0, split_item=split_item)
    expected = [np.concatenate([x @ weight + bias
                                for x, weight, bias in zip(x_values, weights, biases)])]
    _compare(outputs, expected, ms.float16)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=8.0)
def test_npu_grouped_matmul_group_list_none_minus1_split2_rejected():
    """
    Feature: mint.npu.npu_grouped_matmul Tensor overload combined output.
    Description: Ask for split_item=2 with group_list=None and group_type=-1.
    Expectation: Infer rejects it because group_type=-1 supports only split_item 0 or 1.
    """
    _configure()
    x_values = [Tensor(_values((32, 64)), ms.float16)]
    weights = [Tensor(_values((64, 32)), ms.float16)]
    ms.runtime.synchronize()
    with pytest.raises(ValueError, match='group_list'):
        npu_grouped_matmul(x_values, weights, group_list=None, group_type=-1, split_item=2)
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=8.0)
def test_npu_grouped_matmul_group_list_none_k_group_split2_rejected():
    """
    Feature: mint.npu.npu_grouped_matmul Tensor overload combined output.
    Description: Ask for split_item=2 with group_list=None and group_type=2.
    Expectation: Infer rejects it because K-axis grouping requires explicit group metadata.
    """
    _configure()
    x_values = [Tensor(_values((32, 64)), ms.float16)]
    weights = [Tensor(_values((64, 32)), ms.float16)]
    ms.runtime.synchronize()
    with pytest.raises(ValueError, match='group_list'):
        npu_grouped_matmul(x_values, weights, group_list=None, group_type=2, split_item=2)
        ms.runtime.synchronize()

@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=8.0)
@pytest.mark.parametrize('group_type', [0, 2])
@pytest.mark.parametrize('split_item', [0, 1])
def test_npu_grouped_matmul_group_list_none_group_type_split_rejected(group_type, split_item):
    """
    Feature: mint.npu.npu_grouped_matmul Tensor overload group_list=None contract.
    Description: Use split_item 0/1 with group_type=0 or 2 and no group_list.
    Expectation: Infer rejects it because None with split_item<2 supports only group_type=-1.
    """
    _configure()
    x_values = [Tensor(_values((16, 64)), ms.float16), Tensor(_values((32, 64), 3), ms.float16)]
    weights = [Tensor(_values((64, 32), 5), ms.float16), Tensor(_values((64, 32), 7), ms.float16)]
    with pytest.raises(ValueError, match='supports only group_type=-1'):
        npu_grouped_matmul(x_values, weights, group_list=None, group_type=group_type, split_item=split_item)
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=8.0)
def test_npu_grouped_matmul_group_list_none_stacked_weight_rejected():
    """
    Feature: mint.npu.npu_grouped_matmul Tensor overload group_list=None contract.
    Description: Use a single 3-D stacked weight with split_item=0 and no group_list.
    Expectation: Infer rejects it because None with split_item<2 requires separate 2-D weights.
    """
    _configure()
    x_values = [Tensor(_values((16, 64)), ms.float16), Tensor(_values((32, 64), 3), ms.float16)]
    weight = Tensor(_values((2, 64, 32)), ms.float16)
    with pytest.raises(ValueError, match='stacked weight'):
        npu_grouped_matmul(x_values, [weight], group_list=None, group_type=-1, split_item=0)
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=8.0)
def test_npu_grouped_matmul_group_list_none_empty_tensor_rejected():
    """
    Feature: mint.npu.npu_grouped_matmul Tensor overload group_list contract.
    Description: Pass a zero-length Tensor group_list.
    Expectation: Infer rejects it; an empty Tensor is not equivalent to None or group_list=[].
    """
    _configure()
    x_values = [Tensor(_values((16, 64)), ms.float16)]
    weights = [Tensor(_values((64, 32)), ms.float16)]
    empty_group = Tensor(np.array([], dtype=np.int64), ms.int64)
    with pytest.raises(ValueError, match='must not be empty'):
        npu_grouped_matmul(x_values, weights, group_list=empty_group, group_type=-1, split_item=0)
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=8.0)
@pytest.mark.parametrize('split_item', [2, 3])
def test_npu_grouped_matmul_group_list_none_3d_x_combined_rejected(split_item):
    """
    Feature: mint.npu.npu_grouped_matmul Tensor overload combined output.
    Description: Use 3-D x matrices with group_type=0, split_item=2/3 and no group_list.
    Expectation: Infer rejects it because the None combined path requires 2-D x matrices.
    """
    _configure()
    x_values = [Tensor(_values((2, 16, 64)), ms.float16), Tensor(_values((2, 32, 64), 3), ms.float16)]
    weights = [Tensor(_values((64, 32), 5), ms.float16), Tensor(_values((64, 32), 7), ms.float16)]
    with pytest.raises(ValueError, match='2-D x'):
        npu_grouped_matmul(x_values, weights, group_list=None, group_type=0, split_item=split_item)
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=8.0)
def test_npu_grouped_matmul_group_list_none_act_type_rejected():
    """
    Feature: mint.npu.npu_grouped_matmul Tensor overload group_list=None contract.
    Description: Request activation with group_list=None.
    Expectation: Infer rejects it because activation requires explicit group metadata.
    """
    _configure()
    x_values = [Tensor(_values((16, 64)), ms.float16), Tensor(_values((32, 64), 3), ms.float16)]
    weights = [Tensor(_values((64, 32), 5), ms.float16), Tensor(_values((64, 32), 7), ms.float16)]
    with pytest.raises(ValueError, match='act_type'):
        npu_grouped_matmul(x_values, weights, group_list=None, group_type=-1, split_item=0, act_type=1)
        ms.runtime.synchronize()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level1', card_mark='onecard', mem_peak=8.0)
def test_npu_grouped_matmul_tuning_config_out_of_range_rejected():
    """
    Feature: mint.npu.npu_grouped_matmul tuning_config boundary.
    Description: Use a tuning hint larger than the maximum x rows.
    Expectation: Infer rejects it; the first tuning value must be within [0, max x rows].
    """
    _configure()
    x_values = [Tensor(_values((16, 64)), ms.float16), Tensor(_values((32, 64), 3), ms.float16),
                Tensor(_values((64, 64), 5), ms.float16)]
    weights = [Tensor(_values((64, 32), 7), ms.float16), Tensor(_values((64, 32), 9), ms.float16),
               Tensor(_values((64, 32), 11), ms.float16)]
    with pytest.raises(ValueError, match='tuning_config'):
        npu_grouped_matmul(x_values, weights, group_list=None, group_type=0, split_item=2,
                           tuning_config=[65])
        ms.runtime.synchronize()

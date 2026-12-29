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
"""Ascend storage layout and gradient tests for npu_format_cast."""
import numpy as np
import pytest

import mindspore as ms
from mindspore import Tensor, mint
from mindspore._c_expression import MSContext
from mindspore.mint.npu import npu_format_cast
from tests.mark_utils import arg_mark


@pytest.fixture(autouse=True)
def pynative_context():
    """Run through the public Ascend eager API."""
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")


def make_data(shape, dtype=ms.float16):
    """Give adjacent rows, columns and batches different values."""
    data = (np.arange(np.prod(shape)).reshape(shape) % 127).astype(np.float32)
    return Tensor(data, dtype).move_to("Ascend")


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
@pytest.mark.parametrize("shape", [(15, 17), (2, 19, 47)])
@pytest.mark.parametrize("dtype", [ms.float16, ms.bfloat16, ms.float32, ms.int8, ms.int32])
def test_npu_format_cast_roundtrip(shape, dtype):
    """
    Feature: Physical ND and FRACTAL_NZ layouts.
    Description: Use non-aligned shapes and compare the complete logical tensor after conversion in both directions.
    Expectation: Logical dtype and shape are unchanged. The NZ buffer accounts for physical padding.
    """
    x = make_data(shape, dtype)
    y = npu_format_cast(input=x, acl_format=29)
    assert y.shape == x.shape and y.dtype == x.dtype
    assert y.untyped_storage().nbytes() > x.untyped_storage().nbytes()
    z = npu_format_cast(y, 2)
    np.testing.assert_array_equal(z.astype(ms.float32).asnumpy(), x.astype(ms.float32).asnumpy())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
def test_npu_format_cast_reference():
    """
    Feature: Tensor format reference.
    Description: Convert by positional and keyword references with different shapes and types.
    Expectation: Only the storage format is inherited. Both directions preserve all data.
    """
    x = make_data((31, 59))
    ref = npu_format_cast(make_data((16, 32), ms.int8), 29)
    for y in (npu_format_cast(x, ref), npu_format_cast(x, dst=ref)):
        assert y.shape == x.shape and y.dtype == x.dtype
        assert y.untyped_storage().nbytes() == 32 * 64 * 2
        np.testing.assert_array_equal(npu_format_cast(y, x).asnumpy(), x.asnumpy())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
def test_npu_format_cast_same():
    """
    Feature: Identity and scalar tensor overload precedence.
    Description: Use ND, a scalar tensor reference and an already packed destination.
    Expectation: No extra storage is allocated for a matching format.
    """
    x = make_data((31, 59))
    ref = Tensor(29, ms.int64).move_to("Ascend")
    for y in (npu_format_cast(x, 2), npu_format_cast(x, ref)):
        assert y.data_ptr() == x.data_ptr()
    packed = npu_format_cast(x, 29)
    assert npu_format_cast(packed, packed).data_ptr() == packed.data_ptr()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
def test_npu_format_cast_base_alias():
    """
    Feature: Layout changes between base formats.
    Description: Relabel the same two dimensional input several times before a private conversion.
    Expectation: NCHW, NHWC and ND conversions share storage and the final round trip is exact.
    """
    x = make_data((15, 17))
    expected = x.asnumpy().copy()
    for code in (0, 1, 2):
        assert npu_format_cast(x, code).data_ptr() == x.data_ptr()
    np.testing.assert_array_equal(npu_format_cast(npu_format_cast(x, 29), 2).asnumpy(), expected)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
def test_npu_format_cast_base_view():
    """
    Feature: Ascend 910B storage conversion for views.
    Description: Change shape or offset before conversion and transpose a packed matrix before unpacking.
    Expectation: Shape, offset, strides and all logical values are preserved.
    """
    if "910b" not in MSContext.get_instance().get_ascend_soc_version().lower():
        pytest.skip("The base storage fallback requires Ascend 910B.")
    x = make_data((32, 64))
    for view in (x.reshape(-1), x.transpose(1, 0), x[1:31]):
        packed = npu_format_cast(view, 29)
        assert packed.stride() == view.stride() and packed.storage_offset() == view.storage_offset()
        np.testing.assert_array_equal(npu_format_cast(packed, 2).asnumpy(), view.asnumpy())
    transposed = npu_format_cast(x, 29).transpose(1, 0)
    np.testing.assert_array_equal(npu_format_cast(transposed, 2).asnumpy(), x.asnumpy().T)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
def test_npu_format_cast_view():
    """
    Feature: Non-contiguous ND source.
    Description: Transpose before conversion, passing dtype hints as a type and a scalar number.
    Expectation: The materialized NZ tensor preserves the logical view.
    """
    x = make_data((17, 19))
    y = npu_format_cast(x.transpose(1, 0), 29, customize_dtype=ms.float16, input_dtype=5)
    np.testing.assert_array_equal(npu_format_cast(y, 2).asnumpy(), x.asnumpy().T)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
def test_npu_format_cast_tiling():
    """
    Feature: Int32 storage with different C0 sizes on Ascend 910B.
    Description: Override the default block width with the int32 layout.
    Expectation: Widths of 16 and 8 produce distinct buffer sizes and exact round trips.
    """
    if "910b" not in MSContext.get_instance().get_ascend_soc_version().lower():
        pytest.skip("Ascend 910B supports explicit int32 tiling.")
    x = make_data((15, 17), ms.int32)
    for hint, logical, size in ((None, None, 2048), (ms.int32, None, 1536), (3, None, 1536),
                                (None, ms.int32, 1536), (ms.float16, 3, 2048)):
        y = npu_format_cast(x, 29, customize_dtype=hint, input_dtype=logical)
        assert y.untyped_storage().nbytes() == size
        np.testing.assert_array_equal(npu_format_cast(y, 2).asnumpy(), x.asnumpy())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
def test_npu_format_cast_input_dtype():
    """
    Feature: Interaction of logical dtype and physical block width.
    Description: Set only input_dtype and then override it for tiling with customize_dtype.
    Expectation: C0 changes from 8 to 16 while all float32 values are preserved.
    """
    x = make_data((15, 17), ms.float32)
    for block_type, size in ((None, 1536), (ms.float16, 2048)):
        y = npu_format_cast(x, 29, input_dtype=ms.float32, customize_dtype=block_type)
        assert y.untyped_storage().nbytes() == size
        back = npu_format_cast(y, 2, input_dtype=ms.float32, customize_dtype=block_type)
        np.testing.assert_array_equal(back.asnumpy(), x.asnumpy())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
def test_npu_format_cast_rank_four():
    """
    Feature: CANN image descriptor.
    Description: Request NZ for an NCHW tensor and the same shape marked ND.
    Expectation: Ascend 950 rejects both and Ascend 910B preserves the data through its fallback.
    """
    for relabel in (False, True):
        x = make_data((2, 3, 16, 16))
        if relabel:
            x = npu_format_cast(x, 2)
        if "950" in MSContext.get_instance().get_ascend_soc_version():
            with pytest.raises(RuntimeError, match=r"aclnnNpuFormatCast(?:CalculateSizeAndFormat|GetWork[Ss]paceSize)"):
                npu_format_cast(x, 29)
                ms.runtime.synchronize()
        else:
            y = npu_format_cast(x, 29)
            np.testing.assert_array_equal(npu_format_cast(y, 2).asnumpy(), x.asnumpy())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
def test_npu_format_cast_packed():
    """
    Feature: Packed int4 input on Ascend 910B.
    Description: Cast packed bytes with rank-specific base descriptors to NZ and back.
    Expectation: A pair of logical elements still occupies a single byte after both conversions.
    """
    if "910b" not in MSContext.get_instance().get_ascend_soc_version().lower():
        pytest.skip("Packed INT4 conversion through the legacy path requires Ascend 910B.")
    for shape in ((2, 32, 64), (2, 3, 32, 64)):
        x = make_data(shape, ms.uint8)
        y = npu_format_cast(x, 29, input_dtype=285)
        assert y.untyped_storage().nbytes() == x.untyped_storage().nbytes()
        np.testing.assert_array_equal(npu_format_cast(y, 2, input_dtype=285).asnumpy(), x.asnumpy())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
def test_npu_format_cast_word():
    """
    Feature: Interpret a 32-bit storage buffer with an equal-width logical dtype.
    Description: Use a float32 input descriptor for int32 storage.
    Expectation: Each bit pattern survives and the caller still receives an int32 tensor.
    """
    x = make_data((15, 17), ms.int32)
    y = npu_format_cast(x, 29, input_dtype=ms.float32)
    assert y.dtype == x.dtype and y.untyped_storage().nbytes() == 1536
    np.testing.assert_array_equal(npu_format_cast(y, 2, input_dtype=ms.float32).asnumpy(), x.asnumpy())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
def test_npu_format_cast_legacy_base():
    """
    Feature: Image and volume storage groups on Ascend 910B.
    Description: Request a different base format after padding, including a row at a nonzero offset.
    Expectation: Unpacking preserves all logical values and the requested row.
    """
    if "910b" not in MSContext.get_instance().get_ascend_soc_version().lower():
        pytest.skip("Image and volume layouts require Ascend 910B.")
    x = make_data((10, 4), ms.float32)
    y = npu_format_cast(x, 3)
    np.testing.assert_array_equal(npu_format_cast(y[1], 0).asnumpy(), x.asnumpy()[1])
    np.testing.assert_array_equal(npu_format_cast(y, 0).asnumpy(), x.asnumpy())
    x = make_data((4, 8, 28, 28), ms.float32)
    view = npu_format_cast(x, 3).reshape(4, -1)
    np.testing.assert_array_equal(npu_format_cast(view, 0).asnumpy(), x.asnumpy().reshape(4, -1))
    for shape, target in (((2, 2, 4, 4), 3), ((2, 2, 2, 2, 4), 32), ((2, 2, 2, 2, 4), 33)):
        x = make_data(shape)
        y = npu_format_cast(npu_format_cast(x, 2), target)
        np.testing.assert_array_equal(npu_format_cast(y, 2).asnumpy(), x.asnumpy())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
def test_npu_format_cast_image():
    """
    Feature: Image layout on Ascend 910B.
    Description: Cast an NCHW input with a non-aligned channel count to NC1HWC0.
    Expectation: Channel padding is reflected in the storage size and the reverse cast restores the image.
    """
    if "910b" not in MSContext.get_instance().get_ascend_soc_version().lower():
        pytest.skip("The NC1HWC0 image case requires Ascend 910B.")
    x = make_data((2, 3, 4, 4))
    y = npu_format_cast(x, 3)
    assert y.untyped_storage().nbytes() == 2 * 16 * 4 * 4 * 2
    np.testing.assert_array_equal(npu_format_cast(y, 0).asnumpy(), x.asnumpy())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
@pytest.mark.parametrize("use_reference", [False, True])
def test_npu_format_cast_backward(use_reference):
    """
    Feature: Gradient of the two format cast overloads.
    Description: Differentiate the logical layout conversion with respect to its data tensor.
    Expectation: Every input element receives the incoming unit gradient.
    """
    x = make_data((16, 32))
    target = npu_format_cast(x, 29) if use_reference else 29
    dx = ms.grad(lambda value: npu_format_cast(value, target))(x)
    np.testing.assert_array_equal(dx.asnumpy(), np.ones(x.shape, np.float16))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
def test_npu_format_cast_backward_reference():
    """
    Feature: Tensor overload with an explicit gradient.
    Description: Differentiate with a nonuniform gradient and a reference of a different shape.
    Expectation: The input gradient is unchanged and the reference gradient is zero.
    """
    x = make_data((15, 17))
    ref = npu_format_cast(make_data((16, 32)), 29)
    sensitivity = make_data(x.shape)
    grad = ms.ops.GradOperation(get_all=True, sens_param=True)(npu_format_cast)
    dx, dref = grad(x, ref, sensitivity)
    np.testing.assert_array_equal(dx.asnumpy(), sensitivity.asnumpy())
    np.testing.assert_array_equal(dref.asnumpy(), np.zeros(ref.shape, np.float16))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard')
def test_npu_format_cast_bad_format():
    """
    Feature: Unsupported format.
    Description: Request an unknown format identifier.
    Expectation: The invalid identifier is rejected.
    """
    with pytest.raises((ValueError, RuntimeError), match="acl_format"):
        mint.npu.npu_format_cast(make_data((16, 32)), 999)
        ms.runtime.synchronize()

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
"""PyNative readback of Ascend tensors with explicit storage layouts."""
from pathlib import Path

import numpy as np
import pytest

import mindspore as ms
from mindspore.ops import CustomOpBuilder
from tests.mark_utils import arg_mark


@pytest.fixture(scope="module", name="layout_reader")
def _build_layout_reader(tmp_path_factory):
    """Load a producer of descriptors over buffers packed independently in NumPy."""
    ms.set_device("Ascend")
    ms.set_context(mode=ms.PYNATIVE_MODE)
    source = Path(__file__).parent / "jit_test_files" / "ascend_layout_readback.cpp"
    build_dir = tmp_path_factory.mktemp("layout_readback")
    return CustomOpBuilder("ascend_layout_readback", [str(source)], backend="Ascend", build_dir=str(build_dir),
                           cflags="-DENABLE_PYTHON", ldflags="-lmindspore_common").load()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=4.00)
@pytest.mark.parametrize("alias", [True, False])
def test_nhwc_readback(layout_reader, alias):
    """
    Feature: Ascend NHWC device-to-host copies.
    Description: Compare a metadata-only NHWC label with physically transposed storage.
    Expectation: Both restore the same NCHW values and leave the original device buffer untouched.
    """
    expected = np.arange(2 * 3 * 7 * 7, dtype=np.float16).reshape(2, 3, 7, 7)
    physical = expected if alias else expected.transpose(0, 2, 3, 1).copy()
    raw = ms.Tensor(physical).move_to("Ascend")
    result = layout_reader.describe_storage(raw, expected.shape, False, alias)
    assert result.data_ptr() == raw.data_ptr()
    np.testing.assert_array_equal(result.asnumpy(), expected)
    np.testing.assert_array_equal(raw.asnumpy(), physical)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=4.00)
@pytest.mark.parametrize("tile", [8, 16])
@pytest.mark.parametrize("shape", [(15, 17), (16, 32), (2, 19, 17)])
def test_fractal_nz_readback(layout_reader, shape, tile):
    """
    Feature: Ascend FRACTAL_NZ device-to-host copies.
    Description: Pack int32 matrices with different tile widths, including equal-capacity layouts.
    Expectation: Readback uses the physical tile width, handles batches, and omits padding.
    """
    expected = np.arange(np.prod(shape), dtype=np.int32).reshape(shape)
    rows, cols = shape[-2:]
    padding = [(0, 0)] * (len(shape) - 2) + [(0, -rows % 16), (0, -cols % tile)]
    padded = np.pad(expected, padding, constant_values=-1)
    blocks = padded.reshape(*shape[:-2], padded.shape[-2] // 16, 16, padded.shape[-1] // tile, tile)
    physical = np.moveaxis(blocks, -2, -4).copy()
    raw = ms.Tensor(physical).move_to("Ascend")
    result = layout_reader.describe_storage(raw, shape, True, False)
    assert result.data_ptr() == raw.data_ptr()
    np.testing.assert_array_equal(result.asnumpy(), expected)
    np.testing.assert_array_equal(result.transpose(-1, -2).asnumpy(), expected.swapaxes(-1, -2))
    np.testing.assert_array_equal(result[:1].asnumpy(), expected[:1])
    np.testing.assert_array_equal(raw.asnumpy(), physical)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=4.00)
def test_fractal_nz_invalid_storage(layout_reader):
    """
    Feature: Ascend FRACTAL_NZ storage validation.
    Description: Supply enough bytes but exchange the tile counts of the two matrix axes.
    Expectation: Reject the inconsistent descriptor before decoding the host buffer.
    """
    raw = ms.Tensor(np.zeros((1, 2, 16, 16), np.int32)).move_to("Ascend")
    result = layout_reader.describe_storage(raw, (16, 32), True, False)
    with pytest.raises(RuntimeError, match="Invalid FRACTAL_NZ storage"):
        result.asnumpy()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=4.00)
@pytest.mark.parametrize("tile", [8, 16])
def test_fractal_nz_views(layout_reader, tile):
    """
    Feature: Logical views over an NZ allocation.
    Description: Read producer-restored views and views created from a packed matrix in PyNative.
    Expectation: Slices, transposes and their composition return exact logical values without altering storage.
    """
    expected = (np.arange(32 * 64) % 239).astype(np.float16).reshape(32, 64)
    physical = expected.reshape(2, 16, 64 // tile, tile).transpose(2, 0, 1, 3).copy()
    raw = ms.Tensor(physical).move_to("Ascend")
    matrix = layout_reader.describe_storage(raw, expected.shape, True, False)
    offset = layout_reader.describe_view(matrix, (30, 64), (64, 1), 64)
    transpose = layout_reader.describe_view(matrix, (64, 32), (1, 64), 0)
    for result, reference in ((offset, expected[1:31]), (transpose, expected.T), (matrix[:16], expected[:16]),
                              (matrix.transpose(1, 0), expected.T), (matrix[1:31].transpose(1, 0), expected[1:31].T)):
        assert result.untyped_storage().nbytes() == raw.untyped_storage().nbytes()
        np.testing.assert_array_equal(result.asnumpy(), reference)
    np.testing.assert_array_equal(raw.asnumpy(), physical)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=4.00)
def test_fractal_nz_view_bounds(layout_reader):
    """
    Feature: Validate explicit NZ view metadata.
    Description: A full-sized view with nonzero offset would cross the last logical row.
    Expectation: Reject the descriptor before accessing a view element.
    """
    raw = ms.Tensor(np.zeros((4, 2, 16, 16), np.float16)).move_to("Ascend")
    matrix = layout_reader.describe_storage(raw, (32, 64), True, False)
    invalid = layout_reader.describe_view(matrix, (32, 64), (64, 1), 1)
    with pytest.raises(RuntimeError, match="Invalid FRACTAL_NZ storage"):
        invalid.asnumpy()

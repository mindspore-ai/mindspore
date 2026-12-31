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
"""Check TorchNPU storage format queries on Ascend tensors and their aliases."""
import os

import numpy as np
import pytest

import mindspore as ms
from mindspore import msadapter as msa
from mindspore.utils.dlpack import from_dlpack, to_dlpack
import torch_npu  # pylint: disable=wrong-import-order
from tests.mark_utils import arg_mark


@pytest.fixture(scope="module", name="device")
def ascend_device():
    """Run the format queries on one visible Ascend device."""
    device_id = int(os.environ.get("DEVICE_ID", "0"))
    ms.set_device("Ascend", device_id)
    return f"npu:{device_id}"


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
def test_get_npu_format(device):
    """
    Feature: MSAdapter storage format queries.
    Description: Read the format before and after allocating new storage.
    Expectation: A view keeps the original layout while a clone uses its own layout.
    """
    base = msa.ones((1, 1, 16, 16), dtype=msa.float16, device=device)
    view = base.view(1, 16, 16)
    assert torch_npu.get_npu_format(base) is torch_npu.Format.NCHW
    assert torch_npu.get_npu_format(view) is torch_npu.Format.NCHW
    assert torch_npu.get_npu_format(view.detach()) is torch_npu.Format.NCHW
    assert torch_npu.get_npu_format(view.data) is torch_npu.Format.NCHW
    assert torch_npu.get_npu_format(view.clone()) is torch_npu.Format.ND
    assert torch_npu.get_npu_format(view.transpose(1, 2).contiguous()) is torch_npu.Format.ND
    assert torch_npu.get_npu_format(msa.ones((64, 2, 128), device=device)) is torch_npu.Format.ND
    assert torch_npu.get_npu_format(msa.ones((1, 1, 1, 2, 2), device=device)) is torch_npu.Format.NCDHW


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
@pytest.mark.parametrize("shape,code", [((16, 16), 2), ((1, 1, 16, 16), 2), ((1, 1, 16, 16), 0), ((4, 4, 4, 4), 1)])
def test_explicit_npu_format(device, shape, code):
    """
    Feature: Explicit Ascend storage formats.
    Description: Query aliases after dropping autograd metadata, including nested views.
    Expectation: Shared storage preserves the explicit format independently of shape.
    """
    tensor = msa.ones(shape, dtype=msa.float16, device=device)
    with msa.no_grad():
        base = ms.ops.auto_generate.format_cast(tensor, code)
        view = base.view(1, 1, 16, 16) if len(shape) == 2 else base.view(16, 16)
        for alias in (base, view, view.detach(), view.data, view.view(-1).detach(), view.detach().view(-1)):
            assert torch_npu.get_npu_format(alias) is torch_npu.Format(code)
            assert alias.data_ptr() == base.data_ptr() != 0


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
def test_invalid_npu_format_input():
    """
    Feature: TorchNPU format query input validation.
    Description: Query unsupported devices and non-tensor inputs.
    Expectation: Match the errors from TorchNPU without creating NPU storage.
    """
    with pytest.raises(RuntimeError):
        torch_npu.get_npu_format(1)
    for value in (None, msa.ones((2,), device="cpu"), msa.empty((2,), device="meta")):
        with pytest.raises(NotImplementedError):
            torch_npu.get_npu_format(value)


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
@pytest.mark.parametrize("shape,code", [((1, 1, 16, 16), 0), ((1, 1, 1, 16, 16), 30), ((1, 1, 16, 16), 2)])
def test_set_npu_format(device, shape, code):
    """
    Feature: Rebinding an NPU tensor to existing storage.
    Description: Exercise tensor and storage sources with implicit and explicit strides.
    Expectation: The destination and its aliases report the source storage format.
    """
    base = msa.ones(shape, dtype=msa.float16, device=device)
    if code == 2:
        base = ms.ops.auto_generate.format_cast(base, code)
    source = base.view(16, 16)
    assigned = msa.empty((1,), dtype=msa.float16, device=device)
    assigned.data = source
    assert torch_npu.get_npu_format(assigned) is torch_npu.Format(code)
    for obj in (source, source.untyped_storage()):
        for args in ((), (0, (16, 16), (16, 1))):
            dest = msa.empty((1,), dtype=msa.float16, device=device)
            dest.set_(obj, *args)
            assert torch_npu.get_npu_format(dest) is torch_npu.Format(code)
            assert dest.data_ptr() == source.data_ptr() != 0
            assert torch_npu.get_npu_format(dest.view(-1).detach()) is torch_npu.Format(code)
            rebound = msa.empty((1,), dtype=msa.float16, device=device)
            rebound.set_(dest.untyped_storage())
            assert torch_npu.get_npu_format(rebound) is torch_npu.Format(code)


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
def test_reset_npu_format(device):
    """
    Feature: Replacing previously formatted storage.
    Description: Cache storage before rebinding and check both old and new aliases.
    Expectation: Only the destination changes format, including after set_() without arguments.
    """
    source = msa.ones((16, 16), dtype=msa.float16, device=device)
    dest = msa.ones((1, 1, 16, 16), dtype=msa.float16, device=device)
    old = dest.untyped_storage()
    prior_view = dest.view(-1)
    dest.set_(source)
    assert torch_npu.get_npu_format(dest) is torch_npu.Format.ND
    assert dest.untyped_storage().data_ptr() == source.data_ptr() != 0
    assert torch_npu.get_npu_format(prior_view) is torch_npu.Format.NCHW
    alias = msa.empty((1,), dtype=msa.float16, device=device)
    alias.set_(old)
    assert alias.data_ptr() == prior_view.data_ptr() == old.data_ptr() != 0
    assert torch_npu.get_npu_format(alias) is torch_npu.Format.NCHW
    alias.set_()
    assert torch_npu.get_npu_format(alias) is torch_npu.Format.ND


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
def test_sibling_view_format_after_release(device):
    """
    Feature: Shared NPU storage across independent views.
    Description: Drop the source and a nested branch, then reassign a surviving view twice.
    Expectation: The layout survives with the sibling and clears when the address changes.
    """
    with msa.no_grad():
        base = msa.ones((1, 1, 16, 16), dtype=msa.float16, device=device)
        source = ms.ops.auto_generate.format_cast(base, 2)
        first = source.view(16, 16)
        sibling = source.view(1, 16, 16)
        del source, base
        nested = first.view(-1)
        assert torch_npu.get_npu_format(nested) is torch_npu.Format.ND
        del nested, first
        alias = msa.empty((1,), dtype=msa.float16, device=device)
        alias.data = sibling
        assert torch_npu.get_npu_format(alias) is torch_npu.Format.ND
        assert alias.data_ptr() == sibling.data_ptr() != 0
        del sibling
        assert torch_npu.get_npu_format(alias) is torch_npu.Format.ND
        assert alias.float().sum().item() == 256
        # TorchNPU may reuse the input when converting NCHW to ND.
        replacement = msa.ones((1, 1, 16, 16), dtype=msa.float16, device=device)
        assert replacement.data_ptr() != alias.data_ptr()
        alias.data = replacement.view(16, 16)
        assert torch_npu.get_npu_format(alias) is torch_npu.Format.NCHW
        assert alias.data_ptr() == replacement.data_ptr() != 0
        assert torch_npu.get_npu_format(alias.detach().view(-1)) is torch_npu.Format.NCHW


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
@pytest.mark.parametrize("shape,code", [((1, 1, 16, 16), 0), ((1, 1, 1, 16, 16), 30)])
def test_diagonal_rebound_npu_format(device, shape, code):
    """
    Feature: Storage format of diagonal views.
    Description: Rebind a matrix to higher-rank storage and take diagonals with different offsets.
    Expectation: Each diagonal retains its storage format and selects the expected elements.
    """
    base = msa.arange(256, dtype=msa.float16, device=device).reshape(shape).clone()
    matrix = msa.empty((0,), dtype=msa.float16, device=device)
    matrix.set_(base, 0, (16, 16), (16, 1))
    assert torch_npu.get_npu_format(matrix) is torch_npu.Format(code)
    for offset, start in ((0, 0), (1, 1), (-1, 16)):
        diagonal = matrix.diagonal(offset)
        assert torch_npu.get_npu_format(diagonal) is torch_npu.Format(code)
        assert torch_npu.get_npu_format(diagonal.detach()) is torch_npu.Format(code)
        assert diagonal.untyped_storage().data_ptr() == base.data_ptr() != 0
        assert diagonal.storage_offset() == start
        expected = [start + 17 * i for i in range(16 - abs(offset))]
        assert diagonal.cpu().numpy().tolist() == expected
    empty = matrix.diagonal(16)
    assert torch_npu.get_npu_format(empty) is torch_npu.Format(code)
    assert empty.numel() == 0


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
@pytest.mark.parametrize("shape,code", [((1, 1, 16, 16), 2), ((1, 1, 16, 16), 0)])
def test_transpose_inplace_npu_format(device, shape, code):
    """
    Feature: In-place transpose of explicitly formatted NPU tensors.
    Description: Transpose the original tensor and query it and a surviving alias.
    Expectation: The stride changes while the storage address and format stay unchanged.
    """
    tensor = msa.ones(shape, dtype=msa.float16, device=device)
    base = ms.ops.auto_generate.format_cast(tensor, code)
    sibling = base.view(16, 16)
    assert torch_npu.get_npu_format(base) is torch_npu.Format(code)
    address = base.data_ptr()
    assert address != 0
    result = base.transpose_(-1, -2)
    assert result is base
    assert torch_npu.get_npu_format(base) is torch_npu.Format(code)
    assert base.data_ptr() == address
    assert tuple(base.stride())[-2:] == (1, 16)
    for alias in (base.detach(), sibling, sibling.diagonal()):
        assert torch_npu.get_npu_format(alias) is torch_npu.Format(code)


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
@pytest.mark.parametrize("shape,code", [((0,), 2), ((1, 0, 1, 16), 0), ((1, 0, 1, 1, 16), 30)])
def test_empty_npu_format(device, shape, code):
    """
    Feature: Format queries on empty NPU tensors.
    Description: Flatten an allocation with zero elements without inspecting its pointer.
    Expectation: The empty view retains the original storage format regardless of rank.
    """
    base = msa.empty(shape, dtype=msa.float16, device=device)
    view = base.view(0)
    assert torch_npu.get_npu_format(base) is torch_npu.Format(code)
    assert torch_npu.get_npu_format(view) is torch_npu.Format(code)
    assert view.numel() == 0


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
@pytest.mark.parametrize("new_stream", [False, True], ids=["default", "new"])
@pytest.mark.parametrize("shape,code", [((1, 1, 16, 16), 2), ((1, 1, 16, 16), 0)])
def test_npu_format_before_stream_sync(device, shape, code, new_stream):
    """
    Feature: Format visibility on the default and a separate NPU stream.
    Description: Query a newly formatted tensor and its diagonal before reading any storage pointer.
    Expectation: Immediate queries and queries after stream synchronization agree with TorchNPU.
    """
    stream = msa.npu.Stream() if new_stream else msa.npu.default_stream()
    with msa.npu.stream(stream):
        tensor = msa.ones(shape, dtype=msa.float16, device=device)
        tensor.add_(1)
        base = ms.ops.auto_generate.format_cast(tensor, code)
        diagonal = base.view(16, 16).diagonal(1)
        before = torch_npu.get_npu_format(diagonal)
        base.transpose_(-1, -2)
        transposed = torch_npu.get_npu_format(base)
        stream.synchronize()
        expected = torch_npu.Format(code)
        assert before is expected
        assert transposed is expected
        assert torch_npu.get_npu_format(diagonal) is expected
        assert torch_npu.get_npu_format(base) is expected


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
@pytest.mark.parametrize("shape,stride,code", [
    ((2, 3, 4, 5), (60, 20, 5, 1), 0),
    ((2, 3, 4, 5), (1, 2, 6, 24), 0),
    ((2, 3, 4, 5), (0, 20, 5, 1), 0),
    ((2, 3, 4, 5), (61, 20, 5, 1), 2),
    ((2, 3, 4, 5, 6), (360, 120, 30, 6, 1), 30),
    ((2, 3, 4, 5, 6), (361, 120, 30, 6, 1), 2),
    ((2, 3, 0, 5), (15, 5, 5, 1), 0),
    ((2, 3), (3, 1), 2),
])
def test_empty_strided_npu_format(device, shape, stride, code):
    """
    Feature: NPU storage format of strided allocations.
    Description: Compare the storage span with the logical size, including holes, overlap and zero elements.
    Expectation: Only allocations larger than the logical tensor fall back to one-dimensional ND storage.
    """
    tensor = ms.mint.empty_strided(shape, stride, dtype=msa.float32, device=device.split(":")[0])
    assert torch_npu.get_npu_format(tensor) is torch_npu.Format(code)
    assert tuple(tensor.stride()) == stride
    alias = tensor.transpose(0, 1)
    assert torch_npu.get_npu_format(alias) is torch_npu.Format(code)
    if tensor.numel():
        assert alias.data_ptr() == tensor.data_ptr() != 0


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
@pytest.mark.parametrize("rank,code", [(0, 2), (3, 2), (4, 0), (5, 30)])
def test_view_as_real_npu_format(device, rank, code):
    """
    Feature: Complex storage shared with a real view.
    Description: Add a trailing component dimension across NPU format boundaries.
    Expectation: Source, real view and detached view share their format and nonzero data pointer.
    """
    source = msa.empty((2,) * rank, dtype=msa.complex64, device=device)
    view = msa.view_as_real(source)
    assert torch_npu.get_npu_format(view) is torch_npu.Format(code)
    assert torch_npu.get_npu_format(source) is torch_npu.Format(code)
    assert torch_npu.get_npu_format(view.detach()) is torch_npu.Format(code)
    assert tuple(view.shape) == tuple(source.shape) + (2,)
    assert view.data_ptr() == source.data_ptr() != 0


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
def test_view_as_real_slice_npu_format(device):
    """
    Feature: Storage lifetime and indexing of a non-contiguous real view.
    Description: Reinterpret a complex slice with a nonzero offset and release its source.
    Expectation: Real components, strides, offset and storage format remain valid.
    """
    source = msa.arange(1, 9, dtype=msa.float32, device=device).view(msa.complex64)
    sliced = source[1::2]
    view = msa.view_as_real(sliced)
    assert torch_npu.get_npu_format(view) is torch_npu.Format.ND
    assert view.data_ptr() == sliced.data_ptr() != 0
    assert tuple(view.stride()) == (4, 1)
    assert view.storage_offset() == 2
    del source, sliced
    assert view.tolist() == [[3., 4.], [7., 8.]]


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
@pytest.mark.parametrize("shape,code", [((1, 1, 16, 16), 0), ((1, 1, 1, 16, 16), 30)])
@pytest.mark.parametrize("use_storage", [False, True])
def test_stop_gradient_after_set_format(device, shape, code, use_storage):
    """
    Feature: StopGradient on a rebound tensor.
    Description: Pass a 2D alias of a higher-rank allocation through the VM copy path.
    Expectation: The new tensor id keeps the storage layout, contents and address.
    """
    base = msa.ones(shape, dtype=msa.float16, device=device)
    source = base.untyped_storage() if use_storage else base
    alias = msa.empty((1,), dtype=msa.float16, device=device)
    alias.set_(source, 0, (16, 16), (16, 1))
    result = ms.ops.stop_gradient(alias)
    assert result.data_ptr() == alias.data_ptr() == base.data_ptr() != 0
    assert torch_npu.get_npu_format(alias) is torch_npu.Format(code)
    assert torch_npu.get_npu_format(result) is torch_npu.Format(code)
    assert result.float().sum().item() == 256


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
@pytest.mark.parametrize("shape,code", [((1, 1, 16, 16), 0), ((1, 1, 1, 16, 16), 30)])
@pytest.mark.parametrize("size", [0, 256, 512, 1024])
def test_storage_resize_refreshes_format(device, shape, code, size):
    """
    Feature: Shared NPU storage format after resize_.
    Description: Resize a cached storage and query existing aliases and a new binding.
    Expectation: All aliases report ND, even for equal-size resize and resize to zero.
    """
    base = msa.ones(shape, dtype=msa.float16, device=device)
    storage = base.untyped_storage()
    alias = msa.empty((1,), dtype=msa.float16, device=device).set_(storage, 0, (16, 16), (16, 1))
    sibling = base.view(-1).detach()
    assert alias.data_ptr() == sibling.data_ptr() == base.data_ptr() != 0
    assert torch_npu.get_npu_format(alias) is torch_npu.Format(code)
    storage.resize_(size)
    # After shrinking, only inspect metadata of the original views.
    rebound = msa.empty((1,), dtype=msa.float16, device=device).set_(storage, 0, (1, size // 2), (size // 2, 1))
    for tensor in (base, alias, sibling, rebound):
        assert torch_npu.get_npu_format(tensor) is torch_npu.Format.ND
    if size:
        assert rebound.data_ptr() == alias.data_ptr() == base.data_ptr() != 0


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
@pytest.mark.parametrize("binding", ["tensor", "storage", "data"])
def test_rebound_stop_gradient_preserves_source_format(device, binding):
    """
    Feature: Rebind a tensor previously using explicit ND.
    Description: Copy the rebound tensor through StopGradient with sibling views alive.
    Expectation: Stale kernel metadata must not overwrite the new storage format.
    """
    base = msa.ones((1, 1, 16, 16), dtype=msa.float16, device=device)
    sibling = base.view(-1)
    dest = ms.ops.auto_generate.format_cast(msa.ones((1, 1, 16, 16), dtype=msa.float16, device=device), 2)
    assert torch_npu.get_npu_format(dest) is torch_npu.Format.ND
    old = dest.view(-1)
    previous = old.data_ptr()
    assert previous != 0 and previous != base.data_ptr()
    if binding == "data":
        dest.data = base.view(16, 16)
    else:
        source = base if binding == "tensor" else base.untyped_storage()
        dest.set_(source, 0, (16, 16), (16, 1))
    assert torch_npu.get_npu_format(dest) is torch_npu.Format.NCHW
    result = ms.ops.stop_gradient(dest)
    for tensor in (base, sibling, dest, result):
        assert tensor.data_ptr() == base.data_ptr() != 0
        assert torch_npu.get_npu_format(tensor) is torch_npu.Format.NCHW
    assert old.data_ptr() == previous
    assert torch_npu.get_npu_format(old) is torch_npu.Format.ND


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
@pytest.mark.parametrize("source", ["numpy", "dlpack"])
@pytest.mark.parametrize("export_first", [False, True])
@pytest.mark.parametrize("shape,code", [((2, 3, 4), 2), ((1, 2, 3, 4), 0), ((1, 1, 2, 3, 4), 30)])
def test_imported_storage_aliases(device, source, export_first, shape, code):
    """
    Feature: Storage layout of imported tensors.
    Description: Copy a rank-changing view through StopGradient before or after exposing the storage.
    Expectation: The order of storage queries cannot change the layout of any alias.
    """
    if source == "numpy":
        base = msa.from_numpy(np.ones(shape, np.float32)).npu()
    else:
        owner = msa.ones(shape, dtype=msa.float32, device=device)
        base = from_dlpack(to_dlpack(owner))
        assert base.data_ptr() == owner.data_ptr() != 0
    if export_first:
        assert base.untyped_storage().data_ptr() == base.data_ptr() != 0
    sibling = base.view(-1)
    view = base.view(1, 2, 3, 4) if len(shape) == 3 else base.view(2, 3, 4)
    expected = torch_npu.Format(code)
    assert torch_npu.get_npu_format(base) is expected
    result = ms.ops.stop_gradient(view)
    for tensor in (base, sibling, view, result):
        assert tensor.data_ptr() == base.data_ptr() != 0
        assert torch_npu.get_npu_format(tensor) is expected


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
@pytest.mark.parametrize("export_first", [False, True])
def test_imported_storage_rebound_nd(device, export_first):
    """
    Feature: Rebinding a tensor with explicit ND format to an imported NCHW tensor.
    Description: Copy the rebound alias while a sibling and the old storage are alive.
    Expectation: The alias cannot publish its stale kernel layout to the shared storage.
    """
    base = msa.from_numpy(np.ones((1, 1, 16, 16), np.float16)).npu()
    if export_first:
        assert base.untyped_storage().data_ptr() == base.data_ptr() != 0
    sibling = base.view(16, 16)
    dest = ms.ops.auto_generate.format_cast(msa.ones((1, 1, 16, 16), dtype=msa.float16, device=device), 2)
    assert torch_npu.get_npu_format(dest) is torch_npu.Format.ND
    old = dest.view(-1)
    previous = old.data_ptr()
    assert previous != 0 and previous != base.data_ptr()
    dest.data = sibling
    assert torch_npu.get_npu_format(dest) is torch_npu.Format.NCHW
    result = ms.ops.stop_gradient(dest)
    for tensor in (base, sibling, dest, result):
        assert tensor.data_ptr() == base.data_ptr() != 0
        assert torch_npu.get_npu_format(tensor) is torch_npu.Format.NCHW
    assert old.data_ptr() == previous
    assert torch_npu.get_npu_format(old) is torch_npu.Format.ND


@pytest.mark.env_onecard
@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", mem_peak=0.1)
def test_view_as_real_dtype_contract(device):
    """
    Feature: Real views of complex tensors.
    Description: Check double precision complex and real inputs.
    Expectation: Only a complex input yields an alias with a trailing pair of real components.
    """
    base = msa.empty((2, 3), dtype=msa.complex128, device=device)
    view = msa.view_as_real(base)
    assert tuple(view.shape) == (2, 3, 2)
    assert view.dtype == msa.float64
    assert view.data_ptr() == base.data_ptr() != 0
    with pytest.raises(RuntimeError, match="complex"):
        msa.view_as_real(msa.empty((2, 3), dtype=msa.float64, device=device))

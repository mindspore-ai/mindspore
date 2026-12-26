"""DUT-side checks for cann_ops_transformer.lightning_indexer_metadata.

The pinned upstream repository has no ATK JSON for this metadata operator, and
its own tests never compare the metadata tensor against a CPU golden: metadata
is materialized as an input sidecar for the attention kernel. The dual-end
category (test_lightning_indexer_metadata_atk.py) therefore carries the numeric
acceptance: real torch_npu against MSAdapter on the same saved descriptors with
an integer-exact comparison. This file covers the DUT execution itself -- the
public contract, actual device placement, dtype/shape and documented
determinism -- so ordinary pytest exercises the adapter directly as well.
"""

import inspect
import os

import numpy as np
import pytest

from common.artifacts import check_output_devices
import metadata_cases


from runtime_contract import metadata_contract

from tests.mark_utils import arg_mark


TENSOR_FIELDS = ("cu_seqlens_q", "cu_seqlens_k", "seqused_q", "seqused_k", "cmp_residual_k")


def _device_checked(result, torch, device):
    """Validate the real returned tensor before any host copy."""
    import conftest

    if not hasattr(result, "shape") or not hasattr(result, "dtype"):
        raise TypeError("metadata result is not a Tensor")
    if result.dtype != torch.int32:
        raise TypeError(f"metadata dtype must be int32, got {result.dtype}")
    if result.dim() != 1:
        raise ValueError(f"metadata must be rank-1, got rank {result.dim()}")
    check_output_devices(result, torch.Tensor, device)
    conftest.DEVICE_PROOF["verified"] += 1
    return result


def _place(arguments, device, torch):
    """Recreate the saved int32 descriptors on the current Ascend device.

    Mirrors the sibling third-party test pattern in this PR: ``toggle``/``ms``
    Tensor creation happens on the device selected by ``pytest_configure``.
    """
    del device
    tensors = {}
    for field in TENSOR_FIELDS:
        values = arguments[field]
        if values is not None:
            tensors[field] = torch.tensor(np.array(values, dtype=np.int32, copy=True), dtype=torch.int32)
    return tensors


def _invoke(function, arguments, tensors):
    """Call the unmodified upstream signature with device tensors."""
    return function(arguments["num_heads_q"], arguments["num_heads_k"], arguments["head_dim"], arguments["topk"],
                    cu_seqlens_q=tensors.get("cu_seqlens_q"), cu_seqlens_k=tensors.get("cu_seqlens_k"),
                    seqused_q=tensors.get("seqused_q"), seqused_k=tensors.get("seqused_k"),
                    cmp_residual_k=tensors.get("cmp_residual_k"), batch_size=arguments["batch_size"],
                    max_seqlen_q=arguments["max_seqlen_q"], max_seqlen_k=arguments["max_seqlen_k"],
                    layout_q=arguments["layout_q"], layout_k=arguments["layout_k"],
                    mask_mode=arguments["mask_mode"], cmp_ratio=arguments["cmp_ratio"])


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_alias_and_signature():
    """
    Feature: cann_ops_transformer.lightning_indexer_metadata public contract.
    Description: Compare the adapted signature and aliases with the pinned upstream entry.
    Expectation: Identical objects at both documented import paths and the fixed parameter names.
    """
    from cann_ops_transformer import lightning_indexer_metadata
    from cann_ops_transformer.ops import lightning_indexer_metadata as ops_entry
    from cann_ops_transformer.ops.attention.lightning_indexer_v2 import lightning_indexer_metadata as deep_entry

    assert lightning_indexer_metadata is ops_entry is deep_entry
    signature = inspect.signature(lightning_indexer_metadata)
    assert list(signature.parameters) == [
        "num_heads_q", "num_heads_k", "head_dim", "topk", "cu_seqlens_q", "cu_seqlens_k", "seqused_q",
        "seqused_k", "cmp_residual_k", "batch_size", "max_seqlen_q", "max_seqlen_k", "layout_q", "layout_k",
        "mask_mode", "cmp_ratio"]
    expected_defaults = {"cu_seqlens_q": None, "cu_seqlens_k": None, "seqused_q": None, "seqused_k": None,
                         "cmp_residual_k": None, "batch_size": 0, "max_seqlen_q": -1, "max_seqlen_k": -1,
                         "layout_q": "BSND", "layout_k": "BSND", "mask_mode": 0, "cmp_ratio": 1}
    for name, value in expected_defaults.items():
        assert signature.parameters[name].default == value
    for name in ("num_heads_q", "num_heads_k", "head_dim", "topk"):
        assert signature.parameters[name].default is inspect.Parameter.empty


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=260.0)
def test_rejects_invalid_arguments():
    """
    Feature: argument validation in the Python adapter.
    Description: Pass non-Tensor descriptors, non-string layouts and undeclared layouts.
    Expectation: TypeError for wrong types and ValueError for values outside the native contract.
    """
    import msadapter as torch
    from cann_ops_transformer import lightning_indexer_metadata

    for attrs in ({"cu_seqlens_q": [0, 4]}, {"cmp_residual_k": 0}, {"layout_q": 1}, {"layout_k": 2}):
        with pytest.raises(TypeError):
            lightning_indexer_metadata(1, 1, 128, 64, **attrs)
    with pytest.raises(ValueError, match="layout_q"):
        lightning_indexer_metadata(1, 1, 128, 64, layout_q="BNSD")
    with pytest.raises(ValueError, match="layout_k"):
        lightning_indexer_metadata(1, 1, 128, 64, layout_k="NTD")
    descriptor = torch.zeros((2, 2), dtype=torch.int32)
    with pytest.raises(ValueError, match="rank-1"):
        lightning_indexer_metadata(1, 1, 128, 64, cu_seqlens_q=descriptor)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=260.0)
def test_full_upstream_matrix_on_device():
    """
    Feature: DUT execution of the copied upstream metadata matrix.
    Description: Run every fixed upstream case on the allocated logical device.
    Expectation: int32 rank-1 descriptor of installed length, on device, and a deterministic defined prefix.
    """
    import msadapter as torch
    from cann_ops_transformer import lightning_indexer_metadata

    device = int(os.environ.get("DEVICE_ID", "0"))
    cases = metadata_cases.load_combinations()
    assert len(cases) == 22
    for case in cases:
        arguments = case["arguments"]
        tensors = _place(arguments, device, torch)
        first = _device_checked(_invoke(lightning_indexer_metadata, arguments, tensors), torch, device)
        assert first.shape == (metadata_contract()[0],)
        second = _device_checked(_invoke(lightning_indexer_metadata, arguments, tensors), torch, device)
        # Only the kernel-defined prefix is contract data; the tail past the
        # LiV2Metadata struct is never written and is not deterministic.
        if not np.array_equal(first.asnumpy()[:metadata_contract()[1]], second.asnumpy()[:metadata_contract()[1]]):
            raise AssertionError(f"{case['id']}: defined metadata prefix is not deterministic")
        # Query work with a non-zero length must enable at least one core entry.
        query_work = sum(arguments["seqused_q"]) if arguments["seqused_q"] is not None else arguments["batch_size"]
        if query_work > 0 and not np.count_nonzero(first.asnumpy()[:metadata_contract()[1]]):
            raise AssertionError(f"{case['id']}: metadata is empty although query work exists")


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=260.0)
def test_documented_native_rejections():
    """
    Feature: native ACLNN parameter validation reaches the caller.
    Description: Omit cu_seqlens_q for TND, and omit max_seqlen_k for a BSND key without seqused_k.
    Expectation: the native status surfaces through the existing MS async mechanism, and a valid call still succeeds.
    """
    import mindspore as ms
    import msadapter as torch
    from cann_ops_transformer import lightning_indexer_metadata

    device = int(os.environ.get("DEVICE_ID", "0"))

    def expect_native_error(**kwargs):
        # PyNative PyBoost dispatch is asynchronous, so a rejected ACLNN check
        # surfaces at the documented MS synchronization point, not at the call.
        lightning_indexer_metadata(1, 1, 128, 64, **kwargs)
        with pytest.raises(RuntimeError):
            ms.runtime.synchronize()

    def call_and_drain():
        result = lightning_indexer_metadata(1, 1, 128, 64, batch_size=1, max_seqlen_q=1, max_seqlen_k=8,
                                            layout_q="BSND", layout_k="BSND")
        ms.runtime.synchronize()
        return _device_checked(result, torch, device)

    expect_native_error(batch_size=2, max_seqlen_q=4, max_seqlen_k=8, layout_q="TND", layout_k="TND")
    # A valid call plus synchronize drains the recorded failure so the next
    # rejection is reported for its own inputs, not the previous one.
    assert call_and_drain().shape == (metadata_contract()[0],)
    expect_native_error(batch_size=1, max_seqlen_q=1, layout_q="BSND", layout_k="BSND")
    assert call_and_drain().shape == (metadata_contract()[0],)

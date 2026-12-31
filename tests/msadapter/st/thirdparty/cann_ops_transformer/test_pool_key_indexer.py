"""Contract and paired Ascend tests for PoolKeyIndexer."""
import os
from pathlib import Path

import pytest

from common.runner import run_paired
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=512.0)
@pytest.mark.parametrize("values", [True, False])
def test_pool_key_indexer(values):
    """
    Feature: Pooled sparse token selection.
    Description: Call the top-level function with CPU tail metadata and verify both output contracts.
    Expectation: One index per selected token plus tail space, and one optional score per selected pool.
    """
    import msadapter as torch
    from cann_ops_transformer import pool_key_indexer
    from cann_ops_transformer.ops.attention.pool_key_indexer import pool_key_indexer as nested

    assert pool_key_indexer is nested
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        query = torch.randn(2, 64, 8, 128, dtype=torch.float16).npu()
        key = torch.randn(2, 256, 1, 128, dtype=torch.float16).npu()
        weights = torch.randn(2, 64, 8, dtype=torch.float16).npu()
        tail = torch.tensor([0, 8], dtype=torch.int64, device="cpu")
        indices, scores = pool_key_indexer(query, key, weights, tail, topk=128, pool_size=16, return_value=values)
    stream.synchronize()
    assert indices.dtype == torch.int32 and tuple(indices.shape) == (2, 64, 143)
    assert scores.dtype == torch.float32 and tuple(scores.shape) == ((2, 64, 8) if values else (0,))
    assert indices.device == scores.device == query.device
    assert (indices.cpu().numpy()[0, :, 128:] == -1).all()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=1024.0)
def test_pool_key_indexer_paired(request, record_property):
    """
    Feature: Ascend pooled indexer parity.
    Description: Replay the eager examples, including non-unit scales and independent page strides on A5.
    Expectation: Exact indices and values across the two frameworks, and matching errors for invalid inputs.
    """
    import mindspore as ms

    device = int(os.environ.get("DEVICE_ID", "0"))
    is_a5 = ms.hal.get_device_name(device, "Ascend").startswith("Ascend950")
    run_paired(request, record_property, Path(__file__).with_name("pool_key_indexer_paired.py"),
               "pool_key_indexer", {"accuracy": 15 if is_a5 else 9, "exceptions": 2})

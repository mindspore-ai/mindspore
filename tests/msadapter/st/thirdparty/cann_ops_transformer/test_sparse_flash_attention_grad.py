"""SparseFlashAttentionGrad public contract (host-side checks only).

This file validates the adapter *without* touching the device: import paths,
signature/defaults, documentation and the import-time argument validation. Real
device execution needs a *real* forward cache, which the adapter does not ship;
the paired ATK entry (``test_sparse_flash_attention_grad_atk.py``) builds that
cache with the real torch_npu forward, runs both ends on npu:0 and compares them.
"""
import importlib
import inspect

import pytest

from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_sparse_flash_attention_grad_imports():
    """
    Feature: Public import paths of the adapted third-party interface.
    Description: Import from the canonical ops submodule, leaf module and package top level.
    Expectation: All names resolve to the same function under msa_thirdparty.
    """
    import cann_ops_transformer
    from cann_ops_transformer import ops
    from cann_ops_transformer.ops import sparse_flash_attention_grad as nested
    from cann_ops_transformer.ops.sparse_flash_attention_grad import sparse_flash_attention_grad as leaf

    assert ops.sparse_flash_attention_grad is nested is leaf
    assert cann_ops_transformer.sparse_flash_attention_grad is nested
    assert inspect.getfile(nested).endswith(
        "cann_ops_transformer/ops/sparse_flash_attention_grad/sparse_flash_attention_grad.py")


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_sparse_flash_attention_grad_signature():
    """
    Feature: Documented signature and keyword-only defaults.
    Description: Inspect the bound Python entry against the upstream OpBuilder schema.
    Expectation: Parameter order, positional/keyword split and defaults match upstream.
    """
    entry = importlib.import_module("cann_ops_transformer.ops").sparse_flash_attention_grad
    signature = inspect.signature(entry)
    parameters = list(signature.parameters)
    assert parameters[:8] == ["query", "key", "value", "sparse_indices", "d_out", "out",
                              "softmax_max", "softmax_sum"]
    assert parameters[8] == "sinks"
    assert parameters[9:11] == ["scale_value", "sparse_block_size"]
    assert parameters[11:15] == ["query_rope", "key_rope", "actual_seq_qlen", "actual_seq_kvlen"]
    assert signature.parameters["layout"].default == "BSND"
    assert signature.parameters["sparse_mode"].default == 3
    assert signature.parameters["win_left"].default == 9223372036854775807
    assert signature.parameters["win_right"].default == 9223372036854775807
    assert signature.parameters["attention_mode"].default == 0


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_sparse_flash_attention_grad_docstring():
    """
    Feature: API documentation present on the adapted entry.
    Description: Read the docstring source written by this adapter.
    Expectation: Args, keyword args, returns, raises and platform sections all exist.
    """
    entry = importlib.import_module("cann_ops_transformer.ops").sparse_flash_attention_grad
    doc = entry.__doc__ or ""
    for section in ("Args:", "Keyword Args:", "Returns:", "Raises:", "Supported Platforms:"):
        assert section in doc, section
    for name in ("query", "key", "value", "sparse_indices", "d_out", "out", "softmax_max",
                 "softmax_sum", "sinks", "query_rope", "key_rope", "actual_seq_qlen", "actual_seq_kvlen"):
        assert name in doc, name


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_sparse_flash_attention_grad_rejects_undefined_query():
    """
    Feature: Argument validation of the adapted entry.
    Description: Supply an undefined query; the adapter raises before any device work.
    Expectation: A documented RuntimeError mentioning "defined Tensor".
    """
    entry = importlib.import_module("cann_ops_transformer.ops").sparse_flash_attention_grad
    with pytest.raises(RuntimeError, match="defined Tensor"):
        entry(None, None, None, None, None, None, None, None)

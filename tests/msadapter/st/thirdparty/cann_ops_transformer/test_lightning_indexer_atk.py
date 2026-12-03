"""LightningIndexer paired acceptance against real torch_npu on identical inputs."""
from pathlib import Path

from common.runner import run_paired


def test_lightning_indexer_atk(request, record_property):
    """
    Feature: LightningIndexer paired third-party acceptance on A2/A5.
    Description: Run the fixed upstream-derived cases through real torch_npu and MSAdapter
        on the same saved inputs, then compare int32 indices and float32 values exactly.
    Expectation: A2 compares all 6 outputs. A5 compares 5 outputs and checks the
        explicit missing-metadata RuntimeError on both backends; CPU golden is diagnostic only.
    """
    run_paired(request, record_property, Path(__file__).with_name("lightning_indexer_paired.py"),
               "lightning_indexer", {"atk": 6})

"""Regression for where/nonzero tuple consumers on the CPU plugin route."""
import os
import numpy as np
import pytest
import mindspore as ms
import msadapter as msa
from msadapter import configs


@pytest.mark.parametrize("pyboost", [False, True])
def test_nonzero_tuple_then_setitem(pyboost):
    """
    Feature: nonzero plugin shape.
    Description: Use where indices to update tensors before materializing the indices.
    Expectation: Indices and in-place updates match NumPy in both PyBoost modes.
    """
    if not os.getenv("MS_OP_PLUGIN_PATH"):
        pytest.skip("Requires the CPU op-plugin library")
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
    previous = configs.use_pyboost()
    configs.set_pyboost(pyboost)
    try:
        for length, count in [(91, 0), (317, 10), (6736, 265),
                              (6736, 1), (186, 0), (2699, 21)]:
            source = np.zeros(length, np.int64)
            positions = np.linspace(0, length - 2, count, dtype=np.int64)
            source[positions] = 123
            indexes = msa.where(msa.tensor(source) == 123)[0]
            target = msa.tensor(np.zeros(length, np.int64))
            # Business chain: do not synchronize or materialize indexes first.
            for pos in indexes:
                target[pos + 1] = -100
            target[indexes - 1] = -100
            expected = np.zeros(length, np.int64)
            expected[positions + 1] = -100
            expected[positions - 1] = -100
            np.testing.assert_array_equal(indexes.asnumpy(), positions)
            np.testing.assert_array_equal(target.asnumpy(), expected)
    finally:
        configs.set_pyboost(previous)

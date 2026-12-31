"""Ascend eager regression for the public Omni Sinkhorn operator."""
import numpy as np
import pytest

from tests.mark_utils import arg_mark


def _reference(x, iterations, eps):
    """Compute independent row and column reductions and expose iteration-major caches."""
    exp = np.exp(x - x.max(-1, keepdims=True))
    norm = [exp / exp.sum(-1, keepdims=True)]
    value = norm[0] + eps
    sums = [np.zeros(x.shape[:-1], dtype=x.dtype)]
    for step in range(1, 2 * iterations):
        axis = -2 if step % 2 else -1
        total = value.sum(axis=axis, keepdims=True) + eps
        value = value / total
        norm.append(value)
        sums.append(total.squeeze(axis))
    return value, np.moveaxis(np.stack(norm), (-2, -1), (1, 2)), np.moveaxis(np.stack(sums), -1, 1)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=256.0)
@pytest.mark.parametrize('shape,save', [((1024, 4, 4), 1), ((2, 128, 4, 4), 0), ((2, 128, 4, 4), 1)])
def test_sinkhorn(shape, save):
    """
    Feature: Omni Sinkhorn training and inference.
    Description: Compare leading layouts, iteration-major caches and default empty outputs.
    Expectation: Results match the independent CPU calculation and the public tuple contract.
    """
    import mindspore as ms
    import msadapter as torch
    import omni_training_custom_ops  # pylint: disable=unused-import

    ms.set_context(mode=ms.PYNATIVE_MODE)
    source = np.random.default_rng(10).uniform(-10, 10, shape).astype(np.float32)
    x = torch.tensor(source).npu()
    op = torch.ops.custom.npu_sinkhorn
    actual = op.default(x, out_flag=1) if save else op(x)
    assert isinstance(actual, tuple) and len(actual) == 3
    expected = _reference(source, 20, 1e-6)
    for idx, output in enumerate(actual):
        assert output.dtype == torch.float32 and output.device == x.device
        if idx and not save:
            assert tuple(output.shape) == (0,)
            continue
        ref = expected[idx]
        data = output.asnumpy()
        assert data.shape == ref.shape
        # The first softmax has no reduction sum in the backward formula.
        if idx == 2:
            data, ref = data[1:], ref[1:]
        np.testing.assert_allclose(data, ref, rtol=1e-5, atol=2 ** -16)
    with pytest.raises(TypeError):
        op(x, 1)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=256.0)
@pytest.mark.parametrize("save", [0, 1])
def test_sinkhorn_meta(save):
    """
    Feature: Shape-only Sinkhorn inference.
    Description: Request BSNN caches for three iterations and check the empty inference result.
    Expectation: Every result stays on Meta with the correct dtype and leading dimensions.
    """
    import msadapter as torch
    import omni_training_custom_ops  # pylint: disable=unused-import

    x = torch.empty((2, 128, 4, 4), dtype=torch.float32, device="meta")
    outputs = torch.ops.custom.npu_sinkhorn(x, out_flag=save, num_iters=3)
    caches = [(6, 4, 4, 2, 128), (6, 4, 2, 128)] if save else [(0,), (0,)]
    assert [tuple(t.shape) for t in outputs] == [tuple(x.shape)] + caches
    assert all(t.device.type == "meta" and t.dtype == x.dtype for t in outputs)

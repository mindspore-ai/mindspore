"""Backward regression using independently constructed normalized matrices."""
import numpy as np

from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=256.0)
def test_sinkhorn_grad():
    """
    Feature: Explicit mHC Sinkhorn gradient.
    Description: Differentiate normalization at a uniform matrix with unit sums and zero epsilon.
    Expectation: The result is the doubly centered incoming gradient divided by the matrix width.
    """
    import mindspore as ms
    import msadapter as torch
    import omni_training_custom_ops  # pylint: disable=unused-import

    ms.set_context(mode=ms.PYNATIVE_MODE)
    source = np.random.default_rng(135).standard_normal((1024, 4, 4)).astype(np.float32)
    dy = torch.tensor(source).npu()
    norm = torch.full((40, 4, 4, 1024), 0.25, dtype=dy.dtype, device=dy.device)
    sums = torch.ones((40, 4, 1024), dtype=dy.dtype, device=dy.device)
    actual = torch.ops.custom.npu_sinkhorn_grad(dy, norm, sums)
    assert actual.dtype == dy.dtype and actual.device == dy.device
    assert tuple(actual.shape) == source.shape
    centered = source - source.mean(axis=-2, keepdims=True)
    expected = (centered - centered.mean(axis=-1, keepdims=True)) / 4
    np.testing.assert_allclose(actual.asnumpy(), expected, rtol=1e-5, atol=2 ** -16)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=256.0)
def test_sinkhorn_grad_bsnn():
    """
    Feature: Explicit Sinkhorn gradient with batch and sequence axes.
    Description: Generate nonuniform caches for three iterations and differentiate each reduction.
    Expectation: Backward recovers the input gradient without mixing independent tokens.
    """
    import mindspore as ms
    import msadapter as torch
    import omni_training_custom_ops  # pylint: disable=unused-import

    ms.set_context(mode=ms.PYNATIVE_MODE)
    rng = np.random.default_rng(312)
    shape = (2, 128, 4, 4)
    exp = np.exp(rng.uniform(-1, 1, shape).astype(np.float32))
    norms = [exp / exp.sum(-1, keepdims=True)]
    sums = [np.zeros(shape[:-1], dtype=np.float32)]
    state = norms[0] + 1e-6
    axes = (-2, -1, -2, -1, -2)
    for axis in axes:
        total = state.sum(axis=axis, keepdims=True) + 1e-6
        state = state / total
        norms.append(state)
        sums.append(total.squeeze(axis))
    dy = rng.uniform(-1, 1, shape).astype(np.float32)
    grad = dy
    for i in range(len(axes), 0, -1):
        axis = axes[i - 1]
        dot = (grad * norms[i]).sum(axis=axis, keepdims=True)
        grad = (grad - dot) / np.expand_dims(sums[i], axis)
    expected = norms[0] * (grad - (grad * norms[0]).sum(axis=-1, keepdims=True))
    norm = np.moveaxis(np.stack(norms), (-2, -1), (1, 2))
    total = np.moveaxis(np.stack(sums), -1, 1)
    args = [torch.tensor(np.ascontiguousarray(x)).npu() for x in (dy, norm, total)]
    actual = torch.ops.custom.npu_sinkhorn_grad(*args)
    assert actual.device == args[0].device and actual.dtype == torch.float32
    np.testing.assert_allclose(actual.asnumpy(), expected, rtol=1e-5, atol=2 ** -16)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', mem_peak=256.0)
def test_sinkhorn_grad_meta():
    """
    Feature: Sinkhorn gradient shape inference.
    Description: Dispatch three Meta tensors through the public gradient operator.
    Expectation: The result has the incoming gradient's shape, dtype and Meta device.
    """
    import msadapter as torch
    import omni_training_custom_ops  # pylint: disable=unused-import

    args = [torch.empty(size, dtype=torch.float32, device="meta")
            for size in ((32, 4, 4), (6, 4, 4, 32), (6, 4, 32))]
    actual = torch.ops.custom.npu_sinkhorn_grad(*args)
    assert actual.device.type == "meta" and actual.dtype == args[0].dtype and actual.shape == args[0].shape

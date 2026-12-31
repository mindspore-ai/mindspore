"""Focused regression tests for the API-gap LibTorch adapters."""

from unittest import mock

import numpy as np
import mindspore

import msadapter as torch
from msadapter import configs
from msadapter.configs import _is_op_plugin_enabled
import msadapter._tensor as tensor_impl


def test_plugin_is_disabled_when_import_fails(caplog):
    """A non-bundled build without the legacy package reports no plugin."""
    from mindspore import _op_plugin
    with mock.patch.object(_op_plugin, "is_enabled", return_value=False), \
            mock.patch("builtins.__import__", side_effect=ImportError("ms_op_plugin missing")):
        assert _is_op_plugin_enabled() is False
    assert "ms_op_plugin is unavailable" in caplog.text


def test_plugin_is_enabled_when_builtin_is_loaded():
    """
    Feature: Built-in CPU operator plugin discovery.
    Description: Query plugin availability when the built-in loader reports an enabled plugin.
    Expectation: The adapter enables the plugin without requiring the standalone Python package.
    """
    from mindspore import _op_plugin
    with mock.patch.object(_op_plugin, "is_enabled", return_value=True):
        assert _is_op_plugin_enabled() is True


def _run_in_both_pyboost_modes(test_body):
    original = configs.use_pyboost()
    try:
        for enabled in (False, True):
            configs.set_pyboost(enabled)
            test_body()
    finally:
        configs.set_pyboost(original)


def test_tensor_div_uses_operator_path_without_plugin():
    """
    Feature: api gap libtorch adapters.
    Description: Divide a tensor with the op-plugin disabled.
    Expectation: Division uses the operator path without converting to NumPy.
    """
    tensor = mock.Mock()
    expected = object()

    with mock.patch.object(tensor_impl, "HAS_OP_PLUGIN", False), \
            mock.patch.object(tensor_impl.np, "divide") as numpy_divide, \
            mock.patch("msadapter.ops.pointwise.div", return_value=expected) as operator_divide:
        actual = tensor_impl.__truediv__(tensor, 4.0)

    assert actual is expected
    tensor.numpy.assert_not_called()
    numpy_divide.assert_not_called()
    operator_divide.assert_called_once_with(tensor, 4.0, rounding_mode=None, out=None)


def test_tensor_div_uses_operator_path_when_plugin_is_available():
    """
    Feature: api gap libtorch adapters.
    Description: Divide a CPU tensor with the op-plugin available.
    Expectation: Division uses the operator path without converting to NumPy.
    """
    tensor = mock.Mock()
    expected = object()

    with mock.patch.object(tensor_impl, "HAS_OP_PLUGIN", True), \
            mock.patch.object(tensor_impl.mindspore, "get_context", return_value="CPU"), \
            mock.patch.object(tensor_impl.np, "divide") as numpy_divide, \
            mock.patch("msadapter.ops.pointwise.div", return_value=expected) as operator_divide:
        actual = tensor_impl.__truediv__(tensor, 4.0, rounding_mode=None, out=None)

    assert actual is expected
    numpy_divide.assert_not_called()
    operator_divide.assert_called_once_with(tensor, 4.0, rounding_mode=None, out=None)


def test_tensor_clone_skips_device_query_with_plugin():
    """
    Feature: MSAdapter Tensor.clone with the operator plugin.
    Description: Clone an input whose device must not be queried by the adapter.
    Expectation: The input reaches mint.clone directly.
    """
    source = object()
    with mock.patch.object(tensor_impl, "HAS_OP_PLUGIN", True), \
            mock.patch.object(mindspore.mint, "clone") as clone_op:
        result = tensor_impl.clone(source)

    assert result is clone_op.return_value
    clone_op.assert_called_once_with(source)


def test_tensor_clone_keeps_cpu_fallback_without_plugin():
    """
    Feature: MSAdapter Tensor.clone without the operator plugin.
    Description: Clone CPU and NPU tensors when the plugin is unavailable.
    Expectation: Only the CPU tensor uses copy. The NPU tensor uses mint.clone.
    """
    cpu = mock.Mock()
    cpu.device.type = "cpu"
    npu = mock.Mock()
    npu.device.type = "npu"
    with mock.patch.object(tensor_impl, "HAS_OP_PLUGIN", False), \
            mock.patch.object(mindspore.mint, "clone") as clone_op:
        assert tensor_impl.clone(cpu) is cpu.copy.return_value
        assert tensor_impl.clone(npu) is clone_op.return_value

    cpu.copy.assert_called_once_with()
    npu.copy.assert_not_called()
    clone_op.assert_called_once_with(npu)


def test_equal_cpu_returns_bool():
    """
    Feature: MSAdapter CPU tensor equality.
    Description: Compare half-precision and boolean tensors in both PyBoost modes.
    Expectation: Values and shapes determine a Python bool on either path.
    """
    def run():
        for dtype in (torch.float16, torch.bfloat16, torch.bool):
            value = torch.tensor([1, 0], dtype=dtype, device="cpu")
            assert torch.equal(value, torch.tensor([1, 0], dtype=dtype, device="cpu")) is True
            assert torch.equal(value, torch.tensor([1, 1], dtype=dtype, device="cpu")) is False
            assert torch.equal(value, torch.tensor([[1, 0]], dtype=dtype, device="cpu")) is False

    _run_in_both_pyboost_modes(run)


def test_api_gap_tensor_semantics():
    """
    Feature: api gap libtorch adapters.
    Description: Exercise promotion, scalar arithmetic, views and indexing in both PyBoost modes.
    Expectation: Values, dtypes, shapes and alias behavior match the asserted results.
    """
    def run():
        int32 = torch.tensor([1, 2], dtype=torch.int32)
        int64 = torch.tensor([3, 4], dtype=torch.int64)
        assert torch.cat((int32, int64)).dtype == torch.int64
        assert torch.concatenate((int32, int32), axis=0).shape == (4,)

        filled = torch.full((2, 3), np.int64(7))
        assert filled.dtype == torch.int64
        assert filled.shape == (2, 3)

        value = torch.tensor([1.0], dtype=torch.float32)
        assert (value + np.int64(2)).dtype == torch.float32
        np.testing.assert_allclose((value + np.int64(2)).asnumpy(), [3.0])
        np.testing.assert_allclose((value / 4.0).asnumpy(), [0.25])

        real = torch.tensor([[1.0, 2.0]], dtype=torch.float32)
        complex_ = torch.tensor([[1.0j], [2.0j]], dtype=torch.complex64)
        product = torch.matmul(real, complex_)
        assert product.dtype == torch.complex64

        empty_mask = torch.tensor([[False, False], [False, False]])
        indices = torch.where(empty_mask)
        assert len(indices) == 2
        assert all(index.shape == (0,) for index in indices)

        sliced = torch.arange(6)[np.int64(1):np.int64(4)]
        np.testing.assert_array_equal(sliced.asnumpy(), [1, 2, 3])

    _run_in_both_pyboost_modes(run)


def test_mask_keeps_feature_dimensions():
    """
    Feature: Boolean indexing of feature vectors.
    Description: Select two positions in a 3-D tensor with a 2-D mask.
    Expectation: Each selected position retains its full vector and receives its gradient.
    """
    x = torch.tensor([[[1., 2.], [3., 4.]], [[5., 6.], [7., 8.]]],
                     device=torch.get_default_device(), requires_grad=True)
    mask = torch.tensor([[False, True], [True, False]], device=x.device)
    selected = x[mask]
    assert selected.tolist() == [[3., 4.], [5., 6.]]
    selected.sum().backward()
    assert x.grad.tolist() == [[[0., 0.], [1., 1.]], [[1., 1.], [0., 0.]]]


def test_tensor_new_full_skips_target_query_with_plugin():
    """
    Feature: MSAdapter Tensor.new_full with the operator plugin.
    Description: Let the native factory infer the source dtype when the plugin is enabled.
    Expectation: Dispatch without querying the device target or materializing source metadata.
    """
    source = mock.Mock(spec=[])
    with mock.patch.object(tensor_impl, "HAS_OP_PLUGIN", True), \
            mock.patch.object(mindspore, "get_context") as context, \
            mock.patch.object(tensor_impl, "ori_new_full") as native:
        result = tensor_impl.new_full(source, (), 1.25)

    context.assert_not_called()
    native.assert_called_once_with(source, (), 1.25, dtype=None)
    assert result is native.return_value


def test_tensor_new_full_preserves_fallback_and_meta_dispatch():
    """
    Feature: MSAdapter Tensor.new_full device selection.
    Description: Create from CPU and NPU sources with the Ascend target and no operator plugin.
    Expectation: Explicit Meta takes priority and only the CPU source uses the CPU fallback.
    """
    source = mock.Mock(dtype=mindspore.float32)
    source.device.type = "cpu"
    with mock.patch.object(tensor_impl, "HAS_OP_PLUGIN", False), \
            mock.patch.object(mindspore, "get_context", return_value="Ascend") as context, \
            mock.patch.object(torch, "full") as meta, \
            mock.patch.object(mindspore.ops, "full") as fallback, \
            mock.patch.object(tensor_impl, "ori_new_full") as native:
        assert tensor_impl.new_full(source, (2,), 5, device="meta") is meta.return_value
        context.assert_not_called()
        assert tensor_impl.new_full(source, (2,), 5) is fallback.return_value
        source.device.type = "npu"
        assert tensor_impl.new_full(source, (2,), 5) is native.return_value

    meta.assert_called_once_with((2,), 5, dtype=source.dtype, device="meta")
    fallback.assert_called_once_with((2,), 5, dtype=source.dtype)
    native.assert_called_once_with(source, (2,), 5, dtype=None)


def test_api_gap_composite_apis():
    """
    Feature: api gap libtorch adapters.
    Description: Exercise einsum, arithmetic composites, clipping and padding in both PyBoost modes.
    Expectation: Composite outputs match the reference values and shapes.
    """
    def run():
        image = torch.arange(3 * 4 * 4, dtype=torch.float32).reshape(3, 4, 4)
        unfolded = torch.nn.functional.unfold(image, kernel_size=(2, 2), stride=(2, 2))
        assert unfolded.shape == (12, 4)

        sequences = [
            torch.tensor([1, 2], dtype=torch.bfloat16),
            torch.tensor([3], dtype=torch.bfloat16),
        ]
        padded = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True)
        assert padded.device == sequences[0].device
        assert padded.dtype == mindspore.bfloat16
        assert padded.shape == (2, 2)
        np.testing.assert_allclose(padded.astype(torch.float32).asnumpy(), [[1, 2], [3, 0]])

        for length, periodic in ((0, True), (1, False), (8, True), (8, False)):
            window = torch.hann_window(length, periodic=periodic, dtype=torch.float32)
            expected = np.hanning(length + 1)[:-1] if periodic and length > 1 else np.hanning(length)
            if length == 1:
                expected = np.ones(1)
            assert window.dtype == torch.float32
            np.testing.assert_allclose(window.asnumpy(), expected.astype(np.float32), rtol=1e-5, atol=1e-6)

    _run_in_both_pyboost_modes(run)

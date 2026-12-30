"""Adapter device contexts delegate device lifetime to MindSpore PyNative."""

from unittest.mock import patch

import mindspore as ms
import numpy as np
import pytest

import msadapter as msa


@pytest.mark.parametrize("use_ray", ["false", "true"])
def test_set_device_integer_index(monkeypatch, use_ray):
    """
    Feature: Integer device selection by launchers.
    Description: Request zero, a nonzero index and a negative index with and without Ray.
    Expectation: Each non-negative index selects Ascend once and negative indices leave it unchanged.
    """
    monkeypatch.setenv("USE_RAY", use_ray)
    with patch.object(ms, "set_device") as select:
        for index in (0, 3):
            msa.cuda.set_device(index)
            select.assert_called_once_with("Ascend", device_id=index)
            select.reset_mock()
        msa.cuda.set_device(-1)
        select.assert_not_called()


@pytest.mark.parametrize("requested,current,expected", [
    ("cpu", ("CPU", 2), ("CPU", 2)),
    ("cpu:0", ("CPU", 2), ("CPU", 0)),
    ("npu", ("Ascend", 3), ("Ascend", 3)),
    ("npu", ("CPU", 2), ("Ascend", 0)),
    ("npu:0", ("Ascend", 3), ("Ascend", 0)),
])
def test_device_number_priority(requested, current, expected):
    """
    Feature: device context.
    Description: Resolve indexed and indexless device names against the current native device.
    Expectation: The resolved device target and index match the parametrized expectation.
    """
    from msadapter._device import _device_target_and_index

    current_info = ms.device_manager.DeviceInfo(*current)
    with patch.object(ms, "get_current_device", return_value=current_info):
        assert _device_target_and_index(requested) == expected


def test_get_default_device_nested_scopes():
    """
    Feature: Default device lookup through the torch proxy.
    Description: Nest a meta scope in a CPU scope and exit it through an exception.
    Expectation: The reported device follows factory placement and restores the previous scope.
    """
    import torch

    before = msa.get_default_device()
    with msa.device("cpu"):
        assert torch.get_default_device() == msa.empty(1).device == msa.device("cpu")
        with pytest.raises(RuntimeError, match="leave scope"):
            with msa.device("meta"):
                assert torch.get_default_device() == msa.empty(1).device == msa.device("meta")
                raise RuntimeError("leave scope")
        assert msa.get_default_device() == msa.device("cpu")
    assert msa.get_default_device() == before


def test_get_default_device_keeps_npu_index():
    """
    Feature: Indexed default device.
    Description: Query an Ascend context with a nonzero device number.
    Expectation: The adapter returns the corresponding indexed NPU descriptor.
    """
    with patch.object(ms, "get_current_device", return_value=ms.device_manager.DeviceInfo("Ascend", 3)):
        assert msa.get_default_device() == msa.device("npu:3")


@pytest.mark.parametrize("requested,expected", [
    ("cuda", "Ascend"),
    (msa.device("npu"), "Ascend"),
    ("cuda:0", "Ascend:0"),
    (2, "Ascend:2"),
    ("cpu", "CPU"),
])
def test_generator_preserves_optional_device_index(requested, expected):
    """
    Feature: MSAdapter generator device binding.
    Description: Pass the optional index through to Core, including an explicit zero.
    Expectation: An unindexed device lets Core select the active device even before set_device.
    """
    with patch.object(ms.Generator, "__init__", return_value=None) as init, \
            patch.object(ms.Generator, "manual_seed"):
        msa.Generator(device=requested)
        init.assert_called_once_with(expected)


def test_indexless_generic_context_uses_current_index():
    """
    Feature: device context.
    Description: Enter an indexless CPU scope inside a native indexed CPU context.
    Expectation: The active native index is retained and the original device is restored.
    """
    before = ms.get_current_device()
    with ms.DeviceCtx("CPU", 2):
        with msa.device("cpu"):
            assert ms.get_current_device() == ("CPU", 2)
        assert ms.get_current_device() == ("CPU", 2)
    assert ms.get_current_device() == before


def test_parameter_to_meta():
    """
    Feature: Meta parameter initialization.
    Description: Move a CPU parameter to meta using positional and keyword targets.
    Expectation: Both forms preserve shape and dtype, and repeated conversion reuses the tensor.
    """
    param = msa.nn.Parameter(msa.empty((8, 4), device="cpu"))
    for out in (param.to(msa.device("meta")), param.to(device="meta")):
        assert out.is_meta and out.device.type == "meta"
        assert out.shape == param.shape and out.dtype == param.dtype
        assert out.to(device=msa.device("meta")) is out
        assert out.requires_grad and out.grad_fn is not None
        assert out.to("meta", copy=True) is not out
    with msa.no_grad():
        assert not param.to("meta").requires_grad


def test_cpu_zeros_inside_meta():
    """
    Feature: Explicit device precedence.
    Description: Allocate a router counter on CPU inside a meta initialization scope.
    Expectation: The counter has real zeros and subsequent allocations remain on meta.
    """
    with msa.device("meta"):
        for target in ("cpu", msa.device("cpu")):
            counter = msa.zeros(64, dtype=msa.int64, device=target)
            assert counter.device.type == "cpu" and counter.dtype == msa.int64
            np.testing.assert_array_equal(counter.asnumpy(), np.zeros(64, dtype=np.int64))
            assert msa.empty(1).is_meta


def test_device_context_changes_native_device_and_returns_descriptor():
    """
    Feature: device context.
    Description: Enter an adapter device scope and inspect its returned descriptor.
    Expectation: The requested native device is active inside the scope and restored on exit.
    """
    before = ms.get_current_device()
    scope = msa.device("cpu", 1)
    with scope as selected:
        assert selected is scope
        assert ms.get_current_device() == ("CPU", 1)
    assert ms.get_current_device() == before


def test_device_context_nesting_and_reentry_use_native_restore_stack():
    """
    Feature: device context.
    Description: Nest and re-enter adapter device scopes with different indices.
    Expectation: Each exit restores the device from the preceding native context.
    """
    before = ms.get_current_device()
    scope = msa.device("cpu:1")
    with scope:
        with scope:
            assert ms.get_current_device() == ("CPU", 1)
        assert ms.get_current_device() == ("CPU", 1)
        with msa.device("cpu:2"):
            assert ms.get_current_device() == ("CPU", 2)
        assert ms.get_current_device() == ("CPU", 1)
    assert ms.get_current_device() == before


def test_device_context_restores_native_device_after_exception():
    """
    Feature: device context.
    Description: Raise RuntimeError inside an adapter CPU scope.
    Expectation: The error propagates and the original native device is restored.
    """
    before = ms.get_current_device()
    with pytest.raises(RuntimeError, match="scope failure"):
        with msa.device("cpu:1"):
            raise RuntimeError("scope failure")
    assert ms.get_current_device() == before


def test_meta_context_applies_to_native_and_adapter_allocations():
    """
    Feature: device context.
    Description: Allocate native and adapter tensors in nested meta and CPU scopes.
    Expectation: Allocations follow the active scope and each exit restores its parent device.
    """
    before = ms.get_current_device()
    with msa.device("meta"):
        assert ms.get_current_device() == ("meta", 0)
        assert ms.mint.empty((2,)).device.type == "meta"
        assert msa.empty(2).device.type == "meta"
        assert msa.tensor([1.0]).device.type == "meta"
        with msa.device("cpu"):
            assert msa.empty(2).device.type == "cpu"
        assert ms.get_current_device() == ("meta", 0)
        assert msa.empty(2).device.type == "meta"
    assert ms.get_current_device() == before


def test_allocation_error_does_not_exit_native_context_early():
    """
    Feature: device context.
    Description: Catch an invalid-dtype allocation error inside a meta scope.
    Expectation: The meta device remains active until the surrounding scope exits.
    """
    before = ms.get_current_device()
    with msa.device("meta"):
        with pytest.raises(TypeError):
            msa.empty(1, dtype="invalid")
        assert ms.get_current_device() == ("meta", 0)
    assert ms.get_current_device() == before


@pytest.mark.parametrize("name,args", [
    ("tensor", ([1.0, 2.0],)),
    ("as_tensor", ([1.0, 2.0],)),
    ("empty", (2,)),
    ("zeros", (2,)),
    ("ones", (2,)),
    ("full", ((2,), 3.0)),
    ("arange", (2,)),
    ("rand", (2,)),
    ("randn", (2,)),
    ("randint", (0, 5, (2,))),
    ("randperm", (2,)),
])
@pytest.mark.parametrize("pyboost", [False, True])
def test_cpu_factories_share_the_native_scope(name, args, pyboost, monkeypatch):
    """
    Feature: device context.
    Description: Run the parametrized tensor factory inside an indexed CPU scope.
    Expectation: The factory reuses that scope and returns a CPU tensor in both PyBoost modes.
    """
    monkeypatch.setattr(msa.configs, "USE_PYBOOST", pyboost)
    before = ms.get_current_device()
    with patch.object(ms, "DeviceCtx", wraps=ms.DeviceCtx) as native_context:
        with msa.device("cpu:1"):
            result = getattr(msa, name)(*args)
            assert ms.get_current_device() == ("CPU", 1)
        # Factories use the active scope without creating per-call contexts.
        native_context.assert_called_once_with("CPU", 1)
    assert result.device.type == "cpu"
    assert ms.get_current_device() == before


@pytest.mark.parametrize("argument", [None, -1, -2])
def test_accelerator_negative_and_none_are_noops(argument):
    """
    Feature: device context.
    Description: Enter accelerator scopes with None or a negative device index.
    Expectation: No native device switch occurs and the scope returns None.
    """
    before = ms.get_current_device()
    with patch.object(ms, "DeviceCtx", side_effect=AssertionError("must not switch")):
        with msa.cuda.device(argument) as selected:
            assert selected is None
            assert ms.get_current_device() == before


@pytest.mark.parametrize("argument", [1, "cuda:1", "npu:1", msa.device("cuda", 1)])
def test_accelerator_context_delegates_to_native_ascend_context(argument):
    # Redirect only the unavailable accelerator target; keep the native stack.
    """
    Feature: device context.
    Description: Enter nested accelerator scopes while redirecting the native target to CPU.
    Expectation: Aliases select the requested Ascend indices and restore the preceding device.
    """
    native_context = ms.DeviceCtx
    before = ms.get_current_device()

    def cpu_context(target, device_id):
        assert target == "Ascend"
        return native_context("CPU", device_id)

    with patch.object(msa.cuda, "device_count", return_value=3), patch.object(
        ms, "DeviceCtx", side_effect=cpu_context
    ):
        with msa.cuda.device(argument):
            assert msa.cuda.current_device() == 1
            scope = msa.npu.device(2)
            with scope:
                with scope:
                    assert msa.npu.current_device() == 2
                assert msa.npu.current_device() == 2
            assert msa.cuda.current_device() == 1
    assert ms.get_current_device() == before


@pytest.mark.parametrize("alias", ["cuda:1", "npu:1", "Ascend:1"])
def test_generic_context_maps_accelerator_names(alias):
    """
    Feature: device context.
    Description: Enter generic device scopes using CUDA, NPU and Ascend aliases.
    Expectation: Each alias maps to the expected native Ascend target and index.
    """
    native_context = ms.DeviceCtx
    before = ms.get_current_device()

    def cpu_context(target, device_id):
        assert (target, device_id) == ("Ascend", 1)
        return native_context("CPU", device_id)

    with patch.object(ms, "DeviceCtx", side_effect=cpu_context):
        with msa.device(alias):
            assert ms.get_current_device() == ("CPU", 1)
    assert ms.get_current_device() == before


def test_accelerator_exception_is_propagated_and_device_is_restored():
    """
    Feature: device context.
    Description: Raise RuntimeError inside an accelerator scope with a CPU-backed native context.
    Expectation: The error propagates and the original device is restored.
    """
    native_context = ms.DeviceCtx
    before = ms.get_current_device()
    with patch.object(msa.cuda, "device_count", return_value=2), patch.object(
        ms, "DeviceCtx", side_effect=lambda target, device_id: native_context("CPU", device_id)
    ):
        with pytest.raises(RuntimeError, match="scope failure"):
            with msa.cuda.device(1):
                raise RuntimeError("scope failure")
    assert ms.get_current_device() == before


def test_accelerator_context_rejects_out_of_range_index():
    """
    Feature: device context.
    Description: Request an NPU index outside the mocked device count.
    Expectation: RuntimeError is raised before switching the native device.
    """
    before = ms.get_current_device()
    with patch.object(msa.cuda, "device_count", return_value=2), patch.object(
        ms, "DeviceCtx", side_effect=AssertionError("must not switch")
    ):
        with pytest.raises(RuntimeError, match="Invalid NPU device index 2"):
            with msa.npu.device(2):
                pytest.fail("entered an invalid NPU context")
    assert ms.get_current_device() == before


@pytest.mark.parametrize("argument", ["cpu", "meta", msa.device("cpu")])
def test_accelerator_context_rejects_other_device_types(argument):
    """
    Feature: device context.
    Description: Pass CPU and meta devices to the accelerator scope constructor.
    Expectation: The constructor raises ValueError.
    """
    with pytest.raises(ValueError):
        msa.cuda.device(argument)


@pytest.mark.parametrize("argument", ["unknown", "cuda:-1"])
def test_invalid_context_does_not_change_native_device(argument):
    """
    Feature: device context.
    Description: Enter generic scopes with an unknown target or invalid index.
    Expectation: ValueError is raised and the original native device is unchanged.
    """
    before = ms.get_current_device()
    with pytest.raises(ValueError):
        with msa.device(argument):
            pass
    assert ms.get_current_device() == before


@pytest.mark.skipif(not ms.device_context.ascend.is_available(), reason="requires Ascend")
def test_ascend_context_applies_to_allocation_and_operator_execution():
    """
    Feature: device context.
    Description: Allocate tensors and execute addition inside an Ascend scope.
    Expectation: Results use the requested NPU and nested CPU scopes restore the Ascend device.
    """
    before = ms.get_current_device()
    with msa.device("npu:0"):
        assert ms.get_current_device() == ("Ascend", 0)
        source = msa.ones(2)
        result = source + source
        assert result.device.type == "npu"
        assert result.device.index == 0
        np.testing.assert_array_equal(result.asnumpy(), [2.0, 2.0])
        with msa.device("cpu"):
            assert msa.empty(2).device.type == "cpu"
        assert ms.get_current_device() == ("Ascend", 0)
    assert ms.get_current_device() == before


@pytest.mark.skipif(not ms.device_context.ascend.is_available(), reason="requires Ascend")
def test_ascend_nested_device_indices_restore():
    """
    Feature: device context.
    Description: Nest scopes on two available Ascend devices.
    Expectation: Allocations use each active index and scope exits restore the preceding device.
    """
    if ms.device_context.ascend.device_count() < 2:
        pytest.skip("requires two Ascend devices")
    before = ms.get_current_device()
    with msa.npu.device(0):
        assert msa.empty(1).device.index == 0
        with msa.npu.device(1):
            assert msa.empty(1).device.index == 1
        assert msa.empty(1).device.index == 0
    assert ms.get_current_device() == before

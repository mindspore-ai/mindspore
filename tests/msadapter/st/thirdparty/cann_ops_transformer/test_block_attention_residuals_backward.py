"""MSAdapter-side public contract and DUT execution for BlockAttentionResidualsGrad."""
import os

import numpy as np
import pytest

from tests.mark_utils import arg_mark


def _devices():
    return int(os.environ.get("DEVICE_ID", "0"))


def _import_entry():
    import mindspore as ms
    import msadapter as torch
    from cann_ops_transformer import block_attention_residuals_backward

    return ms, torch, block_attention_residuals_backward


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_alias_and_signature():
    """
    Feature: cann_ops_transformer.block_attention_residuals_backward public contract.
    Description: Check top-level and nested import aliases, the exact upstream signature and default attribute.
    Expectation: Every public spelling resolves to one function whose signature matches the frozen upstream entry.
    """
    import inspect

    import mindspore as ms

    from cann_ops_transformer import (
        block_attention_residuals_backward,
        block_attention_residuals_grad,
    )
    from cann_ops_transformer.ops import block_attention_residuals_backward as ops_entry
    from cann_ops_transformer.ops.mhc.block_attention_residuals_grad import (
        block_attention_residuals_backward as nested_entry,
    )

    assert block_attention_residuals_backward is ops_entry is nested_entry
    assert block_attention_residuals_grad is block_attention_residuals_backward
    assert str(inspect.signature(block_attention_residuals_backward)) == (
        "(partial_block, block_res, proj_weight, norm_weight, grad_hidden_states, inv_norm, probs, "
        "*, valid_block_num=-1)")
    assert inspect.signature(block_attention_residuals_backward).parameters[
        "valid_block_num"].default == -1
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", _devices())


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=428.0)
def test_rejects_invalid_arguments():
    """
    Feature: Documented dtype/rank/shape/attribute validation.
    Description: Feed inputs that violate the frozen README/ACLNN constraint table without touching the device.
    Expectation: Each violation raises before any native launch, with the documented error class.
    """
    ms, torch, entry = _import_entry()
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", _devices())

    def make(dtype=torch.float32, token_num=64, block_num=4, hidden=2048):
        p = torch.zeros((token_num, hidden), dtype=dtype)
        r = torch.zeros((token_num, block_num, hidden), dtype=dtype)
        w = torch.zeros((1, hidden), dtype=dtype)
        n = torch.zeros((hidden,), dtype=dtype)
        g = torch.zeros((token_num, hidden), dtype=dtype)
        i = torch.ones((token_num, block_num + 1), dtype=torch.float32)
        s = torch.full((token_num, block_num + 1), 1.0 / (block_num + 1), dtype=torch.float32)
        return p, r, w, n, g, i, s

    # rank violations
    with pytest.raises(ValueError, match="partial_block must be a 2D tensor"):
        entry(torch.zeros((64, 2048, 1)), *make()[1:])
    with pytest.raises(ValueError, match="block_res must be a 3D tensor"):
        entry(make()[0], torch.zeros((64, 2048)), *make()[2:])
    # dtype violations
    p, r, w, n, g, i, s = make(dtype=torch.float32)
    with pytest.raises(TypeError, match="inv_norm dtype must be float32"):
        entry(p, r, w, n, g, i.astype(torch.float16), s)
    with pytest.raises(TypeError, match="dtype must be same as partial_block"):
        entry(p, r.astype(torch.float16), w, n, g, i, s)
    # shape violations
    p, r, w, n, g, i, s = make()
    with pytest.raises(ValueError, match="block_res must have shape"):
        entry(p, torch.zeros((64, 4, 1024)), w, n, g, i, s)
    with pytest.raises(ValueError, match="norm_weight must have shape"):
        entry(p, r, w, torch.zeros((1024,)), g, i, s)
    with pytest.raises(ValueError, match="inv_norm must have shape"):
        entry(p, r, w, n, g, torch.ones((64, 4)), s)
    over = make(token_num=64, block_num=129, hidden=2048)
    with pytest.raises(ValueError, match="block_res.shape.1. must be in"):
        entry(*over)
    # The installed ACLNN layer rejects T < 64; the adapter must refuse before launch.
    with pytest.raises(ValueError, match=r"partial_block.shape\[0\] must be >= 64"):
        entry(*make(token_num=4))
    # The installed ACLNN layer rejects H outside [2048, 500000].
    with pytest.raises(ValueError, match=r"partial_block.shape\[1\] must be in \[2048, 500000\]"):
        entry(*make(hidden=1024))
    # reserved attribute
    p, r, w, n, g, i, s = make()
    with pytest.raises(ValueError, match="valid_block_num must be"):
        entry(p, r, w, n, g, i, s, valid_block_num=3)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=396.0)
def test_dut_output_contract():
    """
    Feature: Real DUT execution and output contract on the allocated device.
    Description: Run one BF16 and one FP32 case through the adapter, checking four outputs, shapes, dtypes
                and the reported device of the returned tensors.
    Expectation: The adapter returns four device tensors whose dtype/shape follow the contract.
    """
    import mindspore as ms
    from mindspore.msa_thirdparty._extension import load_extension

    from common.artifacts import check_output_devices

    _, torch, entry = _import_entry()
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", _devices())
    for dtype in (torch.bfloat16, torch.float32):
        token_num, block_num, hidden = 64, 4, 2048
        p = torch.randn((token_num, hidden), dtype=dtype)
        r = torch.randn((token_num, block_num, hidden), dtype=dtype)
        w = torch.randn((1, hidden), dtype=dtype)
        n = torch.randn((hidden,), dtype=dtype)
        g = torch.randn((token_num, hidden), dtype=dtype)
        inv = torch.rand((token_num, block_num + 1), dtype=torch.float32) + 0.5
        probs = torch.rand((token_num, block_num + 1), dtype=torch.float32)
        probs = probs / probs.sum(dim=-1, keepdim=True)
        result = entry(p, r, w, n, g, inv, probs)
        check_output_devices(result, torch.Tensor, _devices())
        import conftest
        conftest.DEVICE_PROOF["verified"] += 1
        assert isinstance(result, tuple) and len(result) == 4
        expected = [p.shape, r.shape, w.shape, n.shape]
        for value, shape in zip(result, expected):
            assert tuple(value.shape) == tuple(shape)
            assert value.dtype == dtype
        extension = load_extension()
        assert extension.cann_ops_transformer is not None
        assert callable(extension.cann_ops_transformer.block_attention_residuals_backward)
        assert tuple(result[0].asnumpy().shape) == tuple(p.shape)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_shared_dependency_boundaries():
    """
    Feature: Public interface and dependency boundaries of the shared bridge.
    Description: Prove lazy loading, one cached shared extension and the documented missing-extension
                 error, without touching a device or building anything.
    Expectation: The package import stays lightweight, the loader caches a single module, the shared
                 extension still registers the other libraries and a missing extension raises the
                 documented install error instead of a silent fallback.
    """
    import importlib
    import sys
    import tempfile
    from pathlib import Path as _Path

    import mindspore.msa_thirdparty._extension as extension_module

    # Importing the package must not load the native extension by itself.
    before = set(sys.modules)
    importlib.import_module("cann_ops_transformer")
    # The pytest conftest may already have loaded it; only assert no *new* load.
    assert importlib.import_module("mindspore.msa_thirdparty._extension") is extension_module
    newly = {name for name in set(sys.modules) - before if name == "mindspore.msa_thirdparty._ms_ops"}
    assert not newly

    extension_module.load_extension.cache_clear()
    first = extension_module.load_extension()
    second = extension_module.load_extension()
    assert first is second
    for submodule in ("fla_npu", "cann_ops_nn", "cann_ops_transformer"):
        assert getattr(first, submodule) is not None
    assert callable(first.cann_ops_transformer.block_attention_residuals_backward)

    # A package exposing this loader without the native extension must raise the
    # documented install error; it must not fall back to CPU or JIT.
    package = _Path(tempfile.mkdtemp(prefix="msa-ext-test-"))
    (package / "fake_thirdparty").mkdir()
    (package / "fake_thirdparty" / "__init__.py").write_text("")
    (package / "fake_thirdparty" / "_extension.py").write_text(
        (_Path(extension_module.__file__).read_text(encoding="utf-8")), encoding="utf-8")
    sys.path.insert(0, str(package))
    try:
        fake = importlib.import_module("fake_thirdparty._extension")
        with pytest.raises(ImportError, match="prebuilt mindspore.msa_thirdparty._ms_ops"):
            fake.load_extension()
    finally:
        sys.path.remove(str(package))
        for name in list(sys.modules):
            if name.startswith("fake_thirdparty"):
                del sys.modules[name]
        import shutil
        shutil.rmtree(package, ignore_errors=True)
        extension_module.load_extension.cache_clear()
        extension_module.load_extension()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=324.0)
def test_cpu_diagnostic_reference():
    """
    Feature: Diagnostic comparison against the frozen README formulas on CPU.
    Description: Compute the independent FP32 CPU reference once and compare a BF16 device case.
    Expectation: Result is recorded as a diagnostic and is not part of the paired acceptance denominator.
    """
    _, torch, entry = _import_entry()
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "bwd_paired",
        str(__import__("pathlib").Path(__file__).with_name("block_attention_residuals_backward_paired.py")))
    bwd_paired = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bwd_paired)
    cpu_reference = bwd_paired.cpu_reference
    torch_values = bwd_paired._torch_values  # pylint: disable=protected-access

    values = torch_values(torch, "bfloat16", 64, 4, 2048)
    device = entry(values["partial_block"], values["block_res"], values["proj_weight"], values["norm_weight"],
                   values["grad_hidden_states"], values["inv_norm"], values["probs"])
    reference = cpu_reference(values, -1)
    for index, (actual, expected) in enumerate(zip(device, reference)):
        actual_np = actual.astype(__import__("mindspore").float32).asnumpy()
        expected_np = expected.float().numpy()
        assert np.isfinite(actual_np).all()
        # Diagnostic tolerance only; the paired real torch_npu run is the acceptance standard.
        np.testing.assert_allclose(actual_np, expected_np, rtol=2e-2, atol=2e-2,
                                   err_msg=f"diagnostic output {index}")

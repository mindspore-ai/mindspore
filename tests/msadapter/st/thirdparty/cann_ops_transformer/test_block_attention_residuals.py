"""Public contract, metadata and error handling for the MSAdapter entry.

Numerical acceptance lives in the paired real-torch_npu entry; the cases here
check the public call contract and the documented rejections. The module also
records which MSAdapter file it actually bound next to the JUnit report so the
host can reject an upstream-only run.
"""
import hashlib
import inspect
import json
import os
from pathlib import Path

import numpy as np
import pytest

import block_attention_residuals_reference as reference

from tests.mark_utils import arg_mark


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture(scope="module", autouse=True)
def _runtime_provenance(request):
    """Record the real DUT binding before and after the module's cases."""
    os.environ.setdefault("DEVICE_ID", "0")
    api_file = extension = mindspore_path = None
    device = device_type = None
    try:
        from cann_ops_transformer.ops import attention_residuals

        api_file = Path(inspect.getsourcefile(attention_residuals.block_attention_residuals)).resolve()
    except Exception:  # pylint: disable=broad-except
        api_file = None
    yield
    try:
        import mindspore as ms

        mindspore_path = Path(ms.__file__).resolve()
    except Exception:  # pylint: disable=broad-except
        mindspore_path = None
    try:
        from mindspore.msa_thirdparty._extension import load_extension

        extension = Path(load_extension().__file__).resolve()
    except Exception:  # pylint: disable=broad-except
        extension = None
    try:
        import msadapter as torch

        probe = torch.zeros((2, 2), dtype=torch.float32).to("Ascend")
        device = int(os.environ.get("DEVICE_ID", "0"))
        device_type = "npu" if "npu" in str(probe.device) or str(probe.device).startswith("Ascend") else None
    except Exception:  # pylint: disable=broad-except
        device, device_type = None, None
    junit = getattr(request.config.option, "xmlpath", None)
    if not junit:
        return
    report = Path(junit).with_name("pytest-contract-runtime.json")
    record = {"api": str(api_file) if api_file else "",
              "api_sha256": _digest(api_file) if api_file and api_file.is_file() else "",
              "mindspore": str(mindspore_path) if mindspore_path else "",
              "extension": str(extension) if extension else "",
              "extension_sha256": _digest(extension) if extension and extension.is_file() else "",
              "device": device, "device_type": device_type, "python": __import__("sys").executable}
    report.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def _rejected(ms, function, *args, **kwargs):
    """Run a call and surface MindSpore's deferred PyNative rejection here.

    A rejected PyBoost call is reported on the next Python op boundary, not at
    the call site, so every negative case must synchronize inside its
    ``pytest.raises`` block. ``ms.runtime.synchronize()`` is the documented
    explicit form; reading tensor data must not be used for exception syncing.
    """
    function(*args, **kwargs)
    ms.runtime.synchronize()


def _frame_array(tokens, blocks, hidden, dtype, seed):
    """Build all four inputs with the case's declared dtype, exactly representable."""
    rng = np.random.default_rng(seed)
    arrays = {
        "block_res": reference.round_low_precision(rng.standard_normal((tokens, blocks, hidden)) * 0.5, dtype),
        "partial_block": reference.round_low_precision(rng.standard_normal((tokens, hidden)) * 0.5, dtype),
        "proj_weight": reference.round_low_precision(rng.standard_normal((1, hidden)) * 0.5, dtype),
        "norm_weight": reference.round_low_precision(rng.standard_normal((hidden,)) * 0.5 + 1.0, dtype),
    }
    return arrays


@pytest.fixture(name="backend", scope="module")
def _backend():
    """Initialize PyNative on the allocated device and return both frameworks."""
    import mindspore as ms
    import msadapter as torch

    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("Ascend", int(os.environ.get("DEVICE_ID", "0")))
    return ms, torch


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_public_signature_and_exports():
    """
    Feature: block_attention_residuals public entry points.
    Description: Import the adapter from each documented module path.
    Expectation: The same callable is exported and the upstream defaults are preserved.
    """
    from cann_ops_transformer import block_attention_residuals
    from cann_ops_transformer.ops import block_attention_residuals as ops_entry
    from cann_ops_transformer.ops.attention_residuals import block_attention_residuals as module_entry

    assert block_attention_residuals is ops_entry is module_entry
    signature = inspect.signature(block_attention_residuals)
    parameters = signature.parameters
    for name in ("partial_block", "block_res", "proj_weight", "norm_weight"):
        assert parameters[name].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    defaults = {name: parameter.default for name, parameter in parameters.items()}
    assert defaults["valid_block_num"] == reference.VALID_BLOCK_NUM
    assert defaults["norm_eps"] == reference.NORM_EPS


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=292.0)
@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16", "float32"])
@pytest.mark.parametrize("proj_2d", [True, False])
def test_output_contract(backend, dtype_name, proj_2d):
    """
    Feature: Output dtype, shape and device for every declared dtype and weight rank.
    Description: Run one case per dtype with 1-D and 2-D projection weights.
    Expectation: Output is [T,H] on npu:0 with the input dtype.
    """
    ms, torch = backend
    from cann_ops_transformer import block_attention_residuals

    dtype = reference.torch_dtype(torch, dtype_name)
    arrays = _frame_array(3, 2, 16, dtype_name, 41 + (1 if proj_2d else 0))
    proj = arrays["proj_weight"] if proj_2d else arrays["proj_weight"].reshape(-1)
    values = [torch.tensor(array, dtype=dtype).npu() for array in
              (arrays["partial_block"], arrays["block_res"], proj, arrays["norm_weight"])]
    output = block_attention_residuals(*values)
    assert tuple(output.shape) == (3, 16)
    assert output.dtype == dtype
    assert output.device.type == "npu" and output.device.index == int(os.environ.get("DEVICE_ID", "0"))
    assert output.astype(ms.float32).asnumpy().shape == (3, 16)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=292.0)
@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16", "float32"])
def test_cpu_diagnostic_reported_separately(backend, dtype_name):
    """
    Feature: Diagnostic view of the frozen documented formula.
    Description: Evaluate the CPU formula on the same values and report the gap, not gate on it.
    Expectation: The device output is finite and the CPU gap is recorded for the paired report only.
    """
    ms, torch = backend
    from cann_ops_transformer import block_attention_residuals

    arrays = _frame_array(4, 3, 32, dtype_name, 51)
    dtype = reference.torch_dtype(torch, dtype_name)
    values = [torch.tensor(arrays[name], dtype=dtype).npu() for name in
              ("partial_block", "block_res", "proj_weight", "norm_weight")]
    actual = block_attention_residuals(*values).astype(ms.float32).asnumpy()
    expected = reference.reference(arrays)
    assert np.isfinite(actual).all()
    gap = float(np.abs(actual.astype(np.float64) - expected).max())
    print(f"cpu-diagnostic {dtype_name}: max_abs_gap={gap:.6g}")


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=292.0)
def test_non_contiguous_inputs(backend):
    """
    Feature: Non-contiguous ND inputs.
    Description: Present sliced views with a storage offset for three inputs.
    Expectation: The result matches the contiguous call of the same values.
    """
    _, torch = backend
    from cann_ops_transformer import block_attention_residuals

    arrays = _frame_array(5, 3, 32, "float32", 61)
    dtype = torch.float32
    contiguous = [torch.tensor(arrays[name], dtype=dtype).npu() for name in
                  ("partial_block", "block_res", "proj_weight", "norm_weight")]
    expected = block_attention_residuals(*contiguous).asnumpy()

    padded_history = torch.zeros((5, 5, 32), dtype=dtype).npu()
    padded_history[:, 1:-1, :] = contiguous[1]
    padded_prefix = torch.zeros((10, 32), dtype=dtype).npu()
    padded_prefix[::2] = contiguous[0]
    padded_norm = torch.zeros((64,), dtype=dtype).npu()
    padded_norm[::2] = contiguous[3]
    slices = [padded_prefix[::2], padded_history[:, 1:-1, :], contiguous[2], padded_norm[::2]]
    for index in (0, 1, 3):
        assert slices[index].stride() != contiguous[index].stride(), "view must be non-contiguous"
    actual = block_attention_residuals(*slices).asnumpy()
    np.testing.assert_array_equal(actual, expected)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=292.0)
@pytest.mark.parametrize("tokens", [0, 1, 5])
def test_token_edges(backend, tokens):
    """
    Feature: Token-count edges including an empty batch.
    Description: Run T=0, T=1 and an odd token count with N=2, H=16.
    Expectation: Output keeps shape [T,H] and the declared dtype.
    """
    ms, torch = backend
    from cann_ops_transformer import block_attention_residuals

    arrays = _frame_array(tokens, 2, 16, "float16", 71 + tokens)
    values = [torch.tensor(arrays[name], dtype=torch.float16).npu() for name in
              ("partial_block", "block_res", "proj_weight", "norm_weight")]
    output = block_attention_residuals(*values)
    assert tuple(output.shape) == (tokens, 16)
    assert output.dtype == torch.float16
    assert output.astype(ms.float32).asnumpy().size == tokens * 16


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=292.0)
def test_valid_block_num_and_eps_options(backend):
    """
    Feature: valid_block_num and norm_eps handling.
    Description: Accept -1 and N explicitly, and a custom positive norm_eps.
    Expectation: Both valid_block_num forms agree and a larger eps changes the result.
    """
    _, torch = backend
    from cann_ops_transformer import block_attention_residuals

    arrays = _frame_array(2, 3, 16, "float32", 81)
    values = [torch.tensor(arrays[name], dtype=torch.float32).npu() for name in
              ("partial_block", "block_res", "proj_weight", "norm_weight")]
    default = block_attention_residuals(*values, valid_block_num=-1).asnumpy()
    explicit = block_attention_residuals(*values, valid_block_num=3).asnumpy()
    np.testing.assert_array_equal(default, explicit)
    larger_eps = block_attention_residuals(*values, norm_eps=1e-3).asnumpy()
    assert not np.array_equal(larger_eps, default)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=260.0)
@pytest.mark.parametrize("target,shape,message", [
    ("partial", (2, 4, 16), "partial_block"),
    ("block", (2, 16), "block_res"),
    ("block", (2, 4, 16, 1), "block_res"),
])
def test_rejected_ranks(backend, target, shape, message):
    """
    Feature: Rank validation.
    Description: Pass a malformed rank for one structured input.
    Expectation: A RuntimeError naming the documented contract.

    The match pattern stays a plain identifier: pytest treats it as a regex, so
    the bracket literals of the message text cannot be used unescaped here.
    """
    ms, torch = backend
    from cann_ops_transformer import block_attention_residuals

    arrays = _frame_array(2, 4, 16, "float32", 91)
    values = [torch.tensor(arrays[name], dtype=torch.float32) for name in
              ("partial_block", "block_res", "proj_weight", "norm_weight")]
    values[0 if target == "partial" else 1] = torch.zeros(shape, dtype=torch.float32)
    with pytest.raises(RuntimeError, match=message):
        _rejected(ms, block_attention_residuals, *values)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=260.0)
@pytest.mark.parametrize("hidden", [0])
def test_rejected_hidden_size(backend, hidden):
    """
    Feature: H>=1 constraint.
    Description: Request a zero-width hidden size.
    Expectation: A RuntimeError about the shape range.
    """
    ms, torch = backend
    from cann_ops_transformer import block_attention_residuals

    partial = torch.zeros((2, hidden), dtype=torch.float32)
    history = torch.zeros((2, 2, hidden), dtype=torch.float32)
    proj = torch.zeros((hidden,), dtype=torch.float32)
    norm = torch.zeros((hidden,), dtype=torch.float32)
    with pytest.raises(RuntimeError, match="shape range"):
        _rejected(ms, block_attention_residuals, partial, history, proj, norm)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=260.0)
@pytest.mark.parametrize("blocks", [0, 101])
def test_rejected_block_num(backend, blocks):
    """
    Feature: 1<=N<=100 constraint.
    Description: Request out-of-range block counts.
    Expectation: A RuntimeError about the shape range.
    """
    ms, torch = backend
    from cann_ops_transformer import block_attention_residuals

    partial = torch.zeros((2, 16), dtype=torch.float32)
    history = torch.zeros((2, blocks, 16), dtype=torch.float32)
    proj = torch.zeros((16,), dtype=torch.float32)
    norm = torch.zeros((16,), dtype=torch.float32)
    with pytest.raises(RuntimeError, match="shape range"):
        _rejected(ms, block_attention_residuals, partial, history, proj, norm)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_rejected_valid_block_num(backend):
    """
    Feature: valid_block_num must be -1 or N.
    Description: Pass a block count that differs from N.
    Expectation: A RuntimeError naming the constraint.
    """
    ms, torch = backend
    from cann_ops_transformer import block_attention_residuals

    arrays = _frame_array(2, 3, 16, "float32", 101)
    values = [torch.tensor(arrays[name], dtype=torch.float32) for name in
              ("partial_block", "block_res", "proj_weight", "norm_weight")]
    with pytest.raises(RuntimeError, match="valid_block_num"):
        _rejected(ms, block_attention_residuals, *values, valid_block_num=2)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=260.0)
def test_rejected_unsupported_dtype(backend):
    """
    Feature: Only the three declared compute dtypes are accepted.
    Description: Call with float64 and int32 inputs.
    Expectation: A RuntimeError naming the dtype list instead of an opaque native failure.
    """
    ms, torch = backend
    from cann_ops_transformer import block_attention_residuals

    for dtype in (torch.float64, torch.int32):
        partial = torch.zeros((2, 16), dtype=dtype)
        history = torch.zeros((2, 3, 16), dtype=dtype)
        proj = torch.zeros((16,), dtype=dtype)
        norm = torch.zeros((16,), dtype=dtype)
        with pytest.raises(RuntimeError, match="float16, bfloat16 or float32"):
            _rejected(ms, block_attention_residuals, partial, history, proj, norm)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
@pytest.mark.parametrize("eps", [0.0, -1.0])
def test_rejected_norm_eps(backend, eps):
    """
    Feature: norm_eps must be finite and positive.
    Description: Pass zero and a negative epsilon.
    Expectation: A RuntimeError naming norm_eps.
    """
    ms, torch = backend
    from cann_ops_transformer import block_attention_residuals

    arrays = _frame_array(2, 3, 16, "float32", 111)
    values = [torch.tensor(arrays[name], dtype=torch.float32) for name in
              ("partial_block", "block_res", "proj_weight", "norm_weight")]
    with pytest.raises(RuntimeError, match="norm_eps"):
        _rejected(ms, block_attention_residuals, *values, norm_eps=eps)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=260.0)
def test_rejected_weight_shapes(backend):
    """
    Feature: proj_weight [H]|[1,H] and norm_weight [H].
    Description: Pass a 2-D projection with two rows and a short norm weight.
    Expectation: A RuntimeError describing the weight contract.
    """
    ms, torch = backend
    from cann_ops_transformer import block_attention_residuals

    arrays = _frame_array(2, 3, 16, "float32", 121)
    partial = torch.tensor(arrays["partial_block"], dtype=torch.float32)
    history = torch.tensor(arrays["block_res"], dtype=torch.float32)
    good_proj = torch.tensor(arrays["proj_weight"], dtype=torch.float32)
    good_norm = torch.tensor(arrays["norm_weight"], dtype=torch.float32)
    with pytest.raises(RuntimeError, match="proj_weight"):
        _rejected(ms, block_attention_residuals, partial, history, torch.zeros((2, 16)), good_norm)
    with pytest.raises(RuntimeError, match="norm_weight"):
        _rejected(ms, block_attention_residuals, partial, history, good_proj, torch.zeros((8,)))


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_rejected_dtype_mismatch(backend):
    """
    Feature: one dtype for all four inputs.
    Description: Pass a float16 input next to float32 peers.
    Expectation: A RuntimeError rather than an implicit cast.
    """
    ms, torch = backend
    from cann_ops_transformer import block_attention_residuals

    arrays = _frame_array(2, 3, 16, "float32", 131)
    partial = torch.tensor(arrays["partial_block"], dtype=torch.float32)
    history = torch.tensor(arrays["block_res"], dtype=torch.float16)
    proj = torch.tensor(arrays["proj_weight"], dtype=torch.float32)
    norm = torch.tensor(arrays["norm_weight"], dtype=torch.float32)
    with pytest.raises(RuntimeError, match="dtype must match"):
        _rejected(ms, block_attention_residuals, partial, history, proj, norm)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=260.0)
def test_rejected_undefined_input(backend):
    """
    Feature: undefined Tensor rejection.
    Description: Call with None in place of a required input.
    Expectation: A RuntimeError naming the defined-Tensor requirement.
    """
    ms, torch = backend
    from cann_ops_transformer import block_attention_residuals

    arrays = _frame_array(2, 3, 16, "float32", 141)
    history = torch.tensor(arrays["block_res"], dtype=torch.float32)
    proj = torch.tensor(arrays["proj_weight"], dtype=torch.float32)
    norm = torch.tensor(arrays["norm_weight"], dtype=torch.float32)
    with pytest.raises(RuntimeError, match="defined"):
        _rejected(ms, block_attention_residuals, None, history, proj, norm)


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
@pytest.mark.parametrize("proj_2d", [False, True])
def test_residual_training_gradients(backend, proj_2d):
    """
    Feature: First-order autograd for block attention residuals.
    Description: Compare both projection ranks to an unfused differentiable reference.
    Expectation: All four gradient edges survive, while no_grad retains the inference path.
    """
    _, torch = backend
    from cann_ops_transformer import block_attention_residuals

    arrays = _frame_array(64, 2, 2048, "float32", 71)
    projection = arrays["proj_weight"] * 0.02
    values = (arrays["partial_block"], arrays["block_res"],
              projection if proj_2d else projection.reshape(-1), arrays["norm_weight"])
    inputs = [torch.tensor(x, dtype=torch.float32).npu().requires_grad_() for x in values]
    partial, history, weight, norm = inputs
    with torch.no_grad():
        inference = block_attention_residuals(*inputs)
        assert not inference.requires_grad
    result = block_attention_residuals(*inputs)
    assert result.requires_grad
    rows = torch.cat((history, partial.unsqueeze(1)), dim=1)
    normalized = rows * torch.rsqrt(rows.square().mean(-1, keepdim=True) + 1e-6)
    probs = (normalized * (weight.reshape(-1) * norm)).sum(-1).softmax(-1)
    reference_out = (probs.unsqueeze(-1) * rows).sum(1)
    upstream = history[:, 0, :].detach()
    actual = torch.autograd.grad(result, inputs, upstream)
    expected = torch.autograd.grad(reference_out, inputs, upstream)
    for got, want in zip(actual, expected):
        assert got.shape == want.shape
        np.testing.assert_allclose(got.detach().cpu().numpy(), want.detach().cpu().numpy(), rtol=2e-3, atol=2e-3)

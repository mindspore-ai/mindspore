"""MSAdapter public-interface and shared-dependency checks for MhcPreSinkhornBackward.

These checks are host-only where possible and prove the adapter is a thin
binding over the one shared msa_thirdparty extension. Numerical acceptance lives
in the paired ATK category, never here.
"""
import importlib
from pathlib import Path
import sys
import tempfile

import pytest

from tests.mark_utils import arg_mark

UPSTREAM = Path(__file__).resolve().parent / "upstream" / "mhc_pre_sinkhorn_backward"


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_top_level_and_nested_imports():
    """
    Feature: every documented MSAdapter import spelling.

    Description: The top-level package, the ops namespace and the nested module
        must all resolve to one function whose source lives in the installed
        adapter package, never in an installed third-party wheel.

    Expectation: All three spellings are identical and come from the adapter tree.
    """
    from cann_ops_transformer import mhc_pre_sinkhorn_backward as top
    from cann_ops_transformer.ops import mhc_pre_sinkhorn_backward as ops
    from cann_ops_transformer.ops.mhc_pre_sinkhorn_backward import (
        mhc_pre_sinkhorn_backward as nested,
    )

    assert top is ops is nested
    source = Path(nested.__code__.co_filename).resolve()
    import mindspore.msa_thirdparty as thirdparty
    package = Path(thirdparty.__file__).resolve().parent
    assert source.is_relative_to(package), f"API is outside the loaded adapter package: {source}"
    assert "msa_thirdparty" in source.parts



@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_signature_and_default():
    """
    Feature: fixed upstream positional signature.

    Description: Check exactly twelve positional tensors plus ``hc_eps=1e-6`` so a
        caller written against the upstream entry keeps working unchanged.

    Expectation: Signature string matches the frozen upstream entry.
    """
    import inspect

    from cann_ops_transformer.ops.mhc_pre_sinkhorn_backward import mhc_pre_sinkhorn_backward

    assert str(inspect.signature(mhc_pre_sinkhorn_backward)) == (
        "(grad_hin, grad_h_post, grad_h_res, x, phi, alpha, bias, h_pre, hc_before_norm, "
        "inv_rms, sum_out, norm_out, hc_eps=1e-06)"
    )


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_pinned_asset_hashes():
    """
    Feature: immutability of the copied upstream assets.

    Description: The vendored input.py/golden.py/LICENSE must stay byte-identical
        to the frozen cann_ops_transformer snapshot recorded in upstream.json,
        and the aclnn extract must be non-empty with five cases.

    Expectation: Every recorded hash matches and the extract carries five cases.
    """
    import hashlib
    import json

    pin_path = Path(__file__).resolve().parent / "upstream_mhc_pre_sinkhorn_backward.json"
    pin = json.loads(pin_path.read_text(encoding="utf-8"))
    assert pin["commit"] == "0b08075141913daeaf1e856faf7480ed393c8949"
    for name, expected in pin["files"].items():
        digest = hashlib.sha256((UPSTREAM / name).read_bytes()).hexdigest()
        assert digest == expected, f"{name} changed: {digest}"
    text = (UPSTREAM / "aclnn_ut_cases.txt").read_text(encoding="utf-8")
    assert text.count("case: ") == 5


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0',
          card_mark='onecard', mem_peak=256.0)
def test_shared_dependency_boundaries():
    """
    Feature: lazy shared-extension loading and documented failure mode.

    Description: Importing the adapter package must not load the native extension
        eagerly; the loader caches exactly one module; all three library submodules
        stay registered; a package exposing the loader without the built extension
        raises the documented install error instead of a CPU/JIT fallback.

    Expectation: No eager load, cached singleton, all submodules present, documented ImportError.
    """
    import mindspore.msa_thirdparty._extension as extension_module

    before = set(sys.modules)
    importlib.import_module("cann_ops_transformer")
    newly = {name for name in set(sys.modules) - before if name == "mindspore.msa_thirdparty._ms_ops"}
    assert not newly, "importing the adapter package must not load the native extension"

    extension_module.load_extension.cache_clear()
    first = extension_module.load_extension()
    second = extension_module.load_extension()
    assert first is second
    for submodule in ("fla_npu", "cann_ops_nn", "cann_ops_transformer"):
        assert getattr(first, submodule) is not None
    assert callable(first.cann_ops_transformer.mhc_pre_sinkhorn_backward)

    package = Path(tempfile.mkdtemp(prefix="msa-ext-test-"))
    (package / "fake_thirdparty").mkdir()
    (package / "fake_thirdparty" / "__init__.py").write_text("", encoding="utf-8")
    (package / "fake_thirdparty" / "_extension.py").write_text(
        Path(extension_module.__file__).read_text(encoding="utf-8"), encoding="utf-8")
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

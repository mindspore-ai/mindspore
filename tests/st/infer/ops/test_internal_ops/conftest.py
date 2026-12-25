"""
Configuration file for pytest fixtures used in test_internal_ops.
"""
import os
from pathlib import Path

import pytest


# Only suites that exercise internal kernels or their input contracts belong here.
# Keep numerical tests with a standard implementation (e.g. MatMul and SwiGLU) running.
_INTERNAL_KERNEL_MODULES = {
    "test_add_rms_norm",  # Compares internal fusion against ACLNN.
    "test_add_rms_norm_dynamic_quant",  # Checks the internal kernel in the device log.
    "test_apply_rotary_pos_emb",  # Rank-2 cos/sin with rank-3 queries.
    "test_asd_flash_attention",
    "test_asd_paged_attention",
    "test_flash_attention_score_th_tnd",
    "test_fused_add_topk_div",
    "test_group_topk",
    "test_grouped_matmul",  # The internal path requires transpose_b=True.
    "test_paged_attention",
    "test_reshape_and_cache",
    "test_reshape_and_cache_nz",
    "test_swiglu_reshape_dyn_quant",  # Reference uses fused SwiGLUDynamicQuant with reshape.
}

# Mixed suites still exercise the standard kernels for the remaining cases.
_INTERNAL_KERNEL_CASES = {
    "test_flash_attention_score": {
        # Additive FP16 masks.
        "test_flash_attention_score_bsh_mask",
        "test_flash_attention_score_bsh_mask_alibi",
        "test_flash_attention_score_d256_amask_fp16",
        # Implicit lower-triangular masks with different query and key lengths.
        "test_flash_attention_score_bsh",
        "test_flash_attention_score_d256_low_tri_bf16",
        "test_flash_attention_score_dynamic",
    },
    # The MatmulBiasSplitOut3 reference adds the bias before rounding to FP16.
    "test_matmul_biasadd_split": {"test_matmul_qkv_1408_128_128"},
}


def pytest_runtest_setup(item):
    """Skip internal-only cases for Ascend ABI 1 builds that omit the bundled kernels."""
    module = item.module.__name__.rsplit(".", 1)[-1]
    if module not in _INTERNAL_KERNEL_MODULES and item.originalname not in _INTERNAL_KERNEL_CASES.get(module, ()):
        return

    import mindspore as ms

    # cmake/ascend_variables.cmake disables the bundled ABI 0 library for ABI 1.
    # A missing plugin on ABI 0 or a partially installed bundle must still fail.
    if not hasattr(ms, "compiled_with_cxx11_abi") or not ms.compiled_with_cxx11_abi():
        return
    ascend = Path(ms.__file__).resolve().parent / "lib" / "plugin" / "ascend"
    if ascend.is_dir() and not any(os.path.lexists(ascend / name) for name in (
            "libmindspore_internal_kernels.so", "ms_kernels_internal")):
        pytest.skip("Requires the Ascend internal kernels excluded from the ABI 1 build (issue #767)")


@pytest.fixture(scope="function", autouse=False)
def enable_asd_env_fixture():
    old = os.environ.get("MS_ENABLE_INTERNAL_BOOST")
    old_matmul = os.environ.get("MS_INTERNAL_DISABLE_CUSTOM_KERNEL_LIST")
    os.environ["MS_ENABLE_INTERNAL_BOOST"] = "off"
    os.environ["MS_INTERNAL_DISABLE_CUSTOM_KERNEL_LIST"] = "MatMulElemwise"
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("MS_ENABLE_INTERNAL_BOOST", None)
        else:
            os.environ["MS_ENABLE_INTERNAL_BOOST"] = old
        if old_matmul is None:
            os.environ.pop("MS_INTERNAL_DISABLE_CUSTOM_KERNEL_LIST", None)
        else:
            os.environ["MS_INTERNAL_DISABLE_CUSTOM_KERNEL_LIST"] = old_matmul


@pytest.fixture(scope="function", autouse=False)
def enable_internal_env_fixture():
    ms_sync_on = os.environ.get("MS_SYNC_RUN")
    os.environ["MS_SYNC_RUN"] = "on"
    old = os.environ.get("MS_ENABLE_INTERNAL_BOOST")
    if old is None:
        os.environ.pop("MS_ENABLE_INTERNAL_BOOST", None)
    else:
        os.environ.pop("MS_ENABLE_INTERNAL_BOOST", old)
    if ms_sync_on is None:
        os.environ.pop("MS_SYNC_RUN", None)
    else:
        os.environ.pop("MS_SYNC_RUN", ms_sync_on)

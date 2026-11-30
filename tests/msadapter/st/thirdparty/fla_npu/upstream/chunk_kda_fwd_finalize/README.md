# Upstream Finalize test assets

The JSON and executor in this directory are verbatim copies from
[flash-linear-attention-npu](https://github.com/flashserve/flash-linear-attention-npu/tree/131fd3e937bd7607e372cf80c1022a80ed5fb853/tests/atk/chunk_kda_fwd_finalize),
commit `131fd3e937bd7607e372cf80c1022a80ed5fb853`, under
`tests/atk/chunk_kda_fwd_finalize/`.

The upstream `LICENSE` and `NOTICE` are retained. These original project test
files have no overriding file-level license notice and use the upstream BSD
3-Clause license. No CANN kernels or PyTorch Stable-ABI headers are copied here.

The local test uses only the executor's CPU reference and input preprocessing.
Its NPU/GPU entry points are preserved verbatim but are not called; the optional
GPU script is not included. MSAdapter supplies the DUT in the test entry point.

Update these two files together from a reviewed upstream revision and update
`../../upstream.json`. Do not patch the vendored reference to make a DUT pass.
The JSON in this PR defines the complete ATK case scope on both A2 and A5;
no external fla_npu source checkout or duplicated case list in the PR body is needed.

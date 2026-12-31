# torch.ops.custom.npu_ai_infra_manifold_constrained_hyper_connection_post

Omni Ops v1.5.0 at [b30917ebbbcb6a16b93f4199d7a24493978a6d2d](https://gitee.com/omniai/omni-ops/tree/b30917ebbbcb6a16b93f4199d7a24493978a6d2d).

The original PyTorch tests require a separate environment with the corresponding Omni OPP and torch_npu.
Each `.py.txt` file contains the original Python bytes. Keep it outside Python module discovery so the
two frameworks do not share imports or pytest configuration. The launcher restores the original filenames
in a temporary directory, prints the SHA-256 hashes and forwards the remaining arguments to pytest.
Use an absolute path for reports. From the parent `upstream` directory, run the PyNative tests with

```bash
python run_reference.py mhc_post -k "not aclgraph" -q
```

The original paths in the Omni repository are listed below.

- `training/ascendc/src/ops-transformer/mhc/ai_infra_manifold_constrained_hyper_connection_post/tests/st/test_ai_infra_manifold_constrained_hyper_connection_post.py`
- `training/ascendc/torch_ops_extension/omni_training_custom_ops/ops_transformer/mhc/ai_infra_manifold_constrained_hyper_connection_post/test/test_npu_ai_infra_manifold_constrained_hyper_connection_post.py`

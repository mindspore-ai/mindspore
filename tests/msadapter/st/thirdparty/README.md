# MSAdapter third-party operator tests

Group tests by their public library under `fla_npu/`, `fla/`,
`cann_ops_transformer/`, or `cann_ops_nn/`. Add a directory when its tests are
implemented. Shared external-reference and result-directory options live in
`conftest.py`. Keep each operator's tests and upstream reference assets with
its implementation commit.

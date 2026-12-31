# All MSAdapter third-party bindings share one Python extension. Add operators
# to this target and register them under their package's submodule in bindings.cpp.
pybind11_add_module(msa_thirdparty NO_EXTRAS
    bindings.cpp
    cann_ops_nn/situ_glu.cpp
    fla_npu/ascendc/chunk_kda_fwd_finalize.cpp
    fla_npu/ascendc/causal_conv1d_fn.cpp
    fla_npu/ascendc/causal_conv1d_bwd.cpp
    fla_npu/ascendc/chunk_fwd_h.cpp
    fla_npu/ascendc/kda_state.cpp
    fla_npu/ascendc/chunk_gated_delta_rule_bwd_dhu.cpp
    fla_npu/ascendc/chunk_kda_bwd_finalize.cpp
    fla_npu/ascendc/chunk_kda_bwd_prepare.cpp
    fla_npu/ascendc/chunk_kda_fwd_prepare.cpp
    cann_ops_transformer/block_attention_residuals.cpp
    cann_ops_transformer/mhc/block_attention_residuals_grad.cpp
    cann_ops_transformer/lightning_indexer.cpp
    cann_ops_transformer/lightning_indexer_metadata.cpp
    cann_ops_transformer/attention/sparse_flash_attention_grad.cpp
    cann_ops_transformer/attention/sparse_flash_mla.cpp
    cann_ops_transformer/attention/sparse_flash_mla_metadata.cpp
    cann_ops_transformer/attention/sparse_flash_mla_grad.cpp
    cann_ops_transformer/attention/sparse_flash_mla_grad_metadata.cpp
    cann_ops_transformer/mhc_pre_sinkhorn.cpp
    cann_ops_transformer/mhc/mhc_pre_sinkhorn_backward.cpp
    cann_ops_transformer/mhc/mhc_post.cpp
    cann_ops_transformer/mhc/mhc_post_backward.cpp
)
target_include_directories(msa_thirdparty PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/mindspore/include
    ${CMAKE_SOURCE_DIR}/mindspore/core/include
    ${CMAKE_SOURCE_DIR}/mindspore/core/mindrt
    ${CMAKE_SOURCE_DIR}/mindspore/core/mindrt/include
    ${CMAKE_SOURCE_DIR}/mindspore/ccsrc
    ${CMAKE_SOURCE_DIR}/mindspore/ops
    ${CMAKE_SOURCE_DIR}/mindspore/ops/include
    ${ASCEND_PATH}/include
    ${ASCEND_PATH}/include/external
)
target_compile_definitions(msa_thirdparty PRIVATE CUSTOM_ASCEND_OP)
target_link_libraries(msa_thirdparty PRIVATE
    mindspore_core mindspore_ms_backend mindspore_pynative mindspore_pyboost
    mindspore_ops_ascend mindspore_ascend ${ACL}
)
# The installed module lives in mindspore/msa_thirdparty. Resolve
# MindSpore libraries relative to it, without embedding build-machine paths.
set_target_properties(msa_thirdparty PROPERTIES
    OUTPUT_NAME _ms_ops
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH "$ORIGIN/../lib;$ORIGIN/../lib/plugin;$ORIGIN/../lib/plugin/ascend"
    INSTALL_RPATH_USE_LINK_PATH FALSE
)

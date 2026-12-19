# This extension uses MindSpore's PyBoost SDK and resolves optional ACLNN kernels at run time.
pybind11_add_module(_cmhc_pre NO_EXTRAS cmhc_pre.cc)
target_compile_definitions(_cmhc_pre PRIVATE CUSTOM_ASCEND_OP)
target_include_directories(_cmhc_pre PRIVATE
    ${CMAKE_SOURCE_DIR}/mindspore/include
    ${CMAKE_SOURCE_DIR}/mindspore/core/include
    ${CMAKE_SOURCE_DIR}/mindspore/core/mindrt
    ${CMAKE_SOURCE_DIR}/mindspore/core/mindrt/include
    ${CMAKE_SOURCE_DIR}/mindspore/ccsrc
    ${CMAKE_SOURCE_DIR}/mindspore/ops
    ${CMAKE_SOURCE_DIR}/mindspore/ops/include
    ${ASCEND_PATH}/include
    ${ASCEND_PATH}/include/external)
target_link_libraries(_cmhc_pre PRIVATE mindspore_core mindspore_ms_backend mindspore_pynative
    mindspore_pyboost mindspore_ops_ascend mindspore_ascend ${ACL})
set_target_properties(_cmhc_pre PROPERTIES BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH "$ORIGIN/../lib;$ORIGIN/../lib/plugin;$ORIGIN/../lib/plugin/ascend")

set(CMAKE_CXX_COMPILER g++)
set(CMAKE_C_COMPILER gcc)
set(OP_PROTO_TARGET "cust_op_proto")
set(LIBRARY_OUTPUT_PATH ${OP_PROTO_PATH})
if(DEFINED ENV{ASCEND_CUSTOM_PATH})
    set(ASCEND_TENSOR_COMPILER $ENV{ASCEND_CUSTOM_PATH}/cann/compiler)
else()
    set(ASCEND_TENSOR_COMPILER /usr/local/Ascend/cann/compiler)
endif()

# add source files
aux_source_directory(. SRCS)
aux_source_directory(utils UTILS_SRCS)

include_directories(${CMAKE_SOURCE_DIR}/mindspore/ccsrc/transform/graph_ir/)
include_directories(${CMAKE_SOURCE_DIR}/mindspore/ccsrc/plugin/ascend/res_manager/op_adapter/)

# avoid cpp error as CANN is deprecating current version of ops protos by Dec 2026
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-error=cpp")

# CANN loads this standalone registration library directly. Its REG_OP macros
# call GE's legacy std::string interfaces. No MindSpore host objects are linked.
if(DEFINED MS_ABI_DEFINE)
    remove_definitions(-D${MS_ABI_DEFINE})
    add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=0)
endif()
add_library(${OP_PROTO_TARGET} SHARED ${SRCS} ${UTILS_SRCS})

find_library(graph libgraph.so ${ASCEND_CANN_RUNTIME_PATH})
target_link_libraries(${OP_PROTO_TARGET} ${graph} ${MS_GRAPH_BASE})
# The parent installs this directory verbatim. Do not embed the build
# machine's CANN path in the wheel or override the runtime set_env.sh.
set_target_properties(${OP_PROTO_TARGET} PROPERTIES SKIP_BUILD_RPATH TRUE)

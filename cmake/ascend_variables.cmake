# default cann install path: /usr/local/Ascend
if(DEFINED ENV{ASCEND_CUSTOM_PATH})
    set(ASCEND_PATH_BASE $ENV{ASCEND_CUSTOM_PATH})
else()
    set(ASCEND_PATH_BASE /usr/local/Ascend)
endif()

# for CANN 8.5.0 and above, the default install path is /usr/local/Ascend/cann
if(EXISTS ${ASCEND_PATH_BASE}/cann)
    set(ASCEND_PATH ${ASCEND_PATH_BASE}/cann)
    message("Compiling MindSpore with CANN 8.5.0 and above.")
elseif(EXISTS ${ASCEND_PATH_BASE}/ascend-toolkit/latest)
    set(ASCEND_PATH ${ASCEND_PATH_BASE}/ascend-toolkit/latest)
    message("Compiling MindSpore with CANN 8.3.0 and below.")
else()
    message(FATAL_ERROR "Can not find CANN installation path in the environment."
                        "Please check if the cann package is installed properly.")
endif()
message("ASCEND_PATH is set to: ${ASCEND_PATH}")

# CANN binary search paths
set(ASCEND_CANN_RUNTIME_PATH ${ASCEND_PATH}/lib64)
set(ASCEND_CANN_OPP_PATH ${ASCEND_PATH}/opp/built-in/op_impl/ai_core/tbe/op_tiling/lib/linux)
set(ASCEND_CANN_OPP_AARCH64_PATH ${ASCEND_CANN_OPP_PATH}/aarch64)
set(ASCEND_CANN_OPP_X86_64_PATH ${ASCEND_CANN_OPP_PATH}/x86_64)
set(ASCEND_CANN_PLUGIN_PATH ${ASCEND_CANN_RUNTIME_PATH}/plugin/opskernel)
set(ASCEND_CANN_AICPU_KERNEL_PATH ${ASCEND_PATH}/opp/built-in/op_impl/aicpu/aicpu_kernel)

# AscendString and graph types can be exported by a separate libgraph_base.
# Clear cached paths after changing the CANN installation.
get_filename_component(_ms_cann_root "${ASCEND_PATH}" REALPATH)
if(NOT MS_CACHED_CANN_ROOT STREQUAL _ms_cann_root)
    foreach(_lib GE_RUNNER GRAPH ACL PROFILING graph)
        unset(${_lib} CACHE)
    endforeach()
    set(MS_CACHED_CANN_ROOT "${_ms_cann_root}" CACHE INTERNAL "Selected CANN installation")
endif()
set(MS_GRAPH_BASE "")
if(EXISTS "${ASCEND_CANN_RUNTIME_PATH}/libgraph_base.so")
    set(MS_GRAPH_BASE "${ASCEND_CANN_RUNTIME_PATH}/libgraph_base.so")
endif()

# nnal packages (for ATB kernel and ASDSIP kernel)
set(ASCEND_NNAL_RUNTIME_PATH ${ASCEND_PATH_BASE}/nnal/)

if(MS_CXX11_ABI EQUAL 1)
    message(STATUS "ABI 1: bundled internal kernels and low-latency collective are disabled")
    unset(ENV{MS_INTERNAL_KERNEL_HOME})
endif()

# ATB has the same SONAME for both ABIs. Check a string-returning API before
# enabling any of the consumers, without running target code on the build host.
function(ms_configure_atb)
    set(reason "")
    string(TOUPPER "${MS_ATB}" mode)
    if(NOT mode MATCHES "^(AUTO|ON|OFF)$")
        message(FATAL_ERROR "MS_ATB must be AUTO, ON or OFF")
    endif()
    if(mode STREQUAL "OFF" OR NOT DEFINED MS_CXX11_ABI)
        message(STATUS "ATB disabled (MS_ATB=${mode}, system=${CMAKE_SYSTEM_NAME})")
        return()
    endif()

    set(root "${ASCEND_NNAL_RUNTIME_PATH}atb/latest/atb/cxx_abi_${MS_CXX11_ABI}")
    set(lib "${root}/lib/libatb.so")
    if(NOT EXISTS "${root}/include/atb/utils.h" OR NOT EXISTS "${lib}")
        set(reason "missing ATB headers or library")
    else()
        include(CheckCXXSourceCompiles)
        set(CMAKE_CXX_STANDARD 17)
        set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
        set(CMAKE_REQUIRED_DEFINITIONS "-D${MS_ABI_DEFINE}")
        set(CMAKE_REQUIRED_INCLUDES "${root}/include" "${ASCEND_PATH}/include")
        set(CMAKE_REQUIRED_LIBRARIES "${lib}")
        set(CMAKE_REQUIRED_LINK_OPTIONS "-Wl,-rpath-link,${root}/lib" "-Wl,-rpath-link,${ASCEND_CANN_RUNTIME_PATH}")
        # Recheck on every configure, including changes to the 'latest' symlink.
        unset(MS_ATB_LINKS CACHE)
        check_cxx_source_compiles("#include <atb/utils.h>
            int main() { return atb::Utils::GetAtbVersion().empty(); }" MS_ATB_LINKS)
        if(NOT MS_ATB_LINKS)
            set(reason "could not link atb::Utils::GetAtbVersion()")
        endif()
    endif()
    if(reason)
        if(mode STREQUAL "ON")
            message(FATAL_ERROR "ATB required for ABI ${MS_CXX11_ABI} at ${root}: ${reason}")
        endif()
        message(STATUS "ATB disabled for ABI ${MS_CXX11_ABI} at ${root}: ${reason}")
        return()
    endif()

    get_filename_component(real_lib "${lib}" REALPATH)
    get_filename_component(real_include "${root}/include" REALPATH)
    add_library(mindspore::atb SHARED IMPORTED GLOBAL)
    set_target_properties(mindspore::atb PROPERTIES IMPORTED_LOCATION "${real_lib}"
        INTERFACE_INCLUDE_DIRECTORIES "${real_include}")
    add_compile_definitions(ENABLE_ATB)
    message(STATUS "ATB ABI ${MS_CXX11_ABI}: ${real_lib}, headers: ${real_include}")
endfunction()

ms_configure_atb()

set(ASCEND_NNAL_ASDSIP_PATH ${ASCEND_NNAL_RUNTIME_PATH}/asdsip/latest/)

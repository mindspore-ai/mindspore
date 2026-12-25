file(GLOB_RECURSE ATB_SRC_LIST RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
    "*.cc"
)
list(REMOVE_ITEM ATB_SRC_LIST
    "atb_kernel_build.cc"
)

if(TARGET mindspore::atb)
    add_library(mindspore_atb_kernels SHARED ${ATB_SRC_LIST})
    target_link_libraries(mindspore_atb_kernels PRIVATE mindspore::atb mindspore_ascend)
    target_link_options(mindspore_atb_kernels PRIVATE -Wl,-z,now)
    set_target_properties(mindspore_atb_kernels PROPERTIES INSTALL_RPATH
        $ORIGIN:$ORIGIN/../:$ORIGIN/../../:$ORIGIN/../../../)
endif()

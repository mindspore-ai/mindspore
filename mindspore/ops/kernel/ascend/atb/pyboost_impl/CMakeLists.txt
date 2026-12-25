if(TARGET mindspore::atb)
    file(GLOB_RECURSE PYBOOST_ATB_SRCS RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
        atb_runner.cc
        ../kernel_mod_impl/atb_adapter.cc
    )

    add_library(mindspore_pyboost_atb_kernels SHARED ${PYBOOST_ATB_SRCS})
    target_link_options(mindspore_pyboost_atb_kernels PRIVATE -Wl,-z,now)
    target_link_libraries(mindspore_pyboost_atb_kernels PRIVATE mindspore::atb mindspore_backend_common
        mindspore_pyboost mindspore_ascend)
    set_target_properties(mindspore_pyboost_atb_kernels PROPERTIES INSTALL_RPATH
        $ORIGIN:$ORIGIN/../:$ORIGIN/../../:$ORIGIN/../../../)
endif()

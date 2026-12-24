file(GLOB_RECURSE AKG_SRC RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} "*.cc")

# The runtime only provides AkgKernelBuilder and its registry for Linux AKG builds.
if(NOT ENABLE_AKG OR NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    list(REMOVE_ITEM AKG_SRC "kernel_mod_impl/akg_ascend_kernel_build.cc")
endif()

add_library(_mindspore_ops_kernel_ascend_akg_obj OBJECT ${AKG_SRC})

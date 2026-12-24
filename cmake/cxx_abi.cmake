# Decide the host ABI before selecting any prebuilt Ascend libraries.
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    return()
endif()

if(ENABLE_GLIBCXX)
    set(MS_CXX11_ABI 1)
else()
    set(MS_CXX11_ABI 0)
endif()
set(MS_ABI_DEFINE "_GLIBCXX_USE_CXX11_ABI=${MS_CXX11_ABI}")

# A second definition in CXXFLAGS can silently override directory compile definitions.
foreach(_flags CMAKE_CXX_FLAGS CMAKE_CXX_FLAGS_DEBUG CMAKE_CXX_FLAGS_RELEASE OPTION_CXX_FLAGS)
    string(REGEX MATCHALL "-[DU][ \t]*_GLIBCXX_USE_CXX11_ABI(=[^ \t]+)?" _defs "${${_flags}}")
    foreach(_def IN LISTS _defs)
        string(REPLACE " " "" _def "${_def}")
        if(NOT _def STREQUAL "-D${MS_ABI_DEFINE}")
            message(FATAL_ERROR "${_flags} contains ${_def}, expected -D${MS_ABI_DEFINE}. Use ENABLE_GLIBCXX.")
        endif()
    endforeach()
endforeach()

add_compile_definitions(${MS_ABI_DEFINE})
message(STATUS "Linux host: ${CMAKE_CXX_COMPILER} ${CMAKE_CXX_COMPILER_VERSION}, ${MS_ABI_DEFINE}")

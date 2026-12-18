cmake_minimum_required(VERSION 3.14.0)
project(MindSpore_op_plugin)

# Capture source identity at configure time, rather than from the packaging checkout.
execute_process(COMMAND git -C "${CMAKE_CURRENT_SOURCE_DIR}" rev-parse HEAD
    OUTPUT_VARIABLE OP_PLUGIN_COMMIT_ID OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE OP_PLUGIN_GIT_RESULT ERROR_QUIET)
if(NOT OP_PLUGIN_GIT_RESULT EQUAL 0)
    set(OP_PLUGIN_COMMIT_ID "unknown")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/.commit_id" "${OP_PLUGIN_COMMIT_ID}\n")

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 9.0.0)
        message(FATAL_ERROR
            "Bundled libtorch 2.7.1 requires GCC 9 or newer for the cxx11 ABI, "
            "but found ${CMAKE_CXX_COMPILER_VERSION}")
    elseif(CMAKE_CXX_COMPILER_VERSION VERSION_GREATER 11.3.0)
        message(WARNING
            "GCC version ${CMAKE_CXX_COMPILER_VERSION} is greater than 11.3.0, may cause unknown problems.")
    endif()
endif()

# Generic compilation options

if(WIN32)
    message(STATUS "Building on Windows platform with MSVC")
    if(MSVC_VERSION LESS 1930)
        message(FATAL_ERROR
            "Bundled libtorch 2.7.1 on Windows requires Visual Studio 2022 17.0 or newer "
            "(MSVC 19.30+), but found MSVC ${MSVC_VERSION}")
    endif()
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
    add_definitions(-DWIN32_LEAN_AND_MEAN)
    set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /EHsc /W3 /bigobj")
    if(MSVC_VERSION GREATER_EQUAL 1930) # For VS2022+
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /std:c++17 /EHsc /W3")
    endif()
elseif(UNIX)
    if(APPLE)
        message(STATUS "Building on macOS platform")
        # Set default architecture to arm64 for Apple Silicon if not specified
        if(NOT CMAKE_OSX_ARCHITECTURES)
            # Check if we're on Apple Silicon
            execute_process(
                COMMAND uname -m
                OUTPUT_VARIABLE UNAME_ARCH
                OUTPUT_STRIP_TRAILING_WHITESPACE
                ERROR_QUIET
            )
            if(UNAME_ARCH MATCHES "arm64|aarch64")
                set(CMAKE_OSX_ARCHITECTURES "arm64" CACHE STRING "OSX architectures")
                message(STATUS "Auto-detected Apple Silicon, setting CMAKE_OSX_ARCHITECTURES=arm64")
            endif()
        endif()
    else()
        message(STATUS "Building on Linux platform")
    endif()

    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-std=c++17" SUPPORT_CXX17)
    if(NOT SUPPORT_CXX17)
        message(
            FATAL_ERROR "-- please choose a compiler which support C++ 17 standard")
    endif()
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -pipe -Wall -fPIC -fstack-protector-all -Wno-uninitialized -Wno-parentheses")

    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++17 -pipe -Wall -Wno-unknown-pragmas \
    -Wno-unused-result -Wsign-compare -fPIC -fstack-protector-all -Wno-uninitialized \
    -Wno-parentheses -DTORCH_API_INCLUDE_EXTENSION_H")

    # macOS doesn't support these linker flags
    if(NOT APPLE)
        set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -Wl,-z,relro,-z,now,-z,noexecstack")
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wl,-z,relro,-z,now,-z,noexecstack")
    endif()
endif()


if("${CMAKE_BUILD_TYPE}" STREQUAL "Debug")
    message("-- Build in Debug mode")
    if(WIN32)
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /Od /Zi /RTC1")
    else()
        set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -O0 -g -rdynamic -ftrapv")
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O0 -g -rdynamic -ftrapv")
    endif()
else()
    message("-- Build in Release mode")
    if(WIN32)
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /O2")
    else()
        set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -O2 -D_FORTIFY_SOURCE=2 -Werror")
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O2 -D_FORTIFY_SOURCE=2 -Werror")
    endif()
endif()
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Set Path
set(OP_PLUGIN_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR})
get_filename_component(OP_PLUGIN_SOURCE_DIR "${OP_PLUGIN_SOURCE_DIR}" ABSOLUTE)
message("OP_PLUGIN_SOURCE_DIR = ${OP_PLUGIN_SOURCE_DIR}")


# libtorch
set(TORCH_LIBS ${OP_PLUGIN_SOURCE_DIR}/third_party/libtorch)
set(OP_PLUGIN_TORCH_ROOT "" CACHE PATH "Installed CPU Torch root; empty uses bundled runtime")
set(OP_PLUGIN_TORCH_VERSION "2.7.1" CACHE STRING "Exact LibTorch build version")
if(APPLE OR WIN32)
    set(OP_PLUGIN_DEFAULT_ABI "0")
else()
    set(OP_PLUGIN_DEFAULT_ABI "1")
endif()
set(OP_PLUGIN_CXX11_ABI "${OP_PLUGIN_DEFAULT_ABI}" CACHE STRING "LibTorch C++ ABI")
set(OP_PLUGIN_RUNTIME_MODE "bundled")
if(OP_PLUGIN_TORCH_ROOT)
    set(TORCH_LIBS ${OP_PLUGIN_TORCH_ROOT})
    set(OP_PLUGIN_RUNTIME_MODE "installed")
elseif(NOT OP_PLUGIN_TORCH_VERSION STREQUAL "2.7.1")
    message(FATAL_ERROR "Bundled build must use the default LibTorch 2.7.1")
endif()
set(TORCH_INCLUDE_MARKER ${TORCH_LIBS}/include/torch/csrc/api/include/torch/torch.h)

if(NOT EXISTS "${TORCH_INCLUDE_MARKER}")
    message(FATAL_ERROR
        "Bundled libtorch headers are not ready.\n"
        "Use build.sh/build.bat so the required bundled headers can be prepared automatically."
    )
endif()

# Share the host interface and keep generated files in the build tree.
include_directories(BEFORE ${CMAKE_CURRENT_BINARY_DIR}/generated ${OP_PLUGIN_SOURCE_DIR}/../mindspore/ops)
include_directories(${OP_PLUGIN_SOURCE_DIR}/op_plugin)
# Keep -Werror for project sources while suppressing diagnostics from bundled
# third-party libtorch headers on stricter Linux toolchains.
include_directories(SYSTEM
    ${TORCH_LIBS}/include
    ${TORCH_LIBS}/include/torch/csrc/api/include
    ${TORCH_LIBS}/include/TH
    ${TORCH_LIBS}/include/THC
)
# Detect architecture - prioritize CMAKE_OSX_ARCHITECTURES on macOS
# This ensures we use the actual compilation target, not the host architecture
if(APPLE)
    if(CMAKE_OSX_ARCHITECTURES)
        # Extract the first architecture from the list
        string(REPLACE ";" " " _arch_list "${CMAKE_OSX_ARCHITECTURES}")
        separate_arguments(_arch_list)
        list(GET _arch_list 0 DETECTED_ARCH)
        message(STATUS "Using CMAKE_OSX_ARCHITECTURES (first): ${DETECTED_ARCH} (full: ${CMAKE_OSX_ARCHITECTURES})")
        if(CMAKE_OSX_ARCHITECTURES MATCHES ";")
            message(WARNING "Multiple architectures detected in CMAKE_OSX_ARCHITECTURES. Using first: ${DETECTED_ARCH}")
            message(WARNING "Note: Universal binaries may require special handling for library paths.")
        endif()
    else()
        # Try to detect from compiler target
        execute_process(
            COMMAND ${CMAKE_C_COMPILER} -dumpmachine
            OUTPUT_VARIABLE COMPILER_TARGET
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )
        if(COMPILER_TARGET MATCHES "arm64|aarch64")
            set(DETECTED_ARCH "arm64")
        elseif(COMPILER_TARGET MATCHES "x86_64|amd64")
            set(DETECTED_ARCH "x86_64")
        else()
            # Fallback to uname -m
            execute_process(
                COMMAND uname -m
                OUTPUT_VARIABLE UNAME_ARCH
                OUTPUT_STRIP_TRAILING_WHITESPACE
                ERROR_QUIET
            )
            set(DETECTED_ARCH ${UNAME_ARCH})
        endif()
        message(STATUS "Detected architecture from compiler: ${DETECTED_ARCH}")
    endif()
elseif(WIN32)
    # On Windows, use CMake's built-in processor detection
    # CMAKE_SYSTEM_PROCESSOR is set by CMake and works on all platforms
    set(DETECTED_ARCH ${CMAKE_SYSTEM_PROCESSOR})
    message(STATUS "Using CMAKE_SYSTEM_PROCESSOR for Windows: ${DETECTED_ARCH}")
    # Fallback to CMAKE_HOST_SYSTEM_PROCESSOR if CMAKE_SYSTEM_PROCESSOR is not set
    if(NOT DETECTED_ARCH)
        set(DETECTED_ARCH ${CMAKE_HOST_SYSTEM_PROCESSOR})
        message(STATUS "CMAKE_SYSTEM_PROCESSOR not set, using CMAKE_HOST_SYSTEM_PROCESSOR: ${DETECTED_ARCH}")
    endif()
else()
    # On Linux/Unix (non-macOS), use uname -m which is available
    execute_process(
        COMMAND uname -m
        OUTPUT_VARIABLE UNAME_ARCH
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(UNAME_ARCH)
        set(DETECTED_ARCH ${UNAME_ARCH})
    else()
        # Fallback to CMAKE_SYSTEM_PROCESSOR if uname fails
        set(DETECTED_ARCH ${CMAKE_SYSTEM_PROCESSOR})
        message(WARNING "uname -m failed, using CMAKE_SYSTEM_PROCESSOR: ${DETECTED_ARCH}")
    endif()
endif()

message(STATUS "Final detected architecture: ${DETECTED_ARCH}")
message(STATUS "CMAKE_HOST_SYSTEM_PROCESSOR: ${CMAKE_HOST_SYSTEM_PROCESSOR}")
message(STATUS "CMAKE_SYSTEM_PROCESSOR: ${CMAKE_SYSTEM_PROCESSOR}")
message(STATUS "CMAKE_OSX_ARCHITECTURES: ${CMAKE_OSX_ARCHITECTURES}")

if(DETECTED_ARCH MATCHES "aarch64" OR DETECTED_ARCH MATCHES "arm64" OR DETECTED_ARCH MATCHES "ARM64")
    if(APPLE OR WIN32)
        set(NORMALIZED_ARCH "arm64")
    else()
        set(NORMALIZED_ARCH "aarch64")
    endif()
elseif(DETECTED_ARCH MATCHES "x86_64" OR DETECTED_ARCH MATCHES "AMD64" OR DETECTED_ARCH MATCHES "amd64")
    set(NORMALIZED_ARCH "x86_64")
else()
    message(FATAL_ERROR "Unsupported architecture '${DETECTED_ARCH}'")
endif()

if(APPLE)
    if(NOT NORMALIZED_ARCH STREQUAL "arm64")
        message(FATAL_ERROR "macOS x86_64 is no longer supported. Use Apple Silicon arm64.")
    endif()
    set(TORCH_LIBS_PATH ${TORCH_LIBS}/lib/darwin/arm64)
elseif(WIN32)
    if(NOT (NORMALIZED_ARCH STREQUAL "x86_64" OR NORMALIZED_ARCH STREQUAL "arm64"))
        message(FATAL_ERROR "Unsupported Windows architecture '${NORMALIZED_ARCH}'")
    endif()
    set(TORCH_LIBS_PATH ${TORCH_LIBS}/lib/win/${NORMALIZED_ARCH})
else()
    if(NOT (NORMALIZED_ARCH STREQUAL "x86_64" OR NORMALIZED_ARCH STREQUAL "aarch64"))
        message(FATAL_ERROR "Unsupported Linux architecture '${NORMALIZED_ARCH}'")
    endif()
    set(TORCH_LIBS_PATH ${TORCH_LIBS}/lib/linux/${NORMALIZED_ARCH})
endif()
if(OP_PLUGIN_TORCH_ROOT)
    set(TORCH_LIBS_PATH ${OP_PLUGIN_TORCH_ROOT}/lib)
endif()
message(STATUS "Using ${OP_PLUGIN_RUNTIME_MODE} libtorch runtime path: ${TORCH_LIBS_PATH}")

if(NOT APPLE AND NOT WIN32)
    # PyTorch 2.7.1 Linux CPU binaries are built with the C++11 ABI.
    add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=${OP_PLUGIN_CXX11_ABI})
    message(STATUS "Using libtorch C++11 ABI setting: ${OP_PLUGIN_CXX11_ABI}")
endif()

unset(TORCH_CPU CACHE)
unset(C10 CACHE)
find_library(TORCH_CPU NAMES torch_cpu PATHS ${TORCH_LIBS_PATH} NO_DEFAULT_PATH)
find_library(C10 NAMES c10 PATHS ${TORCH_LIBS_PATH} NO_DEFAULT_PATH)
if(NOT TORCH_CPU OR NOT C10)
    message(FATAL_ERROR "Required bundled libtorch runtime libraries were not found in ${TORCH_LIBS_PATH}")
endif()
message("libraries： ${TORCH_CPU} ${C10}")

#set python_path
# Auto-detect active environment (Conda or venv) and FORCE CMake to use it
if(DEFINED ENV{VIRTUAL_ENV})
    set(ACTIVE_ENV_PATH "$ENV{VIRTUAL_ENV}")
    message(STATUS "Virtual environment detected: ${ACTIVE_ENV_PATH}")
elseif(DEFINED ENV{CONDA_PREFIX})
    set(ACTIVE_ENV_PATH "$ENV{CONDA_PREFIX}")
    message(STATUS "Conda environment detected: ${ACTIVE_ENV_PATH}")
endif()

if(DEFINED ACTIVE_ENV_PATH)
    # Construct path to Python executable based on OS
    if(WIN32)
        if(EXISTS "${ACTIVE_ENV_PATH}/python.exe")
            set(MANUAL_PYTHON_EXE "${ACTIVE_ENV_PATH}/python.exe")
        else()
            set(MANUAL_PYTHON_EXE "${ACTIVE_ENV_PATH}/Scripts/python.exe")
        endif()
    else()
        set(MANUAL_PYTHON_EXE "${ACTIVE_ENV_PATH}/bin/python")
    endif()

    # If the python binary exists in the active env, FORCE CMake to use it
    if(EXISTS "${MANUAL_PYTHON_EXE}")
        message(STATUS "!!! FORCING Python executable to: ${MANUAL_PYTHON_EXE} !!!")

        # 1. Get the real path (resolve symlinks) for better reliability
        get_filename_component(MANUAL_PYTHON_EXE_REAL "${MANUAL_PYTHON_EXE}" REALPATH)
        message(STATUS "Resolved Python path: ${MANUAL_PYTHON_EXE_REAL}")

        # 2. Extract version to help locate config files
        execute_process(
            COMMAND "${MANUAL_PYTHON_EXE_REAL}" -c
                "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
            OUTPUT_VARIABLE PYTHON_VERSION_SHORT
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )

        # Check if PYTHON_VERSION_SHORT is empty to prevent string processing errors
        if(NOT PYTHON_VERSION_SHORT)
            message(FATAL_ERROR "Failed to detect Python version from executable: ${MANUAL_PYTHON_EXE_REAL}")
        endif()

        message(STATUS "Detected Python version: ${PYTHON_VERSION_SHORT}")

        # 3. FORCE the executable into cache - this is the key step
        set(Python3_EXECUTABLE "${MANUAL_PYTHON_EXE_REAL}" CACHE FILEPATH
            "Forced Python from virtual environment" FORCE)

        # 4. CRITICAL for macOS: Disable Framework search
        # This prevents CMake from ignoring our path and jumping to /opt/homebrew/Frameworks
        if(APPLE)
            set(Python3_FIND_FRAMEWORK NEVER CACHE STRING "Disable Python framework search" FORCE)
        endif()

        # 5. Set searching strategy to prioritize our specified location
        set(Python3_FIND_STRATEGY LOCATION CACHE STRING "Python search strategy" FORCE)
        set(Python3_FIND_REGISTRY NEVER CACHE STRING "Disable Python registry search" FORCE)

        # 6. Add potential config file locations to CMAKE_PREFIX_PATH
        # This helps CMake find Python3Config.cmake in conda/venv environments
        list(APPEND CMAKE_PREFIX_PATH
            "${ACTIVE_ENV_PATH}"
        )

        # Conditionally add platform-specific config paths
        if(APPLE)
            list(APPEND CMAKE_PREFIX_PATH
                "${ACTIVE_ENV_PATH}/lib/python${PYTHON_VERSION_SHORT}/config-${PYTHON_VERSION_SHORT}-darwin-x86_64"
                "${ACTIVE_ENV_PATH}/lib/python${PYTHON_VERSION_SHORT}/config-${PYTHON_VERSION_SHORT}-darwin-arm64"
            )
        elseif(UNIX)
            list(APPEND CMAKE_PREFIX_PATH
                "${ACTIVE_ENV_PATH}/lib/python${PYTHON_VERSION_SHORT}/config-${PYTHON_VERSION_SHORT}-x86_64-linux-gnu"
                "${ACTIVE_ENV_PATH}/lib/python${PYTHON_VERSION_SHORT}/config-${PYTHON_VERSION_SHORT}-aarch64-linux-gnu"
            )
        elseif(WIN32)
            # Windows doesn't typically use config directories in the same way
            # Just add the cmake directory
            list(APPEND CMAKE_PREFIX_PATH
                "${ACTIVE_ENV_PATH}/lib/cmake/python${PYTHON_VERSION_SHORT}"
            )
        endif()

        # Add remaining common paths regardless of platform
        list(APPEND CMAKE_PREFIX_PATH
            "${ACTIVE_ENV_PATH}/lib/cmake/python${PYTHON_VERSION_SHORT}"
            "${ACTIVE_ENV_PATH}/lib/python${PYTHON_VERSION_SHORT}"
            "${ACTIVE_ENV_PATH}/share/cmake"
        )

        # 7. Try to find Python3 package (use QUIET to not fail if config is missing)
        find_package(Python3 ${PYTHON_VERSION_SHORT} COMPONENTS Interpreter Development QUIET
            HINTS "${ACTIVE_ENV_PATH}" "${ACTIVE_ENV_PATH}/bin"
        )

        # 8. If find_package failed, manually set all required variables
        if(NOT Python3_FOUND OR NOT Python3_Development_FOUND)
            message(STATUS "find_package(Python3) failed or incomplete, setting variables manually...")

            # Get additional info from Python
            execute_process(
                COMMAND "${MANUAL_PYTHON_EXE_REAL}" -c
                    "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')"
                OUTPUT_VARIABLE PYTHON_VERSION_FULL
                OUTPUT_STRIP_TRAILING_WHITESPACE
                ERROR_QUIET
            )

            execute_process(
                COMMAND "${MANUAL_PYTHON_EXE_REAL}" -c "import sysconfig; print(sysconfig.get_path('include'))"
                OUTPUT_VARIABLE PYTHON_INCLUDE_DIR
                OUTPUT_STRIP_TRAILING_WHITESPACE
                ERROR_QUIET
            )

            execute_process(
                COMMAND "${MANUAL_PYTHON_EXE_REAL}" -c
                    "import sysconfig; print(sysconfig.get_config_var('LIBDIR') or '')"
                OUTPUT_VARIABLE PYTHON_LIB_DIR
                OUTPUT_STRIP_TRAILING_WHITESPACE
                ERROR_QUIET
            )

            message(STATUS "Python version (full): ${PYTHON_VERSION_FULL}")
            message(STATUS "Python include dir: ${PYTHON_INCLUDE_DIR}")
            message(STATUS "Python lib dir: ${PYTHON_LIB_DIR}")

            # Set all Python3 variables manually
            set(Python3_VERSION "${PYTHON_VERSION_FULL}" CACHE STRING "Python3 version" FORCE)
            set(Python3_VERSION_MAJOR "3" CACHE STRING "Python3 major version" FORCE)

            # Extract minor version from PYTHON_VERSION_SHORT (e.g., from "3.10" get "10")
            string(REGEX MATCHALL "\\.[0-9]+" PYTHON_VERSION_MINOR_PART "${PYTHON_VERSION_SHORT}")
            string(SUBSTRING "${PYTHON_VERSION_MINOR_PART}" 1 -1 PYTHON_VERSION_MINOR_VALUE)
            set(Python3_VERSION_MINOR "${PYTHON_VERSION_MINOR_VALUE}" CACHE STRING "Python3 minor version" FORCE)

            set(Python3_INCLUDE_DIRS "${PYTHON_INCLUDE_DIR}" CACHE STRING "Python3 include directories" FORCE)

            # Try to find the Python library
            if(APPLE)
                find_library(Python3_LIBRARY_RELEASE
                    NAMES python${PYTHON_VERSION_SHORT} python${PYTHON_VERSION_SHORT}m
                        libpython${PYTHON_VERSION_SHORT}.dylib
                    PATHS "${PYTHON_LIB_DIR}" "${ACTIVE_ENV_PATH}/lib"
                    NO_DEFAULT_PATH
                )
            elseif(WIN32)
                # On Windows, Python libraries can be named python311 or python3.11
                string(REPLACE "." "" PYTHON_VERSION_NODOT "${PYTHON_VERSION_SHORT}")
                find_library(Python3_LIBRARY_RELEASE
                    NAMES python${PYTHON_VERSION_NODOT} python${PYTHON_VERSION_SHORT} python${PYTHON_VERSION_SHORT}m
                    PATHS "${PYTHON_LIB_DIR}" "${ACTIVE_ENV_PATH}/libs" "${ACTIVE_ENV_PATH}/lib"
                    NO_DEFAULT_PATH
                )
            else()
                find_library(Python3_LIBRARY_RELEASE
                    NAMES python${PYTHON_VERSION_SHORT} python${PYTHON_VERSION_SHORT}m
                    PATHS "${PYTHON_LIB_DIR}" "${ACTIVE_ENV_PATH}/lib"
                    NO_DEFAULT_PATH
                )
            endif()

            if(Python3_LIBRARY_RELEASE)
                set(Python3_LIBRARIES "${Python3_LIBRARY_RELEASE}" CACHE STRING "Python3 libraries" FORCE)
                set(Python3_LIBRARY "${Python3_LIBRARY_RELEASE}" CACHE STRING "Python3 library" FORCE)
                message(STATUS "Found Python library: ${Python3_LIBRARY_RELEASE}")

                # Only set FOUND flags to TRUE if both include dirs and libraries are found
                set(Python3_FOUND TRUE CACHE BOOL "Python3 found" FORCE)
                set(Python3_Interpreter_FOUND TRUE CACHE BOOL "Python3 Interpreter found" FORCE)
                set(Python3_Development_FOUND TRUE CACHE BOOL "Python3 Development found" FORCE)
            else()
                # If library not found, it's okay for header-only usage or dynamic linking
                message(STATUS "Python library not found (this is okay for header-only or dynamic linking)")
                set(Python3_LIBRARIES "" CACHE STRING "Python3 libraries" FORCE)

                # Only set Development_FOUND to FALSE if library is missing, Interpreter_FOUND can still be TRUE
                set(Python3_FOUND TRUE CACHE BOOL "Python3 found" FORCE)
                set(Python3_Interpreter_FOUND TRUE CACHE BOOL "Python3 Interpreter found" FORCE)
                set(Python3_Development_FOUND FALSE CACHE BOOL "Python3 Development found" FORCE)
            endif()

            message(STATUS "=== Manually configured Python3 ===")
            message(STATUS "Python3_EXECUTABLE: ${Python3_EXECUTABLE}")
            message(STATUS "Python3_VERSION: ${Python3_VERSION}")
            message(STATUS "Python3_INCLUDE_DIRS: ${Python3_INCLUDE_DIRS}")
            message(STATUS "Python3_LIBRARIES: ${Python3_LIBRARIES}")
            message(STATUS "Python3_FOUND: ${Python3_FOUND}")
            message(STATUS "Python3_Development_FOUND: ${Python3_Development_FOUND}")
            message(STATUS "====================================")
        else()
            message(STATUS "=== Python3 found via find_package ===")
            message(STATUS "Python3_EXECUTABLE: ${Python3_EXECUTABLE}")
            message(STATUS "Python3_VERSION: ${Python3_VERSION}")
            message(STATUS "Python3_INCLUDE_DIRS: ${Python3_INCLUDE_DIRS}")
            message(STATUS "Python3_LIBRARIES: ${Python3_LIBRARIES}")
            message(STATUS "=======================================")
        endif()

        # 9. Verify we got the right Python executable
        if(NOT Python3_EXECUTABLE STREQUAL MANUAL_PYTHON_EXE_REAL)
            message(WARNING "CMake found different Python than expected!")
            message(WARNING "  Expected: ${MANUAL_PYTHON_EXE_REAL}")
            message(WARNING "  Found:    ${Python3_EXECUTABLE}")
            message(WARNING "This may cause issues. Try: rm -rf build/CMakeCache.txt")
        endif()
    else()
        message(WARNING "Python executable not found at: ${MANUAL_PYTHON_EXE}")
        message(WARNING "Falling back to standard Python search")
        find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
    endif()
else()
    # No virtual environment detected, use standard search
    message(STATUS "No virtual environment detected, using standard Python search")
    find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
endif()

if(Python3_FOUND)
    set(PYTHON_INCLUDE_DIRS "${Python3_INCLUDE_DIRS}")
    set(PYTHON_LIBRARIES "${Python3_LIBRARIES}")

    if(WIN32)
        if(Python3_DIR)
            message("Python3_DIR set already: " ${Python3_DIR})
        else()
            string(LENGTH ${PYTHON_LIBRARIES} PYTHON_LIBRARIES_LEN)
            string(LENGTH "libpythonxx.a" Python3_NAME_LEN)
            math(EXPR Python3_DIR_LEN  ${PYTHON_LIBRARIES_LEN}-${Python3_NAME_LEN})
            string(SUBSTRING ${Python3_LIBRARIES} 0 ${Python3_DIR_LEN} Python3_DIR)
            message("Python3_DIR: " ${Python3_DIR})
        endif()
        link_directories(${Python3_DIR})
    endif()
else()
    find_python_package(py_inc py_lib)
    set(PYTHON_INCLUDE_DIRS "${py_inc}")
    set(PYTHON_LIBRARIES "${py_lib}")
endif()
message("PYTHON_INCLUDE_DIRS = ${PYTHON_INCLUDE_DIRS}")
message("PYTHON_LIBRARIES = ${PYTHON_LIBRARIES}")
include_directories(${PYTHON_INCLUDE_DIRS})


# Auto-generate operator registry
file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/generated/ops)
set(GENERATED_REG_FILE ${CMAKE_CURRENT_BINARY_DIR}/generated/ops/generated_reg.h)
add_custom_target(generate_op_registry ALL
  COMMAND ${CMAKE_COMMAND}
    -DKERNEL_DIR=${OP_PLUGIN_SOURCE_DIR}/op_plugin/ops/kernel
    -DOUTPUT_FILE=${GENERATED_REG_FILE}
    -P ${OP_PLUGIN_SOURCE_DIR}/cmake/generate_op_registry.cmake
  DEPENDS ${OP_PLUGIN_SOURCE_DIR}/cmake/generate_op_registry.cmake
  COMMENT "Generating operator registry from kernel files"
  VERBATIM
)


# Source file lists
file(
    GLOB
    OP_PLUGIN_SRCS
    CONFIGURE_DEPENDS
    ${OP_PLUGIN_SOURCE_DIR}/op_plugin/ops/*.cc
    ${OP_PLUGIN_SOURCE_DIR}/op_plugin/ops/kernel/*.cc
    ${OP_PLUGIN_SOURCE_DIR}/op_plugin/utils/*.cc)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

# Ensure multi-config generators (e.g., Visual Studio) also place outputs in build/ root
if(WIN32)
    foreach(cfg Debug Release RelWithDebInfo MinSizeRel)
        string(TOUPPER ${cfg} CFG_UPPER)
        set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${CFG_UPPER} ${CMAKE_CURRENT_BINARY_DIR})
        set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_${CFG_UPPER} ${CMAKE_CURRENT_BINARY_DIR})
        set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY_${CFG_UPPER} ${CMAKE_CURRENT_BINARY_DIR})
    endforeach()
endif()

add_library(ms_op_plugin SHARED ${OP_PLUGIN_SRCS})

# Ensure the library depends on the generated registry
add_dependencies(ms_op_plugin generate_op_registry)

if(ENABLE_ASAN)
  target_compile_options(ms_op_plugin PUBLIC -fsanitize=address)
  target_compile_options(ms_op_plugin PUBLIC -fno-omit-frame-pointer)
  target_compile_options(ms_op_plugin PUBLIC -g)
  target_link_options(ms_op_plugin PUBLIC -fsanitize=address)
endif()

# Set RPATH so the library can find its dependencies
# On Linux: $ORIGIN expands to the directory containing the libms_op_plugin.so
# On macOS: @loader_path expands to the directory containing the libms_op_plugin.dylib
if(APPLE)
    set_target_properties(ms_op_plugin PROPERTIES
      INSTALL_RPATH "@loader_path/"
      BUILD_WITH_INSTALL_RPATH TRUE
    )
else()
    set_target_properties(ms_op_plugin PROPERTIES
      INSTALL_RPATH "$ORIGIN/"
      BUILD_WITH_INSTALL_RPATH TRUE
    )
endif()

target_link_libraries(ms_op_plugin PUBLIC ${TORCH_CPU} ${C10})

@echo off
REM Copyright 2025 Huawei Technologies Co., Ltd
REM Licensed under the Apache License, Version 2.0 (the "License");
REM you may not use this file except in compliance with the License.
REM You may obtain a copy of the License at
REM
REM http://www.apache.org/licenses/LICENSE-2.0
REM
REM Unless required by applicable law or agreed to in writing, software
REM distributed under the License is distributed on an "AS IS" BASIS,
REM WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
REM See the License for the specific language governing permissions and
REM limitations under the License.

REM This should run with MSVC environment initialized

setlocal enabledelayedexpansion


set "MS_OP_PLUGIN_PATH_DIR=%~dp0"
if "%MS_OP_PLUGIN_PATH_DIR:~-1%"=="\" set "MS_OP_PLUGIN_PATH_DIR=%MS_OP_PLUGIN_PATH_DIR:~0,-1%"
set "BUILD_DIR=%MS_OP_PLUGIN_PATH_DIR%\build\"
set "OUTPUT_PATH=%MS_OP_PLUGIN_PATH_DIR%\output\"
set "BUILD_TYPE=Release"
set "CLEAN_BUILD=0"
set "LIBTORCH_DIR=%MS_OP_PLUGIN_PATH_DIR%\third_party\libtorch"
set "LIBTORCH_INCLUDE_DIR=%LIBTORCH_DIR%\include"
set "LIBTORCH_INCLUDE_ARCHIVE=%LIBTORCH_DIR%\include.tar.gz"
set "LIBTORCH_INCLUDE_MARKER=%LIBTORCH_INCLUDE_DIR%\torch\csrc\api\include\torch\torch.h"
set "PLATFORM_CONFIG=%MS_OP_PLUGIN_PATH_DIR%\platform_config.json"
if not defined TARGET_ARCH set "TARGET_ARCH=x86_64"
for %%a in (%*) do (
    if /I "%%~a"=="clean" set "CLEAN_BUILD=1"
    if /I "%%~a"=="arm64" set "TARGET_ARCH=arm64"
    if /I "%%~a"=="x86_64" set "TARGET_ARCH=x86_64"
    if /I "%%~a"=="amd64" set "TARGET_ARCH=x86_64"
)
if /I "%PROCESSOR_ARCHITECTURE%"=="ARM64" set "TARGET_ARCH=arm64"
if /I "%PROCESSOR_ARCHITEW6432%"=="ARM64" set "TARGET_ARCH=arm64"
if /I "%VSCMD_ARG_TGT_ARCH%"=="arm64" set "TARGET_ARCH=arm64"
echo MS_OP_PLUGIN_PATH_DIR:%MS_OP_PLUGIN_PATH_DIR%
echo BUILD_DIR:%BUILD_DIR%
echo OUTPUT_PATH:%OUTPUT_PATH%
echo TARGET_ARCH:%TARGET_ARCH%
if "%CLEAN_BUILD%"=="1" (
    echo Clean build enabled
)

if not exist "%PLATFORM_CONFIG%" (
    echo [ERROR] Platform configuration file not found: %PLATFORM_CONFIG%
    exit /b 1
)

call :mk_new_dir "%BUILD_DIR%"
echo Created %BUILD_DIR%
call :mk_new_dir "%OUTPUT_PATH%"
echo Created %OUTPUT_PATH%

echo -------------------- MindSpore_Op_Plugin: build start --------------------

call :check_command cmake || exit /b 1
call :check_command ninja || exit /b 1

call :init_msvc_env || exit /b 1
call :ensure_supported_msvc || exit /b 1
if /I "%VSCMD_ARG_TGT_ARCH%"=="arm64" set "TARGET_ARCH=arm64"
call :check_command cl || exit /b 1
python "%MS_OP_PLUGIN_PATH_DIR%\tools\build_torch_variant.py" --output "%BUILD_DIR%torch_build_args.txt"
if errorlevel 1 exit /b 1
set "TORCH_CMAKE_ARGS="
set "USER_TORCH_ROOT="
for /f "usebackq delims=" %%a in ("%BUILD_DIR%torch_build_args.txt") do (
    set TORCH_CMAKE_ARGS=!TORCH_CMAKE_ARGS! "%%a"
    for /f "tokens=1,* delims==" %%b in ("%%a") do (
        if "%%b"=="-DOP_PLUGIN_TORCH_ROOT" set "USER_TORCH_ROOT=%%c"
    )
)
if not defined USER_TORCH_ROOT (
    if not exist "%LIBTORCH_DIR%\" (
        echo [ERROR] No installed Torch or bundled LibTorch is available; install the configured Torch first
        exit /b 1
    )
    call :ensure_libtorch_runtime || exit /b 1
    call :ensure_libtorch_headers || exit /b 1
)


cmake -G Ninja -B "build" -S "." -DCMAKE_BUILD_TYPE=%BUILD_TYPE% %TORCH_CMAKE_ARGS%
if errorlevel 1 (
    echo [ERROR] CMake configure failed! && exit /b 1
)
cmake --build build
if errorlevel 1 (
    echo [ERROR] Build failed! && exit /b 1
)
set "TORCH_DLL_DIR=third_party\libtorch\lib\win\%TARGET_ARCH%"
if defined USER_TORCH_ROOT set "TORCH_DLL_DIR=%USER_TORCH_ROOT%\lib"
copy "%TORCH_DLL_DIR%\*.dll" "build\" || (
    echo [ERROR] DLL copy failed! && exit /b 1
)


pushd "%BUILD_DIR%"
if not exist "ms_op_plugin.dll" (
    echo [ERROR] ms_op_plugin.dll not exist! && popd && exit /b 1
)
copy "ms_op_plugin.dll" "%OUTPUT_PATH%" >nul || (
    echo [ERROR] Failed to copy DLL to output && popd && exit /b 1
)
popd


pushd "%OUTPUT_PATH%"
call "%MS_OP_PLUGIN_PATH_DIR%\package.bat" || (
    echo [ERROR] package.bat failed! && popd && exit /b 1
)
call :write_checksum
popd

echo -------------------- MindSpore_Op_Plugin: build end --------------------
endlocal
exit /b 0




:ensure_libtorch_headers
if exist "%LIBTORCH_INCLUDE_MARKER%" (
    echo Bundled libtorch headers already extracted, skipping
    exit /b 0
)
set "NEED_FETCH=0"
if not exist "%LIBTORCH_INCLUDE_ARCHIVE%" set "NEED_FETCH=1"
if "%NEED_FETCH%"=="0" (
    call :is_lfs_pointer_file "%LIBTORCH_INCLUDE_ARCHIVE%"
    if not errorlevel 1 set "NEED_FETCH=1"
)
if "%NEED_FETCH%"=="1" (
    call :fetch_libtorch_headers_archive || exit /b 1
)
if not exist "%LIBTORCH_INCLUDE_ARCHIVE%" (
    echo [ERROR] Bundled libtorch headers are unavailable after the automatic fetch step
    exit /b 1
)
call :is_lfs_pointer_file "%LIBTORCH_INCLUDE_ARCHIVE%"
if not errorlevel 1 (
    echo [ERROR] Bundled libtorch headers are still unresolved after the automatic fetch step
    exit /b 1
)
call :check_command tar || exit /b 1
echo Preparing bundled libtorch headers
pushd "%LIBTORCH_DIR%" >nul || (
    echo [ERROR] Failed to enter %LIBTORCH_DIR% for bundled libtorch header preparation
    exit /b 1
)
tar -xzf "include.tar.gz"
if errorlevel 1 (
    popd >nul
    echo [ERROR] Failed to prepare bundled libtorch headers!
    exit /b 1
)
popd >nul
if not exist "%LIBTORCH_INCLUDE_MARKER%" (
    echo [ERROR] Bundled libtorch headers were prepared, but required header files are still missing
    exit /b 1
)
echo Bundled libtorch headers are ready
exit /b 0

:ensure_libtorch_runtime
call :resolve_libtorch_runtime_layout_from_config || exit /b 1
set "NEED_FETCH=0"
if not exist "%LIBTORCH_RUNTIME_DIR%\" set "NEED_FETCH=1"
if "%NEED_FETCH%"=="0" (
    call :has_lfs_pointer_files_in_dir "%LIBTORCH_RUNTIME_DIR%"
    if not errorlevel 1 set "NEED_FETCH=1"
)
if "%NEED_FETCH%"=="0" (
    call :validate_libtorch_runtime_files_from_config
    if errorlevel 1 set "NEED_FETCH=1"
)
if "%NEED_FETCH%"=="1" (
    call :fetch_libtorch_runtime_artifacts || exit /b 1
)
if not exist "%LIBTORCH_RUNTIME_DIR%\" (
    echo [ERROR] Bundled libtorch runtime artifacts are unavailable after the automatic fetch step
    exit /b 1
)
call :has_lfs_pointer_files_in_dir "%LIBTORCH_RUNTIME_DIR%"
if not errorlevel 1 (
    echo [ERROR] Bundled libtorch runtime artifacts are still unresolved after the automatic fetch step
    exit /b 1
)
call :validate_libtorch_runtime_files_from_config
if errorlevel 1 (
    echo [ERROR] Bundled libtorch runtime artifacts are still incomplete after the automatic fetch step
    exit /b 1
)
echo Bundled libtorch runtime artifacts are ready
exit /b 0

:resolve_libtorch_runtime_layout_from_config
set "PLATFORM_KEY=win_%TARGET_ARCH%"
for /f "usebackq delims=" %%i in (`powershell -NoProfile -Command "(Get-Content '%PLATFORM_CONFIG%' | ConvertFrom-Json).platforms.'%PLATFORM_KEY%'.runtime_dir"`) do set "LIBTORCH_RUNTIME_DIR=%LIBTORCH_DIR%\%%i"
for /f "usebackq delims=" %%i in (`powershell -NoProfile -Command "(Get-Content '%PLATFORM_CONFIG%' | ConvertFrom-Json).platforms.'%PLATFORM_KEY%'.lfs_path"`) do set "LIBTORCH_LFS_RUNTIME_PATH=%%i"
set "LIBTORCH_RUNTIME_FILES_LIST="
for /f "usebackq delims=" %%i in (`powershell -NoProfile -Command "(Get-Content '%PLATFORM_CONFIG%' | ConvertFrom-Json).platforms.'%PLATFORM_KEY%'.runtime_files -join ' '"`) do set "LIBTORCH_RUNTIME_FILES_LIST=%%i"
exit /b 0

:is_lfs_pointer_file
if not exist "%~1" exit /b 1
findstr /b /c:"version https://git-lfs.github.com/spec/v1" "%~1" >nul 2>&1
if errorlevel 1 exit /b 1
exit /b 0

:has_lfs_pointer_files_in_dir
if not exist "%~1\" exit /b 1
for /r "%~1" %%f in (*) do (
    call :is_lfs_pointer_file "%%f"
    if not errorlevel 1 exit /b 0
)
exit /b 1

:fetch_libtorch_headers_archive
for /f "usebackq delims=" %%i in (`powershell -NoProfile -Command "(Get-Content '%PLATFORM_CONFIG%' | ConvertFrom-Json).libtorch_headers.lfs_path"`) do set "HEADERS_LFS_PATH=%%i"
call :fetch_lfs_objects "%HEADERS_LFS_PATH%" "bundled libtorch headers" || exit /b 1
exit /b 0

:fetch_libtorch_runtime_artifacts
call :fetch_lfs_objects "%LIBTORCH_LFS_RUNTIME_PATH%" "bundled libtorch runtime artifacts" || exit /b 1
exit /b 0

:fetch_lfs_objects
call :check_command git || exit /b 1
call git -C "%MS_OP_PLUGIN_PATH_DIR%" rev-parse --is-inside-work-tree >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Automatic fetch for %~2 requires a Git working tree
    exit /b 1
)
call git -C "%MS_OP_PLUGIN_PATH_DIR%" lfs version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Git LFS support is required so the build can fetch %~2 automatically
    exit /b 1
)
echo Fetching %~2 automatically through Git LFS
call git -C "%MS_OP_PLUGIN_PATH_DIR%" lfs pull --include="%~1" --exclude=""
if errorlevel 1 (
    echo [ERROR] Automatic fetch of %~2 failed
    exit /b 1
)
exit /b 0

:validate_libtorch_runtime_files_from_config
for %%f in (%LIBTORCH_RUNTIME_FILES_LIST%) do (
    if not exist "%LIBTORCH_RUNTIME_DIR%\%%f" exit /b 1
)
exit /b 0

:mk_new_dir
set "create_dir=%~1"
if "%CLEAN_BUILD%"=="1" if exist "!create_dir!\" (
    rmdir /s /q "!create_dir!" >nul 2>&1 || exit /b 1
)
if not exist "!create_dir!\" (
    mkdir "!create_dir!" >nul 2>&1 || (
        echo [ERROR] Cannot create dir: !create_dir! && exit /b 1
    )
)
exit /b 0

:write_checksum
for %%f in (*.whl) do (
    echo Generating checksum for: %%f
    certutil -hashfile "%%f" SHA256 | findstr /v ":" > "temp_sha256.txt" || (
        echo [ERROR] Checksum failed for %%f && exit /b 1
    )
    set /p sha256=<"temp_sha256.txt"
    >"%%f.sha256" (
        echo %%f
        echo !sha256!
    )
    del "temp_sha256.txt" >nul 2>&1
    echo Checksum generated successfully for: %%f
)
exit /b 0

:check_command
where %~1 >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Required command not found: %~1
    exit /b 1
)
exit /b 0

:init_msvc_env
if defined VSCMD_VER (
    if /I "%TARGET_ARCH%"=="arm64" (
        if /I "%VSCMD_ARG_TGT_ARCH%"=="arm64" exit /b 0
    ) else (
        if /I not "%VSCMD_ARG_TGT_ARCH%"=="arm64" exit /b 0
    )
)
set "VSWHERE_EXE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%VSWHERE_EXE%" (
    for /f "usebackq delims=" %%i in (`"%VSWHERE_EXE%" -latest -products * -property installationPath`) do (
        if /I "%TARGET_ARCH%"=="arm64" (
            if exist "%%i\VC\Auxiliary\Build\vcvarsarm64.bat" (
                call "%%i\VC\Auxiliary\Build\vcvarsarm64.bat"
                exit /b 0
            )
        )
        if exist "%%i\VC\Auxiliary\Build\vcvars64.bat" (
            call "%%i\VC\Auxiliary\Build\vcvars64.bat"
            exit /b 0
        )
    )
)
for /f "delims=" %%i in (
    'powershell.exe -ExecutionPolicy Bypass -Command "Get-ChildItem HKLM:\SOFTWARE\Wow6432Node\Microsoft\Windows\CurrentVersion\Uninstall | foreach { Get-ItemProperty $_.PsPath } | where { $_.DisplayName -like '*Visual Studio*' -and $_.InstallLocation.Length -gt 0 } | sort InstallDate -Descending | foreach { Join-Path $_.InstallLocation 'VC\Auxiliary\Build' }"'
) do (
    if /I "%TARGET_ARCH%"=="arm64" (
        if exist "%%i\vcvarsarm64.bat" (
            call "%%i\vcvarsarm64.bat"
            exit /b 0
        )
    )
    if exist "%%i\vcvars64.bat" (
        call "%%i\vcvars64.bat"
        exit /b 0
    )
)
echo [ERROR] Visual Studio 2022 17.0 or newer Build Tools not found. Please install MSVC and try again.
exit /b 1

:ensure_supported_msvc
set "VS_VERSION_RAW=%VisualStudioVersion%"
if not defined VS_VERSION_RAW set "VS_VERSION_RAW=%VSCMD_VER%"
if not defined VS_VERSION_RAW (
    echo [ERROR] Unable to detect the active Visual Studio version. Visual Studio 2022 17.0 or newer is required.
    exit /b 1
)
for /f "tokens=1 delims=." %%i in ("%VS_VERSION_RAW%") do set "VS_VERSION_MAJOR=%%i"
if not defined VS_VERSION_MAJOR (
    echo [ERROR] Unable to parse the active Visual Studio version "%VS_VERSION_RAW%". Visual Studio 2022 17.0 or newer is required.
    exit /b 1
)
if %VS_VERSION_MAJOR% LSS 17 (
    echo [ERROR] Visual Studio 2022 17.0 or newer is required, but found version %VS_VERSION_RAW%.
    exit /b 1
)
exit /b 0

:check_binary_file
set "binary_dir=%~1"
for %%f in ("%binary_dir%\*.o") do (
    find /c /v "" < "%%f" > lines.tmp || exit /b 1
    set /p file_lines=<lines.tmp
    if !file_lines! equ 3 (
        find "oid sha256" "%%f" >nul && (
            echo -- Warning: %%f is not a valid binary file.
            del lines.tmp >nul
            exit /b 1
        )
    )
)
del lines.tmp >nul
exit /b 0

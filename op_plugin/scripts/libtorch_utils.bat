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

REM Shared libtorch utility functions for Windows batch scripts
REM Requires: PLATFORM_CONFIG, LIBTORCH_DIR, MS_OP_PLUGIN_PATH_DIR to be set before sourcing

if not defined PLATFORM_CONFIG (
    echo [ERROR] PLATFORM_CONFIG is not set. Cannot read platform configuration.
    exit /b 1
)
if not exist "%PLATFORM_CONFIG%" (
    echo [ERROR] Platform configuration file not found: %PLATFORM_CONFIG%
    exit /b 1
)

REM Resolve runtime layout from configuration file
REM Sets: LIBTORCH_RUNTIME_DIR, LIBTORCH_LFS_RUNTIME_PATH, LIBTORCH_RUNTIME_FILES_LIST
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
REM A clone created before `git lfs install` may have git-lfs available on the
REM machine but not configured for this repository yet. Bootstrap the local
REM filter/hook setup here so the build can fetch bundled artifacts directly.
call git -C "%MS_OP_PLUGIN_PATH_DIR%" lfs install --local >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Failed to initialize Git LFS for the current repository
    exit /b 1
)
echo Fetching %~2 automatically through Git LFS
call git -C "%MS_OP_PLUGIN_PATH_DIR%" lfs pull --include="%~1" --exclude=""
if errorlevel 1 (
    echo [ERROR] Automatic fetch of %~2 failed
    exit /b 1
)
exit /b 0

:fetch_libtorch_headers_archive
for /f "usebackq delims=" %%i in (`powershell -NoProfile -Command "(Get-Content '%PLATFORM_CONFIG%' | ConvertFrom-Json).libtorch_headers.lfs_path"`) do set "HEADERS_LFS_PATH=%%i"
call :fetch_lfs_objects "%HEADERS_LFS_PATH%" "bundled libtorch headers" || exit /b 1
exit /b 0

:fetch_libtorch_runtime_artifacts
call :fetch_lfs_objects "%LIBTORCH_LFS_RUNTIME_PATH%" "bundled libtorch runtime artifacts" || exit /b 1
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

:validate_libtorch_runtime_files_from_config
for %%f in (%LIBTORCH_RUNTIME_FILES_LIST%) do (
    if not exist "%LIBTORCH_RUNTIME_DIR%\%%f" exit /b 1
)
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

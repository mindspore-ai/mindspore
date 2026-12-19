@echo off
REM Copyright 2025 Huawei Technologies Co., Ltd
REM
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

setlocal enabledelayedexpansion

set BASEPATH=%~dp0
set OUTPUT_PATH=%BASEPATH%output
set PYTHON=python

REM Create output directory
if not exist "%OUTPUT_PATH%" (
    mkdir "%OUTPUT_PATH%"
)

REM Get platform information
if defined TARGET_ARCH (
    set "ARCH=%TARGET_ARCH%"
) else (
    if defined VSCMD_ARG_TGT_ARCH (
        set "ARCH=%VSCMD_ARG_TGT_ARCH%"
    ) else (
        if defined PROCESSOR_ARCHITEW6432 (
            set "ARCH=%PROCESSOR_ARCHITEW6432%"
        ) else (
            for /f "tokens=*" %%i in ('echo %PROCESSOR_ARCHITECTURE%') do set ARCH=%%i
        )
    )
)
if /I "%ARCH%"=="AMD64" set ARCH=x86_64
if /I "%ARCH%"=="x64" set ARCH=x86_64
if /I "%ARCH%"=="ARM64" set ARCH=arm64

REM Get Python version
for /f "tokens=2" %%i in ('%PYTHON% --version 2^>^&1') do set PY_VERSION=%%i
for /f "tokens=1,2 delims=." %%a in ("%PY_VERSION%") do (
    set PY_MAJOR=%%a
    set PY_MINOR=%%b
)

REM Set Python tags based on version
if "%PY_MAJOR%.%PY_MINOR%"=="3.9" set PY_TAGS=cp39-cp39
if "%PY_MAJOR%.%PY_MINOR%"=="3.10" set PY_TAGS=cp310-cp310
if "%PY_MAJOR%.%PY_MINOR%"=="3.11" set PY_TAGS=cp311-cp311
if "%PY_MAJOR%.%PY_MINOR%"=="3.12" set PY_TAGS=cp312-cp312

if not defined PY_TAGS (
    echo Error: Python version %PY_VERSION% is not supported. Please use Python 3.9-3.12
    exit /b 1
)

REM Write version file
if not exist "%BASEPATH%version.txt" (
    set "branch="
    set "version="
    for /f "tokens=2" %%i in ('git branch 2^>nul ^| findstr /r "^\*"') do set "branch=%%i"
    if not defined branch (
        echo Error: Unable to detect current git branch to derive package version.
        exit /b 1
    )
    if /i "!branch:~0,8!"=="release_" set "version=!branch:~8!"
    if not defined version if /i "!branch:~0,8!"=="release-" set "version=!branch:~8!"
    if not defined version if /i "!branch:~0,8!"=="release/" set "version=!branch:~8!"
    if not defined version if "!branch:~0,1!"=="r" set "version=!branch:~1!"
    if not defined version set "version=!branch!"
    echo(!version!| findstr /r "^[0-9][0-9]*\.[0-9][0-9]*\.[0-9][0-9]*$" >nul
    if errorlevel 1 (
        echo Error: Cannot derive package version from branch "!branch!". Please create version.txt explicitly.
        exit /b 1
    )
    > "%BASEPATH%version.txt" echo !version!
)

REM Change to base directory
cd /d "%BASEPATH%"

REM Build wheel (allow setuptools to stage into build\lib)
echo Building for platform: %ARCH%/win with Python %PY_VERSION%
%PYTHON% setup.py bdist_wheel

REM Move wheels to output directory
move dist\*.whl "%OUTPUT_PATH%\"

REM Cleanup setuptools staging dirs not needed by our layout
if exist "%BASEPATH%build\lib" (
    rmdir /s /q "%BASEPATH%build\lib"
)
for /d %%d in ("%BASEPATH%build\temp.*") do (
    rmdir /s /q "%%d"
)

REM Generate checksums
cd /d "%OUTPUT_PATH%"
for %%f in (ms_op_plugin-*.whl) do (
    echo Generating checksum for: %%f
    certutil -hashfile "%%f" SHA256 > "%%f.sha256"
)

echo === Build completed successfully ===
echo Output directory: %OUTPUT_PATH%
dir /b "%OUTPUT_PATH%\*.whl" 2>nul || echo No wheel files found

endlocal

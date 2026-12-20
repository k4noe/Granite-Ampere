@echo off
setlocal enabledelayedexpansion
rem Granite-Ampere build script (Windows x64, Visual Studio Build Tools + CUDA + Ninja)
rem Usage: build.bat [cuda_arch] [models]
rem   build.bat             -> sm_86, all models
rem   build.bat 86 all      -> same
rem   build.bat 86 qwen4exp -> one model family
rem   build.bat 86 "qwen4exp;gemma4;inkling2" -> selected model families
rem The TUI (tui\granite_basalt_tui.py) is stdlib Python and is copied to bin\tui automatically.
set "ROOT=%~dp0"
cd /d "%ROOT%"

set "ARCH=%~1"
if "%ARCH%"=="" set "ARCH=86"
set "MODELS=%~2"
if "%MODELS%"=="" set "MODELS=all"
if not defined BASALT_JOBS set "BASALT_JOBS=8"

where cmake >nul 2>nul
if errorlevel 1 (
  echo [build] error: cmake was not found on PATH. Install CMake 3.24 or newer.
  exit /b 1
)
where ninja >nul 2>nul
if errorlevel 1 (
  echo [build] error: ninja was not found on PATH. Install Ninja and add it to PATH.
  exit /b 1
)
where nvcc >nul 2>nul
if errorlevel 1 (
  echo [build] error: nvcc was not found on PATH. Install CUDA 13 and add its bin directory to PATH.
  exit /b 1
)

rem Put MSVC (cl.exe) on PATH unless this shell is already a Developer prompt.
where cl >nul 2>nul
if errorlevel 1 (
  set "VCVARS="
  if exist "%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" (
    for /f "usebackq delims=" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -find VC\Auxiliary\Build\vcvars64.bat 2^>nul`) do set "VCVARS=%%i"
  )
  if not defined VCVARS if exist "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
  if not defined VCVARS if exist "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
  if not defined VCVARS if exist "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
  if not defined VCVARS if exist "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
  if not defined VCVARS if exist "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
  if not defined VCVARS (
    echo [build] error: MSVC cl.exe was not found. Run this script from an x64 "Developer Command Prompt for VS 2022" or install the Visual Studio C++ build tools.
    exit /b 1
  )
  echo [build] using MSVC environment: !VCVARS!
  call "!VCVARS!"
  if errorlevel 1 exit /b 1
)

echo [build] configuring Granite-Ampere: CUDA arch sm_%ARCH%, models=%MODELS%
cmake -S "%ROOT%." -B "%ROOT%build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=%ARCH% -DBASALT_MODELS=%MODELS% -DBUILD_TESTING=OFF
if errorlevel 1 (
  echo [build] configure failed.
  exit /b 1
)

echo [build] building with %BASALT_JOBS% jobs...
cmake --build "%ROOT%build" -j %BASALT_JOBS%
if errorlevel 1 (
  echo [build] build failed.
  exit /b 1
)

if exist "%ROOT%tui\granite_basalt_tui.py" (
  if not exist "%ROOT%bin\tui" mkdir "%ROOT%bin\tui"
  copy /Y "%ROOT%tui\granite_basalt_tui.py" "%ROOT%bin\tui\granite_basalt_tui.py" >nul
  echo [build] Python TUI fallback bundled: bin\tui\granite_basalt_tui.py
)
where cargo >nul 2>nul
if not errorlevel 1 (
  if exist "%ROOT%Rusting\Cargo.toml" (
    echo [build] building Rust TUI - Phase A2...
    pushd "%ROOT%Rusting"
    cargo build --release -p granite-basalt-tui
    if errorlevel 1 (
      echo [build] warning: Rust TUI build failed; Python TUI fallback will be used
    ) else (
      copy /Y "target\release\granite-basalt-tui.exe" "%ROOT%bin\granite-basalt-tui.exe" >nul
      echo [build] Rust TUI bundled: bin\granite-basalt-tui.exe
    )
    popd
  )
)

echo [build] done. Binaries:
dir /b "%ROOT%bin\*.exe"
echo [build] serve with: bin\basalt.exe serve --model MODEL.basalt --kv int8 --max-context 32768
echo [build] terminal UI with: bin\basalt.exe --ui
exit /b 0

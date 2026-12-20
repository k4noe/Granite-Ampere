@echo off
setlocal enabledelayedexpansion
rem Granite-Ampere Rusting build script (Windows x64).
rem
rem   build.bat              build the Rust workspace in release (LTO fat + strip,
rem                          optional UPX --best --lzma when installed) and place
rem                          the CUDA/NVRTC DLLs beside basalt-rust.exe
rem   build.bat --with-cpp   also build the copied C++ engine in cpp\ and copy
rem                          basalt.exe and its companion binaries beside basalt-rust.exe
rem
rem Environment:
rem   BASALT_JOBS      build parallelism (default 8)
rem   BASALT_CPP_MODELS model families for the C++ build (default qwen4exp;gemma4;inkling2)
set "ROOT=%~dp0"
cd /d "%ROOT%"
if not defined BASALT_JOBS set "BASALT_JOBS=8"
if not defined BASALT_CPP_MODELS set "BASALT_CPP_MODELS=qwen4exp;gemma4;inkling2"
set "WITH_CPP=0"
if /I "%~1"=="--with-cpp" set "WITH_CPP=1"

where cargo >nul 2>nul
if errorlevel 1 (
  echo [build] error: cargo was not found on PATH.
  exit /b 1
)

echo [build] building Rust workspace - release, fat LTO + strip...
set "CARGO_PROFILE_RELEASE_LTO=fat"
set "CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1"
set "CARGO_PROFILE_RELEASE_STRIP=symbols"
set "CARGO_PROFILE_RELEASE_PANIC=abort"
set "CARGO_PROFILE_RELEASE_OPT_LEVEL=3"
cargo build --release --workspace
if errorlevel 1 (
  echo [build] Rust build failed.
  exit /b 1
)

set "OUT=%ROOT%target\release"
if not exist "%OUT%\basalt-rust.exe" (
  echo [build] error: %OUT%\basalt-rust.exe was not produced.
  exit /b 1
)

rem ---- optional high-ratio executable compression ----
where upx >nul 2>nul
if not errorlevel 1 (
  echo [build] compressing release binaries with UPX --best --lzma...
  for %%F in ("%OUT%\basalt-rust.exe" "%OUT%\granite-basalt-tui.exe") do (
    if exist "%%~F" upx --best --lzma -q "%%~F" >nul 2>nul
  )
) else (
  echo [build] note: UPX not found; binaries are stripped with fat LTO only.
)

rem ---- CUDA runtime / NVRTC DLLs beside basalt-rust.exe ----
echo [build] placing runtime DLLs beside %OUT%\basalt-rust.exe...
set "DLL_SRC="
if exist "%ROOT%..\bin" set "DLL_SRC=%ROOT%..\bin"
if defined DLL_SRC (
  for %%F in ("%DLL_SRC%\cudart64_*.dll" "%DLL_SRC%\cublas64_*.dll" "%DLL_SRC%\cublasLt64_*.dll") do (
    if exist "%%~F" copy /Y "%%~F" "%OUT%\" >nul
  )
)
if not defined CUDA_PATH if exist "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5" set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
if defined CUDA_PATH (
  for %%F in ("%CUDA_PATH%\bin\nvrtc64_*.dll" "%CUDA_PATH%\bin\nvrtc-builtins*.dll" "%CUDA_PATH%\bin\nvjitlink*.dll") do (
    if exist "%%~F" copy /Y "%%~F" "%OUT%\" >nul
  )
  rem CUDA 13 toolkit layout: bin\x64
  for %%F in ("%CUDA_PATH%\bin\x64\nvrtc64_*.dll" "%CUDA_PATH%\bin\x64\nvrtc-builtins*.dll" "%CUDA_PATH%\bin\x64\nvjitlink*.dll") do (
    if exist "%%~F" copy /Y "%%~F" "%OUT%\" >nul
  )
)
if exist "%ROOT%target\release\granite-basalt-tui.exe" (
  echo [build] TUI: %OUT%\granite-basalt-tui.exe
)

rem ---- optional C++ reference build from the copied sources ----
if "%WITH_CPP%"=="1" (
  if not exist "%ROOT%cpp\CMakeLists.txt" (
    echo [build] error: cpp\CMakeLists.txt is missing.
    exit /b 1
  )
  where cmake >nul 2>nul
  if errorlevel 1 (
    echo [build] error: cmake was not found on PATH.
    exit /b 1
  )
  where ninja >nul 2>nul
  if errorlevel 1 (
    echo [build] error: ninja was not found on PATH.
    exit /b 1
  )
  where nvcc >nul 2>nul
  if errorlevel 1 (
    echo [build] error: nvcc was not found on PATH.
    exit /b 1
  )
  where cl >nul 2>nul
  if errorlevel 1 (
    set "VCVARS="
    if exist "%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" (
      for /f "usebackq delims=" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -find VC\Auxiliary\Build\vcvars64.bat 2^>nul`) do set "VCVARS=%%i"
    )
    if not defined VCVARS if exist "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
    if not defined VCVARS if exist "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
    if not defined VCVARS if exist "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
    if not defined VCVARS (
      echo [build] error: MSVC cl.exe was not found. Run from an x64 Developer Command Prompt.
      exit /b 1
    )
    call "!VCVARS!"
    if errorlevel 1 exit /b 1
  )
  echo [build] configuring C++ engine from cpp - sm_86, %BASALT_CPP_MODELS%...
  cmake -S "%ROOT%cpp" -B "%ROOT%cpp\build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DBASALT_MODELS=%BASALT_CPP_MODELS% -DBUILD_TESTING=OFF
  if errorlevel 1 exit /b 1
  echo [build] building C++ engine with %BASALT_JOBS% jobs...
  cmake --build "%ROOT%cpp\build" -j %BASALT_JOBS%
  if errorlevel 1 exit /b 1
  for %%E in (basalt.exe basalt-vision.exe basalt-bench.exe basalt-probe.exe basalt-vision.exe) do (
    for /f "delims=" %%P in ('dir /b /s "%ROOT%cpp\build\%%E" 2^>nul') do (
      copy /Y "%%P" "%OUT%\" >nul
    )
  )
  echo [build] copied C++ engine binaries beside basalt-rust.exe.
)

echo [build] done: %OUT%\basalt-rust.exe
exit /b 0


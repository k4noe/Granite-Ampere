@echo off
setlocal
rem Build the Phase A2 Rust TUI and copy it beside the engine binaries.
set "HERE=%~dp0"
set "RUSTING=%HERE%.."
set "ROOT=%RUSTING%\.."
pushd "%RUSTING%"
cargo build --release -p granite-basalt-tui
if errorlevel 1 exit /b 1
if not exist "%ROOT%\bin" mkdir "%ROOT%\bin"
copy /Y "target\release\granite-basalt-tui.exe" "%ROOT%\bin\granite-basalt-tui.exe" >nul
echo [tui] built %ROOT%\bin\granite-basalt-tui.exe
popd
exit /b 0

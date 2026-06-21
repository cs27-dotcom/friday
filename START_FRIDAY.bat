@echo off
setlocal EnableExtensions
pushd "%~dp0"

chcp 65001 >nul 2>&1

if not exist "system_internal\.env" (
    echo [WARN] system_internal\.env not found. Create or configure manually.
)

if not exist "venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found. Run: python -m venv venv
    pause
    exit /b 1
)

echo Launching FRIDAY...
echo (use --voice or -v for voice input mode)
"venv\Scripts\python.exe" -u "nexus/entry/launcher.py" %*

if %ERRORLEVEL% neq 0 (
    echo [ERROR] FRIDAY exited with code %ERRORLEVEL%
    pause
)

popd
endlocal
exit /b %ERRORLEVEL%

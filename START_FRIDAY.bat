@echo off
setlocal EnableExtensions
pushd "%~dp0"

chcp 65001 >nul 2>&1
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1

set "FFMPEG_DIR=%LOCALAPPDATA%\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-8.1.2-full_build\bin"
if exist "%FFMPEG_DIR%\ffmpeg.exe" set "PATH=%FFMPEG_DIR%;%PATH%"

if not exist "system_internal\.env" (
    echo [WARN] system_internal\.env not found. Create or configure manually.
)

set VENV_DIR=venv
if not exist "%VENV_DIR%\Scripts\python.exe" (
    if exist ".venv\Scripts\python.exe" (
        set VENV_DIR=.venv
    ) else (
        echo [ERROR] Virtual environment not found. Run: python -m venv venv
        pause
        exit /b 1
    )
)

echo Launching FRIDAY... (Voice Mode Auto-On)
echo (use --text or -t for keyboard input mode)
"%VENV_DIR%\Scripts\python.exe" -u "nexus/entry/launcher.py" %*

if %ERRORLEVEL% neq 0 (
    echo [ERROR] FRIDAY exited with code %ERRORLEVEL%
    pause
)

popd
endlocal
exit /b %ERRORLEVEL%

@echo off
setlocal DisableDelayedExpansion
set "PROJECT_ROOT=%~dp0"
set "PYTHON=%PROJECT_ROOT%.pixi\envs\default\python.exe"
set "LAUNCHER=%PROJECT_ROOT%src\amane\desktop\launcher.py"
if not exist "%PYTHON%" (
    echo [Error] Pixi Python is missing. Run pixi install from the Amane project.
    exit /b 1
)
"%PYTHON%" "%LAUNCHER%" %*
exit /b %ERRORLEVEL%

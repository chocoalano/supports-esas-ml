@echo off
rem Wrapper so the build runs from a double-click or a plain cmd.exe.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0build-windows.ps1" %*
exit /b %errorlevel%

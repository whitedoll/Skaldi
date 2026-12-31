@echo off
rem Skaldi installer. Double-click this file. (ASCII only: cmd.exe reads .bat in the system code page)
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\setup.ps1" %*
set "RC=%ERRORLEVEL%"
echo.
if not defined SKALDI_NOPAUSE pause
exit /b %RC%

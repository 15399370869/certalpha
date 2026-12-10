@echo off
set ELECTRON_RUN_AS_NODE=
cd /d "%~dp0"
if not exist "%~dp0node_modules\electron\dist\electron.exe" (
  echo Electron runtime is missing. Run npm ci and then node node_modules/electron/install.js in this folder.
  pause
  exit /b 1
)
start "" "%~dp0node_modules\electron\dist\electron.exe" "%~dp0"

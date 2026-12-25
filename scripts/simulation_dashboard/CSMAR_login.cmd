@echo off
setlocal
title CertAlpha - CSMAR Python API
"%~dp0..\..\.venv\Scripts\python.exe" -I "%~dp0replay_capitals.py" --login
pause
endlocal

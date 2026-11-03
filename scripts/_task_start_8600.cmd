@echo off
rem ASCII-only on purpose: cmd reads this file in the OEM codepage, Chinese
rem paths would break. WorkingDirectory of the scheduled task is the project
rem root, so everything below is relative.
set HTTP_PROXY=http://127.0.0.1:7897
set HTTPS_PROXY=http://127.0.0.1:7897
set NO_PROXY=localhost,127.0.0.1,10.0.0.0/8,192.168.0.0/16,.local
".venv\Scripts\python.exe" scripts\workspace_server.py --port 8600 --key-file "C:\Users\17479\AppData\Local\hermes\.env"

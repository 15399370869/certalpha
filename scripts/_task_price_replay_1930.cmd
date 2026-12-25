@echo off
cd /d "%CERTALPHA_REPO_ROOT%"
".venv\Scripts\python.exe" scripts\daily_account_price_update.py >> "outputs\account_price_replay_v2\logs\daily_task.log" 2>&1
exit /b %ERRORLEVEL%

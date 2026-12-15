@echo off
rem Start localhost:8800 (maps/serve.py) from the main tree, appending logs to artifacts/trainworld/ops/serve-8800.log.
rem Invoked through trainworld/tools/country/start_hidden.ps1 by restart_serve.py so 8800 outlives every session.
set "MAPS=C:\Users\anita\projects\maps"
set "LOGDIR=%MAPS%\artifacts\trainworld\ops"
if not exist "%LOGDIR%" mkdir "%LOGDIR%"
set PYTHONUNBUFFERED=1
cd /d "%MAPS%"
rem The maps venv, not the system Python: the board build and the watch import trainworld tools that need its packages (h3).
"%MAPS%\venv\Scripts\python.exe" serve.py >> "%LOGDIR%\serve-8800.log" 2>&1

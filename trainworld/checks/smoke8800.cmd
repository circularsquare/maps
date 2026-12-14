@echo off
set MAPS=%~dp0..\..
cd /d %MAPS%
set TW_CORES=4
node trainworld\checks\smoke.mjs http://localhost:8800/trainworld/ > "%MAPS%\artifacts\trainworld\smoke8800-light.log" 2>&1

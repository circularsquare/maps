@echo off
rem 8800 rebuild on a freeze: packs and drives from the freeze named in %2.
rem Run: cmd /c "trainworld\checks\snapbuild-frozen.cmd <hash> <freeze> > <log> 2>&1"
set MAPS=%~dp0..\..
set TW_PACKS=%MAPS%\trainworld\data\frozen\%2\packs
set TW_MARKET_DRIVES=%MAPS%\trainworld\data\frozen\%2\packs\market-drives.bin
call %~dp0snapbuild.cmd %1

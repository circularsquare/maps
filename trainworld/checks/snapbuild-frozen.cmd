@echo off
rem 8800 rebuild on a freeze: packs and drives from the freeze named in %2.
rem Run only by tools/ops/snap8800.py, as snapbuild.cmd.
set MAPS=%~dp0..\..
set TW_PACKS=%MAPS%\trainworld\data\frozen\%2\packs
set TW_MARKET_DRIVES=%MAPS%\trainworld\data\frozen\%2\packs\market-drives.bin
call %~dp0snapbuild.cmd %1

@echo off
rem Rebuild 8800's snapshot at the master commit given as %1 (an explicit hash, never HEAD).
rem Builds into dist-new beside the served dist and swaps at the end (T-2483).
rem Run only by tools/ops/snap8800.py, which claims the cores and deletes the old build afterwards.
rem About 3 minutes when the full WASM for this sim/ is stored, about 15 when it is built here.
set MAPS=%~dp0..\..
git -C %MAPS%\.tw-snap checkout --detach %1 || exit /b 1
rem packs in dist as hard links to data/packs (or to the freeze's, snapbuild-frozen.cmd), not 6 GB of copies
set TW_LINK_PACKS=1
set PATH=%USERPROFILE%\.cargo\bin;%PATH%
cd /d %MAPS%\.tw-snap\trainworld\app || exit /b 1
set SWAP=%MAPS%\trainworld\tools\ops\snap_swap.py
rem snap8800.py's delete of the last build (see below) is normally done; if it still runs this finds the rest and waits
for /d %%d in (dist-trash-*) do rmdir /s /q "%%d"
python "%SWAP%" prepare || exit /b 1
set OUT=dist-new
if exist %OUT% goto swap
node "%~dp0vite-config.mjs" . %OUT% || exit /b 1
rem the two WASM modules at the same time, each with its own Cargo target dir; then what `npm run build` does after wasm
python "%MAPS%\trainworld\tools\snap_wasm.py" --if-light "%MAPS%\.tw-snap-target" "%MAPS%\.tw-snap-target-demand" || exit /b 1
call npx tsc --noEmit || exit /b 1
call npx vite build --outDir %OUT% || exit /b 1
if not exist %OUT%\index.html exit /b 1
rem T-2962: the served build's files stay beside the new ones, so a tab open across this swap can still load its lazy files
if exist dist python "%MAPS%\trainworld\tools\keep_assets.py" carry dist %OUT% || exit /b 1
:swap
python "%SWAP%" swap
if errorlevel 1 exit /b %errorlevel%
rem the old build (7 GB) is renamed out of the way, so the next build cannot trip on it; snap8800.py deletes it after its release,
rem since what starts here ends with the build
if exist dist-old move dist-old dist-trash-%RANDOM% >nul
rem localhost:8800/twwiki/ (T-2854); a failure here leaves the old pages up and the game swapped
python "%MAPS%\trainworld\tools\wiki_build.py" --html
echo swapped

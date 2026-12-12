# Frame rate on 8800 vs live (her 12-11), diagnosis

Her Shanghai save (`artifacts/trainworld/scratch/fps-diag/fetched/shanghai-day8.save`) is save level 90, written by 8800; live (level 41) refuses it, so the live-vs-8800 pair uses the Tokyo stand-in (`perfbench/saves/t3939-standin-13zones.save`, 165 lines, 2411 stations). Headless Chrome 1400x900, 4 pinned cores, Cores on Auto (`demandWorkers=0`), clock at speed 1 after the game is playable, basemap tiles on. Five 3 s phases: still at z13, street pan z15, city pan z12, zoom 11-16, wide pan z10.5. Live = `.tw-trees/t5900` dist (v0.4.7.3); 8800 = `.tw-snap` dist at 127.0.0.1:8800. Script: scratchpad `fpsdiag.mjs` (a copy of tools/fps_bench.mjs with Auto cores, a running clock and a CPU profile); outputs in `artifacts/trainworld/scratch/fps-diag/`.

| Tokyo stand-in | live | 8800 |
|---|---|---|
| all frames: p50 / p95 / longest, ms | 16.7 / 33.5 / 150 | 16.7 / 50.0 / 283 |
| mean fps | 49.6 | 44.5 |
| city pan z12: fps, overlay draw ms | 51.0, 4.3 | 41.7, 10.4 |
| wide pan z10.5: fps, overlay draw ms | 39.8, 6.5 | **20.6, 24.5** |
| train guard, main thread ms in the 15 s sweep | 1266 | **4364** |

Shanghai on 8800 (no live figure possible): p50 16.7, p95 33.5, longest 319 ms, 48.6 fps; wide pan 32 fps with 18.1 ms overlay draw; the train guard takes 3743 ms of the 18 s profile (21% of the main thread).
The master dist on its own port (PACK_LINES off, as a published beta) gives the same: wide pan 21.8 fps, overlay 25.6 ms, guard 4438 ms. So it ships in the beta.

## Cause 1 (most of it): the train guard's place check is quadratic, every frame

`app/src/map/trainGuard.ts:962` `holdForPlaces`, called from `update` (`:872`) every drawn frame. For each train heading to a dead-end place that is "taken", the loop at `:1020-1024` scans every guarded train (`leftFrom` and `drop.has` per pair). Since 06e7b90b2 (11-29, T-3231 one-platform end patch) a place counts as taken as soon as any train is on its way in (`:981`), and the scan lost its early exit (it now always runs to the end to find `behind`). So nearly every train passes the filter and the check is O(trains²) per frame. In the profiles: `holdForPlaces` 415 ms on live, 2919 ms on 8800 (Tokyo); its self time plus `leftFrom` (`:40`, inlined, about 1.3 s) top the 8800 profile on both saves. It grows with trains in view, which is why the wide pan halves.

Fix (about 20 min, plus typecheck and 1 game run): bucket the trains once per frame before the `order` loop, by the place they stand at (`B[x+2]` with `stand[x]`) and by the place they are leaving (`leftFrom(B[x])` with `leaving(x)`), skipping dropped and single-wait trains; the loop at `:1020` then reads only `place`'s two lists. Same `other` and `behind` (an OR and a min), so the same drawing and no figure change (the guard only draws). Invariant: the guard's per-frame cost is linear in trains in view.

## Cause 2 (smaller): the rest of the guard

`update`'s own time is 453 ms on live and 1035 ms on 8800 (Tokyo), about +0.5 ms a frame. No single line stands out in the minified profile; candidates are the following rule's two caps per entry per pass (`holdsBody`/`holdsPlat` -> `occupiedBack`, `:839-867`, 3e09ce056 12-08, T-5801) and `stand`'s `profileS` per train in `holdForPlaces` (`:967`). Leave it until cause 1 is fixed and measured again.

## Also seen, not frame rate

- Network on screen after import: live 7.4 s, 8800 21.1 s, master dist on its own port 18.9 s (Tokyo, one run each, so not PACK_LINES). About 2.6x; not diagnosed here. A lead for T-5270's release run (`perf_bench` firstMap).
- `tools/fps_bench.mjs` blocks every outside host. A v0.4.7.x build loads its basemap style from openfreemap, so its map never finishes loading and the game overlay never draws (0 draws in my first live run). Its old-build comparisons (T-5270-prelim, v0471) measured an empty map. Fix: serve the style locally or allow tiles.openfreemap.org for old builds.

## Block the beta?

Yes by her rule: wide-zoom frame rate is about 2x worse and the guard's main-thread time 3.4x on a real-sized save, so this goes to her now. Cause 1's fix is small and changes no figures, so it can land before the publish; then 1 fps run each side again (Tokyo stand-in, same script) to confirm.

Runs used: 5 headless runs (2 live, 1 master dist, 2 against 8800), about 20 minutes; no benchmarks from the budget table.

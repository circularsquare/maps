VERDICT: simplest

1. Simplest model: extends the existing opt-in recorder ([freezeTrace.ts], [freezeTrace.worker.ts]) and reader ([diag_report.mjs]), reuses `createSourceMapper` ([bench_gate.mjs]) and existing `trains:steady:*` counters ([rendererDraw.ts]), with no second log or UI.
   rule: While the freeze recorder is on (`?diagnostics=1`), every slow frame (50 ms or more) is logged with its scripts and what the player was doing, and each minute records frame-time counts and train-step counts; with the recorder off nothing runs; exceptions: none.

2. edit time ok
   Nothing runs on any edit path or when diagnostics are off. When recording, `PerformanceObserver` fires only on frames >= 50 ms, the rAF loop updates counters/intervals only, and signals are read with `peek()` only when writing a slow-frame or minute event (never per frame).

3. derived state: none
   "What the player was doing" is read live via `peek()` from existing signals/state at event-write time, and the minute bucket is recorder-local telemetry that resets each minute, on hide, or on stop.

4. visible: as asked
   No new UI, buttons, graphs, or player text; the existing opt-in diagnostics strip is unchanged.

5. limits: ok
   No fixed speed/memory stop rule (only asks to report measured time per frame), no penalties/rules/refusals removed or loosened, and no track rules touched.

6. gaps:
   - **8800 hidden source maps (`snapbuild.cmd`, `deploy.py`, `createSourceMapper`):**
     - [snap8800.py] delegates the build to [snapbuild.cmd] (`npx vite build --outDir dist-new`), which is missing from Production files and does not pass `--sourcemap hidden` (unlike [perf_bench.mjs]).
     - `.js.map` files must be moved out of `dist-new/assets/` before `keep_assets.py carry` and `swap` ([snapbuild.cmd]), because [deploy.py] publishes all of `dist/assets/` via [keep_assets.py].
     - The kept source-map folder for the last 3 builds must live **outside** `.tw-snap/trainworld/` (or be gitignored), because [deploy.py] runs `git status --porcelain -- trainworld` inside `.tw-snap` and refuses to publish if untracked folders exist there ([trainworld/.gitignore] only ignores `app/dist/`).
     - `createSourceMapper(distDir).resolveOffset()` ([bench_gate.mjs]) needs **both** `<distDir>/<rel>` (the built `.js`, to map `sourceCharPosition` to line/col) and `<distDir>/<rel>.map`, so archiving only `.js.map` without the matching `.js` files breaks mapping for older builds (and even the current build if `.map` is in another folder). Likewise, plan item 1 ("file name only, no address or query") must keep the `assets/<name>.js` relative path (or `diag_report.mjs` must prepend `assets/`), since `safePath(absDist, rel)` looks under `distDir`.
   - **Demand cache key pollution & missing `main.ts`:** [demandClient.ts] imports [freezeTrace.ts], and `demandKey()` ([vite.config.ts]) hashes every static and dynamic import reachable from `demandClient.ts` (note the warning at [freezeTrace.ts]). Zoom and lines/trains drawn live on `map`/`renderer` in [main.ts] (no `zoom` or `trainsDrawn` signal exists in `game/`). Wire `frameTrace` / a context-reader callback from [main.ts] (add it to Production files), as `setDemandSnapshot` ([freezeTrace.ts]) does, so `freezeTrace.ts` never imports map/UI modules.
   - **Stop-recording teardown & `trains:steady:*` ownership:** Make explicit that clicking **Stop recording** ([freezeTrace.ts]) disconnects the `PerformanceObserver` and cancels the rAF loop. Also clarify how per-minute `trains:steady:*` counts are computed (currently [freezeTrace.worker.ts] only sums `count` messages session-wide, and `trains:steady:*` counts `hide`/`back`/`jump` from [rendererDraw.ts], not clock re-bases).
   - **Unit test doc pointer:** [gates.mjs] requires a new app test's top comment to cite an actual `#` heading. "Freeze diagnostics" ([architecture.md]) is currently a bullet under `### Loading, panics and memory` ([architecture.md]), so either promote it to `#### Freeze diagnostics` or cite `docs/architecture.md "Loading, panics and memory"`.
   - **Allowlist & budget:** `tsc`, `npm run test:ts`, `checks/gates.mjs`, `checks/play.mjs`, and `tools/diag_report.mjs` are all allowed by [worker_allowlist.py]; `tools/ops/snap8800.py` is in `REFUSED_DIRS = ("ops", "aws")` ([worker_allowlist.py]), so the worker can only syntax-check / unit-test a pure helper, not run `snap8800.py`. Note also "Done when" runs two quick game checks (with and without `?diagnostics=1`), vs the 1-run "App logic" row in [CLAUDE.md].

## Goals

- No goal tag in [TASKS.md].
- goals: none further away

## Extra questions

- **Does anything already count frames or read `long-animation-frame`?**
  - **Frame counts:** [overlay.ts] keeps `frames`, `mapFrames`, `drawMs`, and a 120-entry `frameGap` ring (only while `clock.ticking`, [overlay.ts]) for the `?debug=1` HUD and `tw.stats()` ([main.ts], [main.ts]); it counts only drawn overlay frames, not all rAF frames, and does not log to diagnostics. `tw.lagStart()` ([main.ts]) is a `?debug=1` camera-lag probe only.
  - **`long-animation-frame`:** Nothing in `trainworld/app/src/` uses `PerformanceObserver` or reads `long-animation-frame`. Only the benchmark harness [fps_bench.mjs] observes `long-animation-frame` (and [edit_bench.mjs] observes `longtask`).
- **Is the recorder really off (no loop, no observer) for players without `?diagnostics=1`?**
  - Yes: [freezeTrace.ts] returns at line 119 before spawning the worker or registering any timers/listeners unless `?diagnostics=1` is present or `localStorage["tw-freeze-trace"] === "1"` was set by an earlier opt-in (cleared by **Stop recording** or `?diagnostics=0`). Starting the observer and rAF loop only when `recording` is true (and tearing them down on **Stop recording**) keeps them completely off for normal players.
- **Do builds for 8800 (`tools/ops/snap8800.py`) make hidden source maps today?**
  - No. [snap8800.py] runs [snapbuild.cmd] (`call npx vite build --outDir dist-new`) with no `--sourcemap` flag, and [vite.config.ts] sets no `build.sourcemap` option. Only [perf_bench.mjs] passes `--sourcemap hidden`.

CHECK: PASS WITH FIXES

# T-8269: the diagnostics recorder logs slow frames

**Call made mid-build, 12-29 11:55 (orchestrator, to t8269):** The recorder's last look says FIX 2, plus one point on what the game look added (frame-gap events with the page's busy time, stroke and upload totals, card ms). Those additions are wanted: I asked for them, add one line to the plan's calls saying so, and keep them. Two mends: 1) scriptFile() in frameTrace.ts may only turn a name ending in .js or .mjs into assets/<name>; a page address (index.html, trainsworld) becomes empty, so diag_report prints it as inline. 2) frame-gap must not eat the slots of the slow frames in traceRetention.ts (it starts with frame-, so each slow frame now takes two of the 3000): give it its own cap there, or whatever is simplest. Extend the frame test for both, then typecheck, that test and gates. No game run. Someone waits for this one, so report as soon as it is green, in three lines.

Anita, 12-29: "idk when it feels choppy. but its jst on big saves. maybe i could just play normally and we could record everything?"

## Calls of 12-29 (orchestrator, after notes/T-8269-check.md; they win over the text below)

1. **Step 7 is dropped.** 8800's build tools stay as they are: extra files there could be published with the game. When a file comes in, that commit is built apart with `--sourcemap hidden`, as perf_bench does. So `diag_report.mjs --dist <folder>` matches a script by its name without the hash when the hash differs, says so in one line, and refuses if two files fit.
2. A script's file is kept as `assets/<name>.js`, without address or query.
3. `freezeTrace.ts` imports nothing from the map or the panels (demandClient.ts reaches it, and its imports are part of the trips' cache key). `main.ts` hands in one function that returns what the player was doing, the way `setDemandSnapshot` is handed in. `frameTrace.ts` is started from `main.ts` only while recording.
4. Stop recording disconnects the observer and cancels the loop.
5. Step 4: the worker already sums `trains:steady:*` for the session. The minute's event carries how much each of hide, back and jump grew in that minute. They are the drawn trains' own corrections; clock re-bases are not in them.
6. The unit test's comment cites a real heading: make "Freeze diagnostics" a `####` heading in architecture.md.
7. Two short game checks, with and without the flag, are approved.
8. Keep frame-gap events with page busy time, stroke and upload totals and graphics card time in milliseconds, with their own retention allowance.

**Rule.** While the freeze recorder is on (`?diagnostics=1`), every slow frame is kept with what ran in it and what the player was doing, and every minute of play has a count of its frames. With the recorder off nothing runs: no observer, no frame loop. Exceptions: none.

**Simplest model.** The recorder that exists (`game/freezeTrace.ts` on the page, `workers/freezeTrace.worker.ts` for the log) gets one more source. No second log, no upload, no new button: she plays, then Download diagnostics as today.

## Do

1. **Slow frames.** When recording, a `PerformanceObserver` for `long-animation-frame` (Chrome 123 and later; feature-checked, others skip it). For each entry of 50 ms or more: duration, blocking time, time in script, in style and layout, and the five longest scripts, each with its duration, invoker, invoker type, file name, function name and character position. The position is what a source map needs, so keep it exactly; file name only, no address or query.
2. **Uneven frames.** One `requestAnimationFrame` loop, only while recording and the page is visible, comparing frame times. It keeps counts for the running minute, no event per frame: frames, over 25 ms, over 33, over 50, over 100, the worst, and the display's usual interval (the median). A minute is posted as one event. Frames after the page was hidden don't count.
3. **What the player was doing.** Each slow frame and each minute carries: game speed and paused or not, zoom to one decimal, map moving or still, the armed tool, the open panel or tab, the demand view, calculating or not, loading card up or not, lines and trains drawn. Read from the signals that exist, with `peek()`, at the moment the event is written, never per frame. No names, no places.
4. **Train steps.** Per minute: how often the clock re-based or jumped, from the "Steady" counters the recorder already gets (`trains:steady:*`).
5. **Its own share of the log** in the worker's `CAPS`: `frame: 3000`, oldest out first. Nothing else is pushed out, and `PREVIOUS_EVENTS` keeps its size for the others with 1,500 frames of its own, so a reload doesn't lose the evening.
6. **Reader.** `tools/diag_report.mjs` gets a section "FRAMES": minutes ranked by slow frames with what was going on, then the script positions ranked by total ms and by count, split by doing (moving, still, calculating, tool armed). With `--dist <folder>` it names positions through the hidden source maps with `createSourceMapper` of `tools/bench_gate.mjs`; without it, it prints file and position.
7. **Source maps for 8800.** `tools/ops/snap8800.py` keeps each build's hidden source maps beside the build, out of what 8800 serves, for the last three builds. If the build makes none today, find how `perfbench/dist` builds do and use the same option.

**Cost while recording:** the frame loop adds a subtraction and three comparisons a frame. State the measured time per frame in the report.

**Not here:** sending anything, a recorder for all players, a graph in the game, GPU timings.

**Tests.** One unit test on the pure parts: a list of frame times gives the right counts, hidden time left out; the log's share drops the oldest. A save's or the game's figures don't change.

**Player text:** none. The recorder's own strip keeps its words.

**Done when:** typecheck, app tests, gates; one game run with `?diagnostics=1` on the typical save with a deliberate 120 ms block from the console, which shows in the export with its script and in `diag_report.mjs`; a run without the flag shows no observer and no loop; docs (architecture.md "Freeze diagnostics", code-map.md) say it. Changelog: none.

## Production files

- `trainworld/app/src/game/freezeTrace.ts`
- `trainworld/app/src/game/frameTrace.ts` (new)
- `trainworld/app/src/workers/freezeTrace.worker.ts`
- `trainworld/tools/diag_report.mjs`
- `trainworld/app/src/main.ts`
- `trainworld/docs/architecture.md`
- `trainworld/docs/code-map.md`

# T-6320 plan: time the players' stop clicks (edit_bench burst mode and a step split)

Written 12-12 against master 51c4c7f72 (edit_bench.mjs last changed 12-10). Read only: nothing was built or run, except a
log grep for the biggest lines the bench has picked. Tooling change during the freeze: her 12-12 "yes new mode in edit
benchmark fine". Leads, her 12-12: big connected networks (more stops reachable), lines with hundreds of stops.

## Simplest model and invariant
- **Invariant: every millisecond from a stop click's press to its line path drawn belongs to exactly one named step,
  measured in order on that same click, and the bench clicks as players do: clock running, the next click not waiting
  for the last.**
- Why today's rows can't see 10-20 s: `play#sample` waits for quiet (1 s with no edit-path event) before each press and
  the game is paused. So each stop click is timed alone, after the previous click's rows, network, marker reads
  (`markerTiers`, `loopTiers`, `linePlatforms`), its dry second click (`clickPath`, stopMarkers.ts#activate ->
  `hoverStop`), demand's snapshot (500 ms debounce) and the trips and boarding that follow have all finished. Those are
  exactly what a player's next click waits behind.
- Nothing new is needed in the game. The data is already stamped: an edit's answer carries `queued`, `behind:<task>`
  (every worker message is lapped by name, clock.worker.ts:217 `msgLap`, plus `tick`, `boarding steps`, `demand's
  snapshot`), `forced:<follow-up>` and `apply` (clockState.ts#waitedFor, clock.worker.ts#handleEdit), in dist builds too.
  The page side is stamped by `INSTALL`. The bench lacks only (a) clicks fired at a player's pace and (b) one function
  that turns the stamps into the step split. Both are bench code.
- Simpler, ruled out: a player's diagnostics (step 0 below reads them first) don't time the worker queue; `--steps` as it
  is prints one raw JSON per sample, with no split, no shares and no burst; the click run fires timed clicks, but for
  stations (its firing helper is reused, below).

## The mode (all in trainworld/tools/edit_bench.mjs)
1. **`splitOf(edit, answerMs)`**, one owner of the split, used by the single stop rows under `--steps` and by every burst
   click. Milestones from the press, telescoping so the steps add to the whole exactly:
   page before send (press -> post) | worker queue (`queued`, itemised into each `forced:*` and `behind:*` name and an
   unnamed rest) | apply (`apply`) | rows out (rows state in, minus the three before) | rows taken and drawn (rows frame)
   | network wait (net state in) | network take (`takeMs`) | drawn (`setNetwork` + draw, the line path frame). Panel
   wait = to the rows frame; whole = to the line path frame. Read clockFollowUp.ts#takeForced first: if `forced:*`
   ran inside the `queued` window, it is a part of that window, not added again. A click whose milestones are missing or
   out of order is counted as "unordered" and left out of the shares (count printed).
   `editsOf` gains `rowsIn` (first `arrive` state with rows after the post). Page long tasks overlapping the click are
   summed beside the split as a cross-check, not a step.
2. **Burst (`--only` must name `burst`; never in the default set, so no other run gets longer).** After the single
   stop rows, the clock is started as a player starts it (`tw.clock.setRunning(true)`, game/clock.ts#setRunning, at the
   save's speed). Two lines: the save's longest rail line (`C.line`) and its shortest running rail line with at least 6
   stops whose stops are all reachable in the long line's markers (same connected network; none: noted, skipped). For each
   line and each gap, 400 ms (her "quick clicks") and 1500 ms (past the snapshot's 500 ms debounce, so trips calculate
   between clicks):
   - open the line, Edit stops, wait for `tools.stops.line`; pick its 4 middle consecutive stops; camera on them, zoom
     14 stepping down by 0.5 (to 11) until all four are on the map; settle once.
   - 8 clicks on a fixed clock: the four stops (removed), then the same four (added back). Each click: pointer moved onto
     the station 150 ms before its press (its hover asks `clickPath` as a player's pointer does), then pressed and
     released, none awaiting the page (the click run's CDP firing, moved into one helper `fireClicks(page, pts, gapMs,
     leadMs)` used by both).
   - wait for quiet (up to 120 s, 2 s still), press Stop editing, time it to the `finalizeLineCrossovers` network drawn
     (the "Saving stops" wait of report 1796881829), wait for quiet. If the line's stops differ from before, note it.
   - per click: the op and station (a press that sends no edit notes `STOP_WHY` as the single rows do), its split.
3. **Printed and kept.** Per burst: line name, stops, stations reachable / all stations (from `tools.stops.tiers`, read
   once, outside timing), and a table of each step's median ms and share of the whole (summed ms over summed whole, so
   shares add to 100%), the 3 biggest queue items by name the same way. Ledger rows (one value per click):
   `stop burst 0.4 s, long line: panel rows` / `: line path`, the same for 1.5 s and the short line, and
   `stop burst: leave Edit stops, network`. Every click's record goes to `artifacts/trainworld/editbench/splits/<run>.json`.
4. **`PLACES` prints the top 3 rail lines' stop counts and the station count**, so `--only none --final-wait 1
   --no-ledger` tells which save has a long line for the price of a load.
5. **`--dist <folder>`**: serves a production build with checks/static-serve.mjs#serveStatic, as perf_bench does; the
   build name is its `perf-build.json` label and commit (`--build` still wins); the tree's WASM snap is skipped.

## Readers (git grep 12-12; owner: edit_bench.mjs, the only writer)
| What | Readers |
|---|---|
| click firing (moves into `fireClicks`) | edit_bench.mjs:715 `fire`, :716 the click run |
| `editsOf` record (+`rowsIn`) | edit_bench.mjs:238 `stepDetail`, :404 `since`, :420 `--steps` print |
| `stepDetail` (feeds `splitOf`) | edit_bench.mjs:238 |
| `PLACES` result | edit_bench.mjs:400-401, :571-577, :615, :691, :747 |
| ledger rows (new action names) | edit_bench.mjs:846 `linesOf`, :854 `compare`, :879 `--show`, :974-979 baseline; tools/aws/userdata/bench.sh:118 (copies the file); board/build.py:355 (agent names only) |
| new flags `--dist`, `--only burst` | tools/worker_allowlist.py:68 `_BENCH_WORD`, :71 `BENCH_DENY` (an absolute path with no spaces or `..` passes); tools/ops/bench_hold.ps1:24 `-Run`; tools/aws/userdata/bench.sh:91 (uses `--url`, unchanged) |
| in-page names read | `tw.clock.setRunning` (game/clock.ts:125), `tw.tools.stops` `tiers`/`pick`/`marks`/`line` (as `STOP_WHY` at :339), `tw.client` post/arrive/takeStateNow (`INSTALL`) |
| how to read the bench | notes/T-4139.md; tools/checks_index.py:119 and checks/INDEX.md:8 list its actions |

## Deletes
- The click run's inline `fire` (edit_bench.mjs:715-716), replaced by `fireClicks`.
- Nothing else; `--calculating` stays (a burst also runs in that pass when both are asked).

## What the player will see
Nothing. Bench only, no game code, no strings, no changelog item.

## Edit time
No game code changes. In the bench, the reachable count and the line picks read the page once per burst, outside the
timed window. No scan inside a loop over stops, pairs or lines; no cache skipped.

## Derived state
None.

## Production files
- trainworld/tools/edit_bench.mjs#INSTALL#editsOf#stepDetail#splitOf#PLACES#fireClicks#play#main (and its header
  comment: the burst and `--dist`)
- trainworld/notes/T-4139.md (a "Stop burst and the split" section: what each step is, how to read shares)

## Done command and check (builder: Astra; benchmark runs are the orchestrator's)
- `node trainworld/checks/gates.mjs --change tooling`.
- One short check run, under the core hold, on the tree's own Vite, NYC:
  `powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Run "node trainworld/tools/edit_bench.mjs --save nyc --only stop,burst --steps --runs 1 --no-ledger"`
- Stop rule, all in that run: every burst press sends a `toggleStop` and gets a line path (32 of 32); every ordered
  click's steps sum to its whole (print "split sums n/n"); the single stop rows still have samples and the tree's diff
  against master's baseline prints them. A press with no edit: stop and report its `STOP_WHY`, don't hunt.
- No unit test (a tool, checked by its run). Fixture: the real NYC save; no built scene.

## The measuring (orchestrator; a Sonnet bench builder runs steps 2-4, never the orchestrator's session)
0. Read both reports in full (`venv\Scripts\python.exe trainworld/tools/ops/feedback.py 1796822222`, then 1796881829):
   build, save size, any diagnostics (`node trainworld/tools/diag_report.mjs <file>`). 5 min.
1. Astra builds the mode (above).
2. **Long-line probe.** Known biggest rail lines from bench logs: NYC line 2, 49 stops; Belgrade Zemun-Nis, 58; Tokyo
   Tokaido Yokohama, 42. No held save is known to have a line of hundreds of stops. Probe with the `--only none` load on
   perfbench/saves/asianita-day568.save (stress test, only the print), boblovespi-nyc-day489.save, and her Korea community
   save (Downloads, listed under "Her saves" in docs/test-scenes.md). A line of 100+ stops (her "hundreds"): add that save
   to step 4, master only. None: `Ask Anita:` for a player's save with a line of hundreds of stops (1796822222's has
   1,777 stations, 154 routes); meanwhile long minus short line on the same save gives ms per stop.
3. `node trainworld/tools/perf_bench.mjs build master --label t6320-master` (claims its own cores, about 5-9 min);
   v0472 is already at artifacts/trainworld/perfbench/dist/v0472 (v0.4.7.2, what the reports were labelled).
4. Two runs, back to back on the same held cores (absolute paths, no spaces):
   `bench_hold.ps1 -Cores 4 -Run "node trainworld/tools/edit_bench.mjs --dist <maps>/artifacts/trainworld/perfbench/dist/<build> --save nyc,<maps>/artifacts/trainworld/perfbench/saves/t3939-standin-13zones.save,<maps>/artifacts/trainworld/perfbench/saves/belgrade-df9whrkk-r1.save --only stop,burst --steps --runs 3 --label t6320-<build>"`
   for `<build>` = t6320-master, then v0472. About 40-45 min each (Belgrade's trips take 10-14 min to go final). Both
   builds as dists, so the page side compares like with like. Only if the network wait is the biggest step: one more
   master run on that save on Vite, `--steps`, for the worker's own state laps (DEV builds only).
5. **The report** (notes/T-6320.md; to her in seconds and percent). Per save and build: single stop click, each burst
   (gap, line) and leaving Edit stops: whole wait median and p90 (panel, line path); each step in ms and as % of the
   whole click; the 3 biggest queue items by name, ms and %; page long tasks; line stops and stations reachable; long
   minus short per stop; master against v0472 per row as % with seconds; and which fix owns the biggest share and could
   take how much: T-6321 (panel edits rows first), T-6322 (bounded slot search), the survey's fix E (hold demand's
   snapshot while Edit stops is open: her call) or a new task, as "about X% off, Y of Z s". If no burst on a held save
   comes near 10 s, say the players' wait is not reproduced and what is missing.

## Estimate
- Build: about 50-65 min of one agent (Astra), from T-4542's Double up price (52 + 13 min) and T-4267's click-run
  measuring (52 min); its check run about 10 min of that.
- Measuring: about 2 h of wall time for the bench builder (probe 10-15 min, master dist 5-9 min, two runs 80-90 min),
  then about 20 min for the report.

VERDICT: simplest

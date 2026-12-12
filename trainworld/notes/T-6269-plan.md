# T-6269 plan: which gap first, and the probe that names S3's cause

Written 12-12 against master 6b5affd51, read only (no builds, cargo or benchmarks). Sources: notes/T-6269-diagnosis.md,
the bench6269b rows (artifacts/trainworld/scratch/bench6269b/t6269_steps.json), app/src/workers/clockMain.ts at master and
at v0.4.7.2 (1270443ae; copy in artifacts/trainworld/scratch/plan-t6269/), git logs of the state build since the merge base
6692949a3 (same folder, log-clock.txt, log-net.txt). **Verdict: the cause of S3's growth can't be named from code. This
plan is the probe and stops there; the fix gets its own plan from the probe's table.**

## Which gap first

bench6269b, means of 2 runs (drawn = first map):

| | v0.4.7.2 | beta, old save | beta, re-saved |
|---|---:|---:|---:|
| NYC drawn | 7.20 s | 14.65 s | 9.37 s |
| NYC S3 (loaded to state) | 4.68 s | 5.31 s | 6.97 s |
| Tokyo drawn | 6.40 s | 19.62 s | 8.42 s |
| Tokyo S3 | 2.78 s | 4.63 s | 5.47 s |

- **(a) An old save's one-time conversion:** 5.3 of 14.6 s on NYC (36% of that first wait), 11.2 of 19.6 s on Tokyo
  (57%). Paid once per 0.4 save; Anita 12-12: "3 minute conversion is good". Master has already cut the mend since
  beta96ab (3fa679012 about 40% less, 2add5208d about a third less, 7a0076304 settles only the mended lines), so (a) is
  smaller now than measured.
- **(b) Every load of a current save: S3.** Re-saved S3 is 2.29 s over v0.4.7.2 on NYC (24% of the 9.4 s first map) and
  2.69 s on Tokyo (32% of 8.4 s). It is the whole every-load gap: the other spans are equal or faster (re-saved first map
  is +2.17 s NYC, +2.02 s Tokyo). Meeting the task's 20% needs about 0.73 s off S3 on each.
- **(b) first:** every player pays it on every load, and (a) is one-time and accepted. The task's goal should be read on
  re-saved saves (the bench's old saves measure the conversion); the orchestrator may rewrite its Context and Goal so.

## What S3 is

The span from the page hearing `loaded` to hearing `state`. In the clock worker, `restart` (clockMain.ts#restart) posts
`loaded`, then `sendState` -> `stateSteps`: `buildState` (the rows), `networkSteps` (the renderer's buffers), `netForPost`,
`postState`'s first-post branch (every row into `posted`, then one whole post). Then the page: structured clone of the
whole first state, and dispatch on a main thread that may be busy. The page's own `arrive` only defers a big state to
the next paint (clockClient.ts#arrive), so the bench's mark is set before the page takes it.

**New in the first state since v0.4.7.2** (from the two `buildState`s and the logs; each is whole-network on a first build):
- `railLists`: `rail_polylines()` of every piece, `railsByPiece`, `mercOf` and `localOf` of every rail and lead (T-5473
  ed40cbb54, T-5837 f95109a1f).
- `lineLists`: `line_polylines()` of every line, `linesById`, `lineRailsOf` (T-5854 5d3cfa18e, T-5853, T-5852 rows).
- `patchOutside` before the rows (T-4534, T-4363); `flat_loads_in` per period slot, `inactive_crossings_info`,
  `guard_platforms`, `station_stop_joins`, `station_islands`, `move_plan_rows`, `keptStops`.
- In `networkSteps`: edges drawn on the sim's rails (`edgeRails`), lines drawn from the sim's rows, the bands' corridors
  (`besideSamples` plus `steadyBeside` over every edge, T-6079 ca6ab7895), line slots from strokes (`ribbonSlots`, T-6077
  631342e6e), return-only and pattern legs as ribbons (T-4814 2628ee0bf), platforms from the sim's walks (T-5770
  ed932b35b), the `edgeLines` index over rows' branch pieces.
- Bigger line rows (`runRows`, windows, stretches) in the first post's clone.

**Why code can't pick one:**
- Nine whole-network additions, none measured on a first build. The clock's laps that would split them (`cs.timing`:
  s*, n.*, b.*, w.*, bw.*) are filled on every build, but the first state's post carries none, and a dist build none at
  all (clockPost.ts#postState: `timing` is DEV-only and not on the first-post branch).
- Re-saved S3 is slower than the old save's on the same build (+1.66 s NYC, +0.84 s Tokyo), with the same network at that
  point. Code can't say which of these it is:
  - **H1, contention:** on a re-saved load the demand packs open during S3. On an old save they finished during its 8-14 s
    S1. Under the 4-core hold that is page + 3 demand workers + clock.
  - **H2, cold sim caches** that the conversion leaves warm (e.g. `kept_now` behind `guard_platforms`).
  - **H3, a different network** after the export round trip.
  - H1 would mean part of (b) is T-6260's (demand doing more at open), not the clock's.
- On v0.4.7.2 and on the beta's old-save loads, S1+S2+S3 matches the clock thread's CPU in the release bench
  (diagnosis table: 6.3-6.6 s and 13.7-14.1 s). So there S3 is clock work, not waiting.

## The probe (one Sonnet builder, tree `bench6269c`, nothing lands)

Scripts only in `artifacts/trainworld/scratch/bench6269c/`; no file in app/, sim/, checks/ or tools/ changes.

**Part A, browser, both builds in one held run.** Copy bench6269b/t6269_steps.mjs; set `TREE` to the own tree and `OUT`
to the own scratch. Changes:
1. For the first `state` message, also log `m.state.ms`. That is `[buildState ms, networkSteps ms]`, posted by both
   builds' dists (set before `postState`: master clockMain.ts:923, v0.4.7.2 :803; type protocolState.ts:645). The row's
   spans gain `rows`, `buffers` and `rest` = S3 - rows - buffers. Rest is `netForPost`, the first post, the clone and
   the page's dispatch.
2. Write the re-saved bytes to `OUT/resaved-<save>.save` (Part B reads them).
3. Two arms per save, each with ABBA order over 2 runs: v0472 on the original save against head on the re-saved one.
   - The first arm is as today.
   - The second adds `&trips=off` to both URLs (T-3851, in both builds: game/loading.ts `tripsOff`), so no demand
     starts. With trips off the ready wait drops its demand conditions: wait for `window.tw?.world?.value`, then the
     same 1.5 s.
4. Keep the head old-save run that makes the export, with its `ms`. Set beside the re-saved runs, its rows and buffers
   say H2/H3 (the clock's work differs) or H1 (only rest differs).

**Part B, Node laps, master only.** `t6269_laps.mjs`, modelled on checks/t4153-net.mjs (its header through `load()`:
`loadApp` line, the `postMessage` stub, `initSim`, the anchor at the network's median). Differences:
- `postCfg.patchMode` stays at its default, with no band check and no self tests.
- It loads `resaved-<save>.save`, and the original save as a second case. Then `forget(true)`, `syncFrame()`, one
  `sendState()` timed whole.
- It prints `cs.timing` as JSON (it holds every s*, n.*, b.*, w.*, bw.* lap plus `state`, `buffers`, `post`).
- Two fresh processes per case. Needs the tree's WASM (`agent_cargo.py wasm`).

**Report:** one table per save, the mean of 2 runs.
- Rows: v0472, head re-saved and head old save, each with trips on and off.
- Columns: S3, rows, buffers, rest, drawn.
- Then Part B's laps of over 100 ms for each case, largest first.
- Flag NOISY where a cell's two runs differ by more than the v0472-to-head gap in that cell.

## What the probe decides (the next plan's shape)
Compare master re-saved with v0472 in the same run, using the task's 20% as the line:
- **Trips off closes the gap** (re-saved first map within 20% of v0472's with trips off, not with trips on): the clock is
  not the cause. Demand's start competes with the first state. Hand to T-6260, or to a plan that orders demand's pack
  opening after the first state; the clock's S3 work is left alone.
- **`buffers` carries the gap:** Part B's largest n.*/b.* lap names the pass. Likely `lines.bands` (corridors, T-6079),
  `lines.slots` (T-6077) or `edges.loop` on rails. The fix plan states its invariant there. A pass already incremental for
  edits (corridors, slots) may only need its first build to stop redoing work per pair.
- **`rows` carries the gap:** Part B's s* laps. `sEdges` holds `rail_polylines` and the rails' unit conversions,
  `sLineRails` holds `line_polylines`. A Rust-side cost shows as a lap that is mostly the WASM call.
- **`rest` carries the gap:** the first post's clone or a busy page. The next probe is a Chrome trace of the page across
  S3, not a code change.
- **H2/H3 confirmed** (the head's old-save rows+buffers under the re-saved ones): name the cache or the difference in
  network size from Part B's counts (`nEdges`, `nLines`, `w.*`) before planning.

## Invariant, model, deletes, readers
- **Simplest model:** not chosen yet; it depends on which of the four rows above the probe lands in. The probe's own
  rule: no number is added to the game, and every figure comes from code both builds already run.
- `## Deletes` none: the scripts stay in the builder's scratch folder (named in its report), nothing in checks/.
- **Readers of what the probe reads:** `ClockState.ms`, set at clockMain.ts:923 (`stateSteps`) and :828 (`sendRows`),
  typed at protocolState.ts:645. The probe only reads it from the posted message; nothing is written.
- **Edit time:** none. **Derived state:** none. **Production files:** none.

## What the player will see
Nothing from the probe. The fix it leads to should make a saved NYC or Tokyo game's map appear about 2 s sooner on every
load (from about 9.4 to about 7.2 s on NYC). A 0.4 save's one-time conversion stays as it is for now.

## Stop rule
- **Probe:** one held run of Part A and two Node runs per case of Part B, then report. No reruns unless a row failed. If
  a row fails twice, report the error, not a workaround.
- **The later fix:** in one bench run of this script, master's re-saved first map is within 20% of v0472's on both NYC
  and Tokyo (the task's goal), with trips on.

## Done commands (each checked with worker_allowlist.py --tree bench6269c: gemini and claude allowed)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`
- `powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Run "node C:/Users/anita/projects/maps/artifacts/trainworld/scratch/bench6269c/t6269_steps.mjs artifacts/trainworld/perfbench/dist/v0472 artifacts/trainworld/perfbench/dist/beta96ab --saves nyc,tokyo --runs 2"`
- `node C:/Users/anita/projects/maps/artifacts/trainworld/scratch/bench6269c/t6269_laps.mjs nyc` (and `tokyo`)
- **Known refusals from bench6269b:** `mkdir -p` (make the folder with the Write tool) and a `> log` redirect (run without it).

## Dist and overlap
- beta96ab is kept so the rows compare with bench6269b.
- Commits since 96ab62b68 that touch the state build change edits (24375d488, 58412bf43, 68a50d54c) or the conversion
  (7a0076304, 3fa679012, 2add5208d), not a first build's passes. Part B runs master as it is.
- T-6282 (return fill) and T-6260 (trips) are untouched. If Part A lands in the "trips off" row, T-6260 owns the rest.

## Estimate and builder
- About 45 minutes of one agent: script edits 10, the held Part A run about 20 (bench6269b's 12 loads took about 15;
  this is 16 loads plus 2 exports), the tree's WASM and Part B about 10, report 5.
- **Builder: Sonnet.** There is a script to copy, the brief answers each case, and a table checks it. Budget row:
  measurement only, 1 held bench run.

VERDICT: simplest (for a probe: one logged field and one URL flag on an existing script, plus a Node copy of an existing
harness; no game code). The fix's simplest model waits on its result.

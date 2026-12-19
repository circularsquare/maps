# T-7082 plan: trains and lines follow the partner platform's real track

**Call made mid-build, 12-18 23:56 (orchestrator, to t7082):** Review findings: artifacts/trainworld/claude-reviews/t7082-code.md (VERDICT PASS). Fix findings 2 and 5; for finding 1, run agent_cargo.py test --full and report it. Also fold in T-7089 (P1, CONFIRMED by the same review, line 5 there): in Network::end_turn the throat_scissors / throat_branch tracks must pass the same built-only check as the platform piece, so a blueprint crossover never gives a running line 2-platform turning or spreading; use the existing shared built check, not a new copy, and add one test (a terminal whose only scissors is blueprint turns on one platform). Then the full suite, gates, and report with Fate covering T-7082 and T-7089. A failing test whose expected result would change comes back to me first.

**Call made mid-build, 12-19 00:17 (orchestrator, answering t7082's question 1):** (A). A terminal spreads onto the partner platform only when both partner ways really join the runs; a partner train that can't rejoin can't use that platform (same principle as T-7089's built-only check). end_turn returns no alt when either way fails to join. Change only the setup of t6973/t7006 so both runs use the scissors pair, keeping every assert. Say in the report how many spreading ends change on the real saves (you said 0 failed; give the count before and after). Question: "In full suite, 1088 passed and 2 fan tests failed their unused-leg assert (crossover_tests.rs t6973_scissors_past_a_fan_turn_on_both_platforms and t7006_scissors_on_the_outer_tracks_past_a_fan); mend_tests.rs:1278 and real saves (NYC/Tallinn/Leeds: 4 spreading ends, 0 failed) all pass. Cause: in both 2-to-4 fan tests, stub slot 0 fans into both trunk slots 0 and 1. One run uses the scissors pair (1/2 in t6973, 0/3 in t7006), while the other run takes the other fanned track of stub slot 0 (slot 0 in t6973, slot 1 in t7006), so the unused scissors leg (piece 4) lands on a trunk slot that the oth"

**Call made mid-build, 12-19 01:10 (orchestrator, to t7082):** Orchestrator 0: the close check refused landing over one leftover: the debug eprintln of t6973 r0/r1/end0 in the shared test helper w_e_line (crossover_tests.rs about lines 133-135), added after review. Remove it and any other temporary prints you added, run agent_cargo.py check and agent_cargo.py test for t6973, t7006, t5462 and t7089, then report Fate: done. Change nothing else. Details: artifacts/trainworld/review/close-check-T-7082-2026-12-19.md.

Opus planner, 12-18, read only, nothing run. Written against master 12bb3aebc, from notes/T-7082-diagnosis.md and her
23:08 answers: "yes please get rid of it. if worker sees anything else that seems fake please mention it." and "yes of
course a lines color should be drawn along the crossover." Paths are under `trainworld/` unless they start otherwise.
Revised after the plan check (notes/T-7082-check.md); how each finding was folded is at the end.

## Three tasks, one per landing
1. **T-7082 [P2] {L:map-look} {goal:L4} Partner platform ways come from the sim** (sim, Gemini Neon, about 100 min)
   - Context: at a Terminal where trains turn on both platforms, the map makes up a 50 m crossover for a train on the
     other platform (her 12-18 Middleton screenshot, line 19). The sim already picks that platform (`EndAlt`) but never
     says which track such a train runs. notes/T-7082-plan.md landing 1.
   - Goal: for every Terminal end that turns on both platforms, the sim sends the partner train's way in and way out as
     points, and each turning end's throat length.
2. **New [P2] {L:map-look} {goal:L4} {after:T-7082} Trains on the other platform follow the real track** (app, Gemini
   Neon, about 90 min)
   - Context: the train shader, picking and the train guard draw a train on the other platform with a made-up 50 m
     swerve (`acrossAt`, `TURNBACK_M`). T-7082 sends the real ways. Takes over T-7055's bay and row maths.
     notes/T-7082-plan.md landing 2.
   - Goal: a train on the other platform is drawn, clicked and followed along the track it runs; `acrossAt` and
     `TURNBACK_M` are gone.
3. **New [P2] {L:map-look} {goal:L3} {after:tdraw} A line's colour runs along the crossovers its trains use** (app,
   Gemini Neon, about 50 min)
   - Context: close in, a double's pair stroke opens its middle, so a crossover folded into it (T-7021) shows bare grey.
     Her 12-18: "yes of course a lines color should be drawn along the crossover." notes/T-7082-plan.md landing 3.
   - Goal: once a pair parts, a used crossover is drawn in its line's colour; zoomed out the double looks as now.

T-7055 then shrinks to `arriveS` in one copy and the phase maths (its Context and Goal rewritten to that).

## Simplest model and invariant
- **Invariant (R37, already a row): a train on the partner platform is drawn along the partner way the sim works out,
  and a line is drawn in its colour along every crossover its trains use.**
- **Store once.** `Network::end_turn` already decides the partner platform (`EndAlt`: alt slot, scissors `legs`,
  `branch`). It also fixes, once, the two ways an end's partner trains run: **way in** (leaves the arriving run's path at
  a node, ends at the stop on the alt track) and **way out** (starts at the stop on the alt track, joins the next run's
  path at a node). Built from `branch` and `legs` only, no new search. Kept as fixed arrays plus a length on `EndAlt`,
  so `EndAlt` stays `Copy`. Middleton (her save, line id 18, east end): way out 169 t0, 170 t0, joining at node 212 on
  171 t0; way in 171 t1, leg 176, 169 t0.
- **The ways travel with the run rows.** `line_run_rows` appends, per turning end, its throat and, for a spreading end,
  each way's points: the way's own rail at a fixed fine step (no bend tables needed), spread over the run's own
  distance from its end to the join node, so the join lands on the run's point there. The app keeps them in
  `RunRows.alt`, read and refreshed exactly where `runRows` already are (stateRowsParts.ts `heavy`). No new cache, no
  line-table region: every reader of the line table stays as it is.
- **The train reads them from one small texture.** `NetworkBuffers.altWays` (local units, per line 4 slots: run r x
  start or end) becomes `u_alt`. A trip with place OTHER at an end takes its point from the slot inside the slot's
  window and from its row outside it, the switch `rowAt` already makes for T-4816 run-on ends. Lane, band and level
  values still come from its row at the same distance (`L`, `carD`), with side 0 on the slot, as `u_fill` and `u_stretch`
  already do. `acrossAt` and `TURNBACK_M` go.
- **Throat** (one number per turning end): metres from the run's last stop back to the outermost node where any path of
  that end (the next run's start, way in, way out) leaves or joins the arriving run. It replaces the 50 m in the guard's
  hold point and in `CLEAR_M`.
- **Crossover colour.** T-7021 folds a crossover single into its host's pair stroke (`stroke_groups`, the
  `crossover_between` branch), right zoomed out. Close in the pair's middle is see-through, so the crossover shows grey.
  Fix: a crossover member of a pair is also drawn on its own rail, faded in by the same factor that opens the pair's
  middle (one owner of that factor). Unused crossovers stay grey: alt rows now come from the two ways, so only
  crossovers trains take are rows at all.
- **Why nothing simpler:** a sideways shift of the run's samples (what `acrossAt` does) can't draw Middleton: the run is
  on crossover 172 while the partner train is on 170 t0, two different curves. An app-only "skip the swerve where the
  row crosses in the throat" repairs one guess with another.

## Track rules (0 added, 0 removed, 0 rewritten)
- **R37** ("trains, lines and track only along the sim's per-track paths") is the rule the made-up crossover breaks. Code
  column gains `net/turn_end.rs` `end_turn` and `wasm/runrows.rs` `line_run_rows`.
- **R38** ("each track draws at its true offset") is the only sane reading for a used crossover once a pair parts; no
  wording change. Its code column's `bandConstants.ts acrossAt` is a different function and stays.
- **E19** stays as T-7025's re-plan rewrites it (one wide stroke down the middle, zoomed out); still true.
- Goals: serves L4 and L3. No refusal or rollback added; no goal made less true. L4 stays untrue in one place this plan
  doesn't touch: a train overhanging a row end with no tail runs straight on (`lineAtX`), held by T-6477.

## Landing 1 (sim, T-7082)
- **net/turn_end.rs:** `AltWay` (fixed array of `PathEntry`, `WALK_LEGS + 2` long, plus len). `EndAlt` gains `way_in`,
  `way_out`. `end_turn` builds them after `throat_scissors` / `throat_branch`: way out walks `branch` outward on the alt
  slots, joining the departing path where it continues on the same track, else stepping onto it over a `legs` leg;
  way in is the same against the arriving path, reversed. Branch ends (no legs) join at the shared single track. A
  spreading end whose way doesn't join is a bug: debug assert, and the real-saves test counts them (expect 0).
- **wasm/runrows.rs `line_run_rows`:** after run 1's rows, per run end: throat, then a way count and each way's
  `[run, end, s0, s1, n, (x, y) * n]` (plane coordinates, as `run_samples`). Sampling a way reuses `RunSampler`'s
  rail code over a path list (refactor, no copy).
- **wasm/crossovers.rs `alt_ends_in`:** Steps A and C (whole branch on alt slots; both legs not on a run) become the
  two ways' entries not on either run. Step B (half platform past a through stop) stays.
- **app/src/map/runRows.ts** `RunRows.throat`, `RunRows.alt`, `runRowsOf`; **clockPatchLines.test.ts** mocks gain the tail.
- **Tests (what each must show):**
  - crossover_tests.rs `t5462_terminal_overlapping_x_scissors` (the Middleton shape: X at a double Terminal, run
    crossing in the throat): way out is alt track then straight on to the departing row; way in takes the unused leg;
    both join their run's point within 0.5 m (`JOIN_M`).
  - passloop_tests.rs at :406 (branch end): both ways end on the shared single track.
  - runrows_tests.rs :23-25 reads past the new tail: it reads throat and ways, then asserts the end.
  - Existing asserts "alt rows must include unused leg" (crossover_tests.rs:628, :784; mend_tests.rs:1278) keep their
    expected values. If one fails, stop and ask (an expected result).
  - mend_tests.rs `t5531_real_saves_hold_invariants`: prints spreading ends and ways that fail to join (expect 0).
- **Done:** `agent_cargo.py test`, the real-saves run with `--ignored --nocapture`, `npm run check`, `agent_cargo.py
  wasm` then `node trainworld/checks/boot-smoke.mjs --city nyc`, `gates.mjs --change feature`. Budget: Trip figures, sim
  (no `--full`: routes and capacity untouched).

## Landing 2 (app)
- **network.ts** (where the network buffers are built from lines): `altWays` and `endThroat` from each line's
  `runRows`, in local units. **networkTypes.ts** `NetworkBuffers.altWays`, `endThroat`; **protocolState.ts** and
  **clockPost.ts** `SAME_FIELDS` carry them.
- **terminalBays.ts:** one TS owner, `trainRowAt`, with its GLSL exported beside it (the ACROSS_GLSL pattern): for a
  point of a trip, its place (run-on row, alt slot or own row) from its bay codes. `bayP` and `endClear` move under the
  same export. `TerminalEnd.throat`; `CLEAR_M`'s 50 m becomes the end's throat. Delete `acrossAt`, `TURNBACK_M`.
- **rendererShaders.ts TRAIN_VS, PROBE_VS:** `rowAt` and `acrossAt` give way to `trainRowAt`; `shiftAt` loses `across`;
  on a slot the point comes from `u_alt`, side 0, lane and level from `L` at `carD`. **rendererTrains.ts** writes
  `u_alt` whole when `altWays` changes; **renderer.ts** `trainU` and rendererTrains.ts `probeU` list `u_alt`.
- **networkEval.ts** `tripAt`, `pointAt`: the same `trainRowAt` (picking and the follow camera).
- **trainGuard.ts** hold point: `TURNBACK_M` becomes `endThroat`.
- **Parity test:** `trainRowAt` TS against PROBE_VS for an OTHER start, an OTHER end and a run-on end (T-7055's ask).
- **Game run:** her Leeds save at Middleton z17.8 (copy artifacts/trainworld/scratch/d7082/middleton-z178.png): the
  leaving train goes straight out on the top track, the arriving one takes leg 176.
- **DECISIONS.md:** the lie (a trip keeps its run's timetable stretched over its way, a few metres over 100-300 m).
- **Done:** typecheck, the parity test, one boot-smoke, the one game run, `gates.mjs --change fix`. Budget: App logic.

## Landing 3 (app, after tdraw)
- **railPolylines.ts:** `pairCrossovers(lr)`, the one test for "crossover member of a LINE_PAIR stroke" (today inline
  in `planOf` `xoPairs`, networkLines.ts:1163-1167). `drawnRows` is unchanged, so lineToolAhead.ts:79's hover preview is
  untouched.
- **networkLines.ts** `planOf`, `rowStrokes` draw those rows on their own rail, parted only; the stroke shader's
  pair-middle factor (rendererShaders.ts STROKE_VS, as tdraw leaves it) scales their alpha. They share their pair's
  ribbon slot (`drawnOff`).
- **Sweep:** z14-18 every 0.2 at Edward St, Lady Lane (notes/T-7021.md spots) and Middleton, master against tree, one
  run. Stop if any frame at z14-16.4 differs from master outside the crossovers (T-7021's bulge back). Close in, the
  crossover is line coloured.
- **Done:** `npm run check`, the sweep, `gates.mjs --change fix`. Budget: UI (one sweep in place of one screenshot).

## Readers, from a search
| What | Readers | Owner |
|---|---|---|
| `acrossAt` (bays) | rendererShaders.ts:1554, :1657-1658; terminalBays.ts:460; networkEval.ts:12, :321 | deleted |
| `TURNBACK_M` | terminalBays.ts:14, :217; rendererShaders.ts:16, :1560, :1564; trainGuard.ts:37, :1190 | deleted |
| `rowAt` | rendererShaders.ts:1544, :1616, :1641-1642; TS twin networkEval.ts:325-332 | terminalBays.ts `trainRowAt` |
| `terminal_alt_ends` / `alt_ends_in` | polylines.rs:977; platpic.rs:533; platforms.rs:311; crossover_tests.rs:170, :180, :231, :240, :250, :622, :693, :702, :710, :782; mend_tests.rs:1274; passloop_tests.rs:400, :406, :419; plats_tests.rs:20 | net/turn_end.rs `end_turn` |
| `line_run_rows` format | runRows.ts `runRowsOf`; clockMain.ts:230; clockPatchLines.ts:66; stateRowsParts.ts:671; clockPatchLines.test.ts:104; runrows_tests.rs:23-25 | wasm/runrows.rs |
| `NetworkBuffers` new fields | network.ts (build); clockPost.ts:148 `SAME_FIELDS`; protocolState.ts; rendererTrains.ts (`u_alt`); trainGuard.ts; networkEval.ts | network.ts |
| `xoPairs` / `drawnOff` | networkLines.ts:1163-1188; ribbonSlots.ts (`drawnOff`) | railPolylines.ts `pairCrossovers` |
| line table | unchanged: no alt region, so trainGuard.ts:269-275, trainSound.ts:252, :390, trafficBands.ts:227-238, trainSlots.ts:127 `rowKey`, rendererTrains.ts:35-56, :162 read it as now | clockMain.ts `tablesForRuns` |

## Deletes
- terminalBays.ts `acrossAt`, `TURNBACK_M`, the private `smooth`; TRAIN_VS `acrossAt` and `shiftAt`'s `across` argument.
- crossovers.rs `alt_ends_in` Steps A and C (replaced by the ways).
- The inline `xoPairs` test in `planOf` (moves to `pairCrossovers`).
- docs/ui-map "Single-lead crossovers": the stale `lineLeads`/`leadLane` names (gone since T-5473).

## What the player will see
At a Terminal where trains use both platforms, a train leaving the other platform goes straight out along its own
track and takes only the crossover it really uses; arriving trains take the real crossover into the other platform. No
swerve at the platform end. Close in, a line's colour runs along the crossovers its trains use; crossovers no train uses
stay grey. Zoomed out the double looks as it does now. A train waiting for a busy Terminal stops short of the real
throat, so it stands a little further back or closer in than before where the throat isn't 50 m long. One changelog
item per app landing (map, `--fix`).

## Not asked for
- Not built: should a crossover a line passes but none of its trains use (the far leg of a scissors where the line
  never turns) show the line's colour? I'd say no; it stays grey.

## For the worker briefs: other guesses standing in for what the sim knows (her 23:08 ask)
Each worker lists in its report any more it finds. Seen while planning, not fixed here:
- networkEval.ts and TRAIN_VS `lineAtX`: past a row's end with no tail, a train runs on straight for up to 20 m
  (T-6477 holds it). Alt slots, which have no tails, get the same fallback at through Terminals.
- terminalBays.ts `CLEAR_S = 60`: a place frees 60 s after its train leaves when its next trip is unknown.
- trainGuard.ts:1190 and the old `acrossAt`: `2 * half + 5`, a platform taken as at least a train plus 5 m.

## Edit time and derived state
- **Edit time ok.** Ways are built per turning end at service build (at most `WALK_LEGS` = 16 steps), only for lines
  whose service is rebuilt; their points ride in `line_run_rows`, read only for lines the track model names changed.
  `u_alt` is rewritten whole only when `altWays` changes (a few hundred points per spreading line). No line-table
  growth, so the train guard's incremental patch gate (trainGuard.ts:269-275) and every row-key reader are untouched.
- **Derived state: none new.** The ways are stored on `EndAlt` and rebuilt with the service; the app holds them only in
  `RunRows`, refreshed with it. `altWays` and `endThroat` are built from `runRows` with the rest of the buffers.

## Production files
- Landing 1: trainworld/sim/src/track/net/turn_end.rs#AltWay#EndAlt#end_turn;
  trainworld/sim/src/track/wasm/runrows.rs#line_run_rows; trainworld/sim/src/track/wasm/service.rs#RunSampler#run_sampler;
  trainworld/sim/src/track/wasm/crossovers.rs#alt_ends_in;
  trainworld/sim/src/track/wasm/crossover_tests.rs#t5462_terminal_overlapping_x_scissors;
  trainworld/sim/src/track/wasm/passloop_tests.rs#*; trainworld/sim/src/track/wasm/runrows_tests.rs#*;
  trainworld/sim/src/track/wasm/mend_tests.rs#t5531_real_saves_hold_invariants;
  trainworld/app/src/map/runRows.ts#RunRows#runRowsOf; trainworld/app/src/workers/clockPatchLines.test.ts#*;
  trainworld/docs/track-rules.md (R37 code column).
- Landing 2: trainworld/app/src/map/terminalBays.ts#TURNBACK_M#CLEAR_M#acrossAt#bayP#endClear#TerminalEnd#terminalEnds#assignBays#trainRowAt;
  trainworld/app/src/map/rendererShaders.ts#TRAIN_VS#PROBE_VS; trainworld/app/src/map/networkEval.ts#tripAt#pointAt;
  trainworld/app/src/map/trainGuard.ts#*; trainworld/app/src/map/rendererTrains.ts#*; trainworld/app/src/map/renderer.ts#*;
  trainworld/app/src/map/network.ts#*; trainworld/app/src/map/networkTypes.ts#NetworkBuffers;
  trainworld/app/src/workers/protocolState.ts#*; trainworld/app/src/workers/clockPost.ts#SAME_FIELDS;
  trainworld/DECISIONS.md; trainworld/docs/ui-map.md.
- Landing 3: trainworld/app/src/workers/railPolylines.ts#pairCrossovers; trainworld/app/src/map/networkLines.ts#planOf#rowStrokes;
  trainworld/app/src/map/rendererShaders.ts#STROKE_VS; trainworld/app/src/map/ribbonSlots.ts#*.

## Estimate
- T-5852 (sim rows, +292 lines) planned 80-90 min; T-6201 (TRAIN_VS sides, +273/-404) 37 min of Astra plus reruns;
  T-7021 (+371/-119). Landing 1 about 300 lines: **100 min**. Landing 2 about 200 added, 150 removed (smaller than
  before the check: no line-table region): **90 min**. Landing 3 about 80 lines plus the sweep: **50 min**.

## Plan check findings (notes/T-7082-check.md), as folded
- **Simplification (read lane and level from `L`, `carD`):** taken. No per-sample copies.
- **2, the train guard's line count gate:** solved by storing the ways in `RunRows` and a texture of their own instead
  of an alt region in the line table; the gate, `trainSound`, `trafficBands` and the row-key readers see no new rows.
- **3, the `altDrawn` cache and the splice paths:** rejected the cache. The ways ride in `line_run_rows`, refreshed with
  `runRows`, so there is no second copy for `spliceRun0`/`spliceBack` to miss.
- **5, gaps:** runrows_tests.rs added to landing 1. The row-key, `trafficBands`, `trainSound` and guard readers no
  longer change (no line-table region). `u_alt` registered in renderer.ts and `probeU`. `endThroat` plumbing names
  network.ts, protocolState.ts and clockPost.ts `SAME_FIELDS`. Landing 3 leaves `drawnRows` alone (lineToolAhead.ts),
  and its Done line names `npm run check` and `gates.mjs --change fix`.
- **6, L4 gap:** named under Track rules (held by T-6477).

VERDICT: simplest

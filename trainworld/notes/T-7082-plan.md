# T-7082 plan: trains and lines follow the partner platform's real track

Opus planner, 12-18, read only, nothing run. Written against master 12bb3aebc, from notes/T-7082-diagnosis.md and her
23:08 answers: "yes please get rid of it. if worker sees anything else that seems fake please mention it." and "yes of
course a lines color should be drawn along the crossover." Paths are under `trainworld/` unless they start otherwise.

## Simplest model and invariant
- **Invariant (R37, already a row): a train on the partner platform is drawn along the partner way the sim works out,
  and a line is drawn in its colour along every crossover its trains use.**
- **Store once.** `Network::end_turn` already decides the partner platform (`EndAlt`: alt slot, scissors `legs`,
  `branch`). It also fixes, once, the two ways an end's partner trains run: **way in** (leaves the arriving run's path at
  a node, ends at the stop on the alt track) and **way out** (starts at the stop on the alt track, joins the next run's
  path at a node). Built from `branch` and `legs` only, no new search. Kept as fixed arrays plus a length on `EndAlt`,
  so `EndAlt` stays `Copy`. Middleton (her save, line id 18, east end): way out 169 t0, 170 t0, joining at node 212 on
  171 t0; way in 171 t1, leg 176, 169 t0.
- **The train reads them as samples.** Per line, 4 alt slots (run r x its start or end) in the line table. A slot is the
  window of the row its trip is drawn along (run 0's row, or the return run's own row) from the run's end to the join
  node, its points on the way's own rail (side 0), stretched to the row's length over that window. A trip with place
  OTHER at an end is drawn on that slot inside the window and on its row outside it, the same switch `rowAt` already
  makes for T-4816 run-on ends. `acrossAt` and `TURNBACK_M` go.
- **One throat number per turning end** replaces the 50 m guess in the train guard and the bay clearance: metres from
  the run's last stop back to the outermost node where any path of that end (the next run's start, way in, way out)
  leaves or joins the arriving run. Sent by `line_run_rows`.
- **Crossover colour.** T-7021 folds a crossover single into its host's pair stroke (`stroke_groups`, the
  `crossover_between` branch), right zoomed out. Once the pair has parted close in, its middle is see-through and the
  crossover shows bare grey. Fix: a crossover member of a pair is also drawn on its own rail, faded in by the same factor
  that opens the pair's middle (one owner of that factor). Zoomed out nothing changes (no T-7021 bulge); close in the
  line's colour runs along the crossover. Unused crossovers stay grey: alt rows now come from the two ways (below), so
  only crossovers trains take are rows at all.
- **Why nothing simpler:** a sideways shift of the run's samples (what `acrossAt` does) can't draw Middleton: the run is
  on crossover 172 while the partner train is on 170 t0, two different curves. An app-only "skip the swerve where the
  row crosses in the throat" repairs one guess with another. Sending the ways as `line_run_rows` rows (the diagnosis's
  wording) gives the app pieces, not points; trains draw from sim samples (`run_samples`), so the ways go out as samples.

## Track rules (0 added, 0 removed, 0 rewritten)
- **R37** ("trains, lines and track only along the sim's per-track paths") is the rule the made-up crossover breaks. Code
  column gains `net/turn_end.rs` `end_turn` and `wasm/service.rs` `alt_samples`.
- **R38** ("each track draws at its true offset") is the only sane reading for a used crossover once a pair parts; no
  wording change. Its code column's `bandConstants.ts acrossAt` is a different function and stays.
- **E19** stays as T-7025's re-plan rewrites it (one wide stroke down the middle, zoomed out); still true.
- Goals: serves L4 and L3. No refusal or rollback added; no goal made less true.

## Landings (three, all under T-7082; each under 150 min)
1. **Sim: the partner ways, their samples, the throat** (Gemini Neon, about 100 min). Includes the `runRowsOf` reader of
   the new `line_run_rows` tail, so the format and its reader land together.
2. **App: trains follow the ways; acrossAt and TURNBACK_M deleted** {after: 1} (Gemini Neon, about 100 min). Folds
   T-7055's overlap (below).
3. **App: line colour along used crossovers once a pair parts** {after: tdraw lands} (Gemini Neon, about 50 min). It
   edits the stroke code tdraw rewrites (STROKE_VS, `networkLines.ts` `planOf`); it does not depend on 1-2.

## Changes, landing 1 (sim)
- **net/turn_end.rs:** `AltWay` (fixed array of `PathEntry`, `WALK_LEGS + 2` long, plus len). `EndAlt` gains `way_in`,
  `way_out`. `end_turn` builds them after `throat_scissors` / `throat_branch`: way out walks `branch` outward on the alt
  slots, joining the departing path where it continues on the same track, else stepping onto it over a `legs` leg;
  way in is the same against the arriving path, reversed. Branch ends (no legs) join at the shared single track. A
  spreading end with no way that joins is a bug: debug assert, and the real-saves test below counts them (expect 0).
- **wasm/service.rs:** `alt_samples(line, run, end, step, tol)`, same layout as `run_samples` plus the window start on
  the row: points on the way's own rail, side 0, stretched so the join lands on the row's own point there. Sampling a
  way reuses `RunSampler`'s rail code over a path list (refactor, no copy).
- **wasm/runrows.rs `line_run_rows`:** append `throat0, throat1` after run 1's rows (0 where the run doesn't turn).
- **wasm/crossovers.rs `alt_ends_in`:** Steps A and C (whole branch on alt slots; both legs not on a run) become the
  two ways' entries not on either run. Step B (half platform past a through stop) stays.
- **app/src/map/runRows.ts** `RunRows.throat`, `runRowsOf`; **app/src/workers/clockPatchLines.test.ts** mocks gain the tail.
- **Tests (what each must show):**
  - crossover_tests.rs `t5462_terminal_overlapping_x_scissors` (the Middleton shape: X at a double Terminal, run
    crossing in the throat): way out is alt track then straight on to the departing row; way in takes the unused leg;
    both join their row within 0.5 m (`JOIN_M`).
  - passloop_tests.rs at :406 (branch end): both ways end on the shared single track.
  - Existing asserts "alt rows must include unused leg" (crossover_tests.rs:628, :784; mend_tests.rs:1278) keep their
    expected values. If one fails, stop and ask (an expected result).
  - mend_tests.rs `t5531_real_saves_hold_invariants`: prints spreading ends and ways that fail to join (expect 0).
- **Done:** `agent_cargo.py test`, the real-saves run with `--ignored --nocapture`, `npm run check`, `agent_cargo.py
  wasm` then `node trainworld/checks/boot-smoke.mjs --city nyc`, `gates.mjs --change feature`. Budget: Trip figures, sim
  (no `--full`: service routes and capacity untouched).

## Changes, landing 2 (app)
- **clockMain.ts** `tablesForRuns`, `layRuns`: an alt region after the back region (4 rows per line, count 0 where
  none; the back region is always laid when the alt region is, so `backBaseOf` stays right). `altDrawn` keeps each
  line's slots, read whole when the line's samples are read again, dropped in `dropDrawnLine`.
- **terminalBays.ts:** one TS owner, `trainRowAt`, with its GLSL exported beside it (the ACROSS_GLSL pattern): for a
  point of a trip, the row and distance (run-on row, alt slot or its own row) from its bay codes. `TerminalEnd.throat`
  from `RunRows.throat`; `CLEAR_M`'s 50 m becomes the end's throat. Delete `acrossAt`, `TURNBACK_M`.
- **rendererShaders.ts TRAIN_VS:** `rowAt` and `acrossAt` give way to the exported `trainRowAt`; `shiftAt` loses its
  `across` factor; an alt slot is read with side 0 (as an own row). New uniform `u_alt_base` (rendererDraw.ts).
- **networkEval.ts** `tripAt`, `pointAt`: the same `trainRowAt` (picking and the follow camera); `altBaseOf` beside
  `backBaseOf`.
- **trainGuard.ts** hold point: `TURNBACK_M` becomes the end's throat (new `NetworkBuffers.endThroat`, 2 per line,
  networkTypes.ts, filled where the clock worker builds the buffers).
- **Per-sample tables** for alt samples copy their row's value at the same distance: trainSlots.ts `sampleRows`,
  `slottedLineTable`, `bendRows`; rendererTrains.ts `curveTable` and the lane, stretch, fill and level tables;
  networkLines.ts sample tables (`sampleSide` :1383-1387 and kin). Readers that list rows as lines must skip the alt
  region: networkEval.ts `strokeSpans`, demandLayers.ts :222, :370, trainCull.ts :133, checks/t4153-net.mjs :779.
- **T-7055 fold:** this landing writes the row choice and `bayP`/`endClear` once in TS with exported GLSL, and adds a
  parity test (`trainRowAt` TS vs PROBE_VS) for an OTHER start, an OTHER end and a run-on end. T-7055 keeps the rest:
  `arriveS` in one copy and the phase maths.
- **Test:** `app/src/map/curvedTerminus.test.ts` pattern for the TS side (an OTHER trip's points at the stand, in the
  throat and past the join lie on the way, then on the row). One game run on her Leeds save at Middleton z17.8 (copy
  artifacts/trainworld/scratch/d7082/middleton-z178.png): the leaving train goes straight out on the top track.
- **Done:** typecheck, the parity test, one boot-smoke, the one game run, `gates.mjs --change fix`. Budget: App logic.

## Changes, landing 3 (app, after tdraw)
- **railPolylines.ts:** `pairCrossovers(lr)`, the one test for "crossover member of a LINE_PAIR stroke" (today inline
  in `planOf` `xoPairs`, networkLines.ts:1163-1167). `drawnRows` adds those rows, marked parted only.
- **networkLines.ts** `planOf`, `rowStrokes`; the stroke shader's pair-middle factor (rendererShaders.ts STROKE_VS, as
  tdraw leaves it) also scales a parted-only row's alpha. Ribbon slots: the row shares its pair's slot (`drawnOff`).
- **Test:** sweep z14-18 every 0.2 at Edward St, Lady Lane (notes/T-7021.md spots) and Middleton, master against tree.
  Stop if any frame at z14-16.4 differs from master outside the crossovers (T-7021's bulge back). Close in, the
  crossover is line coloured.

## Readers, from a search
| What | Readers | Owner |
|---|---|---|
| `acrossAt` (bays) | rendererShaders.ts:1554, :1657-1658; terminalBays.ts:460; networkEval.ts:12, :321 | deleted |
| `TURNBACK_M` | terminalBays.ts:14, :217; rendererShaders.ts:16, :1560, :1564; trainGuard.ts:37, :1190 | deleted |
| `rowAt` | rendererShaders.ts:1544, :1616, :1641-1642; TS twin networkEval.ts:325-332 | terminalBays.ts `trainRowAt` |
| `terminal_alt_ends` / `alt_ends_in` | polylines.rs:977; platpic.rs:533; platforms.rs:311; crossover_tests.rs:170, :180, :231, :240, :250, :622, :693, :702, :710, :782; mend_tests.rs:1274; passloop_tests.rs:400, :406, :419; plats_tests.rs:20 | net/turn_end.rs `end_turn` |
| `line_run_rows` format | runRows.ts `runRowsOf`; clockMain.ts:230; clockPatchLines.ts:66; stateRowsParts.ts:671; clockPatchLines.test.ts:104 | wasm/runrows.rs |
| `run_samples` | clockMain.ts:87; edit_fuzz.rs:524; ferry_tests.rs:391, :394; t4116_tests.rs:16-21, :80 | wasm/service.rs |
| line table back region | `backBaseOf` callers: demandLayers.ts:222, :370; rendererDraw.ts:1361; rendererTrains.ts:120, :151; trainCull.ts:133; t4153-net.mjs:779; `backSlotOf`: networkLines.ts:1398, networkMarks.ts:483, trainSound.ts:268 | clockMain.ts `tablesForRuns` |
| `xoPairs` / `drawnOff` | networkLines.ts:1163-1188; ribbonSlots.ts (`drawnOff`) | railPolylines.ts `pairCrossovers` |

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
item (map, `--fix`).

## Not asked for
- None of these are built:
  - Should a crossover a line passes but none of its trains use (the far leg of a scissors on a line that never turns
    there) show the line's colour? I'd say no; it stays grey.

## For the worker brief: other guesses standing in for what the sim knows (her 23:08 ask)
Each worker lists in its report any more it finds. Seen while planning, not fixed here:
- networkEval.ts `lineAtX` / TRAIN_VS `lineAtX`: past a row's end with no tail, the train runs on straight for up to
  20 m. Alt slots get this fallback too (no tails), only at through Terminals where a train overhangs.
- terminalBays.ts `CLEAR_S = 60`: a place frees 60 s after its train leaves when its next trip is unknown.
- trainGuard.ts:1190 and the old `acrossAt`: `2 * half + 5`, a platform taken as at least a train plus 5 m.
- Timing on a way: the trip keeps its run's timetable stretched over the way (a few metres over 100-300 m). That is a
  lie a player can't see; landing 2 records it in DECISIONS.md.

## Edit time and derived state
- **Edit time ok.** Ways are built per turning end at service build (at most `WALK_LEGS` steps), only for lines whose
  service is rebuilt. Alt samples are a few hundred metres per spreading line. No whole-world scan, no skipped cache.
  The line table grows 16 floats per line, only when some line spreads.
- **Derived state:** `altDrawn` in clockMain.ts, kept with the line's run samples and dropped with them
  (`dropDrawnLine`); nothing else. Ways live on `EndAlt`, rebuilt with the service.

## Production files
- Landing 1: trainworld/sim/src/track/net/turn_end.rs#AltWay#EndAlt#end_turn;
  trainworld/sim/src/track/wasm/service.rs#alt_samples#run_samples#run_sampler#RunSampler;
  trainworld/sim/src/track/wasm/runrows.rs#line_run_rows; trainworld/sim/src/track/wasm/crossovers.rs#alt_ends_in;
  trainworld/sim/src/track/wasm/crossover_tests.rs#t5462_terminal_overlapping_x_scissors;
  trainworld/sim/src/track/wasm/passloop_tests.rs#*; trainworld/sim/src/track/wasm/mend_tests.rs#t5531_real_saves_hold_invariants;
  trainworld/app/src/map/runRows.ts#RunRows#runRowsOf; trainworld/app/src/workers/clockPatchLines.test.ts#*;
  trainworld/docs/track-rules.md (R37 code column).
- Landing 2: trainworld/app/src/map/terminalBays.ts#TURNBACK_M#CLEAR_M#acrossAt#TerminalEnd#terminalEnds#assignBays#trainRowAt;
  trainworld/app/src/map/rendererShaders.ts#TRAIN_VS#PROBE_VS; trainworld/app/src/map/networkEval.ts#tripAt#pointAt#altBaseOf#strokeSpans;
  trainworld/app/src/map/trainGuard.ts#*; trainworld/app/src/workers/clockMain.ts#tablesForRuns#layRuns#dropDrawnLine;
  trainworld/app/src/map/trainSlots.ts#sampleRows#slottedLineTable#bendRows; trainworld/app/src/map/rendererTrains.ts#curveTable;
  trainworld/app/src/map/rendererDraw.ts#*; trainworld/app/src/map/networkTypes.ts#NetworkBuffers;
  trainworld/app/src/map/networkLines.ts (sample tables); trainworld/app/src/map/demandLayers.ts; trainworld/app/src/map/trainCull.ts;
  trainworld/checks/t4153-net.mjs; trainworld/DECISIONS.md; trainworld/docs/ui-map.md.
- Landing 3: trainworld/app/src/workers/railPolylines.ts#drawnRows#pairCrossovers; trainworld/app/src/map/networkLines.ts#planOf#rowStrokes;
  trainworld/app/src/map/rendererShaders.ts#STROKE_VS; trainworld/app/src/map/ribbonSlots.ts.

## Estimate
- T-5852 (sim rows, +292 lines) planned 80-90 min; T-6201 (TRAIN_VS sides, +273/-404) 37 min of Astra plus reruns;
  T-7021 (+371/-119). Landing 1 about 300 lines: **100 min**. Landing 2 about 250 added, 150 removed: **100 min**.
  Landing 3 about 80 lines plus the sweep: **50 min**.

VERDICT: simplest

# T-6364 plan: a line's colour stays on its rails where a loop's two tracks close into single track

Task: TASKS.md T-6364 [P1] {L:track-drawing}. Repeat: notes/repeats.md "Drawn line routes have gaps / are not continuous"
(T-5349, T-5833). Her save: `C:\Users\anita\Downloads\trainsworld-niigata-day-1.save`. Triage: notes/playtest-2026-12-12-evening.md.
Rule rows: track-rules E19 (a line over a double is one stroke on its middle), R37 (lines drawn only along the sim's paths), R38.

## Why T-5349 and T-5833 didn't reach this case

- **The gap is not between rows.** A planner probe on her save (WASM `line_polylines`, scratch script, not kept): line 0 has 31
  E19 pair stroke rows (`LINE_STROKE | LINE_PAIR`); 24 of their ends sit on the end of a one-track row of the line (pieces
  75/74, 75/70, 77/76, 77/69, 68/67, 62/61, 59/58, 56/55 ...). Their two member rows' rails are 5.07 plane units (4 m) apart at
  the station end and **0.00 m apart at the node** where the single starts, with no lead-moved ends. The sim's rows join exactly.
- **The gap is in how one stroke's halves are drawn.** networkLines.ts `rowStrokes` draws every pair row with its lane fixed
  at 255 (`q.flags & LINE_PAIR ? 255 : 0`), and the shader parts a lane-255 stroke into two halves 2 m either side of its
  middle along its whole length (rendererShaders.ts `lv * lane_off`). Where the rails close to 0 m, the halves still stand
  2 m out and end in round caps beside the single's end: her picture. The track itself narrows correctly because
  networkEdges.ts `railPoints`/`pairLane` give the track stroke a lane per point from its two rails' real gap.
- **T-5349** (closed 12-08) fixed the app's old emission (`planPath`, `backPath`, `recordEmitted`, its guarantee pass) and checked
  it with `checks/t5349-line-continuity.mjs`. T-5473 stage 5b (ed40cbb54) and T-5854 (12-09) deleted that code and that check
  when the map began drawing straight from the sim's rows. Both checked raw segment ends, never the shader's lane parting.
- **T-5833** (12-08) was sim-side: both spines sent and joined, which I5 checks. I5 (`i5Breaks` in railPolylines.ts,
  `i5_breaks` in polylines_tests.rs) reads routed rows only. It leaves out the stroke rows T-6004 added on 12-10, after both
  fixes, and those are what the map draws on a plain double. T-6004-check.md item 4 already flagged the fixed 4 m split.
- **Nothing checks what is drawn.** `checks/t5262-line-jumps.mjs` builds its state without `lineRails`, so it tests the
  pre-T-5854 path. It also pairs strokes with path entries by emission order, which stroke rows break. It is unindexed and dead.

## Simplest model and invariant

**Invariant: at every point of a drawn row, the line's colour lies on the rails its rows run on.** So rows the sim joins also
join on screen, at every zoom. The sim already owns the middle of a pair (`sample_mid`, from both rails at each chainage). It
now also sends, per point, how far apart those two rails are. The app draws that and invents no parting of its own.
**Paired with an app check over the strokes actually built**, posted on the dev/8800 invariants pill and run as a standing
check on real saves, so the next shape that breaks this fails loudly instead of reaching her.

Why nothing simpler works:
- **Narrowing the lane only at ends flagged as merges** patches this shape. It misses tapers inside a row and spread ends.
- **App recomputes the lane from the two member rows (`pairLane`)** would be a second owner of geometry the sim has in hand. It
  also needs equal point counts, which differ wherever one rail tapers and the other doesn't.
- **One polyline per run** (the brief's example): a run's rail is one half of a shared E19 stroke. A per-run polyline either
  draws shared stretches twice, against E19, or rebuilds T-6004/T-6077's stroke and slot model, which is several landings.
  It would still need the per-point parting at zoom-in. The rows already join; joining them again fixes nothing here.

## What the player will see

Zoomed in, at each end of a passing loop, and anywhere a double's two tracks close together, a line's colour follows both
tracks into the single track and joins it. No gap, no round ends beside the track. Zoomed out, the line's band narrows there
with the track instead of ending wide. At the middle zooms where lines sharing track sit side by side, the colour may still
step up to 2 m at those ends (a fraction of a pixel there; step 2 measures it). Nothing else changes, and there is no new
control. On 8800 and dev builds, any remaining break between drawn rows shows on the invariants pill. Changelog: one `--fix`
item (track drawing).

## Changes

1. **Sim, `wasm/polylines.rs`:** line rows' points gain a fourth number, `LINE_PT_STRIDE = 4`: x, y, height, and lane. Lane is
   the rails' gap over `TRACK_PITCH_M` (params.rs), in plane units over `k_at`, clamped 0-1, the same share the app's
   `pairLane` computes. `sample_mid` returns it per point from the `p`, `q` it already has. Routed rows and one-rail stroke
   rows send 0. Rail, stand and platform buffers keep `PT_STRIDE = 3`. `polyline_strides` sends five numbers, and the
   `line_polylines` doc comment names the new column.
2. **App, `workers/railPolylines.ts`:** `checkStrides` and `packed` take the line point stride. `lineEntryRows`, `linesById` and
   `i5Breaks`'s `ends`/`distTo` read 4-number points. `lineRailsOf` hands `local` x, y, height triples and puts the lane, as
   0-255 bytes, on `DrawnLineRow.lane`: one number where constant, else a Uint8Array, reversed with the points for dir 1.
   `protocolState.ts` `DrawnLineRow` gains `lane`.
3. **App, `map/networkLines.ts` `rowStrokes`:**
   - `draw` passes `q.lane` instead of the constant.
   - `trackShiftOf` stays on every row, pair rows included (check fix 1). `lineBands` measures every line's slot from the
     piece's centre line, so a pair row left unshifted would sit off its neighbours' ribbon wherever its rails' middle isn't
     the centre line. That is a second rule mid-piece. Its cost: the planner probe found her loops are asymmetric. At the 24
     merge ends the pair's middle is 2.5 plane units (2 m) from the loop piece's centre-line end, so `centreOff` is 2 m there,
     not 0, and the banded look pulls those ends 2 m off the single. Step 2 records that count, and step 3's no-rise rule
     covers it. If the banded breaks at pair ends are visible (report the px at the zoom where bands are fully on), they get
     their own task: measure the shift from the piece's drawn middle rather than per row kind. They are not fixed here.
   - `LineEntry` gains `rowSegs`: per routed row, the first and end segment of the stroke span that draws it, its own or its
     stroke row's. It is filled beside `rowStroke`, and `pieceStrokes` leaves it empty.
4. **App, new `map/drawnJoins.ts` `drawnJoinBreaks(rails, entries)`:** for consecutive routed rows of one chain (same line, run
   and branch, entry + 1, as `i5Breaks` chains them):
   - It takes each row's drawn end: the end of its `rowSegs` span nearer its own sim end point. It evaluates that end as the
     shader draws it (the shader's lane and band formulas, as the deleted t5262 `evalStrokeEnd`/`joinJumpM` did), in two looks.
   - **Parted look** (zoomed in: lanes parted, bands off): the end is the half (middle ± lane × `HALF_GAP_M`) nearest the row's
     own sim end point.
   - **Banded look** (bands on, one stroke): the end is the point moved by its metres shift along the normal averaged at the
     joint, and the slot (line widths) must match to the Int16 step.
   - **Orientation (check fix 2):** a routed row drawn by a stroke row whose lead runs the other way (run 1 on run 0's stroke)
     has its segment's left normal and its `band` / `band_m` signs reversed against the chain's travel. So each end's normal is
     oriented to the `p -> q` travel, and its slot and metres shift are negated when its span runs against it, before
     averaging normals or comparing slots. Unoriented normals cancel (`nA + nB ≈ 0`), and raw slots false-fail on sign.
   - A break is two ends more than `I5_JOIN_M` apart, reported as
     `{ inv: "I5", line, node: null, detail: "drawn ... m apart (parted|banded), pieces a -> b" }`. `node` is null because
     `DrawnLineRow` carries no node ids (protocolState.ts:490).
5. **App, runtime:** `clockInvariants.ts` `checkDrawn` also runs `drawnJoinBreaks` over the clock worker's last build.
   `clockMain.ts` exports the drawn rows (`lineRailsDrawn`) and the network cache's line entries, beside `keptLineRails`.
   Guard (check fix 3): it runs only when `keptLineRails(model)` is not null, and per line only where `entry.rails === lr.key`.
   That way a cached entry is never paired with newer rows.
6. **Standing check, `checks/drawn-joins.mjs`:** replaces t5262-line-jumps.mjs and keeps its save loader and `buildNet`, now
   passing `render.lineRails` through `linesById` and `lineRailsOf`, as clockMain does. It runs `drawnJoinBreaks` on each save
   given, prints counts per save and look, and exits 1 on any break. In checks/INDEX.md its row replaces t5262's (INDEX.md:218),
   for a bug that happened 4+ times.
7. **Docs:**
   - track-rules.md: E19 gets "its two halves on the two rails as they part and close", with the new test and check in its
     tests column. R37's code list gains `drawnJoins.ts`.
   - notes/T-5473-s5a.md: the line point layout.
   - docs/test-scenes.md "Her saves": a row for the Niigata copy.
   - notes/repeats.md: the cause, under the T-6364 line.

## Deletes

- networkLines.ts `rowStrokes`: the constant `LINE_PAIR ? 255 : 0` lane, and the `LINE_PAIR` import if nothing else uses it.
- `checks/t5262-line-jumps.mjs`, whole, and its INDEX.md:218 row: it tests the pre-T-5854 drawing and is replaced by
  drawn-joins.mjs.

## Readers, from a search (owner in bold)

- **Line point layout (owner: polylines.rs `line_polylines_in`):**
  - sim: polylines.rs:18 (`PT_STRIDE`), :598-616 (emit), :808-810 (`polyline_strides`).
  - sim tests: polylines_tests.rs:105-110 `unpack` (line buffers at :143, :254, :323, :389, :777, :810, :856, :887, :906, :923,
    :945, :1021, :1049, :1064, :1116; the rail/preview readers :414, :1243, :1265 keep 3); :348 (strides assert).
  - sim tests, own unpacking: only mend_tests.rs:785 `t6098_bastioni_last_stop_round_trips` reads line points (`PT_STRIDE`
    chunks), so it moves to `LINE_PT_STRIDE`. Rows only, so no edit: mend_tests.rs:707 `t5531_real_saves_hold_invariants`,
    crossover_tests.rs:1834 `line_alt_rows`, stubturn_tests.rs:110 `t5415_stub_turn_arrival_side`.
  - Unaffected: changed_tests.rs:314-340 and touched.rs:107 (whole-buffer compares), invariants_tests.rs:425-521 (calls only).
  - app: railPolylines.ts:8, :17-20, :23-26, :78-101, :105-125, :137-148, :166-176, :186-192; clockMain.ts:529-539;
    clockInvariants.ts:37-42; protocolState.ts:490.
- **A pair row's lane (owner after: polylines.rs `sample_mid`):** networkLines.ts:1137 is its only app writer. Readers:
  rendererShaders.ts:305 (`lfm`, the zoomed-out pair width) and :438-440 (`lv * lane_off`, the parted halves).
- **Centre shift on line rows (owner: networkLines.ts `trackShiftOf`):** networkLines.ts:1066-1069, :1074 (`addAlong`), and
  :428 and :458 (`bandPoints`' `centreOff`).
- **`LineEntry` (owner: networkLines.ts `rowStrokes`/`pieceStrokes`):** def :558-593; rebuild key :1206, unchanged (`rowSegs`
  is built with the strokes it indexes). New reader: drawnJoins.ts.

## Edit time and derived state

- **Edit time ok.** Lane is one more number per line point, computed in the loop that already samples both rails. No new scan
  per edit or preview. The drawn-join check runs only in the idle invariants sweep (dev, 8800, `?invariants=1`), linear in rows.
- **Cost:** line row buffers grow by a third (8 bytes a point). Not a memory task, so no bench is asked for. The orchestrator
  may still want one `perf_bench` NYC run.
- **Derived state: none to keep in sync.** The lane is worked out on read with its point. `rowSegs` is built in the same pass
  as the strokes it indexes and kept or dropped with them.

## Done command, fixture, budget

1. Copy her save to `artifacts/trainworld/scratch/t6364/fetched/trainsworld-niigata-day-1.save`.
2. **Master's figure, first:** write drawnJoins.ts and drawn-joins.mjs, then run
   `node trainworld/checks/drawn-joins.mjs artifacts/trainworld/scratch/t6364/fetched/trainsworld-niigata-day-1.save trainworld/T-007-real-nyc.save`
   before changes 1-3. Expect parted-look breaks at the pair ends on her save (the probe counts 24). **Stop and report** if there
   are none there, or if the breaking rows at the loop ends are not `LINE_PAIR` stroke rows: then the cause is elsewhere.
   Note NYC's counts, and her save's banded count (the probe's 2 m centre offset predicts up to 24).
3. **After:** the same command shows 0 parted-look breaks on her save, and no count in either look on either save rises above
   step 2's. Banded breaks that step 2 already had (her save's pair ends included) and NYC breaks are reported with piece ids
   and filed, not fixed here.
4. **Rust fixture, scene `single_loop()`:** her shape, a two-way single with a two-platform loop station
   (`crate::track::wasm::test_util::scenes`, handles `loop_piece`, `line`). New test in polylines_tests.rs,
   `t6364_loop_pair_closes_onto_single`. On each pair stroke row over `loop_piece`, it must show:
   - lane 0 (within `JOIN_M / TRACK_PITCH_M`) at its node end and lane 1 at the station;
   - at both ends, the halves (middle ± lane × pitch / 2 along the normal) within `JOIN_M` of its member rows' end points;
   - `check_i5` still passing.
5. Commands:
   - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
   - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture`
   - `npm run check --prefix trainworld/app`
   - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/boot-smoke.mjs --city nyc`
     (`checkStrides` throws at load on a layout mismatch)
   - the drawn-joins command above
   - one game run on her save in the tree's Vite: a zoom-17 screenshot of the piece 75/74 merge on line 0, read before reporting
   - `node trainworld/checks/gates.mjs --change fix`
6. **Budget:** "App logic" plus Rust tests. Routes and service are untouched, so no `--full` and no figure diff.

## Production files and overlap

- `trainworld/sim/src/track/wasm/polylines.rs#LINE_PT_STRIDE#sample_mid#line_polylines_in#polyline_strides`
- `trainworld/sim/src/track/wasm/polylines_tests.rs#unpack#strokes_of#t6364_loop_pair_closes_onto_single`
- `trainworld/sim/src/track/wasm/mend_tests.rs#t6098_bastioni_last_stop_round_trips`
- `trainworld/app/src/workers/railPolylines.ts#LINE_PT_STRIDE#checkStrides#packed#lineEntryRows#linesById#lineRailsOf#distTo#i5Breaks`
- `trainworld/app/src/workers/protocolState.ts#DrawnLineRow`
- `trainworld/app/src/map/networkLines.ts#LineEntry#buildLines`
  (`rowStrokes`, `pieceStrokes` and `trackShiftOf` are closures inside `buildLines`)
- `trainworld/app/src/map/drawnJoins.ts#*` (new)
- `trainworld/app/src/workers/clockInvariants.ts#checkDrawn`
- `trainworld/app/src/workers/clockMain.ts#keptLineRails`, plus the new export beside it
- `trainworld/checks/drawn-joins.mjs#*` (new), `trainworld/checks/t5262-line-jumps.mjs` (deleted), `trainworld/checks/INDEX.md`
- docs: `trainworld/docs/track-rules.md` (E19, R37), `trainworld/docs/test-scenes.md`, `trainworld/notes/T-5473-s5a.md`,
  `trainworld/notes/repeats.md`
- **Read only:** rendererShaders.ts, networkEdges.ts (`pairLane`), compile.rs (`shares_line_stroke`), params.rs.
- **Open trees:** t6300 has uncommitted edits to clockMain.ts and protocolState.ts, so this lands after it or rebases onto it.
  t6323, t6349 and t6353 edit track-rules.md (a doc conflict at most).

## Estimate and builder

- **Similar work:** T-6004 (sim stroke rows plus app drawing, about 200 lines each way) took 62 min. T-5852 (row layout change
  plus tests, +229 lines, Neon) took 58 min.
- **This:** about 220 lines, half of it the check and its harness: **80-90 min**, builder Gemini Neon (track work).
- **If it must split by landing:** A, changes 1-3 plus the Rust test (about 45 min). Then B, the drawn-join check, runtime and
  standing (about 45 min). A then lands without the app-side proof, so one landing is preferred.

VERDICT: simplest
edit time ok
derived state: none
visible: line colour joins single track at loop ends when zoomed in and zoomed out; dev pill on any drawn break
gaps: wide (12 m) doubles still share one stroke whose halves clamp at 2 m mid-piece (ends are fine, so the check passes);
left as T-6004-check item 4's cousin, a candidate task only if she sees it. Banded-look 2 m step at asymmetric loop ends
(centre shift kept per check fix 1): measured at step 2, filed if visible.

## Neon's check (T-6364-check.md "5. gaps"), finding by finding
1. **Keep `trackShiftOf` on pair rows:** taken; the drop is gone from changes 3 and Deletes. Its premise is wrong for her
   save, though: the probe puts the merge ends 2 m off the centre line, so `centreOff` isn't 0 there. That is why step 2
   measures the banded look and a visible step gets its own task.
2. **Banded orientation:** right (rendererShaders.ts:433, :446-448 shift along the segment's own normal). Folded into change 4.
3. **Runtime guard and `node`:** right. `DrawnLineRow` (protocolState.ts:490) has no node ids. Folded into changes 4 and 5.
4. **Minor:** right. t5262 is at INDEX.md:218, so its row is replaced. Only mend_tests.rs:785 reads line points, so
   crossover_tests.rs and stubturn_tests.rs leave the file list.

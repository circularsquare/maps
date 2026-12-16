# T-4442 plan: the regression, and the next landing (each listed line's drawn rows built once per read)

**Call made mid-build, 12-16 13:39 (orchestrator, to t6750):** The failing assertion is in your own new test, so it's yours to fix: find why the changed list isn't empty after the rename (the existing rename test undoes the added station first; yours keeps it). If the added station legitimately leaves the line changed, set your fixture up the way the existing test does; if the handoff leaves a line marked changed that shouldn't be, fix the code. Say which in your report. Then typecheck, the NYC game run with ?patch=check and one NYC clickrun edit_bench printing the new timings, per the plan. General rule: fix your own code and carry on; stop and ask with question.py only before you change an existing test's expected result, loosen or skip a check, or change a rule.

**Call made mid-build, 12-16 14:05 (orchestrator, answering t6750's question 1):** Don't run the bench: benchmark runs are mine, through a builder. Stop the hold if it's still waiting, then report with what passed (Rust, game run, typecheck, gates) and Fate: done if that's all that's left; I'll run the NYC clickrun and the Asia pair on your tree. Question: "The prescribed powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Run node trainworld/tools/edit_bench.mjs --save nyc --only clickrun --steps printed hold -1 physical cores mask 0x0 and has waited over 12 minutes on b6269. If the hold exits before running the benchmark, can you arrange the NYC run via a builder or advise the allowed form? I recommend builder if the launcher is sandboxed. Rust, game, typecheck and gates passed."

Read-only planner, 12-16, master bca54053a. Nothing built or run. Paths under `trainworld/` unless they say otherwise;
`sim/` paths under `sim/src/track/`. Checks notes/T-4442-regression-2026-12-15.md against master as it is now.

## What caused 11-29's 45-199 ms to become 12-15's 318-1300 ms, and what is left

Both suspects the diagnosis named are real, and most of each has already been undone on master since 485ff10b:

1. **42ada2a77 (T-6462/T-6460, 12-15): confirmed by code, undone.** `app/src/workers/clockFollowUp.ts#followSteps`
   built a whole state before the settle whenever `owes_trains()` held, which every station click on running track
   does; `sim/wasm/lines.rs#line_stop_runs#line_stop_ways` built `LineSvc::stored_rail_stops` (service/build.rs) for
   every owed line on every call. **48b9a0e6c (T-6675, 12-15 16:38)** gated the early state on `a.path` (a stop click
   only, `StateAsk.path`) and stores the stop masks once per owed run (`world/history.rs#owed_stops`, a `OnceLock` per
   owed line in `Owed.stored_stops`, reset by a merge or take-back; `lines.rs#stored_stops` reads it).
2. **4c710c8d7 (T-5853, 12-09): confirmed by code, half undone.** `sim/wasm/touched.rs#line_stamp` hashes
   `line_polylines_of(&[l])`, so every stamp builds the line's whole drawn rows (Asia line 112: 7,945 entries).
   - Undone: the name patch's stamped peek. **66ebefc44 (T-6675 plan 2)** moved the name patch after the click (the
     T-6675 pair: master waited 133-156 ms behind it on clicks 2-4, the tree never), and **e3c173008 (T-6701)** made
     the click's patch read `peek_noted_lines` (no stamps) except for owed lines with return stops.
   - **Still true:** the state's take (`sim/wasm/snapshot.rs#take_changed_lines`, via `stamped_kept` -> `stamped` ->
     `live_stamp` -> `line_stamp`) builds the drawn rows of every noted line to hash them, then
     `app/src/workers/clockMain.ts#lineLists` builds the rows of every listed line again (`a.line_polylines_of(since)`).
     Both run in the one task named "rows: read" (`buildStateSteps`, before its first seam), which T-6717 could not cut.
3. Since then **c99f73227 (T-6717)** cut the rest of the rows into pieces. Its pair (notes/T-6717.md, 12-16, Asia
   clickrun, 2 runs): later clicks median **207 ms** (p90 281) against master's 352; what a slow click waits behind is
   now `rows: read` (139-243 ms), plus `settle: timing` (106-152), `previewStation` (41-51) and, rarely, demand's
   snapshot. 12-06's whole `rows` lap was 93-97 ms; T-5853's two builds per listed line are the one thing in the read
   that is new since, which is why this landing goes after them.

Not measured: how `rows: read` splits. The T-6717 pair printed no state timings (`sTake`, `sEdges`, `sLines`...). They
travel only in DEV builds (`clockPost.ts#postState`), and edit_bench's states line came with T-6717 itself; its list
also lacks `sLineRails`, `sEnds` and `sFold`. This landing adds them, so its pair names the split.

## Simplest model and invariant
- **Invariant: in one rows read, each listed line's drawn rows are built once.** The take already builds them for the
  stamp; it hands them to the read's one reader (`lineLists`) instead of dropping them, and `lineLists` builds only
  the lines it was not handed.
- The stamp keeps hashing the rows (T-5853's rule "equal stamps are equal rows" stays), so the list of changed lines
  is exactly what it is now. No line is added to or dropped from any list.
- The hand-over lives one read: taken in `StateRows.begin` right after `take_changed_lines`, read by `lineLists` in
  the same task (no seam between them: T-6717 put the first seam after `applyRunFactors`), dropped after it and at
  every `begin`. A rows-only read (`sendRows`) drops it unread; the next full read builds those lines, as now.
- Kept only for a take of listed lines, never for an "every line" take (a load, a repricing): that would hold a copy
  of every line's rows on her Asia save. Those reads build as now.
- **Why nothing simpler works:**
  - Taking the drawn rows out of the stamp and comparing bytes in `lineLists` (it already does, `put`): a line whose
    only change is its drawn rows would then leave the take's list, so `lineLists` needs the noted list as well, kept
    across rows-only reads: a second list beside the row log. It also changes `drawn_rows_that_move_list_their_line`'s
    expectation. Bigger, for the same build saved.
  - A two-part stamp (cheap fields first, the rows only when those match): saves the row fields too, but a line whose
    cheap part moved has no full stamp kept, so the next rename lists it again: changes two test expectations
    (changed_tests.rs rename asserts). Worth it only if the split shows the row fields, not the drawn rows, are the
    wait: then it is the next landing.
- Track rules: none touched. 0 rows added, 0 removed.

## Changes
1. **sim/wasm/touched.rs `line_stamp`**: builds the drawn rows once, hashes them as now, and gives them back with the
   hash. **`stamped`**: keeps the rows of the lines it lists (stamp moved or none), only on the noted-lines path, not
   the every-line path. `live_stamp` passes them through. The peek keeps none.
2. **sim/wasm/snapshot.rs `take_changed_lines`**: stores the kept rows in a new `TrackApi` field (wasm.rs, beside
   `stamps`); a take that reuses the peek's stamps stores none. New `take_stamped_rows()` (wasm-bound, beside
   `take_changed_lines`) moves them out: per line `[line, length, rows...]`, each rows block exactly
   `line_polylines_of(&[line])`'s buffer. A doc line says it is for the read that just took.
3. **app/src/workers/stateRows.ts `begin`**: right after `take_changed_lines`, `take_stamped_rows` decoded with
   `linesById` per block into `stampedRows: Map<number, Float64Array>` (a line with no rows: absent, as `linesById`
   gives). Cleared at the top of `begin`.
4. **app/src/workers/clockMain.ts `lineLists`**: on the `since` path, ids in `stateRows.stampedRows` take the handed
   buffer; only the rest go to `a.line_polylines_of`. The whole path (`since` null) is unchanged. Clears the map at
   the end. In `patchMode === "check"`, each handed buffer is compared with a fresh `line_polylines_of([id])` and a
   difference logs `T-4442 check: line N's rows from the take differ from a fresh read`.
5. **tools/edit_bench.mjs** (click run `--steps` states line): add `sLineRails`, `sEnds`, `sFold`.
6. **docs/architecture.md** (the T-5853 sentence on kept drawn rows): the lines the take stamped are handed their
   rows, built once.

## Readers, from a search (one owner each)
| What moves or is shared | file:line | Owner |
|---|---|---|
| `line_stamp`, `live_stamp`, `stamped` | sim/wasm/touched.rs:95, :156-176, :210-212 | touched.rs |
| `stamped_kept`, the take, the peek | sim/wasm/snapshot.rs:31-45, :52-63, :65-70 | snapshot.rs |
| `stamps`, `stamps_peeked` | sim/wasm.rs:56, :60, :390-392; snapshot.rs:39, :61; touched.rs:170, :178-185, :232-234 | wasm.rs `TrackApi` |
| `take_changed_lines` callers | app: stateRows.ts:331. Tests: changed_tests.rs, kept_tests.rs, t4116_tests.rs, t5466_tests.rs, tests/answer_tests.rs, polylines.rs (test block), sim/src/bin/edit_fuzz.rs; checks/incremental-state-rows.mjs:305 (stubs the take: the real `take_stamped_rows` then hands nothing) | snapshot.rs |
| `line_polylines_of` / `line_polylines` in app | clockMain.ts:528, :532 (`lineLists`); clockInvariants.ts:40 (dev sweep, whole read); checks/held-saves.mjs:81 | polylines.rs |
| `linesById` | railPolylines.ts:108; clockMain.ts:528, :532; clockInvariants.ts:46 | railPolylines.ts |
| `lineRails`, `lineRailsRead` | clockMain.ts:521-547 (`lineLists`, `keptLineRails`) | clockMain.ts |
| state timings in the bench | tools/edit_bench.mjs:946-948 | edit_bench.mjs |

## Deletes
- Nothing goes. (The stamp's throwaway build becomes the read's build.)

## What the player will see
On a big save, placing stations quickly along running track: a later click waits a little less for the update of the
click before it. Maps, lines and figures come out exactly the same. No new text. Changelog: no new item; c699 (later
clicks) covers it, with `--note` naming this landing.

## Not asked for
- None.

## Edit time
Removes one drawn-rows build per listed line per full read; adds no scan, no loop over stops or lines beyond the
noted list, and no cache across edits. Memory: the handed rows of one take (edit-sized), freed in the same task.

## Derived state
The handed rows: built by the take, owned by `StateRows.begin`, read once by `lineLists`, dropped by the next `begin`.
Never kept across a model change: take and read are one task. The check-mode compare and the dev sweep's "kept rows
out of date" pill catch a stale one.

## Production files
- trainworld/sim/src/track/wasm/touched.rs#line_stamp#live_stamp#stamped
- trainworld/sim/src/track/wasm/snapshot.rs#take_changed_lines#stamped_kept#take_stamped_rows
- trainworld/sim/src/track/wasm.rs#TrackApi
- trainworld/app/src/workers/stateRows.ts#begin#stampedRows
- trainworld/app/src/workers/clockMain.ts#lineLists
- trainworld/tools/edit_bench.mjs
- trainworld/docs/architecture.md

## Done check, tests, stop rule
- **Rust** (`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`): one new test in
  sim/wasm/changed_tests.rs: after a station on a running line's track (fixture: `double_line()` from
  `test_util::scenes`, as `drawn_rows_that_move_list_their_line` uses), `take_changed_lines` lists the line and
  `take_stamped_rows` hands its rows, equal to `line_polylines_of(&[line])`; a second `take_stamped_rows` hands nothing;
  the rename case hands nothing. **T-6462's stop-click case**: the same equality while the click is owed, on
  `anchored_corridor()` after `one_way_stop` (as `t6675_owed_stop_fields_follow_each_click`,
  sim/wasm/stop_pass_tests.rs:374), before `settle_owed`, and again after it. That test and every existing
  changed_tests.rs and stop_pass_tests.rs test pass unchanged.
- `agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, `node trainworld/checks/gates.mjs --change fix`.
- **Game run** ("Edit speed" row), `node trainworld/checks/play.mjs` on the tree's Vite, real NYC save opened with
  `?patch=check` in the URL (the worker reads its mode at start; T-6717's note) and `twPatchChecks(true)`: four
  stations fired 300 ms apart along running edge 130, then a stop removed on a line and undone (the T-6462 path).
  All placed and named; no `T-4442 check`, `T-4291 check`, `T-1540 check` or `T-4214 check` console error; no new
  "kept rows out of date" pill.
- **One edit_bench NYC run**, new build only (`--only clickrun --steps`), to show the states line prints the timings.
- **Stop rule, the orchestrator's Asia pair** (bench builder, `bench_hold.ps1 -Cores 4`, Vite dev servers so state
  timings travel, tree then master back to back): `edit_bench.mjs --save
  C:/Users/anita/projects/maps/artifacts/trainworld/perfbench/saves/asianita-day568.save --only clickrun --steps`.
  Met when (a) the tree's `sLineRails` on the click run's full states is below master's; (b) the largest `rows: read`
  lap behind any tree later click is smaller than the largest behind any master later click; (c) every click ok on
  both, same tries, `noPatch` 0. Report later-click confirm median and p90 both sides, and both states lines: the
  split names the next landing.

## After this, by the split
- `sTake` still big: the stamp's row fields (the two-part stamp above), Rust, after a question about the rename lists.
- `sLines`/`sEdges`/`sNodes` big: the cut inside the read (notes/T-4442-plan-next3.md, four readers).
- `settle: timing` (106-152 ms behind clicks): a native profile on the trunk (notes/T-4442/clickprobe.rs).

## Estimate and builder
- Similar: T-6675 (56/15 lines, Rust and TS, Astra 6.3 worker minutes), T-6701 (33/8, 2.4), T-6717 (62/18, 13.3);
  each about 30-40 minutes wall with WASM builds and the game run, plus a 35-50 minute Asia pair.
- This: about 90 lines across Rust and TS plus two tests: **about 40 minutes** for the worker, **about 40** for the
  pair: **about 80 minutes** in all.
- **Builder: Astra** (app/ and track code).

VERDICT: simplest for the named cause (one build per listed line). Whether it brings later clicks under 100 ms is not
known until the pair's split; the 100 ms goal likely also needs `settle: timing`.

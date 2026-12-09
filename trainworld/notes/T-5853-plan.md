I couldn't save this as a file: this session is read-only and has no write tool. The full plan is below, for `trainworld/notes/T-5853-plan.md`. I only read code; nothing was run. It is written against master cf64e4926, with T-5852 landed (0407208da) and T-5878 not landed (it is stopped on her ask a-2026-12-09-4).

# T-5853 plan: the worker keeps each line's rows (T-5833 L2)

Paths are under `trainworld/sim/src/track/` unless they start with `app/`.

## Simplest model and invariant

**Invariant:** after every full state, the worker's kept rows for each rail line equal `line_polylines_of([l])` as it is now.

**How it holds, with one owner for "what changed":**
- The sim's `take_changed_lines` (wasm/snapshot.rs:31) lists every line whose stamp moved.
- The stamp's rule already reads: "everything the clock worker reads of its row, through the same calls, so equal stamps are equal rows" (wasm/touched.rs:90-91).
- The worker will now read the line's rows, so the stamp hashes them. That is one more call in `line_stamp`: `self.line_polylines_of(&[l])`.

**Carried to the full state by the row log:**
- stateRows takes the list (stateRows.ts:325). Every listed line gets a new row object, which is logged (stateRows.ts:944-950).
- The worker reads rows again for `stateRows.changedSince(read, 2)` (stateRows.ts:199). `drawnLists` makes the same call for edges (clockMain.ts:443-461).
- A whole read (a load or a repricing) returns null, and then every line is read.

**Why nothing simpler works:**
- **No cache, reading every line's rows each state.** That is whole-save work on every edit (all 109 NYC lines), which T-5833 section 4 rules out for L3.
- **Hashing piece vertices (the TASKS text).** Vertices (store.rs:1003) are only one input to the rows. The rows also read:
  - stored eases and station spreads,
  - a wider neighbour's end offset (drawn.rs:88-117),
  - leads, heights and built flags,
  - the terminal's platform length and the running stretch.

  A list of inputs is a second copy of what `line_polylines_in` reads. It goes stale the next time that function reads something new (T-5878's pairs, T-5881's one rail function). Hashing the output leaves no list to keep. The vertex version is the derive-and-repair pattern, so this plan replaces it.
- **The worker joining three sources** (the take, `take_moved_lines`, and lines over `railReach`). That gives two owners of "changed" (Fable rejected it), and it still misses changes that move no rail, such as a platform length or the running stretch.

**On the edge: lines the sim never notes.**
- The stamp only drops noted lines; it never adds one.
- Noting goes by the line's path pieces, return run and stops (world/history.rs:1385-1422; `der.moved` at net/derive.rs:222-238).
- Rows reach a little past those:
  - terminal rows walk past a node-station terminus onto the next piece (polylines.rs:510-547);
  - alt rows run on a Terminal's crossover legs (polylines.rs:591-634);
  - a single track's end is drawn at its wider neighbour's offset (drawn.rs:88-117).
- An edit to only that next piece (dragging its far node, say) may leave the line un-noted, with stale kept rows. I have not confirmed this on a case.
- The dev compare (step 5) names such a line on 8800. If it fires, the fix belongs in the noting, as its own task: `lines_touched_with` would note lines by the pieces their rows lie on. It is not built now, because nothing has failed yet.

## What changes against the TASKS text and the T-5833 plan's L2

1. **The stamp hashes the rows, not piece vertices** (reasons above).
2. **Nothing to replace in code.** The TASKS text says "take_changed_lines replaces dirty_lines, take_moved_lines and the railReach lines", but that union was only proposed (in Fable's review). `dirty_lines` and `take_moved_lines` stay. They own the trains' run samples and bus lines' drawn runs (clockMain.ts:164-185) until the trains' caches merge into the rows, a follow-up from T-5833 section 2. The builder must not touch them.
3. **One kept copy: the sim's rows as sent** (plane metres, one packed buffer per line).
   - No mercator or local copy in L2. A plane copy doesn't move when the anchor moves, so `forgetDrawn` and `shiftNetCache` need no change.
   - T-5854 adds the local copy it strokes.
4. **`ClockRender.lineRails` (protocolState.ts:491-513) and rows in `clockPatchLines.ts` move to T-5854**, which has their reader. In L2 only the dev compare reads the cache.
5. **`{after:T-5878}` isn't needed.**
   - L2 reads first and count as the last two columns, so the stride doesn't matter. The T-5852 plan keeps those two columns last.
   - The only file both tasks touch is app/src/workers/railPolylines.ts, in different functions.
   - T-5878 is stopped on her ask a-2026-12-09-4, so T-5853 can launch now. Whichever lands second rebases.
6. **The edit-time estimate was too low.** T-5833's "about 1 ms" assumed a few lines per edit. `take_changed_lines` also lists lines whose phase tables moved, and a settle re-times lines on shared track. The figures are under Edit time.

## Steps

1. **wasm/touched.rs `line_stamp` (:92-110)**
   - Add `self.line_polylines_of(&[l])` to the `s!` list. A `Vec<f64>` already stamps (:28-30, :44-46).
   - Doc at :90-91: "... and its drawn rows (`line_polylines_of`, the worker's kept rows)". Nothing else changes in the sim.
   - It is safe while services are owed: `svc_line` reads a stale service as not running (wasm/service.rs:921-937). A peek right after an edit therefore sees no turn rows, never dead entries.
   - `wins[k].unwrap()` (polylines.rs:400) can't fail. `line_spines` already needs every `d_entry` (:312), and a missing `d_entry` is the only None in `line_windows` (shunt.rs:89).
2. **wasm/changed_tests.rs, new test `drawn_rows_that_move_list_their_line`**, written after step 1 as the invariant's check.
   - Fixture: `double_line()` (wasm/tests/scenes.rs:115, imported the way polylines_tests.rs:442 does).
   - Take once. Then run three edits:
     - East's platform from 120 to 100 m with `set_station_props` (its terminal rows shorten);
     - `undo`;
     - rename Mid, keeping its platform length.
   - Before and after each edit, read every line's `line_polylines_of(&[l])`.
   - Assert that every line whose rows differ is in `take_changed_lines()`.
   - For the rename, assert the rows are equal and nothing is listed, so the stamp stays stable (as changed_tests.rs:53-58 already asks).
   - If 100 m is refused, try another edit that moves the rows; stop after 2 tries and report the shape.
   - If the test also passes without step 1, it still stands as the invariant's check; say so in the report.
3. **app/src/workers/railPolylines.ts**
   - `linesById(buf)` splits a `line_polylines` buffer into one packed buffer per line, in the same layout (`[n, rows, points]`).
     - Each row's `first` is moved to the line's own points.
     - First and count are read at `LINE_STRIDE - 2` and `LINE_STRIDE - 1`.
     - A line's rows are written together (polylines.rs:372-635 goes line by line), so its points are contiguous too.
   - `linesDiffer(kept, fresh)` returns the line ids whose buffers differ, using `sameBytes` (app/src/same.ts:14). A line missing on either side counts as different.
4. **app/src/workers/clockMain.ts**
   - Beside `railMerc` (:83-89), add `const lineRails = new Map<number, Float64Array>()` and `let lineRailsRead = -1`.
     - Comment: the sim's rows per rail line, read again for the lines whose row changed in the reads since; all of them after a whole read.
   - Add `lineLists(a, lines)` beside `railLists` (:482-516):
     - `since = lineRailsRead < 0 ? null : stateRows.changedSince(lineRailsRead, 2)`.
     - `want` is `since`'s ids. On null, it is every line with no `bus`, and `lineRails.clear()` runs first.
     - Make one call to `a.line_polylines_of(Uint32Array.from(want))` and split it with `linesById`. Set each wanted id's buffer, or delete it when the line has none (a bus, a broken line, a gone line).
     - Then set `lineRailsRead = stateRows.lastRead`.
   - In `buildState`, after `platformLines.setLines` (:569): `if (!rowsOnly) lineLists(a, lines)`. Time it as `cs.timing.sLineRails` so the edit_bench shows it.
   - In `forget(all)` (:139-161): `lineRails.clear(); lineRailsRead = -1;`.
   - Add `export function keptLineRails(a)`. It returns the map, or null while the map is behind:
     - a read happened since the refresh (`stateRows.lastRead !== lineRailsRead`, which a rows state causes), or
     - there are edits not yet read (`touchedSinceRead(a)`, clockPatch.ts:28-31, reused).
5. **app/src/workers/clockInvariants.ts `checkDrawn` (:36-39)**
   - Keep the one fresh full read: `const fresh = model.line_polylines()`, with I5 run on it as now.
   - When `keptLineRails(model)` isn't null, add one I5 break per line from `linesDiffer(kept, linesById(fresh))`, with detail `kept drawn rows differ from the sim's` (`// i18n-ignore: dev only`).
   - No extra model read: the sweep already reads every line here.
6. **docs/architecture.md** (the paragraph at :337-347 on drawn runs): add one sentence. "Each rail line's drawn rows (`line_polylines`) are kept per line in the worker and read again only for the lines whose row changed in the reads since. That includes every line whose rows moved, because a line's stamp hashes them. A whole read reads them all, and the dev invariant sweep compares them with a fresh read [T-5853]."

## Readers, from a search, and their one owner

- **`take_changed_lines`.** Owner: `TrackApi`, wasm/snapshot.rs:31. Its stamp is wasm/touched.rs:92 `line_stamp` and :156 `stamped`.
  - App: stateRows.ts:325, the only app caller.
  - Checks: incremental-state-rows.mjs:302 stubs it for a self-check (no change).
  - Sim:
    - changed_tests.rs:23-134 (17 calls), kept_tests.rs:110, t4116_tests.rs:73 and :78, t5466_tests.rs:32, tests/answer_tests.rs:302 and :307.
    - bin/edit_fuzz.rs:485, :609 and :667. The daily AWS fuzz (tools/aws/daily_fuzz.py) will then run the new stamp after every fuzzed edit, owed states included.
- **`peek_changed_lines`.** Owner: wasm/snapshot.rs:48. It uses the same stamps, which the next take reuses at :39-42.
  - clockPatchLines.ts:27 (each edit's map patch);
  - stateRowsPhases.ts:66 (each full state's phase tables) and :90 (`tablesNow`);
  - clockPatchLines.test.ts:87 fakes it.
- **`line_polylines` / `line_polylines_of`.** Owner: wasm/polylines.rs:351 `line_polylines_in`, :844, :848.
  - App now: clockInvariants.ts:37. After this task, also clockMain.ts `lineLists` and touched.rs `line_stamp`.
  - Sim tests (no change):
    - polylines_tests.rs:284, :318, :319, :325, :339, :841, :875; stand_in_tests.rs:91; stubturn_tests.rs:96;
    - through `check_i5` and `join_gaps`: mend_tests.rs:63-71 and :344, invariants_tests.rs:426-460 and :522.
- **The packed layout.** Owner: the sim's `polyline_strides`, read by `checkStrides` (railPolylines.ts:11) at clock.worker.ts:265.
  - Readers: `packed` :17, `lineEntryRows` :68, `i5Breaks` :127.
  - New: `linesById`, `linesDiffer`.
- **`stateRows.changedSince`.** Owner: stateRows.ts:199, over rowLog.ts:36.
  - clockMain.ts:446 (`drawnLists`); new: `lineLists`.
- **The kept rows, `lineRails`.** Owner: clockMain.ts.
  - In L2 the only reader is the dev compare in clockInvariants.ts. T-5854's networkLines.ts reads it next.
- **Unchanged, listed because the TASKS text says "replaces":**
  - `dirty_lines` (owner wasm/snapshot.rs:22): clockMain.ts:184, clockFollowUp.ts:128, bin/branch_bench.rs:73, tests/answer_tests.rs:256 and :270.
  - `take_moved_lines` (owner wasm/touched.rs:252): clockMain.ts:155 and :169; changed_tests.rs:162, :168, :229, :254, :300.

## Deletes
```
Nothing in code: L2 adds a kept copy and its check.
From the T-5833 L2 text, not built:
- line_stamp hashing piece vertices (the stamp hashes the rows instead)
- the worker's mercator and local copies of the rows (one plane copy; T-5854 adds the local copy it draws)
- ClockRender.lineRails and rows in clockPatchLines.ts (move to T-5854 with their reader)
- {after:T-5878} on T-5853
```

## What the player will see

Nothing new on the map: the kept rows aren't drawn until T-5854. Edits may take a little longer, by however much the edit_bench shows. On 8800, a new I5 pill reading "kept drawn rows differ from the sim's" means a line's kept rows went stale. That is a real miss, and T-5854 would draw that line wrong. There is no new player text and no changelog item.

## Edit time

- **Nothing whole-world:** no whole-world scan inside a loop over stops, pairs or lines, and no cache is skipped. `lineLists` touches only the logged lines. On a whole read (a load or a repricing) it reads every line once, as the stamps already do there.
- **New work per edit, in two parts:**
  - The stamp builds the rows of each noted line, both at the edit's patch (peek) and at the state (take). The take reuses the peek's stamps when nothing moved in between.
  - The worker reads the rows of each listed line once.
- **How many lines:** NYC edits noted 38-44 lines each on 11-25 (T-4149, because a settle re-times lines on shared track); it may be fewer since. So expect up to about 40 lines' rows built twice per edit, not "a few". Stamps already cost 1-13 ms per state (T-4291).
- **Previews:** no preview reads a stamp. Its only callers are the edit's patch and the state.
- **Benchmark:** the board worker runs 1 `edit_bench` on NYC, new build only. Report the edit wait and `sLineRails` against master. If it adds more than 10% to an edit's wait, that goes to her as a trade-off.
- **Load:** on a whole read the stamps now build every line's rows, and the worker reads them all too. That is two extra whole reads per load. L3's perf_bench judges load time and memory, as T-5833 planned.

## Derived state

- **Sim:** nothing new is stored. The existing per-line stamps (wasm.rs:56-61) now cover the rows.
- **Worker:** `lineRails` and `lineRailsRead`, a copy of the sim's rows.
  - Kept in step at each full state from the row log, which the model's list feeds.
  - Cleared on `forget(true)`.
  - Compared with a fresh read by the dev sweep.
  - Same pattern as `drawnLists` and the phase tables (stateRowsPhases.ts).

## Production files and overlap

- sim/src/track/wasm/touched.rs
- sim/src/track/wasm/changed_tests.rs
- app/src/workers/railPolylines.ts
- app/src/workers/clockMain.ts
- app/src/workers/clockInvariants.ts
- docs/architecture.md

Read only: wasm/polylines.rs, wasm/snapshot.rs, stateRows.ts, rowLog.ts, clockPatch.ts, wasm/tests/scenes.rs.

Overlap with open trees:
- t5878 (stopped) changes `LINE_STRIDE` and `lineEntryRows` in railPolylines.ts.
- t5917 changes the scene test helpers; that is a compile risk for the new test only.
- Check `git status` and the taking marks at launch.

## Done command, fixture, budget

- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `npm run check --prefix trainworld/app`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/boot-smoke.mjs --city nyc`
- **One game run** on the tree's own Vite with `?invariants=1`:
  - start a new game, lay a double line with three stations and a line on it, and press Construct;
  - drag a node under the line, add a station, then undo;
  - run `wait.final()` and wait for the quiet sweep;
  - I5 should be at zero, the new compare included.
  - Read the breaks with a scratch script modelled on `checks/t5419-tallinn-invariants.mjs`, not by running that standing check.
- **If time allows:** repeat the run once with one line left out of `lineLists` in the tree, and put it back before the report. The new pill should name that line. Give the result in the report.
- `node trainworld/checks/gates.mjs --change feature`
- **Fixtures:** `double_line()` for the Rust test; the game run builds its layout the way a player would.
- **Budget:** the "Edit speed" row, which is the typecheck, 1 game run, and 1 edit_bench on NYC requested from the orchestrator. Rust tests run without `--full`, since no routes or capacity move. No NYC figure diff, since no figure moves.

## Estimate and builder

Similar finished work:

| Task | Builder | Minutes | What it was |
|---|---|---|---|
| T-5852 | Neon | 67 | sim, app and tests, +292/-50 (launches.jsonl:518, landings.jsonl:340) |
| T-5833 L1a | Neon | 58 | +229 lines |
| T-4281 stage 4 | Sonnet | 37 | a worker cache in clockMain.ts |
| T-4149 stage 3 | Opus | 19 | moved-line resampling in clockMain.ts |

- **T-5853:** about 130 lines (about 3 lines of Rust plus a 45-line test, and about 80 lines of TypeScript), with the WASM build, boot-smoke and one game run. **About 55-70 minutes.**
- **Builder: Gemini Neon**, per her 12-08 "Neon builds all track rework". Nothing in the task needs a Claude-only command (no vite-node).

Model: PASS (the stamp hashes the rows it guards, and the row log carries the list; on the edge: lines the sim never notes)
Invariant: PASS (kept rows equal `line_polylines_of` after every full state, for every line the sim notes; the dev compare names any other)
Edit time: PASS, pending one NYC edit_bench (up to about 40 lines' rows built twice per edit on NYC)
Derived state: PASS (the worker's kept rows only, refreshed from the row log and checked against a fresh read)
VERDICT: simplest

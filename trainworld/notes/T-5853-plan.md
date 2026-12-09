I couldn't save this as a file: the session is read-only and has no write tool. The text below is the full revised plan for `trainworld/notes/T-5853-plan.md`. I only read code and ran nothing except read-only git commands.

# T-5853 plan: the worker keeps each line's rows (T-5833 L2)

Revised 12-09 after Neon's check (notes/T-5853-check.md). Written against master 409f99a88. T-5852 has landed (0407208da). T-5878 has not: tree t5878 is stopped on her ask a-2026-12-09-4. Paths are under `trainworld/sim/src/track/` unless they start with `app/`, `checks/` or `sim/src/bin/`.

## Simplest model and invariant

**Invariant:** after every full state, the worker's kept rows for each rail line equal `line_polylines_of([l])` as it is now.

**One owner for "what changed":**
- `take_changed_lines` (wasm/snapshot.rs:31) lists every noted line whose stamp moved.
- The stamp's rule is already written down: "everything the clock worker reads of its row … so equal stamps are equal rows" (wasm/touched.rs:90-91).
- After this task the worker also reads the line's rows, so the stamp hashes them: one more call in `line_stamp`, `self.line_polylines_of(&[l])`.
- The row log carries the list to the worker. stateRows takes it (stateRows.ts:325), and every listed line gets a new row object that is logged (stateRows.ts:944-950).
- The worker re-reads rows for `stateRows.changedSince(read, 2)` (stateRows.ts:199), the same way `drawnLists` does for edges (clockMain.ts:443-461).
- A whole read (a load, a repricing, `reset`, a model or frame change) makes `changedSince` return null (rowLog.ts:36-48). Then every line is read.

**Making that cheap enough.** Building a line's rows scans every station push in the world once per track on a spread piece: `RailAt::new` at polylines.rs:55. Putting rows in the stamp would run that whole-world scan for every row of about 40 lines per NYC edit. The scan goes first, in step 1: `Spreads` gets push indices by piece, built in the same loop that builds `pushes` (spread.rs:1600-1618).

**Why nothing simpler works:**
- **No cache, reading every line's rows at each state.** That is whole-save work on every edit (all 109 NYC lines), which T-5833 section 4 rules out.
- **Hashing piece vertices (the TASKS text).** Vertices are only one input to the rows. The rows also read eases, station spreads, a wider neighbour's end offset (drawn.rs:88-117), leads, built flags, the terminal's platform length and the running stretch. A list of inputs would be a second copy of what `line_polylines_in` reads, and it goes stale the next time that function reads something new (T-5878's pairs, say). Hashing the output leaves nothing to keep in step.
- **The worker joining three sources** (the take, `take_moved_lines`, and the lines over `railReach`). That gives two owners of "changed" (Fable rejected it). It also misses changes that move no rail, such as a platform length or the running stretch.

**On the edge 1: the worker's cache has no player-facing reader until T-5854.**
- In this landing only the dev compare reads `lineRails`.
- Moving it into T-5854 would make this landing smaller but T-5854 bigger. T-5854 is already 100-120 minutes and would then need splitting anyway.
- T-5833 put the cache here so its edit cost is measured on its own. The total code is the same either way.

**On the edge 2: lines the sim never notes.**
- The stamp only drops noted lines; it never adds one.
- Lines are noted by their path pieces, return run and stops (world/history.rs:1385-1422; `der.moved` at net/derive.rs:222-238).
- Rows reach a little further than that:
  - terminal rows walk past a node-station terminus onto the next piece (polylines.rs:510-547);
  - alt rows lie on a Terminal's crossover legs (polylines.rs:593-633);
  - a single track's end is drawn at its wider neighbour's offset (drawn.rs:88-117).
- An edit to only that next piece may leave a line un-noted, with stale kept rows. I haven't confirmed this on a case.
- The dev compare (step 6) names such a line on 8800. If it fires, the fix is in the noting, as its own task: `lines_touched_with` would note lines by the pieces their rows lie on. A standing check would then belong in sim/src/bin/edit_fuzz.rs `reads` (:472), next to its T-4456 kept-versus-whole assert.

## What changed since the first plan (Neon's findings, one by one)

1. **Edit-time risk in `line_stamp`: right, and worse than the check said.**
   - The check said there was no whole-world scan. There is one: `RailAt::new` (polylines.rs:55) filters every push in the world for each track on a spread piece.
   - The same pattern appears at drawn.rs:52-57 (`spread_push_at`), drawn.rs:71-77 (`push_v_at`), wasm/draw.rs:702-706 and net/spread.rs:424.
   - Step 1 fixes all five with one index. The order within each piece is kept, so sums come out bit-identical.
   - The cost is now counted per call site under Edit time.
   - The two whole reads at load remain, and are said plainly.
2. **`touchedSinceRead` misses edits that only change a line: right.**
   - `peek_touched` (touched.rs:290) lists only edges and nodes, so `set_stops`, `remove_line`, `set_line_one_way` and similar edits leave it empty.
   - `keptLineRails` now uses the sim's own list instead: it returns null while `a.peek_changed_lines()` is non-empty (or ALL).
   - `lineLists` makes no model call when nothing is listed, and still advances its read number.
3. **Readers missed: right.**
   - Added: the `peek_changed_lines` stub at checks/incremental-state-rows.mjs:304, and `changedSince` at app/src/workers/clockDemand.ts:896.
   - Also added: clockDemand.ts:248 `bayTimes`, which peeks through `phaseTablesNow` (stateRows.ts:1020, then stateRowsPhases.ts:90).
4. **Kept from the first plan, checked again against master:**
   - the take reuses the peek's stamps (snapshot.rs:39-42);
   - `wins[k].unwrap()` (polylines.rs:400) can't fail, because `line_spines` needs every `d_entry` (:312);
   - a stale service reads as not running (wasm/service.rs:924-937);
   - `line_polylines_of(&[l])` equals the whole read (polylines_tests.rs:284). A line's rows don't depend on the other lines in the call: `lead_ends` (:242-254) finds the lead at the rail's own piece and end.
5. **Dropped from the first plan:** clearing `lineRails` in `forget(true)`. `stateRows.reset()` logs a whole read (stateRows.ts:251), so the next `lineLists` reads every line anyway, and the row log stays the one place that decides "read all".
6. **Fixed:** the first plan's game run said to read breaks "modelled on t5419-tallinn-invariants.mjs". That check doesn't read I5 pills. The pill is now read from the page.

## Against the TASKS text and T-5833's L2

- **The stamp hashes the rows, not piece vertices** (reasons above).
- **Nothing is replaced.** `dirty_lines` and `take_moved_lines` stay. They own the trains' run samples and bus lines' drawn runs (clockMain.ts:164-185; clockFollowUp.ts:128) until the trains' caches merge into the rows (a T-5833 follow-up). The builder must not touch them.
- **One kept copy:** the sim's rows as sent (plane metres, one packed buffer per line).
  - No mercator or local copy in L2. A plane copy doesn't move when the anchor moves, so `forget` and the anchor shift need no change.
  - `ClockRender.lineRails` and rows in clockPatchLines.ts move to T-5854, which has their reader.
- **`{after:T-5878}` isn't needed.**
  - `linesById` reads first and count as the last two columns, whatever the stride.
  - The only shared file is railPolylines.ts, in different functions.
  - Whichever lands second rebases.
- **Builder: Gemini Neon, not Sonnet**, per her 12-08 "Neon builds all track rework".

## Steps

1. **Station pushes by piece** (net/spread.rs).
   - `Spreads` (:140-147) gets `by_piece: HashMap<u32, Vec<usize>>`: the indices into `pushes`, in push order. Add the index on the line before `out.pushes.push` at :1617.
   - Add `pub fn on(&self, e: u32) -> &[usize]`, which returns an empty slice when the piece has no pushes.
   - Switch the five scans to `on(e)`, each keeping its own filter:
     - polylines.rs:55 `RailAt::new`: filter `key == tr.key`;
     - drawn.rs:52-57 `spread_push_at`: filter key and `exclude`;
     - drawn.rs:71-77 `push_v_at`;
     - wasm/draw.rs:702-706;
     - spread.rs:424 (`o < m` and the window).
   - Leave `pieces` and its 16 readers alone: compile.rs:390, drawn.rs:49 and :68, net/derive.rs:73, spread.rs:421, wasm/crossovers.rs:1267, wasm/draw.rs:698, polylines.rs:55, world/history.rs:271, and the tests at offset_tests.rs:1067, polylines_tests.rs:247 and spread_tests.rs:1832/1839/1857/1974/2015.
     - `pieces` is now `by_piece`'s keys. Folding the two is one-word edits across 11 files, kept out of this landing to stay clear of t5878, t5870 and t5917. Name it in the report.
     - wasm/beside.rs:231 filters by a set of pieces, so switching it would change its order. Leave it and name it too.
   - Existing tests must pass unchanged. A changed expected number means the order moved: stop and report.
2. **wasm/touched.rs `line_stamp` (:92-110).**
   - Add `self.line_polylines_of(&[l])` to the second `s!` list. `Vec<f64>` already stamps (:28-30, :44-46).
   - Doc at :90-91: "... and its drawn rows (`line_polylines_of`, the worker's kept rows)".
   - Nothing else changes in the sim.
3. **wasm/changed_tests.rs, new test `drawn_rows_that_move_list_their_line`**, written after step 2 as the invariant's check.
   - Fixture: `double_line()`, wasm/tests/scenes.rs:115, imported as `crate::track::wasm::test_util::scenes::double_line` (as polylines_tests.rs:837 does).
   - Take once. Then run three edits, reading `line_polylines_of(&[line])` before and after each:
     - East's platform from 120 to 100 m with `set_station_props(east, 100, "East".into())`;
     - `undo`;
     - rename Mid, keeping its length.
   - Assert that a line whose rows differ is in `take_changed_lines()`.
   - For the rename, assert the rows are equal and nothing is listed (stamp stability, as :53-58 already asks).
   - If 100 m is refused, try one other row-moving edit, then stop and report the shape.
   - If the test also passes without step 2, it still stands as the invariant's check. Say so in the report.
4. **app/src/workers/railPolylines.ts**
   - `linesById(buf)` splits a `line_polylines` buffer into one packed `[n, rows, points]` buffer per line.
     - Each row's `first` is rebased to the line's own points. First and count sit at `LINE_STRIDE - 2` and `LINE_STRIDE - 1`.
     - A line's rows and points are contiguous, because polylines.rs:372-635 goes line by line.
   - `linesDiffer(kept, fresh)` returns the ids whose buffers differ under `sameBytes` (app/src/same.ts:14). A line missing on one side counts as different.
5. **app/src/workers/clockMain.ts**
   - Beside `railMerc` (:85), add `const lineRails = new Map<number, Float64Array>()` and `let lineRailsRead = -1`.
     - Comment: the sim's rows per rail line, re-read for the lines whose row changed in the reads since.
   - Add `lineLists(a)` beside `railLists` (:484):
     - `since = stateRows.changedSince(lineRailsRead, 2)`.
     - If `since` is null: `lineRails = linesById(a.line_polylines())`, replacing the map.
     - Else, if `since` is non-empty: one `a.line_polylines_of(Uint32Array.from(since))`, split. Set each id's buffer, or delete it when the line has none (bus, broken, gone).
     - Then `lineRailsRead = stateRows.lastRead`.
   - In `buildState`, after `platformLines.setLines` (:569): `if (!rowsOnly) lineLists(a)`, timed as `cs.timing.sLineRails`. `cs.timing` is a free record (clockState.ts:334), so no type change is needed.
   - Add `export function keptLineRails(a)`. It returns the map, or null while it is behind:
     - `stateRows.lastRead !== lineRailsRead` (a rows state or a read since), or
     - `a.peek_changed_lines().length > 0` (anything noted with a moved stamp, or ALL).
6. **app/src/workers/clockInvariants.ts `checkDrawn` (:36-39).**
   - Keep the one fresh read, `const fresh = model.line_polylines()`, with I5 run on it as now.
   - When `keptLineRails(model)` isn't null, add one I5 break per id in `linesDiffer(kept, linesById(fresh))`: `{ inv: "I5", line, node: null, detail: "kept drawn rows differ from the sim's" }`, marked `// i18n-ignore: dev only`.
   - The sweep already skips while a follow-up waits (:49, :57).
7. **docs/architecture.md**, after the drawn-runs sentence (:337-347), one sentence: "Each rail line's drawn rows (`line_polylines`) are kept per line in the worker and read again only for the lines whose row changed in the reads since. That includes every line whose rows moved, because a line's stamp hashes them. A whole read reads them all, and the dev invariant sweep compares them with a fresh read [T-5853]."

## Readers, from a search, and their one owner

- **`take_changed_lines`.** Owner: wasm/snapshot.rs:31. Stamps: touched.rs:92 `line_stamp`, :156 `stamped`.
  - App: stateRows.ts:325 (the only caller); stateRowsParts.ts:16, :203 (comments).
  - Checks: incremental-state-rows.mjs:302 (a stub).
  - Sim: changed_tests.rs (17 calls), kept_tests.rs:110, t4116_tests.rs:73 and :78 (it reads a line whose runs name gone track: a good guard for the new stamp), t5466_tests.rs:32, tests/answer_tests.rs:302 and :307.
  - sim/src/bin/edit_fuzz.rs:485, :609, :667. The daily AWS fuzz will run the new stamp after every fuzzed edit.
- **`peek_changed_lines`.** Owner: snapshot.rs:48, which never reuses an earlier peek. The next take reuses it (:39-42).
  - App:
    - clockPatchLines.ts:27 (each edit's patch, through clockPatch.ts:45-46);
    - stateRowsPhases.ts:66 (after the take) and :90 (`tablesNow`, from stateRows.ts:1020, from clockDemand.ts:248 `bayTimes`).
    - New: clockMain.ts `keptLineRails`.
  - Fakes and stubs: clockPatchLines.test.ts:87; incremental-state-rows.mjs:304.
- **`line_polylines` / `line_polylines_of`.** Owner: polylines.rs:351 `line_polylines_in`, :844, :848.
  - App: clockInvariants.ts:37. New: touched.rs `line_stamp`, clockMain.ts `lineLists`.
  - Sim tests (no change): polylines_tests.rs:284, :318, :319, :325, :339, :841, :875; stand_in_tests.rs:91; stubturn_tests.rs:96. Also through `check_i5` and `join_gaps` (mend_tests.rs, invariants_tests.rs).
- **`Spreads.pushes` scans.** Owner: spread.rs:1583 `spread_all` (the only builder, :1589).
  - Switched in step 1: polylines.rs:55; drawn.rs:52, :71; wasm/draw.rs:702; spread.rs:424.
  - Unchanged:
    - polylines.rs:74 (reads by index);
    - wasm/beside.rs:231 (filters by a set of pieces);
    - tests: beside_tests.rs:143, offset_tests.rs:1068, spread_tests.rs:1236/1530/1543-1544/1555-1556/1884.
- **`RailAt::new`.** Owner: polylines.rs:52.
  - Callers: polylines.rs:204 (`rail_polylines_in`), :274 (`line_entries`), :399, :566, :602, :721; polylines_tests.rs:367, :403, :426.
- **The packed layout.** Owner: the sim's `polyline_strides` (polylines.rs:825), checked by `checkStrides` (railPolylines.ts:11).
  - Readers: `packed` :17, `lineEntryRows` :68, `i5Breaks` :127. New: `linesById`, `linesDiffer`.
- **`stateRows.changedSince`.** Owner: stateRows.ts:199, over rowLog.ts:36.
  - Readers: clockMain.ts:446 (edges), clockDemand.ts:896 (nodes). New: `lineLists` (lines).
- **The kept rows, `lineRails`.** Owner: clockMain.ts. In L2 its one reader is clockInvariants.ts; T-5854's networkLines.ts reads it next.
- **Unchanged, listed because the TASKS text says "replaces":**
  - `dirty_lines` (snapshot.rs:22): clockMain.ts:184, clockFollowUp.ts:128, sim/src/bin/branch_bench.rs:73, tests/answer_tests.rs:256 and :270.
  - `take_moved_lines` (touched.rs:252): clockMain.ts:155 and :169; changed_tests.rs:162, :168, :229, :254, :300.

## Deletes
```
In code:
- the whole-world push scans at wasm/polylines.rs:55, drawn.rs:52-57 and :71-77, wasm/draw.rs:702-706, net/spread.rs:424 (each becomes a lookup by piece)
From the first T-5853 plan, not built:
- keptLineRails' touchedSinceRead guard (the sim's own peek list replaces it)
- lineRails cleared in forget(true) (the row log's whole read covers it)
From the T-5833 L2 text, not built:
- line_stamp hashing piece vertices (it hashes the rows)
- the worker's mercator and local copies of the rows (one plane copy; T-5854 adds the local copy it draws)
- ClockRender.lineRails and rows in clockPatchLines.ts (move to T-5854 with their reader)
- {after:T-5878} on T-5853
```

## What the player will see

Nothing new on the map: the kept rows aren't drawn until T-5854. Edits may take a little more or a little less time. Station pushes are now looked up by piece wherever track is drawn, and the stamp now builds the rows of the lines an edit notes; the edit_bench gives the net effect. On 8800, a new I5 pill reading "kept drawn rows differ from the sim's" means a line's kept rows went stale. That is a real miss, and T-5854 would draw that line wrong. There is no new player text and no changelog item.

## Edit time

- **Removes a whole-world scan.** Five places looked a piece's station pushes up by scanning every push in the world (NYC has 1,756 stations): per track on a spread piece, per chainage asked, and per edge drawn. All five become a lookup by piece.
- **Adds no whole-world scan inside a loop over lines, and skips no cache.** `spread_all` stays cached (spread.rs:1583). `leads_at` works per piece. `terminal_alt_ends` is per line.
- **New work per edit:**
  - The patch's peek stamps the lines the edit itself noted (a few, before the settle).
  - The state's take stamps the lines the settle noted: 38-44 per NYC edit on 11-25 (T-4149). It reuses the peek's stamps only if nothing moved since, so after a settle the edit's own lines are built twice.
  - The worker reads the rows of the listed lines once more. It makes no call when none are listed.
  - Expect about 40 lines' rows built per edit, a few twice, plus the listed lines once more.
- **Previews:** none reads a stamp. Previews note lines, and those are stamped once at the next state's take, however many previews ran.
- **Load:** the take stamps every line (touched.rs:162-165), so all rows are built once, and `lineLists` reads them all once more. That is two whole reads per load, plus the dev sweep's third read on 8800.
- **Memory:** the kept copy is about 3-6 MB on NYC (T-5833 section 4). That is about 5% of the clock worker's 110 MB, with nothing freed until T-5854. L3's perf_bench judges load and memory, as T-5833 planned. Don't publish between L2 and L3 without that run.
- **Benchmark:** the board worker runs 1 `edit_bench` on NYC, new build only. Report the edit wait and `sLineRails` against master. More than 10% added to an edit's wait (NYC's wait is about 1.5-2.0 s) goes to her as a trade-off.

## Derived state

- **Sim:**
  - The existing per-line stamps (wasm.rs:57, :61) now cover the rows. Nothing new is stored.
  - `Spreads.by_piece` is built in the same pass as `pushes`, inside the cached `Spreads`. It is never edited and is dropped with it, so there is nothing to repair.
- **Worker:** `lineRails` and `lineRailsRead`, a copy of the sim's rows.
  - Refreshed at each full state from the row log, which the take's list feeds.
  - A whole read (load, repricing, reset) re-reads every line.
  - Compared with a fresh read by the dev sweep.
  - Same pattern as `drawnLists` (clockMain.ts:443) and the phase tables (stateRowsPhases.ts).

## Production files and overlap

- sim/src/track/net/spread.rs
- sim/src/track/drawn.rs
- sim/src/track/wasm/draw.rs
- sim/src/track/wasm/polylines.rs (line 55 only)
- sim/src/track/wasm/touched.rs
- sim/src/track/wasm/changed_tests.rs
- app/src/workers/railPolylines.ts
- app/src/workers/clockMain.ts
- app/src/workers/clockInvariants.ts
- docs/architecture.md

Read only: wasm/snapshot.rs, wasm/tests/scenes.rs, app/src/workers/stateRows.ts, rowLog.ts, clockPatch.ts, app/src/same.ts.

Overlap with open trees (git status 12-09):
- **t5878** (stopped) changes polylines.rs (`line_polylines_in`, not `RailAt::new`) and railPolylines.ts (stride, `lineEntryRows`).
- **t5900** changes clockMain.ts (+4 lines) and docs/architecture.md.
- **t5917** changes wasm/tests/scenes.rs, a compile risk for the new test only.
- **t5870** changes polylines_tests.rs, which this plan doesn't edit.
- Check `git status` and the taking marks at launch.

## Done command, fixture, budget

- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, unchanged numbers in the spread and offset tests included.
- `npm run check --prefix trainworld/app`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/boot-smoke.mjs --city nyc`
- **One game run** on the tree's own Vite: `node trainworld/checks/play.mjs start <city> --port <p> --query 'invariants=1'`.
  - Lay a double with three stations, make a line on it, and construct.
  - `act.moveNode` under the line, place a station on it, then undo. Then `do 'wait.final()'`.
  - Let the quiet sweep run. Read the pill's text (ui/InvariantPill.tsx) with `page` in a `do` call.
  - I5 must be at zero, the new compare included.
- **If time allows:** run again with one line left out of `lineLists`, then put it back. The new pill should name that line. Report the result.
- `node trainworld/checks/gates.mjs --change feature`
- **Fixtures:** `double_line()` for the Rust test. The game run builds its layout the way a player would. Neither the scene library nor checks/lib has a game-side scene to copy.
- **Budget:** the "Edit speed" row: the typecheck, 1 game run, and 1 NYC edit_bench requested from the orchestrator.
  - Rust tests run without `--full`: no routes or capacity move.
  - No NYC figure diff: the stamps only filter lists, and the push lookup keeps the order.

## Estimate and builder

Similar finished Neon work (launches.jsonl and landings.jsonl):

| Task | Minutes | What it was |
|---|---|---|
| T-5852 | 67 | sim, app and tests, +292/-50 |
| T-5860 | 70 | sim refactor, +154/-118 |
| T-5914 | 80 | sim refactor, +289/-79 |

- **T-5853:** about +170/-30 lines. That is:
  - about 25 lines for the push index and its five sites;
  - 1 stamp line;
  - a 45-line test;
  - about 80 lines of TypeScript;
  - plus the WASM build, boot-smoke and one game run.
- **About 75-85 minutes.** If the run passes 90 minutes, step 1 lands alone first ("Station pushes looked up by piece"). It stands on its own as a speedup.
- **Builder: Gemini Neon.** Every command above is on Gemini's allowlist (worker_allowlist.py:158-165, per the check). Nothing needs vite-node.

Model: PASS. The stamp hashes the rows it guards; the row log carries the list; the push scan the stamp would multiply is gone. On the edge: the cache has no player-facing reader until T-5854, and some lines are never noted.

Invariant: PASS. Kept rows equal `line_polylines_of` after every full state, for every line the sim notes; the dev compare names any other line.

Edit time: PASS, pending one NYC edit_bench. About 40 lines' rows built per edit, a few twice, minus the push scans; two whole reads per load.

Derived state: PASS. The worker's kept rows, refreshed from the row log and checked against a fresh read; the per-piece push index, built with the pushes and never repaired.

VERDICT: simplest

# T-8396: Delete dead code behind LINE_PATH_AHEAD

**Call made mid-build, 12-29 23:19 (orchestrator, to t8396):** Point 8 of the plan's After the check (after T-8362) is lifted: t8362 is still running and changes stop_edit_tests.rs too. Start now, keep your edits in that file small, the second to land settles the conflict. No cores within ten minutes: Code written, commands under Left.

**Why it is a flag:** T-6075 (`trainworld/ARCHIVE.md:2219`; no `notes/T-6075*.md`) set `LINE_PATH_AHEAD = false` (`lineAhead.ts:19-22`) because drawing uncalculated rail stand-ins on raw track looks wrong against bands, per-track routing, and turnbacks. `git grep` shows nothing ever flips it, hover previews now use `line_polylines` (`hoverPath`), and nothing speaks for keeping it.

**What stays vs goes:**
- **Stays:** `lineAhead.ts` (`aheadStrokes`, `edgesWithoutEnd` for `stationAhead.ts:30`, `drawnEdgesOf` for `pieceAhead.ts:99`/`main.ts:1319`); `lineToolAhead.ts` hover/waypoint pipeline (`targetOf`, `askPath`, `hoverAnswer`, `hoverPath`) and `lineGuess` for `removeLine`/look/panel fields; `clockWord.ts` `lineEdges` (`clockWordLines.ts:29` `copyLine`) and `removeLine` (`edges: null`); `clockWordStations.ts`; buses (`map/busAhead.ts` `busGuess` has its own `buses` branch); all `EditOp`/`EditWord`/`editPath`/`platformReach` messages and WASM exports (`click_path`, `via_path`, `place_path`, `platform_reach_at`, `line_path`, `line_back_path`).
- **Goes (~115 lines):** `LINE_PATH_AHEAD` and `edgesInStretches` (~21); `stopPath`, `withoutEnd`, `cutBack`, and `toggleStop`/`dropStop`/`endLineAt` in `lineGuess` (~45); `LINE_PATH_OPS` and the `LINE_PATH_AHEAD` branch in `pathWord` (~8); the dead `edges` slice in `put_tail`/`DryClick`/`drawn_edges`/`tail_edges`/`pathTail` (only `stopPath` read `pathTail(...).edges`: ~31 Rust, ~4 TS); `docs/architecture.md` flag note (~2).

**Steps:**
1. `trainworld/app/src/map/lineAhead.ts`: delete `LINE_PATH_AHEAD` (:19-22) and `edgesInStretches` (:126-140).
2. `trainworld/app/src/map/lineToolAhead.ts`: delete `stopPath` (:105-113), `withoutEnd` (:115-124), `cutBack` (:126-136), `toggleStop`/`dropStop`/`endLineAt` in `lineGuess` (:144-154), unused `stopsQueued` (:4) and `./lineAhead` import (:11); read `pathTail` directly as `Float64Array` (:78, :86).
3. `trainworld/app/src/workers/clockWord.ts`: drop `LINE_PATH_AHEAD` import (:5) and `LINE_PATH_OPS` (:27-28); narrow `pathBefore` (:39-42) to `op.op === "removeLine"` and `pathWord` (:43-48) to return `{ lines: [{ line: before, edges: null }] }`.
4. `trainworld/sim/src/track/wasm/click_path.rs` & `lines.rs`: drop `DryClick.edges` (:25, :72, :75, :77, :81-83), the `[n, edges(n)]` prefix in `put_tail` (:133-135, doc :32-34), `drawn_edges` (`lines.rs:1270-1278`), and `tail_edges` (`lines.rs:885-892`); simplify `tail_rows` (`lines.rs:894-901`) to `&v[prefix..]`; rebuild WASM.
5. `trainworld/app/src/workers/railPolylines.ts` (:63-69) & `clockQueries.ts` (:21-31): simplify `pathTail` to `data.length > prefix ? data.subarray(prefix) : null` and update `tailToWorld`.
6. `trainworld/docs/architecture.md` (:336-342): remove `LINE_PATH_AHEAD`, stating stop clicks/removals wait for the calculated network while Delete line hides at the click.

**Tests that go:** No TS test or check file goes (`lineAhead.test.ts` tests `aheadParts`/`EdgeLook.spans` and stays). In Rust, `tail_edges` (`lines.rs:885-892`) and redundant `tail_edges` assertions (`stop_edit_tests.rs:1294`, `tram_tests.rs:2672-2673`, `vias_tests.rs:52-53`) go because `edges` in `put_tail` only fed `stopPath`; `stop_edit_tests.rs:1122,1344-1345`, `tests/route_tests.rs:159-165,178-182`, `turns_tests.rs:1961,1984`, and `vias_tests.rs:43,46` switch to `tail_rows` (already asserted in `tram_tests.rs:2674`, `vias_tests.rs:54`).

**Must look the same:** Stop/waypoint/platform hover ghost and tags (`hoverPath`/`hoverAnswer`), stop clicks waiting for the calculated network, Delete line hiding rail lines at the click, `copyLine`/`removeStation`/`removeEdge` ahead drawing, and bus/ferry edits.

**Done:**
- `npm run check --prefix trainworld/app` passes; WASM rebuilt.
- Named tests pass: `npm run test:ts --prefix trainworld/app src/map/lineAhead.test.ts`, `src/workers/clockWordPieces.test.ts`, and `cargo test --manifest-path trainworld/sim/Cargo.toml --lib` (`t5685_click_path_is_the_commit`, `t6910_via_path_is_the_click`, `t7352_stop_edits_keep_a_running_line_on_built_track`, `t6966_ghost_rows_are_the_clicks_rows`).
- One game run on the New York save (`node trainworld/checks/t4170-one-path.mjs http://localhost:6171/ nyc`): a stop click updates on the calculated network with hover preview intact, and a deleted line hides at the click and settles cleanly.

## After the check (this wins over the steps)
notes/T-8396-check.md, section 6, has file and line for each point.
1. **Tests (points 1 to 5):** an answer without a route has the rows `[0.0]`, never an empty list: assert "no rows" as empty or a first number of 0. Edge ids are read from the piece column, as `row_keys_on` does (`stop_edit_tests.rs:1431`), never with `.contains` on the rows. `stop_edit_tests.rs:1122-1133`, `:1344-1345` and `route_tests.rs:159-182` compare with `line_polylines_of` after `settle_owed`, as `t6966` does; `committed_edges` and `live_before` go. Approved: these changed assertions, as long as each still checks that the click's drawn path is the committed one. If a later expected stop list changes from settling between clicks, stop and report.
2. `tail_rows` keeps its length guard: a `platform_reach_at` answer can be shorter than the prefix.
3. **Commands (point 6):** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test <name>` and `agent_cargo.py wasm`, never raw cargo.
4. **The game run (point 7):** one `play.mjs` run on the New York save instead of t4170-one-path: hover a stop and see the ghost, click it, then delete a line and see at the click that it is hidden.
5. **Point 8:** the second ask in `stopMarkers.ts:1470-1471` goes, with its clause at `architecture.md:339-340`. Say in the report that a second click with the pointer still no longer has its refusal ready, and what a player sees then; if that is a refused click without a reason shown, keep the ask.
6. **Points 9 and 10:** the four stale comments are put right.
7. **Point 11 is in:** `pathBefore`, `pathWord` and their `KINDS` entry go if the line still hides at the click by the page's own guess. If that takes more than a few lines, leave it and say so.
8. After T-8362, which changes `stop_edit_tests.rs`.

## Production files
- `trainworld/app/src/map/lineAhead.ts`
- `trainworld/app/src/map/lineToolAhead.ts`
- `trainworld/app/src/workers/clockWord.ts`
- `trainworld/app/src/workers/railPolylines.ts`
- `trainworld/app/src/workers/clockQueries.ts`
- `trainworld/sim/src/track/wasm/click_path.rs`
- `trainworld/sim/src/track/wasm/lines.rs`
- `trainworld/docs/architecture.md`
- `trainworld/app/src/map/stopMarkers.ts`
- `trainworld/sim/src/track/wasm/platforms.rs`

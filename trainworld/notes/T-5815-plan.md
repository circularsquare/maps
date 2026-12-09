# T-5815 plan: one source for the held capacity row layout

Written against master 409f99a88. Paths are under `trainworld/` unless they say otherwise. I planned only and ran nothing (read-only). My tools here can't write files, so the plan is this message; save it as `notes/T-5815-plan.md`.

## Simplest model and invariant
- **Invariant: every number of a `line_held` / `line_row_held` / `line_row_limits_rest` answer is at `row * HELD_STRIDE + column`.**
  - Rust owns the layout: `HELD_STRIDE`, `HELD_LIMIT` and `HELD_CAP` in `sim/src/track/wasm/service.rs`.
  - TS has one mirror: `HELD_STRIDE` and `HELD_COL` in `app/src/workers/infoRows.ts`.
  - The existing cargo parity test fails when the two disagree.
  - No reader anywhere writes a literal offset.
- **Why the row goes row-major.** Today the answer is in blocks: 8 held numbers for each row, then 5 limit numbers for each row, then 1 capped headway for each row. So the offset of anything after the first block depends on the row count n times the widths of the blocks before it (`8 * n + 5 * row`, `13 * n + row`). T-5808 widened the first block, and every later offset moved for every reader. With row-major rows:
  - adding a column changes only the stride and the named columns;
  - it matches every other packed answer (`lines_info` + `LINE_COL`, `station_pick`, the polylines);
  - nobody needs n to find a field.
- **Why nothing simpler works.** Making the TS copy disappear entirely would need one of:
  - TS generated from Rust (a new build step);
  - the layout read from WASM at runtime (`polyline_strides`-style plumbing on every reader, and the main thread has no `TrackApi`);
  - wasm_bindgen structs (these can't be posted from the worker).

  Each costs more than one 13-number row is worth. The codebase already settled on infoRows.ts plus a cargo parity test (T-5113, `snapshot.rs:718`).
- **On the edge.** The parity test checks the stride and the two group starts (`limitS`, `capS`), so widening any group can't leave a reader behind. A swap inside a group (x and y, say) is still not caught. That is acceptable: a swap isn't a widening, and each group is written once in each language.
- **Writers fold too.** `line_held` is `line_row_held` with one slot for each row (`row_slot`), and I checked that the two match line by line for a single slot:
  - the lone/paired figures (:510-511 = :555-556);
  - the limit (:520-527 = `row_limits` :598-602);
  - the capped headway (:514-519 = :596-597);
  - the held loop (:529-539 = :559-569, a `max_by` over one slot).

  So both call one writer, and `line_held`'s inline copy goes. That leaves one writer for the held block and one (`row_limits`) for the limit block.

## Steps
1. **`sim/src/track/wasm/service.rs`**
   - Add `pub(super) const HELD_STRIDE: usize = 13; HELD_LIMIT: usize = 7; HELD_CAP: usize = 12;`, with one doc line pointing to `HELD_COL` in infoRows.ts.
   - New private `fn held_rows(&self, line: u32, rows: &[(usize, Vec<usize>)]) -> Vec<f64>`. Its body is today's `line_row_held` (:547-571), with these changes:
     - `out = vec![0.0; HELD_STRIDE * n]`;
     - the held part is written at `k*HELD_STRIDE .. k*HELD_STRIDE + HELD_LIMIT` as `[wait, kind, node, x, y, tph / rho, cross]` (the unread `tph` goes);
     - it calls `row_limits`.
   - `line_held` (:501): keep the `l >= line_count()` guard, returning `vec![0.0; ROWS * HELD_STRIDE]`. Otherwise `self.held_rows(line, &(0..ROWS).map(|r| (r, vec![net.row_slot(l, r)])).collect::<Vec<_>>())`.
   - `line_row_held` (:546): keep the `line_ok` guard, then `self.held_rows(line, &net.row_slots(l))`.
   - `line_row_limits_rest` (:576): `vec![0.0; HELD_STRIDE * rows.len()]`.
   - `row_limits` (:591): `out[k*HELD_STRIDE + HELD_CAP] = tight` and `out[k*HELD_STRIDE + HELD_LIMIT .. k*HELD_STRIDE + HELD_CAP] = [limit_s, kind, node, x, y]`.
   - Doc comments :493-500, :543-545, :574-575, :589-590: keep what each number means and drop the offset arithmetic.
2. **`sim/src/track/wasm/snapshot.rs`, `t5113_ts_wasm_stride_and_price_parity` (:718)**
   - Add `parse_const(info_rows, "HELD_STRIDE")` equals `super::service::HELD_STRIDE`.
   - Add a small `parse_col(src, "HELD_COL", key)` that strips `//` comments and splits on `,` and `:`. Assert `limitS == HELD_LIMIT` and `capS == HELD_CAP`, with a message that names the fix ("update HELD_COL in app/src/workers/infoRows.ts").
   - In the runtime part (:745-761), on the line it already builds: `a.line_held(l).len() == ROWS * HELD_STRIDE` and `a.line_row_held(l).len() % HELD_STRIDE == 0`.
3. **Rust tests**
   - `wasm/tests/fleet_tests.rs:89` becomes `[HELD_LIMIT..HELD_LIMIT + 5]`.
   - `fleet_tests.rs:109` becomes `.chunks(HELD_STRIDE).all(|r| r[..HELD_LIMIT].iter().all(|&v| v == 0.0))`.
   - `wasm/tram_tests.rs:356-359`: `held[HELD_LIMIT]` / `lim[HELD_LIMIT]` (row 0's limit), and the zero check per row as above.
4. **`app/src/workers/infoRows.ts`**
   - Add `HELD_STRIDE = 13` and `HELD_COL = { wait: 0, kind: 1, node: 2, x: 3, y: 4, most: 5, cross: 6, limitS: 7, limitKind: 8, limitNode: 9, limitX: 10, limitY: 11, capS: 12 }`, with no comments inside the braces (the doc goes in JSDoc above).
   - The header (:1-2) also names `wasm/service.rs`.
5. **`app/src/ui/inspector/LineInspector.tsx`**
   - `rowsIn` (:127) becomes `v.length / HELD_STRIDE`.
   - `heldFrom` (:132) and `limitsFrom` (:146, :149) read every field as `v[k * HELD_STRIDE + HELD_COL.<name>]`, with no positional destructuring.
   - Comments :126 and :141-142 lose "14 numbers" and "the tail".
6. **`app/src/game/capLoad.ts`**
   - `loweredCounts` (:19) reads `d[lev * HELD_STRIDE + HELD_COL.capS]`, and falls back to `HELD_COL.limitS`.
   - `lowerOverCap` (:37, :40) reads `LINE_COL.trains` and `LINE_COL.roundTrip` (the same fault, in the same file).
7. **`app/src/game/capLoad.test.ts`**
   - `held()` (:12-14) builds `new Float64Array(3 * HELD_STRIDE)` through `HELD_COL`.
   - `fakeApi` (:41-42) uses `LINE_COL`.
8. **`checks/t2935-held-count.mjs`**
   - One `loadApp` virtual entry exporting `heldTrains` (capacityKinds.ts) and `HELD_STRIDE`, `HELD_COL`, `LINE_INFO_STRIDE`, `LINE_COL` (infoRows.ts).
   - :19 (`i += 22`, `i + 13..16`) and :36/:39 (`h[8 * lev]`) go through them.
9. **Docs**
   - `docs/track-and-service.md:1954`: "`line_held`'s last three figures" becomes "`line_held`'s capped headway".
   - `docs/ui-inspectors.md:384`: "from the tail of `TrackApi.line_held`" becomes "from `TrackApi.line_held`".

## Readers, from a search (owner: Rust `HELD_*` in service.rs; the TS mirror is `HELD_COL` in infoRows.ts)
- **Writers:**
  - service.rs:502, :517, :526, :538 (`line_held`);
  - :552, :568 (`line_row_held`);
  - :581 (`line_row_limits_rest`);
  - :597, :601 (`row_limits`).
- **Rust readers:**
  - fleet_tests.rs:89, :109 (offsets);
  - fleet_tests.rs:98, :115, :126, :129 (`[0]`, row 0's wait, unchanged);
  - tram_tests.rs:355-359;
  - bus_tests.rs:966 (all zero, no layout);
  - bin/edit_bench.rs:38 (raw dump under `TW_ROWS=1`, no layout);
  - bin/edit_fuzz.rs:517 (call only).
- **TS readers of the raw numbers:**
  - LineInspector.tsx:127, :132, :146, :149;
  - capLoad.ts:19;
  - capLoad.test.ts:13-14;
  - checks/t2935-held-count.mjs:36, :39.
- **Pass-through, no layout:**
  - clockQueries.ts:51;
  - protocolEdits.ts:587;
  - clockClient.ts:115 (POLL_READS);
  - LineInspector.tsx:559, :561;
  - SchedulePanel.tsx:317, :318, :320 (through `limitsFrom`);
  - world.ts:644-647 (`noteHeadwayLimits`, parsed numbers);
  - schedule.tsx:103, :168 (`Limit.capS`).
- **Docs:** track-and-service.md:1954, ui-inspectors.md:384.
- **Same fault, left for the code health review** (not this task's files):
  - `bin/edit_bench.rs:17` `chunks(22)` / `[13..15]`. `LINE_INFO_STRIDE` is `pub(super)`, so the bin can't reach it.
  - `tools/convert_legacy_saves.mjs:27` `LINE_INFO_STRIDE = 22`.
  - `markers`' stride 7, written by hand (`fleet_tests.rs:124` `chunks(7)` and its TS readers).

## Deletes
- service.rs:509-539: `line_held`'s inline copy of the cap, limit and held loops (replaced by `held_rows`).
- The unread "trains an hour through it" column of a held row (service.rs:538, :568; the skipped slot at LineInspector.tsx:132).
- Every literal held offset (all the writer and reader lines listed above), and the literal `lines_info` offsets in capLoad.ts:37/:40, capLoad.test.ts:41-42 and t2935-held-count.mjs:19.
- The prose descriptions of the layout in service.rs:493-500 and :543-545, and LineInspector.tsx:126.

## What the player will see
Nothing. The line panel's "N trains held out" lines, the schedule's limit hovers and red headways, and the counts lowered when a game loads all show the same numbers. No new player text, and no changelog item.

## Edit time
- Ok. No scan is added. `line_held` runs only while a line panel is open, and on load for each hand-set line.
- It does the same `line_limits` and `bottlenecks` work as before, plus a 3-entry `Vec` of rows.
- One loop is deleted. No cache is skipped, and there is no work per save.

## Derived state
None. The layout is a constant pair, Rust and TS, held equal by a cargo test. That is a checked copy, not state.

## Production files
- `sim/src/track/wasm/service.rs`
- `sim/src/track/wasm/snapshot.rs`
- `sim/src/track/wasm/tests/fleet_tests.rs`
- `sim/src/track/wasm/tram_tests.rs`
- `app/src/workers/infoRows.ts`
- `app/src/ui/inspector/LineInspector.tsx`
- `app/src/game/capLoad.ts`
- `app/src/game/capLoad.test.ts`
- `checks/t2935-held-count.mjs`
- `docs/track-and-service.md`
- `docs/ui-inspectors.md`

## Done command, fixtures, budget
- **Commands:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (covers the parity test, fleet_tests, tram_tests and bus_tests).
  - `npm run check --prefix trainworld/app`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/t2935-held-count.mjs`. This is the reader that broke, now reading the real WASM through infoRows.ts. Expect every line PASS; report any FAIL rather than chase it.
  - `node trainworld/checks/gates.mjs --change refactor`
  - `npx vite-node src/game/capLoad.test.ts` from `trainworld/app`. Neon is refused vite-node (worker_allowlist.py:252), so the orchestrator runs this at landing (about 5 s).
- **Fixtures:**
  - `four_minute_line()` (fleet_tests.rs, used at :88 and :121): the terminus-limited line with held trains.
  - `train_over_train(true)` (tram_tests.rs:345): rows and weekend limits.
  - snapshot.rs:745-752: the one-line network for the length asserts.
  - t2935's `fresh()` + `byHand(E, [43, 38, 30])` on the real save.
- **Budget:** "App logic": typecheck, plus the t2935 run in place of a game run (the brief names it), plus one play.mjs look. On the real NYC save, set E to 43/38/30; the line panel's held line should match t2935's "panel" count, and the schedule limit hover should name a place. No benchmarks.
- **Note for anyone comparing builds:** `edit_bench` with `TW_ROWS=1` dumps `line_held` raw. A comparison across this landing differs on every `held` line because of the layout, not the figures.

## Overlap with open trees
- t5910 and t5950 have uncommitted edits to `docs/track-and-service.md`, and t5950 also to `docs/ui-inspectors.md`. This plan changes one phrase in each, so the only risk is a rebase.
- t5900 is the old v0.4.7.2 hotfix branch. Its diff against master is old history, so it is no live overlap.

## Estimate and builder
- **Similar work:**
  - T-5808 widened this same row: launched 17:14, landed 18:09, about 55 min, +54/-52 lines (launches.jsonl:462, landings.jsonl:293).
  - T-5860, a refactor, took about 71 min on its last run (+154/-118, landings.jsonl:363).
- **T-5815:** about +90/-100 lines across 11 files, mechanical once the brief fixes the names. **About 60 min**, one landing.
- **Builder: Gemini Neon** (track-simplify line). The one vite-node run falls to the orchestrator at landing, so no exception is needed.

VERDICT: simplest
edit time ok
derived state: none
visible: nothing
gaps: the TS mirror stays, checked at stride and both group starts, so a swap inside a group isn't caught (on the edge, accepted); three cousins with the same hand-written-stride fault (edit_bench.rs:17, convert_legacy_saves.mjs:27, markers' stride 7) go to the code health review

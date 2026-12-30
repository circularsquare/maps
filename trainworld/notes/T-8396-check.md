Every function the plan deletes is dead with the flag off. Buses, undo and Delete line don't depend on any of them. The deletions are right, but the test instructions are wrong in five places, two commands or claims don't hold, and a few leftovers are missed.

## 1. Simplest model

VERDICT: simplest

- It only deletes. No old path is kept beside the new one.
- rule: "After a stop click, the line changes on the map once its new route is calculated; a deleted line goes at the click."; exceptions: none new.

## 2. Edit time

edit time ok
- Each hover loses the `drawn_edges` walk and a shorter array is sent. No new scan, cache or gate.

## 3. Derived state

derived state: none

## 4. Visible

visible: as asked (nothing changes)

## 5. Limits

limits: ok
- No speed or memory stop rule, no refusal removed, no rule row rewritten. The test names cited by R36 and its exception in `docs/track-rules.md` stay.

## Dead or alive, checked in the code

- **`stopPath`, `withoutEnd`, `cutBack`, `edgesInStretches`:** the only callers are the two flag-gated cases in `lineToolAhead.ts:144-154`. Dead.
- **`edgesWithoutEnd`:** alive, used by `stationAhead.ts:30`. The plan keeps it.
- **Buses:** `lineGuess` returns null for them in these cases, and `busGuess` (`busAhead.ts:48`) fills its own part. Not affected.
- **Undo and redo:** `pendingSent` (`pending.ts:326`) uses `undoGuess`, which calls `undoAhead`, and never `lineGuess`. `lineWord` handles their colours. Not affected.
- **`lineEdges`:** alive through `copyLine` (`clockWordLines.ts:29`).
- **`DryClick.edges`:** read only by `put_tail`, for both `pack_path` and `platforms.rs:1104`. The only page reader of the edges is `stopPath`. Dead once that goes.

## 6. Gaps

gaps: the following.

**Must fix: the tests can't simply "switch to `tail_rows`"**

A click that leaves the line without a route has no edges, but its rows are `[0.0]`, not empty (`polylines.rs:158-164` always pushes the count). Row numbers are also not edge ids.

1. **`vias_tests.rs:43` and `turns_tests.rs:1961`:** `tail_rows(..).is_empty()` fails wherever the click goes through without a route. That is certain at `vias_tests.rs:43` (`hover[2]` is 1), and applies to the `beyond` cases at `turns_tests.rs:1961`. Assert "no rows": empty, or a first number of 0.
2. **`vias_tests.rs:46` and `turns_tests.rs:1984`:** `.contains(&(e as f64))` on rows would match any coordinate or flag, so it proves nothing. Read the piece column (`buf[1 + k * LINE_STRIDE + 3]`), as `row_keys_on` does at `stop_edit_tests.rs:1431`.
3. **`stop_edit_tests.rs:1122-1133`:** the `is_empty()` branch has the same fault. The comparison with `committed_edges` must become equality with `line_polylines_of` after `settle_owed`, as `t6966` does. `committed_edges` and `live_before` then go too. If settling between clicks changes a later expected stop list, stop and report.
4. **`route_tests.rs:159-165, 178-182` and `stop_edit_tests.rs:1344-1345`:** these need the same row equality. The removal case at 178-182 has no `settle_owed` today.
5. **`tail_rows` as `&v[prefix..]`:** this panics on an answer shorter than the prefix (`platform_reach_at` can return an empty one). Keep the length guard.

**Must fix: commands and claims**

6. **Raw `cargo test` is refused to workers** (`worker_allowlist.py:126, 524`). Use `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test <name>` for each test, and `agent_cargo.py wasm` for the build. I read the rules; I couldn't run the allowlist tool here.
7. **`t4170-one-path.mjs` doesn't show what the plan says.**
   - Its stop clicks go through `wm.edit` with no hover (lines 216-231).
   - Its `removeLine` (line 290) checks only the undo, never that the line hides at the click.
   - The plan gives no result for it on master.
   - Use one `play.mjs` run instead: hover a stop and see the ghost, click it, then delete a line and read `renderer.ahead.lines` at the click. Or keep t4170, name master's result, and add those reads.

**Missed parts**

8. **`stopMarkers.ts:1470-1471`:** after each plain stop click it asks for the path again, "what a second click here would draw". That was for `stopPath`.
   - The next pointer move asks anyway (line 1412), and the touch hover never uses it (line 1376).
   - All that remains is a refusal code for a second click with the pointer still.
   - Delete it with the "for a station again behind each click" clause at `architecture.md:339-340`, or say in the plan why it stays.
9. **`platforms.rs:418`:** its comment still gives the `[n, edges(n), rows...]` form. The file isn't in the plan's list.
10. **Stale comments:** `renderer.ts:1095-1096` (the guess that read `netVersion`), `clock.worker.ts:784` ("a stop click's line path") and `clockWord.ts:38`.

**Optional, outside the flag**

11. After step 3, `pathBefore` and `pathWord` only repeat for `removeLine` what the page already drew. `lineGuess` sets the same null, and `pendingWord` keeps the guess when the word has no lines (`pending.ts:450`). Both functions and their `KINDS` entry could go. The page's guess is the half to keep: `notes/T-5475-s2.md:18` measured the word at 38-839 ms.

No new tests, no setting that starts off, and no step added after an edit, so those checks don't apply.

## Goals

- The task's head tag names no goal.
- goals: none further away. No refusal, rollback, route or drawing rule changes.

CHECK: PASS WITH FIXES (items 1-7 before launch; 8-10 added to the steps; 11 optional)

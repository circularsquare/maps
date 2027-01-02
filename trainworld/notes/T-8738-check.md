VERDICT: simplest

1. **Simpler model:** `VERDICT: simplest`
   - In [.tw-trees/round179/trainworld/sim/src/track/wasm/platforms.rs](file:///C:/Users/anita/projects/maps/.tw-trees/round179/trainworld/sim/src/track/wasm/platforms.rs), the file is at exactly 2,000 lines. Moving only `StopMemo`/kept-answer types (`L822-865`) frees ~44 lines; leaving the free-platform block (`L867-1073`, ~207 lines) leaves `platforms.rs` at ~1,360 lines (above the task's ~1,300-line goal). Splitting into `platforms.rs` (~1,155 lines) and `line_commit.rs` (~850 lines) with no `pub use` re-exports is the simplest model.
   - rule: none (internal file split only; no player-visible behaviour changes); exceptions: none.

2. **Edit time:** edit time ok
   - Pure code move within the `sim` crate; same functions, same calls, no new loops, scans or work.

3. **Derived state:** derived state: none
   - No new cache, table or copy; `RouteMemo`, `StopPick`, `CommitKey`, `CommitOutcome` (`platforms.rs:832-865`) only move module path.

4. **Visible / controls:** visible: as asked; controls: none new
   - No player-visible changes, no changelog line, no new controls.

5. **Limits:** limits: ok
   - No fixed speed/memory stop rule, no penalty/refusal/limit removed. No track rule row is added or reworded (only the `Code` column file path updates on 5 rows), so word counts (<=30) and test counts (<=5) are unchanged.

6. **Gaps:** gaps: two minor check-script fixes
   - **Readers & master claims verified:** Every `platforms::` and `use.*platforms` reader across `trainworld/sim/src/` matches the plan's 12-file table (`world.rs:469-471`, `crossovers.rs:271,771-778`, `lines.rs:68,234,1100,1266,1329`, `onetrack.rs:243`, `order_table.rs:3`, `route_search.rs:70,138,169`, `slot_price.rs:4`, `stop_places.rs:4`, `turns.rs:1264`, `plats_tests.rs:988`, `stop_edit_tests.rs:379,792,840,892`, `tests/reach_tests.rs:717,800`). `wasm.rs:614` has `pub(super) mod platforms;`. Budget row "Trip figures, sim" matches (Rust tests only, no game run or benchmark).
   - **Allowlist:** Checked [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py) (`L137`, `L278-290`, `L305`, `L337`): `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, `agent_cargo.py wasm`, `node trainworld/checks/gates.mjs`, `node trainworld/checks/track-rules.mjs`, and scratch `.py`/`.mjs` scripts are all allowed.
   - **Fix 1 (Check 1 — sorted lines):** Sorted non-blank lines is not quite enough on its own (see below); verify ordered chunk reassembly instead/as well.
   - **Fix 2 (Check 4 — copy `sim.d.ts`):** Name `venv/Scripts/python.exe trainworld/tools/worker_copy.py` (or a scratch Python script) for copying `trainworld/app/src/wasm/track/sim.d.ts` to scratch, since shell `cp` is refused by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L9).

### Specific questions

- **Is the cut where the two halves really part?** Yes. `platforms.rs` keeps button geometry/signs, `TurnEnd`, `lights`, `click_visit`, `platform_reach_at`, `#[wasm_bindgen] impl TrackApi`, and `plan_click`; `line_commit.rs` takes routing/settling (`L771-820`, `L1075-1204`), kept-answer types (`L822-865`), free-platform assignment (`L867-1073`, never called from `platforms.rs`), one-way slots (`L1206-1274`, called from `lines.rs`), `commit_*` (`L1332-1668`), and `with_runs` (`L1907-1910`). Only 6 items cross the seam.
- **What has to become visible to the other file?** Nothing. All 6 cross-seam items are already `pub(super)` or `pub(crate)` in [platforms.rs](file:///C:/Users/anita/projects/maps/.tw-trees/round179/trainworld/sim/src/track/wasm/platforms.rs): `finish_line_edit` (`L1344`), `commit_line` (`L1412`), `commit_order` (`L1440`), `with_runs` (`L1908`) used by `platforms.rs`, and `PlatReach` (`L30`, `pub(crate)`) and `refuse_reach` (`L1323`) used by `line_commit.rs`. `StopMemo` fields in [world.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world.rs#L469-L471) are already `pub(super)` (`crate::track`). Only `use super::line_commit::with_runs;` in `platforms.rs` and `use super::platforms::PlatReach;` in `line_commit.rs` are needed.
- **Do the track rule rows and the docs follow?** Yes. All 9 `wasm/platforms.rs` rows in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md) were checked: the 5 rows naming moved symbols (`R33` `plan_removal_ops` `L169`, `R36` `commit_order` only `L173`, `R49` `one_way_end` `L116`, `R77` `commit_line_in` `L117`, `R100` `on_track_ok` `L111`) match the plan; the 4 staying rows (`R48`, `R67`, `R71`, `R93`) and `R36`'s `platform_reach_at` stay in `platforms.rs`. [code-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/code-map.md#L100) gets a line for `line_commit.rs`; [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L1920) cites only `platform_stop` and `line_platforms`, which stay. No other `docs/`, `wiki/`, or `SPEC.md` references exist.
- **Is the proof by sorted lines enough?** Almost, but not strictly: sorting lines proves the multiset of lines is unchanged (catching edits/typos/drops), yet would miss statements, braces, or `#[cfg(test)]`/`#[allow(...)]` attributes moved into the wrong block or reordered inside a function. Because the plan already moves whole contiguous blocks in original order, checking **ordered chunk reassembly** (the staying + moved body chunks, minus headers/`use`/wrapper `impl TrackApi {`/`}`, reassemble into the exact original `platforms.rs` line-for-line in order) is strictly stronger for the same effort.

### Goals

- Task head tag (`TASKS.md:499`) names no goal.
- goals: none further away

CHECK: PASS WITH FIXES

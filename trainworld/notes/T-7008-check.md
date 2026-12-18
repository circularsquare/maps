VERDICT: simplest
Cutting routed rows at each other's window ends before `stroke_groups` and rejoining lone pieces (`polylines.rs:404`, `:665`) reuses the existing `same_window` pairing and the app's existing multi-row `entryOf` cut path ([networkLines.ts:1239-1258](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L1239-L1258)), with no new ABI or shader logic.

2. edit time ok
Per-line bucketing and sorting of window ends per piece inside `line_polylines_by` ([polylines.rs:462-694](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L462-L694)) runs only for changed lines (or one line on hover via `rows_after`, `:456-460`); no whole-world scan or skipped cache.

3. derived state: none
Cut pieces and stroke groups are computed on demand from stored tracks, spines, and service inside `line_polylines_by` ([polylines.rs:462-694](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L462-L694)); nothing is stored or repaired after edits.

4. visible: as asked
Split doubles draw as one pair stroke across the piece as requested; partial same-track overlaps (e.g. a turn leg over part of a spine row) sharing one stroke is minor consistency with existing E19 behaviour.

4b. limits: ok
Stop rules compare the probe's count against master in the same run (no fixed speed/memory numbers), no penalty/rule/test limit is removed, and the rewritten E19 rule is 26 words (at most `MAX_WORDS = 30` in [track-rules.mjs:8-10](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L8-L10)).

5. gaps: E19 `MAX_TESTS` overflow and `ChainRow` type
- `docs/track-rules.md` E19 ([track-rules.md:174](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L174)) already has 5 named checks in its Check column (`t6004_double_with_a_planned_track_keeps_a_stroke_per_track`, `t6004_pushed_apart_double_is_one_stroke_on_the_middle`, `t6592_four_track_line_on_two_tracks_is_one_stroke`, `t6592_real_saves_two_track_strokes`, `drawnJoinBreaks`), which is already at `MAX_TESTS = 5` ([track-rules.mjs:9](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L9), [track-rules.mjs:110-111](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L110-L111)). Adding `t7008_double_cut_on_one_track_is_one_pair` without dropping one existing named check (e.g. `drawnJoinBreaks` or `t6592_real_saves_two_track_strokes`) will fail `gates.mjs`, while omitting the new test fails `unnamedNewTests` ([track-rules.mjs:169-171](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L169-L171)).
- `ChainRow` in [railPolylines.ts:216](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/railPolylines.ts#L216) must add `"piece"` to `Pick<DrawnLineRow, ...>` so `consecutiveRows` can compare `p.piece === q.piece` (all callers pass `LineEntryRow` or `DrawnLineRow`, which have `piece`).
- All readers in the plan's table match the codebase (`stroke_groups`, `line_polylines_by`, `drawnBy`, `consecutiveRows`, `same_window`, and Rust entry-order asserts); done command and fixtures are complete.

6. goals: none further away
T-7008 ([TASKS.md:719](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L719)) has no goal tag in its head line. No goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) is made less true (L1 and L2 get closer; 0 rule rows added, no new refusal/rollback).

CHECK: PASS WITH FIXES

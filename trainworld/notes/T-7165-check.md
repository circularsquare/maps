1.
VERDICT: simplest
Splitting `move_target` into `click_visit` + an `end_pin` gate ([platforms.rs:207-292](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L207-L292)), routing Pinned exact-stop clicks through `plan_click`'s existing step-4 add search restricted to adjacent slots ([platforms.rs:1486-1571](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1486-L1571)), and unifying exact-line adjacency checks on one `RunStop::one_platform_with` method adds no second copy of state or repair pass.

2.
edit time ok
One `end_pin` read per `click_visit`, at most 4 beside-set candidates in step 4 (fewer than a full slot search), and a 3-field compare replacing a node compare in `no_adj`, `add_exact_stop_after`, and `drop_stops_where`. No whole-world scan, skipped cache, or whole-save work.

3.
derived state: none
`RunStop::pin` ([runs.rs:79](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L79)) is already stored once; `platReach` / `platMoves` ([stopMarkers.ts:523-526](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L523-L526)) is already read and invalidated per edit.

4.
visible: as asked
Matches Anita's 12-19 words: clicking another platform of a chosen exact stop keeps it and adds a stop beside it; two stops in a row at one station are allowed on different platforms; automatic stops still move; normal lines don't change; no stop-number dragging.

4b.
limits: ok
No fixed speed or memory numbers. Removes the adjacent-same-station `StopTwice` refusal for different platforms on exact lines and accounts for what it held up (`sync_stops` dedup at [runs.rs:1199](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L1199), `own_rows` grouping at [runs.rs:1261-1265](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L1261-L1265), so `net/validate.rs:546` still sees deduped `fwd` and `routed_back_stops`). New R67 is exactly 30 words (`MAX_WORDS = 30` in [track-rules.mjs:8-10](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L8-L10)).

5.
gaps:
- Readers table verified complete by `git grep` across `trainworld/` (`move_target`, `no_adj`, `StopTwice`, `drop_stops_where`/`drop_station`, `slot_indices`, `guessPlat`), and `stopMarkers.ts:523-526` already exposes `this.platMoves(id, side, place)` for `guessPlat`. Four small fixes needed:
- **Broken-line pair candidates bypass the beside set ([platforms.rs:1510-1525](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1510-L1525)):** Unlike `end_exts` (`!on_line`), lines 1510-1525 are only gated on `d.path.is_empty() && !was_closed`. Clicking another platform of an interior Pinned stop on a broken exact line would emit end-pair candidates placing the new stop at the ends instead of beside the clicked stop. Gate lines 1510-1525 on `beside.is_none()`.
- **Ring `leave_copy` in `no_adj` ([platforms.rs:1486-1488](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1486-L1488), [runs.rs:240](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L240)):** On a closed ring loop where `runs[0][0]` (`leave_copy`) has blank `side`/`place` (e.g. after `reclose_exact_loop`), `runs[0][0].one_platform_with(&new_stop)` returns `true` and blocks slot `pos = 1` (right after the closing stop). When `pos == 1 && leave_copy(run, 0, balloon)`, compare against `run[run.len() - 1]` instead of `run[0]`.
- **`click_visit` run tie-break ([platforms.rs:221-225](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L221-L225)):** Uses `!d.runs[r][i].is_pinned()` rather than `end_pin(&d.runs, r, i) != Pin::Pinned`. A shared end's departing copy `(0, 0)` stores `Pin::Auto` even when its `end_pin` is `Pin::Pinned` ([runs.rs:1164](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L1164)), so it would win over a genuinely Auto stop in run 1. Use `end_pin` in lines 221-225.
- **`MAX_TESTS = 5` in `docs/track-rules.md` ([track-rules.mjs:9](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L9)):** R48 ([track-rules.md:102](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L102)) already has 4 tests and R67 ([track-rules.md:122](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L122)) has 2, so the worker can add at most 1 test name to R48 and 3 to R67 without failing `checks/track-rules.mjs`.

6.
goals: none further away
T-7165's head tag ([TASKS.md:961](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L961)) names no goal id. Across [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md): Track 6 gets truer (chosen exact platforms stay fixed), Track 8 is neutral (R67 rewritten in place, 0 rows or "except"/"unless" clauses added), and no refusal, rollback, or undone edit is added.

CHECK: PASS WITH FIXES

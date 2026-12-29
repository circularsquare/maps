VERDICT: simplest

1. **Simpler model?** No — normalizing waypoint order at the single write door (`set_line_with_service`) with load conversion in `vias_to_passing_run` is simpler than making `past_vias` ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L892-L902)) and `serve_walk` ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L278-L303)) order-strict (which would still need load conversion, steps 4–5, and would force reversals or break saved lines).
   - `rule: Waypoints between two stops are listed in the order trains pass them, however you add them; exceptions: on a line with no route they go where they add least straight-line distance (keep: no route exists to read order from); adding with + on a waypoint row keeps the row's place across different track pieces (keep: lets a player order a detour across pieces) but passing order wins on one piece (see Extra 3 & Goals).`

2. **edit time ok**
   - `past_vias` and `route_cycle` are unchanged, so search states per click stay identical to `claude/t-8129` ([T-8129.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8129.md) table: 320 at 4 / 448 at 8 on one piece).
   - `passing_order` runs in `set_line_with_service` ([edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L552-L579)) for one line only when a gap holds `>= 2` waypoints, doing one linear pass over that line's stored path. `vias_to_passing_run` runs only inside `if load` ([load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L213-L215)) and skips lines without vias.

3. **derived state: none**
   - `d.circuit` remains the single stored source of waypoint order; no cache or parallel table is added. `passing_order` should reuse existing `rows_at`/`match_rows` ([migrate_runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/migrate_runs.rs#L117-L123)) and `via_hits` ([vias.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/vias.rs#L108-L114)) rather than re-deriving stop positions on a path.

4. **visible: as asked**
   - No unasked UI, strings, or notices are added. The only visible change is that adding a waypoint with `+` after a waypoint row on the same piece behind it now places the new row above it in Edit stops (passing order). Changelog item (area `track`) matches the fix.

5. **limits: R53 and the proposed new rule row fail `checks/track-rules.mjs`**
   - No fixed speed/memory stop rule and no refusal is removed or loosened.
   - R53 ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L117)) is already 27 words; adding `"except on one stretch of track"` makes it **33 words** (max 30 in [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L10)).
   - The plan's new rule text ([T-8211-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8211-plan.md#L11-L12)) is **42 words and 4 sentences** (max 30 words, 1 sentence in [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L107-L109)).

6. **gaps: doc omission + unnamed-test/row note + fallback edge case**
   - Readers checked (`line_vias`, `slot_of_shown`, `place_shown`, `via_row`, `put_back.rs:34`, `write_lrw`): all read `d.circuit.vias(run)` in stored order and need no change. `put_back.rs:32-36` ([put_back.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/put_back.rs#L32-L36)) still matches undo-on-click after sorting because removing the added waypoint leaves the pre-click list.
   - Missing doc update: [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L1973-L1986) ("Waypoints") also states that a waypoint row fixes the insertion slot and that a waypoint's place never comes from the route; it needs updating alongside [ui-building.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-building.md#L1397).
   - Tests: no new `#[test]` is added (only extending `t6910_via_path_is_the_click`, `t7785_broken_line_waypoint_survives_stop_edit_and_save`, and `waypoints_keep_their_place`), so unnamed track test count cannot rise and a new row in `track-rules.md` is not needed to satisfy [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L156-L166).
   - Step 1 fallback ("where the list can't be followed at all, sort by first pass"): on a gap that passes a two-way piece twice with another waypoint in between, if that piece was cut while out of order on the second pass, sorting the whole gap by first pass would pull the second-pass waypoints onto the first pass before the middle waypoint.

## Goals

- No `{goal:...}` tag on `T-8211` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L371-L373)).
- **goal Track 8 further away**: [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L25) caps `docs/track-rules.md` at 110 rules and counts every `except` as its own rule. Adding a new row (+1, solely because R25 has 5 tests, even though R25 already states *"that run passes it in order on the waypoint's own track"*) plus `"except on one stretch of track"` on R53 (+1) moves Track 8 two rules further away (currently 121 per [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L381)) without Anita's approval. Drop the new row (no new `#[test]` is added) and either drop/reword the R53 `except` or ask Anita first. All other goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md): none further away.

## Extra checks

1. **Is `set_line_with_service` the one door, trials included, and does re-sorting change a route, Edit stops row, Exact pin, or undo?**
   - **One door**: Yes for live edits and trials — `line_path[i]` is written only in `write_line_with_service` ([edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L620)), reached via `set_line_with_service` for `Op::Line`/`Op::CarryLine` ([ops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L817-L821)) and `set_line`, including `trial*`/`sketch`. Undo/rollback uses `Op::RestoreLine` -> `put_line_with_service` ([edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L582-L585)), bypassing `passing_order` so undo restores verbatim. Only `save/decode.rs` + `read_lrw` + `keep_backs` populate routes/vias on load before `vias_to_passing_run` ([load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L211-L215)), which then calls `set_line`.
   - **Route**: Unchanged — `d.path`/`d.back` are already chosen, and `past_vias`/`serve_walk` already ignore order on one `PathEntry`.
   - **Edit stops**: `via_row` ([vias.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/vias.rs#L165-L177)) depends only on `(run, hop, spot)`, so the stop gap never moves; the order of waypoint rows *within* that gap updates to passing order (intended).
   - **Exact pin & undo**: Untouched — `passing_order` reorders `Entry::Via` only, never `Entry::Stop(RunStop)` ([circuit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/circuit.rs#L11-L15)), and undo uses `put_line_with_service`.

2. **Loop or two-way line passing one piece twice: which pass does each waypoint belong to?**
   - Across two runs (run 0 vs run 1) or two different hops of one run, each waypoint belongs to its own `(run, hop)` and is matched only against that gap's slice of `path`.
   - Within a **single gap** that passes one piece twice (e.g. `WAY_AB` then `WAY_BA`), `passing_order` follows the list greedily: any waypoints before a separating waypoint on another piece bind to pass 1 (`WAY_AB`), and those after it bind to pass 2 (`WAY_BA`), each sorted in that entry's running direction. Without a separating waypoint in between, all waypoints on that piece bind to pass 1 (matching `past_vias`/`serve_walk`, since `TrackSpot` stores no direction or pass index). Only the cut-save fallback ("sort by first pass") can collapse pass-2 waypoints onto pass 1 (see gap 6).

3. **The row's `+` rule: waypoint appearing elsewhere in Edit stops — right and said to the player?**
   - **Right**: Yes on one piece, because trains physically pass the earlier spot first and keeping the asked-for order would break the line on a later cut. Note the piece-boundary quirk: across *two* pieces, `+` after W1 still forces the router to visit W1 then W2 (or loop/break), whereas on *one* piece it accepts passing W2 then W1 and moves W2 above W1.
   - **Said to the player**: No — the plan updates only internal docs (`track-rules.md`, `ui-building.md`), not any in-game text or `wiki/` (which does not document waypoint `+` ordering).

4. **Load-time rewriting: only the order, no save level needed, lines held byte-for-byte elsewhere?**
   - **No save level needed**: `LRW1`/`LRW2` ([mid.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/blocks/mid.rs#L614-L656)) already serialize each run's waypoints as an ordered list; no format change.
   - **Only the order**: `vias_to_passing_run` runs only on load (`if load`, [load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L213-L215)) after `place_filled()`, and rewrites only lines whose waypoint order is wrong (leaving `path`, `back`, `stops`, `runs` unchanged).
   - **Byte-for-byte elsewhere**: Saves already in passing order are untouched (`changed` stays `false`), so existing byte-for-byte roundtrip checks (e.g. [vias_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/vias_tests.rs#L636)) stay identical; undo stays verbatim via `put_line_with_service`.

CHECK: FAIL
PASS WITH FIXES — simplest that works (drop the new `track-rules.md` row so Track 8 doesn't regress, keep R53 within 30 words without adding an `except` or ask Anita first, and update `docs/track-and-service.md` "Waypoints").

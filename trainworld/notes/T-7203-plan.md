# T-7203 plan: On full shared track both kinds of line give way

Revised after `notes/T-7203-check.md` (re-check) and the orchestrator's call. Written against master (after T-7202 and T-7316). Read-only; nothing was run. Paths are under `trainworld/sim/src/track/` unless they start with `trainworld/` or `docs/`.

**Goals (GOALS.md):** none further away. No new refusal, rollback or undo is added, and no track rule row changes. The existing `TrackFull` ("is full") refusal stays exactly as on master (her 12-13 calls, ack -54 and a-2026-12-13-106), so nothing new is asked of her.

## Does the difference still exist on master?
**Yes.** T-7202 and T-7316 left the two cut-backs separate (`notes/T-7202-plan.md:100`):
- `Capacity::fill` (`capacity/fill.rs:9-78`), called by `settle_counts` (`world/settle.rs:940`) and `reshare_full` (`:1320`), already scales headway and count lines down proportionally on full shared track.
- **What breaks symmetry is `over_cap_counts` / `cap_counts` (`world/settle.rs:551-555, 578-615`) vs `auto_counts` / `trim_auto` (`:535-550, 621-679`):** `over_cap_counts` skips headway lines (`:583`) and reads `svc.cap.line_limits(&self.net)` (`:586-589`), which subtracts other lines' rates. When shared track becomes full (a track edit, a new or copied line, a load), `cap_counts` permanently lowers the count line's stored `line_trains`, while `trim_auto` trims the headway line's `trains` without touching `line_auto`. On the next settle (even in the same edit when `pace_merges` re-runs `settle_unpaced` at `:258`, or on any later edit touching that track), `auto_counts` (`:621-649`) restores the headway line's full `fleet_for(auto)` while the count line stays lowered — so the headway line takes a larger share in `Capacity::fill` and ratchets the count line down again.

## Simplest model and invariant
- **Invariant:**
  1. **One rule for who gives way on full shared track, owned in one place (`capacity/fill.rs` `Capacity::fill`):** every line on a full shared resource — headway or train count — keeps its set schedule (`line_auto` or `line_trains`) and is scaled down in proportion to its wanted rate (`3600 / auto` or `trains * 3600 / trip`), so both run less often.
  2. **A stored count is lowered by `cap_counts` only in the edit that changes that line's own track, stops, or route geometry (`Begun.cap_lines`), and once when an older save (`net.end_k_old`, below `save::END_GAPS_LEVEL`) loads — checked against that line's own solo track capacity (`Capacity::line_own_limits`, zero load from other lines), never by another line's edit, never by a schedule/cosmetic/train-length edit, and never by a later settle or reload.**
  3. **The `'is full'` refusal stays unchanged (`world/history.rs` `commit_edit`):** a schedule edit that raises any edited line compares the per-row shared `count_caps` of other count lines in its sharing closure before and after the edit (`shared_caps_of`), and rolls back with `Issue::TrackFull` only where another line ends over its shared cap *and* that row's cap fell in this edit. Schedule edits no longer lower the edited line's own count in the sim; the panel still clamps `+` and typed counts, and joining rows (`rows_ops`) keeps the larger count (showing red if over cap).
- **Proof Finding A cannot happen:**
  - Schedule edits fill `touch.schedules`, not `touch.route_lines` or track/station touches (`net/edit.rs:656-710`), and `reslot` (`world/load.rs:606`) returns before `services_settle`. Cosmetic/fleet `Op::Line` edits (train length, name, colour, group on first copy) do not fill `touch.route_lines`. Thus `cap_lines` is empty on every schedule, train-length, or copy-source edit, even if lower `mix` or a third line's lower delay shortens B's `drawn_trip`.
  - On a track/stop edit to line A, a line B whose own track and stops were not touched is not in `Begun.cap_lines`, so B is never lowered.
  - On reload, every save at `>= END_GAPS_LEVEL` (108, which landed after T-6412 and T-6430) has `net.end_k_old == false`, so `rebuild_service` runs `cap_counts` on zero lines. A shortened `drawn_trip` can never lower B on a later load.
- **Why nothing simpler works:** `line_own_limits` keeps T-6412 (shrinking a line's own track or stops lowers its count in that edit) without cutting lines for sharing track; gating on `Begun.cap_lines` + `end_k_old` eliminates Finding A without a new save level or a second trip formula; comparing before/after shared caps in `commit_edit` keeps the 12-13 `TrackFull` refusal exact without refusing unrelated raises when a line is already over its shared cap.
- **Track rules (`docs/track-rules.md`):** 0 rows added, 0 rows removed.

## Changes
- **`net.rs` `Touch`, `net/edit.rs` `set_line`:** add `route_lines: Vec<u32>` to `Touch` (merged/cleared alongside `lines`). In `set_line`, push `id` to `touch.route_lines` only when the line is newly created/restored or its stops, path, runs, `one_way`, `vias`, `dwell_s`, `turn_s`, `speed_limit`, `fast`, or `tram` changed — not when only `cars`, `name`, `colour`, `symbol`, or `group` changed.
- **`capacity/limits.rs` `Capacity::line_own_limits` (new):** for one line `l` and `lone: bool`, walks `by_line[l]` (via `ensure_index`) and returns `[(f64, u32); SLOTS]` — the tightest solo rate `1.0 / a` across `l`'s limiting resources with zero load from other lines. For `Crossing`/`Junction`, counts only if `l` itself uses both sides (`owner` true and false). Uses `occ_at` when `lone` is true (with only `l`'s own trains), `u.occ` when false.
- **`world.rs` `TrackWorld`, `Begun`:** add transient `cap_lines: Vec<u32>` on `TrackWorld` (initialized empty in `load.rs` `opened`) and `cap_lines: Vec<u32>` on `Begun`; replace `lowered: Vec<(u32, u32)>` with `counts_lowered: bool` (`wasm/service.rs` `take_counts_lowered` takes and returns it; `load.rs` `rebuild_service` clears it).
- **`world/settle.rs` `settle_unpaced`, `over_cap_counts`, `cap_counts`, `shared_caps_of` (new):**
  - `over_cap_counts` iterates only `self.cap_lines` (filtering `in_scope`, count line, `settled_line`, not all rows `<= 1`), checks `count_caps` against `line_own_limits(l, true)` / `line_own_limits(l, false)` when `lone_level(l)`, and returns `Vec<(usize, [u32; 5])>`. `cap_counts` sets `self.counts_lowered = true`. Clear `self.cap_lines` right after the `debug_assert!` in `settle_unpaced` so `pace_merges`'s second `settle_unpaced` pass does not re-run it.
  - `shared_caps_of(&self, edited: &[ScheduleBefore]) -> Vec<(u32, Vec<Option<(u32, u32)>>)>` (new): read-only per-row shared `count_caps` (`line_limits` / `line_limits_lone`) for every settled count line in `sharing_closure(&edited_ids)` outside `edited` (not all rows `<= 1`).
- **`world/history.rs` `commit_edit`, `services_begin`, `services_settle`, `lines_touched_with`:**
  - In `services_begin`, populate `Begun.cap_lines` (accumulated across owed clicks like `Begun.lines`) from `t.route_lines` plus track/station-touched lines (`der.moved`, `der.edges`, `t.backs`, `t.stations`), excluding cosmetic/fleet `Op::Line` edits. In `services_settle`, set `self.cap_lines = b.cap_lines.clone()` before `settle_train_counts` and clear `self.cap_lines` after (including on the undo/redo path where no settle runs).
  - In `commit_edit`, when `schedule` is `Some(lines)`, snapshot `before_caps = self.shared_caps_of(&lines)` before `commit(op)`. After `commit(op)`, if `lines.iter().any(|s| s.raised(&self.net))`, compare `self.shared_caps_of(&lines)` against `before_caps`: refuse with `Issue::TrackFull` only where another line `l` has a row `k` with `old[k] > after_cap` and `after_cap < before_cap` (or `before_cap` was `None`). Clear `self.counts_lowered` at start and on rollback.
- **`world/load.rs` `opened`, `rebuild_service`:** in `rebuild_service`, if `self.net.end_k_old` is true (read before `load.rs:274` takes it), set `self.cap_lines = (0..self.net.line_count() as u32).collect()` before the settle and clear it after. (`reslot`, `retime`, `rework_buses`, and `allocate_unallocated` leave `cap_lines` empty.)
- **`docs/track-and-service.md` (:1592-1595, :2158-2168), `docs/ui-inspectors.md` (:366), `DECISIONS.md` (:237-238):** update to state that on full shared track both kinds keep their schedules and run less often via `Capacity::fill`; stored counts are lowered only when a line's own track or stops shrink (and once on older saves against solo capacity); the `TrackFull` refusal for raising counts or too-short headways stays.

## Readers, from a search (one owner of full-track sharing: `capacity/fill.rs` `Capacity::fill`)
- **`over_cap_counts` / `cap_counts`:** `world/settle.rs:552, :555, :578, :604, :606`.
- **`lowered` / `take_counts_lowered`:** `world.rs:735`; `world/settle.rs:610-613`; `world/history.rs:121, :130, :169`; `world/load.rs:24, :237`; `wasm/service.rs:13-14`; `wasm/t1071_tests.rs:514, :534, :611-612, :621`; `app/src/workers/clockMain.ts:798`.
- **`end_k_old`:** `net.rs:1376`; `save/decode.rs:72`; `world/load.rs:274`.
- **`settle_train_counts` / `settle_unpaced`:** `world/history.rs:1785`; `world/load.rs:249, :254, :561, :830, :853`; `world/settle.rs:236, :247, :258, :531`.
- **`count_caps` (shared owner, unchanged):** `world/settle.rs:568, :593`; `wasm/service.rs:553`.
- **`Issue::TrackFull` / `ScheduleBefore` / `Op::schedule_lines` (kept unchanged):** `world.rs:119, :124, :138`; `world/history.rs:39, :126, :137`; `net.rs:946`; `wasm.rs:607`; `wasm/copy.rs:96`; `app/src/game/issues.ts:171`; `app/src/game/world.ts:324`.

## Deletes
- `TrackWorld::lowered: Vec<(u32, u32)>` (folded back to `counts_lowered: bool`); `over_cap_counts`'s whole-world `line_limits` / `line_limits_lone` calls and returned resource id. No old model or fallback remains.

## What the player will see
- **Which lines run less often and by how much:** when shared track becomes full because of a track edit, a new/constructed line, a copied line, or an older save loading, both headway lines and train-count lines keep the schedule the player set and are scaled down in proportion to their wanted rates (`Capacity::fill`). For example, a 4:00 headway line (15 tph) and a count line wanting 15 tph on a 20 tph shared track both run at 10 tph (every 6:00, one third less often), and keep that split across later edits instead of the count line being ratcheted down. Raising a count or setting a headway too short for full shared track is still refused with "<place> is full" whenever it would cut another count line's cap below its stored count.
- **Stored counts on shared track (Finding C) and the edited line's own count:** each count line is lowered only to its own solo track limit plus one when its own track or stops shrink, so two lines constructed or copied onto the same track can have stored counts that together exceed the shared track; neither is silently cut back, and both run less often. Schedule edits no longer lower the edited line's own count in the sim; the panel still clamps `+` and typed counts, and joining rows (`rows_ops`) keeps the larger count, which shows red if over its cap.
- **Fleet, running cost, and copy/construct charges (Finding D):** running cost follows actual `line_tph`, so a squeezed line pays running cost only for the trains an hour it actually runs. A squeezed count line keeps owning its idle trains (`cars_needed` reads stored counts), while a headway line drops whole idle trains (`trim_auto`). Constructing a planned count line onto full shared track charges for its stored count (matching its quote) rather than silently trimming it before pricing; copying a line starts empty (0 charge), or with default headways trims idle trains as a headway line and leaves the source line's count untouched.
- **Older saves (Finding E):** on load (`< END_GAPS_LEVEL`), counts above a line's own solo limit are lowered once for free (`take_counts_lowered` true, no undo step); counts above the shared limit but within the line's solo limit stay, show red, and run less often. Counts master already lowered do not come back. Saving and reloading never lowers counts again.
- **Timetable panel:** unchanged. Count lines show their actual (longer) headway in red with `schedule.limitWait`, stop `+` at `HELD_CAP`, and show the held-trains alert if a whole train waits. Headway lines show their trimmed train count and typed headway in red with `schedule.limitWait`.
- **Player text:** none added or changed. **Changelog:** one item, area `timetables`, `--fix`: "On full shared track, lines set by headway and by train count now both run less often by the same rule instead of count lines being cut back."

## Not asked for
- On full shared track, a headway line's timetable panel shows its typed headway in red rather than the longer headway it actually runs. Should it show the actual running headway beside it or in the hover?

## Edit time and derived state
- **Edit time:** ok. `over_cap_counts` walks `by_line[l]` only for `cap_lines` (empty on schedule edits). `shared_caps_of` reads the kept `line_limits` cache once before and after a raising schedule edit (`reshare_full` still calls `line_limits` at `settle.rs:1240`).
- **Derived state:** none saved (`cap_lines` and `counts_lowered` last for one edit or load and are cleared on undo/redo too).

## Production files
- trainworld/sim/src/track/net.rs#Touch
- trainworld/sim/src/track/net/edit.rs#set_line
- trainworld/sim/src/track/capacity/limits.rs#line_own_limits (new)
- trainworld/sim/src/track/world.rs#TrackWorld#Begun
- trainworld/sim/src/track/world/settle.rs#settle_unpaced#over_cap_counts#cap_counts#shared_caps_of (new)
- trainworld/sim/src/track/world/history.rs#commit_edit#services_begin#services_settle#lines_touched_with
- trainworld/sim/src/track/world/load.rs#opened#rebuild_service
- trainworld/sim/src/track/wasm/service.rs#take_counts_lowered
- trainworld/sim/src/track/wasm/t1071_tests.rs#load_lowers_two_lines_together_for_free_off_history#t7203_headway_and_count_share_full_track_equally (new)#t7203_raising_a_line_never_lowers_another_via_shorter_trip (new)#t7203_copy_and_construct_on_full_track_keep_counts_and_charge (new)#t7203_over_cap_neighbour_only_refuses_when_its_cap_falls (new)
- trainworld/docs/track-and-service.md
- trainworld/docs/ui-inspectors.md
- trainworld/DECISIONS.md

## Done command, tests, fixture and budget
- **Fixture:** `t1071_tests.rs` `long_line` + `copy_line` (`t1071_tests.rs` is in `UNKEYED` in `checks/track-rules.mjs`).
- **Tests:**
  1. **New `t7203_headway_and_count_share_full_track_equally`:** headway line H and count line C share full track with equal wanted rates (e.g. after a track edit or constructing both onto one track). Must show: both run at equal rates (within 1%), C's stored train count is never lowered, and a later unrelated edit touching the shared track keeps both rates the same (no ratchet).
  2. **New `t7203_raising_a_line_never_lowers_another_via_shorter_trip` (Finding A):** B sits at its own terminus cap on shared track; A is raised past half (or a third line's rate drops) so B's `drawn_trip` shortens. Must show: B's stored count is unchanged in the edit (whether accepted or refused), after changing B's train length or copying an ungrouped line, and after saving and reloading (`take_counts_lowered()` false).
  3. **New `t7203_copy_and_construct_on_full_track_keep_counts_and_charge` (Findings C & D):** constructing a planned count line onto already-full track keeps both lines' stored counts (adding up past the shared track), charges the new line for its stored count (`cars_needed`, matching its quote), drops both lines' `line_tph` and `running_cost` proportionally, and copying with default headways leaves the source count untouched.
  4. **New `t7203_over_cap_neighbour_only_refuses_when_its_cap_falls` (gap a):** with B already over its shared cap in high demand, (1) raising A in a period/row (or stretch) that leaves B's caps alone is **accepted**, and (2) raising A in high demand where it cuts B's cap further is **refused** with `TrackFull:`.
  5. **Updated `load_lowers_two_lines_together_for_free_off_history` (Finding E):** decode at `save::END_GAPS_LEVEL - 1` (`set_load_level`): both lines at 20 trains lower once for free to their solo caps (`< 20`), `take_counts_lowered()` true then false, cash unchanged; saving and loading at `save::LEVEL` lowers nothing (`take_counts_lowered()` false), even when shared counts exceed the shared cap.
  6. Both `t6430_*` tests (`TrackFull` refusal for count raise and short headway), all `t6412_*` tests, and `fleet_tests` pass unchanged.
- **Stop rules:** if any existing test outside `load_lowers_two_lines_together_for_free_off_history` fails, stop and ask before changing its expected result. If test 1 passes on master before the change, fix the fixture so it triggers the ratchet first.
- **Done commands:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t1071`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm` then `node trainworld/checks/boot-smoke.mjs --city nyc` and `node trainworld/checks/held-saves.mjs` (neither run here; if either fails, compare with master before blaming the change)
  - `node trainworld/checks/gates.mjs --change fix`
- **Budget:** "Trip figures, sim" (full Rust suite; `held-saves.mjs` because `rebuild_service` changes; orchestrator runs the NYC figure comparison at landing).

## Estimate and builder
Similar landings in `notes/landings.jsonl`: T-6430 (+157/-75), T-7137 (+105/-184). Sim-only (no app edits, no new save level), ~+115/-30 plus tests: **50-65 min**, one landing. **Builder:** Gemini Neon.

VERDICT: simplest

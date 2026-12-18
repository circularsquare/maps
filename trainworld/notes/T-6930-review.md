### Simplicity first

This diff patches a symptom of a derived field (`LineData::stops`) being re-derived mid-batch during undo/unsketch, rather than fixing the restore path.

- `LineData::stops` is a derived view of `runs` + `path` against `Network` ([runs.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/sim/src/track/runs.rs#L1160-L1164)).
- `Op::Line` always goes through `Network::set_line_with_service` ([ops.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/sim/src/track/world/ops.rs#L716), [edit.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/sim/src/track/net/edit.rs#L450-L472)), which both (a) guesses whether a caller edited `stops` alone and runs `autofill`, and (b) unconditionally calls `d.sync_stops(self)`.
- On an undo/unsketch/rollback of a batch that splits track and updates a line, the inverse batch runs `Op::Line` *before* merging the split track back ([ops.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/sim/src/track/world/ops.rs#L996)). Mid-batch, `sync_stops(self)` reads `d.path` against the still-split network, gets the wrong `simple_asymmetric` answer, and **overwrites `d.stops`**.
- Adding `stops_from_runs()` only prevents `autofill` from firing on a *second* `Op::Line` restore. It **still leaves `self.line_stops[i]` corrupted** after an undo/unsketch/rollback of such a batch (acknowledged in [T-6930.md](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/notes/T-6930.md#L122-L124)), so the stated invariant ("an undo or unsketch hands a line back exactly as it was") is still broken.
- **Simpler model:** `TrackWorld` already knows when it is restoring an inverse (`restore` at [history.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/sim/src/track/world/history.rs#L587), `unsketch` at [history.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/sim/src/track/world/history.rs#L558), `roll_back` at [history.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/sim/src/track/world/history.rs#L531)), and `Op::Line`'s inverse already holds the exact `old: LineData` returned by `set_line_with_service`. Restoring an inverse `LineData` verbatim (skipping both `autofill` and mid-batch `sync_stops`) fixes the root fault, actually upholds the stated invariant for `line_stops` too, and deletes `stops_from_runs()` / `merges_back` / `stops_given`.

---

### 1. Fault vs. symptom, and every caller of `set_line_with_service` / `set_line`

As above, the fix patches a symptom: `set_line_with_service` still calls `d.sync_stops(self)` at [edit.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/sim/src/track/net/edit.rs#L471) on a torn mid-batch network during undo/unsketch, so `stops` is still silently mutated on rollback; only the downstream `autofill` crash is suppressed.

**All callers of `set_line_with_service`:**
- [net/edit.rs:447](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/sim/src/track/net/edit.rs#L446-L448) (`pub fn set_line`): thin wrapper; see `set_line` callers below.
- [world/ops.rs:716](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/sim/src/track/world/ops.rs#L716) (`Op::Line` in `apply_raw`): handles all live edits, undo, redo, unsketch, and rollback. Undo/unsketch/rollback still has `stops` overwritten mid-batch by `sync_stops(self)` (violating the stated invariant); any `Op::Line` caller that edits `stops` alone into the other `stops_from_runs` branch silently loses its edit (see §2).

**All callers of `set_line`:**
- [save/blocks/late.rs:820](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/sim/src/track/save/blocks/late.rs#L820): `c.net.set_line(s, None)` — deletes line; OK.
- [save/decode.rs:123](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/sim/src/track/save/decode.rs#L123-L159): new line with `runs: [vec![], vec![]]` — `old.is_none()` and `empty == true`, so `autofill` still runs; OK.
- [save/decode.rs:697](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/sim/src/track/save/decode.rs#L687-L698) (`fold_manual`): truncates palindrome `d.stops` (`[A, B, C, B, A]` -> `[A, B, C]`) without touching `d.runs` — `d.stops` is shorter than `d.runs[0]`, so `stops_from_runs()` is `false` and `autofill` still runs; OK.
- [wasm/mend.rs:303](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/sim/src/track/wasm/mend.rs#L303) (`undo_worse`): restores saved `LineData` — does not want `autofill`; OK.
- [wasm/saves.rs:53](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/sim/src/track/wasm/saves.rs#L43-L57) (`stop_every_pass`): sets `d.stops = stops` (from `every_pass`) without touching `d.runs`, relying on `autofill`. **Can silently fail** on an asymmetric line where `simple_asymmetric == true` (`old.stops == stops_given(false)`) if `every_pass` inserts run-1-only stops in the exact order of `stops_given(true)`: `stops_from_runs()` returns `true`, `autofill` is skipped, and `sync_stops` reverts `d.stops` back to `stops_given(false)`.
- [wasm/saves.rs:72](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/sim/src/track/wasm/saves.rs#L71-L74) (`reroute_against_ways`): `CycleInput::on_track` updates `d.runs`, `d.path`, `d.back`, and `d.stops`; OK.
- [world/load.rs:65](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/sim/src/track/world/load.rs#L62-L66): mutates `d.runs` via `serve_unserved`; OK.
- [world/load.rs:121](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/sim/src/track/world/load.rs#L88-L121): updates `d.runs` (or uses `on_track`); OK.
- [world/load.rs:274](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/sim/src/track/world/load.rs#L264-L275): `routed` from `resplit_routed` / `on_track`; OK.
- [world/load.rs:291](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/sim/src/track/world/load.rs#L288-L293): sets `d.runs = runs` (`!= o.runs`); OK.
- [world/load.rs:304](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/sim/src/track/world/load.rs#L298-L306): `on_track` updates `d`; OK.
- [world/load.rs:777](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/sim/src/track/world/load.rs#L772-L778): rekeys `d.path` and clears `d.back`; `runs` and `stops` unchanged; OK.
- [bin/realsave.rs:352](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/sim/src/bin/realsave.rs#L352), [bin/realsave.rs:470](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/sim/src/bin/realsave.rs#L470): new lines with empty `runs`; `autofill` still runs; OK.
- [bin/realsave.rs:492](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/sim/src/bin/realsave.rs#L490-L493): sets `d.fast = true` only; OK.
- Tests — [invariants_tests.rs:172, 185, 200](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/sim/src/track/invariants_tests.rs#L172-L200), [runs_tests.rs:302](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/sim/src/track/runs_tests.rs#L302), [save/tests.rs:48, 188](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/sim/src/track/save/tests.rs#L48), [slot_tests.rs:154, 157](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/sim/src/track/slot_tests.rs#L154-L157), [wasm/balloon_tests.rs:202, 219, 275, 289, 353, 379, 385](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/sim/src/track/wasm/balloon_tests.rs#L202-L385), [wasm/built_day_tests.rs:16, 20](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/sim/src/track/wasm/built_day_tests.rs#L16-L20), [wasm/ferry_tests.rs:367](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/sim/src/track/wasm/ferry_tests.rs#L367), [wasm/mend_tests.rs:214, 245](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/sim/src/track/wasm/mend_tests.rs#L214-L245), [wasm/tram_tests.rs:109](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/sim/src/track/wasm/tram_tests.rs#L109): all either pass empty `runs`, edit `runs`/`path`/`tph`/`fast`/`turnaround_s`, use bus lines, or set a disconnected stop not in `runs`; all still get what they need. *(Note: `wasm/trackplat_tests.rs:33` is a local helper `fn set_line`, not `Network::set_line`.)*

---

### 2. Can `stops_from_runs` say "matches" when `stops` is stale/edited for the network?

**Yes.** Because `stops_from_runs()` ([runs.rs:1168-1170](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/sim/src/track/runs.rs#L1168-L1170)) accepts *both* `stops_given(false)` and `stops_given(true)`:

1. **Concrete shape (dropping a return-side stop):** Non-exact open line with `runs[0] = [A, C]`, `runs[1] = [C, B, A]`, where `B` is a return-side one-way stop (`simple_asymmetric == false`, so stored `stops == [A, B, C]`). A legacy caller/test that edits `d.stops = [A, C]` (intending to drop `B`) without touching `d.runs` hits `d.stops == d.stops_given(false)`, so `stops_from_runs()` returns `true`, `autofill` is skipped, and `sync_stops(self)` immediately puts `B` back (`[A, B, C]`).
2. **Concrete shape (adding a return-only loop stop to `stops`):** Non-exact open line with `runs[0] = [A, C]`, `runs[1] = [C, B, A]`, where `B` sits on a separate return-only loop/branch (`simple_asymmetric == true`, so stored `stops == [A, C]`). A caller (such as `stop_every_pass` in [wasm/saves.rs:53](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/sim/src/track/wasm/saves.rs#L53)) that sets `d.stops = [A, B, C]` without touching `d.runs` hits `d.stops == d.stops_given(true)`, so `stops_from_runs()` returns `true`, `autofill` is skipped, and `sync_stops(self)` reverts `d.stops` to `[A, C]`.

---

### 3. `spot_past_split` change

In [wasm/crossovers.rs:1075-1133](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/sim/src/track/wasm/crossovers.rs#L1075-L1133):
- **Can it refuse a crossover a player would expect?** Yes, in two concrete cases:
  1. **Short parallel neck before a fork/loop:** Two singles acting as a double (<= `TRACK_PITCH_MAX_M` = 20 m apart) for long enough to fit a crossover (e.g. 50–80 m), which then diverge within `want` (~60–110 m) past `a_at`. Notably, even in `aggressive` mode (where the crossover itself only needs `least = min_radius_s_len(...)`, much shorter than `want`), line 1131 still checks `pos_on_a(d_far + want)` using the full normal `want`.
  2. **Wide split double (> 20 m):** Two parallel singles acting as a double track spaced > 20 m apart (e.g. flanking a canal or wide boulevard) are now refused (`TRACK_PITCH_MAX_M` = 20.0 m in [params.rs:56](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/sim/src/track/params.rs#L56)), though 20 m is consistent with the game's max track pitch.
- **Does it change any track-rules row's meaning?** No. R80's rule wording in [track-rules.md:164](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/docs/track-rules.md#L164) is unchanged (only its Check column swapped `t6313_a_line_turns_back_past_a_junction` for `t6930_wide_split_singles_get_no_crossover_offer`). Note also that per [T-6930.md:115-116](file:///C:/Users/anita/projects/maps/.tw-trees/t6930/trainworld/notes/T-6930.md#L115-L116), this change did not affect Helsinki L30 or any held save.

---

### 4. Is anything simpler?

Yes — as stated under *Simplicity first*: instead of adding `stops_from_runs()` / `merges_back` / `stops_given` in `runs.rs` and leaving mid-batch `sync_stops` corruption in `set_line_with_service`, restore inverse `Op::Line` data verbatim on `restore` / `unsketch` / `roll_back` (skipping `autofill` and mid-batch `sync_stops` when putting back an inverse). That touches fewer files, removes the `stops_from_runs` false-positive cases, and actually satisfies the stated undo/unsketch invariant for `line_stops` as well as `line_runs`.

VERDICT: FAIL - redo simpler: restore inverse `Op::Line` data verbatim on undo/unsketch/rollback (skipping `autofill` and mid-batch `sync_stops`) instead of adding `stops_from_runs` while leaving `line_stops` corrupted mid-batch.

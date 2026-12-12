VERDICT: simplest
- Reading the per-run split already stored in `runs[0]`/`runs[1]` in [runs.rs:411-643](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L411-L643) instead of re-deriving it on every stop edit adds no new state and touches only `autofill_in` and `sort_stops` (plus `swap_in`, see gaps).

2. edit time ok
- [runs.rs:473,509-523](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L473-L523): keeping interior stops in `keep` and counting only unkept stations in `needs_split` skips `plain_cycle` and E23's 2x per-station trials on most clicks; `sort_stops` ([lines.rs:154-180](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L154-L180)) is unchanged in shape; no whole-world scan or per-save work added.

3. derived state: none
- `runs` is already the stored source of truth and `stops` remains derived solely by `LineData::sync_stops` ([runs.rs:1008-1035](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L1008-L1035)).

4. visible: as asked
- Matches Anita's 12-12 goal ([TASKS.md:696](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L696)): loop clicks keep click order and run once, Sort stops re-decides splits, "N stations passed" works, no new controls or text, and the D4 out-of-order loop click question is surfaced as an Ask.

4b. limits: ok
- Edit bench compares this tree against master in the same run (2x rule per `trainworld/CLAUDE.md`); no fixed speed/memory threshold and no penalty or test limit removed.

5. gaps: two real bugs in `set_only` and `swap_in`, plus a minor T-6299 shared-files omission:
- **`set_only` breaks `sort_stops` on `one` stops and half-pinned interior stops ([runs.rs:414,468](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L414-L468), [lines.rs:149,158](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L149-L158)):**
  1. `player_one` requires `had_r1` (`!old[1].is_empty()`). On a line with a player-set one-way stop (`one: true`) in run 0 and no `Pinned`/`one` stop in run 1, `set_only(&d.runs)` empties `base[1]`, making `had_r1 == false` and silently reverting that `one` stop to both runs on `sort_stops`.
  2. On a two-way interior stop that is `Pin::Pinned` in one run and `Pin::Auto` in the other (created by platform/chip picks in [platforms.rs:454,462](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L454-L462) and [stopchip.rs:52](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stopchip.rs#L52)), `set_only` drops the `Auto` copy; if `base` has `had_r1` and that stop sits interior in `base[0]`, I-kept treats it as single-run and drops it from the other run.
  - **Fix:** Drop `set_only`; pass a `keep_split: bool` to `autofill_in` (false from `sort_stops` and hint callers, true from stop edits) while keeping `autofill`'s 5-arg signature unchanged so no hint caller or T-6299 file is touched.
- **`wasm/standin.rs` `swap_in` ([standin.rs:59-78](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/standin.rs#L59-L78)):** listed in the Readers table, but `swap_in` rewrites `s -> m` in `d.runs` *before* calling `autofill(net, &d.runs, &order, d.one_way, None)`. Under I-kept, `autofill_in` sees `m` as an existing interior stop in `old0`/`old1` and keeps `m` there instead of re-splitting `m` or finding a stand-in (`s`) for the other run ([track-and-service.md:1583](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L1583)).
  - **Fix:** Remove `s` from `d.runs` (instead of rewriting `s -> m` in place) before `autofill`, so `m` is decided as a new stop while all other stops stay kept.
- **T-6299 overlap check ([T-6299-plan.md:200-210](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6299-plan.md#L200-L210)):** **No shared function** is verified (`runs.rs`: `autofill_in` vs `open_ends`/`legacy_kept`; `wasm/lines.rs`: `sort_stops` vs `set_line_with_trains`; `autofill` calls in T-6299's files are empty `old` at [cycle.rs:144-148](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L144-L148) and hinted at [mend.rs:192](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L192)). Minor: [T-6283-plan.md:127](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6283-plan.md#L127) should also note `runs.rs` and `docs/track-and-service.md` as shared files (different functions/sections, rebase only).
- Readers table, done commands, fixture, and pricing/charging: verified complete against `git grep` ([crossovers.rs:1740-1741](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L1740-L1741) confirmed empty `old`; no step added after an edit).

CHECK: PASS WITH FIXES

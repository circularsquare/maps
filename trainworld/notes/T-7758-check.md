VERDICT: simplest

1. **Simplest model:** Opening a clip through the same save-open body (`saves.rs#open_save`, without `progress::during_load()`) deletes `paste`'s parallel 35-line repair list ([copy.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/copy.rs#L152-L195)) instead of keeping two lists in sync. `progress::step` is already a no-op when `during_load()` is not active ([progress.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/progress.rs#L78-L93)).
   rule: A copied selection opens with the same old-save repairs as opening a save; exceptions: none.

2. **Edit time:** edit time ok
   `open_save` runs only inside `TrackApi::paste` once per paste on a temporary `TrackApi` sized to the clip; no other edit, preview, or trial calls it.

3. **Derived state:** derived state: none
   The temporary `TrackApi` is created, opened, copied into `self` via `place_ids`, and dropped before `paste` returns.

4. **Visible extras:** visible: as asked
   No strings, UI changes, or track rule rows; old clips simply open with the same repairs as their save.

5. **Limits:** limits: ok
   No fixed speed/memory thresholds, no removed penalties or test limits, no loosened refusals, no new or rewritten track rule rows.

6. **Gaps:** gaps: one dead-code omission and two minor plan inaccuracies:
   - **Fix required — delete `Network::fill_waiting`:** [copy.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/copy.rs#L195) is the sole caller of `Network::fill_waiting` ([migrate_runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/migrate_runs.rs#L88-L99)). Removing the call without deleting `fill_waiting` leaves dead code (compiler warning). Add `trainworld/sim/src/track/save/migrate_runs.rs` to Production files / Deletes and remove `fill_waiting`.
   - **Minor fix — `TrackApi::new` args in `paste`:** The plan says to make the temporary `TrackApi` "with the clip's origin and side of running (as `clip()` does)" ([T-7758-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7758-plan.md#L11)), but `paste` has not decoded the clip yet; `self.w.net` is the target game, and `open_save` replaces `tmp.w` from `save::decode_at(bytes, level)` ([saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L258-L284)), which carries the clip's own origin and `right_hand`.
   - **Minor fix — free-track claim:** The plan says `lay_old_loops`, `lay_old_passing`, and `mend_old_cycles` run only at 0.4 levels ([T-7758-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7758-plan.md#L13)), whereas on master `mend_old_cycles` also runs below `LOOPS_LEVEL` (80) or when `conns_old` (`< STORED_JOINS_LEVEL`, 94) breaks lines ([saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L318-L320), [saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L357-L362)), and `lay_old_loops`/`lay_old_passing` gate on station state ([load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L294-L300)). The conclusion still holds because `ops_for` clears `built` on every pasted piece and station ([copy.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/copy.rs#L331-L333), [copy.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/copy.rs#L359-L361)), so nothing becomes built for free.
   - **Verified ok:** `paste` callers match (`clockEdits.ts:446`, `clock.worker.ts:693-700,750-753`, and the five Rust test files named in Stop rules). `convert_frame` ([frame.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/frame.rs#L20-L30)) writes bytes directly, so its bundle/crossover step stays. `cut_singles_join_on_load` ([mend_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L1473-L1560)), `t7381_paste_beta_split_clip_keeps_directions` (helper inside an existing `#[test]` at [conns_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/conns_tests.rs#L1678), so unnamed test count does not rise), and `artifacts/trainworld/scratch/t7381/sg-beta105.net` all exist as cited.

## Goals

- Task T-7758 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L361-L364)) names no goal id in its head tag.
- goals: none further away

CHECK: PASS WITH FIXES

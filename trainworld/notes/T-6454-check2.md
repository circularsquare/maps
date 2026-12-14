VERDICT: simplest
Test-only step timers added to the existing `#[cfg(test)]` counter module ([mod.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/mod.rs#L112-L132)) and read by L1's existing native probe ([scan_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/scan_tests.rs#L64-L210)); zero production code or WASM changes, and replaces the dead [notes/T-4441/](file:///C:/Users/anita/projects/maps/trainworld/notes/T-4441) patch/driver.

2. edit time ok
`scans` ([mod.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/mod.rs#L112)) and every call site are under `#[cfg(test)]`, so game/WASM builds compile out all timers (`agent_cargo.py check` also verifies non-test `--lib` builds). No whole-world scans added; tests add ~40 `Instant::now()` calls per edit.

3. derived state: none
Only a thread-local test accumulator emptied by `take_steps()` in the probe.

4. visible: as asked
No production behaviour or player-visible change.

4b. limits: ok
All L2 stop rules (a)-(d) compare within the same run (unnamed vs biggest named step, "of which" vs enclosing step, `services_begin` call count > 1); no fixed speed/memory threshold, and no penalty, rule, or test limit removed.

5. gaps:
- **Stale function names in `world/history.rs` (master moved since `26629e709`):** `apply_paid` and `commit_priced` no longer exist; they are now unified into `commit_edit` ([history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L81-L139)), called via `TrackApi::commit` ([edits.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L99-L130), called by `run` at [edits.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L134)). Current line numbers: `commit_recorded` [:538](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L538), `commit_with` [:1032](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1032), `services_begin` [:1142](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1142), `services_weekend` [:1261](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1261), `services_settle` [:1275](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1275), `services_time` [:1358](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1358), `edits.rs#settle` [:352](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L352).
- **Top-level sum & stopwatch scoping:** `commit_edit` (whole) encloses `commit_with`, `services_*`, and `extra`, so it must not be included in the `tw.*` top-level sum (subtract it from the row to print `edits.rs`'s part, or sum only non-overlapping `tw.*` steps). Likewise, each timed function must keep its own local stopwatch (`&mut Instant` as in [instrumentation.patch](file:///C:/Users/anita/projects/maps/trainworld/notes/T-4441/instrumentation.patch#L59-L63)), not a single shared stopwatch, so nested "of which" laps do not reset outer top-level laps.
- **Minor readers omission:** `crate::track::scans` is also read in [stop_edit_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stop_edit_tests.rs#L130) (unaffected since `take`/`note` stay as is).
- **Verified ok:** `t6454_click_split_probe` calls `allow_invariant_breaks()` ([scan_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/scan_tests.rs#L94)), so `#[cfg(test)] self.test_lines_clean` ([history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1043)) is a no-op; deleted `notes/T-4441/{instrumentation.patch,drive.mjs,build.py}` have no code or allowlist readers; T-6460 overlap ([T-6460-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6460-plan.md#L136-L141)) matches (shared `scan_tests.rs#t6454_click_split_probe` with L2 landing first per `TASKS.md:186`, disjoint functions in `world/history.rs`, and `wasm/edits.rs` untouched by L2); done command and fixture are valid.

CHECK: PASS WITH FIXES

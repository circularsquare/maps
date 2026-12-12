VERDICT: simplest
Pinning `Pass::search` on `k <= k0` reuses its exact stop/via/shunt/`lend` transition rules in two production files ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L691-L872), [load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L69-L76)) instead of duplicating them in a separate run-0 walker. Storing returns once already happens on save; the task targets first load of old saves with no stored returns and requires routes and mended lines unchanged.

2. edit time ok
`on_track_from` is called only in `TrackWorld::reload_with` ([load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L27-L77)), never during edits, trials, or previews. Normal callers (`route_cycle`, `route_cycle_under`, `propose_cycle`, `on_track`) run unpinned; `State` ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L398-L403)) stays 24 bytes on 64-bit (`start` 8 + `PathEntry(u64)` 8 + `k` 2 + `lend` 1 + `pin_idx` 2 = 21 <= 24).

3. derived state: none
`Pin` and `Pass::pin` live only for one `on_track_from` call during `reload_with`; nothing is stored on `Network`, `LineData`, or `TrackWorld`.

4. visible: as asked
First load of old saves spends less time on "deriving the network" with identical routes, returns, mended lines, and broken lines; no new UI or player text.

4b. limits: ok
All stop rules ([T-6282-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6282-plan.md#L132-L142)) compare against master's run in the same session (no fixed seconds/memory threshold; 54% is relative to master's step). `CYCLE_SETTLE_MAX` and all routing penalties/rules stay unchanged.

5. gaps: two small fixes in `net/cycle.rs` (readers table, done command, callers/tests, fixture, and edit-pricing all verified clean: every reader of `State`, `Pass::new`, `Pass::search`, `search_one`, `route_lap`, `route_cycle_in`, `CycleInput::on_track`, and `reload_with` matches `git grep`; T-6017 is already landed on master):
- **Both-ways loop `lap1` cap propagation:** [route_cycle_in](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L991-L1002) runs `lap1` unpinned after `lap0`. Because `on_track_from` runs the pinned check with `no_partway = false`, an exact circle loop's `lap1` could hit `CYCLE_SETTLE_MAX` under `no_partway = false` where master's `lap1` with `no_partway = true` would not. If `lap1`'s `capped` is not OR'd into `Pin::capped`, `on_track_from` would see an uncapped `None` and falsely skip the full search. Fix: propagate `lap1`'s `capped` into `Pin::capped` without pinning `lap1`'s path.
- **Run-0-to-run-1 step predicate wording:** [T-6282-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6282-plan.md#L47-L49) says both "a step from a run-0 state (`k <= k0`) is allowed only if the entries it adds equal the pin's next entries" and "a step that leaves run 0 (`k2 > k0`) is allowed only from the pin's last entry." At `ku == k0` with `at_stop` (`k2 == k0 + 1 > k0`, [cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L770)), the step enters run 1 so `q` is not a run-0 entry. Fix: scope the entry-match check to steps staying in run 0 (`k2 <= k0`), and the `pin.len() - 1` check to steps leaving run 0 (`k2 > k0`).

CHECK: PASS WITH FIXES

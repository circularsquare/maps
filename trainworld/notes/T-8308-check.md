**1. Seeded pass 1 & cases**
- **Full circle** (`feeder = [Some(0), Some(1)]`) and **one-way circle** (`live_runs() == 1`, `feeder = [Some(0), None]`, [boarding.rs:1608-1619](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/boarding.rs#L1608-L1619)): right — pass 1 seeds stop 0 with `aboard` under stop 0's mask ([boarding.rs:1758-1769](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/boarding.rs#L1758-L1769)), so `through` carries the full steady-state load into pass 2.
- **Open line, one end carrying on** (`rides_on = [true, false]`, `feeder = [None, Some(0)]`): right — run 0 runs unseeded to produce exact `through[0]`, and pass 2 replaces run 1's seeded pass 1 (run 1's pass 1 is discarded, harmless).
- **Last trains of a day**: right relative to today — `aboard` is masked to service hours in pass 1, and in pass 2 `carried(t)` ([boarding.rs:1824](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/boarding.rs#L1824)) behaves as today (when `!warm`, `carry_out` past `t0 + DAY` still does not wrap to `[t0, t0 + lap)`, and overnight shutdowns drop post-last-train `carry_out` unless `warm`).
- **Lines without a fed run**: bit-for-bit unchanged (`alight_shares` starts `on = 0` when `!fed`, [boarding.rs:1544](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/boarding.rs#L1544)), **provided** `simulate_with` gates seeding on `fed && carry_in.is_none()` (or passes `Some(&[])` when `!fed`) so float noise in `aboard` cannot leak into unseeded runs.

**2. Always running pass 2 for a fed run**
- Necessary whenever pass 1 was seeded, otherwise the stand-in `aboard` remains baked into `arrivals[0]` and loads when `through[p].is_empty()` ([boarding.rs:1661](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/boarding.rs#L1661)).
- Changes no figure vs skipping pass 2 without a stand-in (both run `carry_in = &[]` with unseeded `arrivals`); extra cost is one `simulate_with` only on fed runs with zero carry-out all day (negligible).

**3. First check points**
- All answered: Issues alerts, past-24h decrease, connecting-line transfer timing, and hover/sample/crowding readers ([T-8308-plan.md:33-39](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8308-plan.md#L33-L39)); `loads.length === board.length` guard ([T-8308-plan.md:20](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8308-plan.md#L20)); `S`-undercount resolved by seeding ([T-8308-plan.md:22-31](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8308-plan.md#L22-L31)); `wasm/boarding.rs` comment and `boarding/tests.rs:756` literal/call ([T-8308-plan.md:46-55](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8308-plan.md#L46-L55)).

VERDICT: simplest

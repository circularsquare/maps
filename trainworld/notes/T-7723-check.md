1.
VERDICT: simplest
One `u8` hill factor per zone (`zone_hill`, omitted when flat = 1, so no old model stays beside it) and one unified zone-speed helper replacing the `density().map(place_min_per_km)` copies across demand is the simplest model; folding slope into `drive_near`/`drive_far` breaks road km pricing/display and buses, and per-pair line slope ties (a) at 1 byte/pair instead of 1 byte/zone.
rule: In steep country, main roads and highways slow down by the average steepness around the two ends of a drive (and buses slow on steep main roads and highways too); exceptions: first and last 2 km of local streets stay flat (**keep** — avoids slowing short town drives by valley walls), ground with a big highway (GRIP4 `tp1 >= 25`) and drawn trunk roads/busways count as flat (**keep** — engineered motorways/busways aren't winding mountain roads), and slope ≤ 3° counts as flat (**keep** — leaves flat and gentle ground unchanged).

2. edit time ok
In [mode.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/mode.rs#L460) `dd[q][2]` already has three spare `0.0` slots (`[free, 0.0, 0.0, 0.0]`), so the hot loop ([mode.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/mode.rs#L1002-L1006)) bakes the factor into main-road speeds and adds one add + one mul per 8-trip SIMD block for the highway middle. On the bus side, [bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L1575-L1580) samples `StreetGrid` in its existing step loop; no new scan or per-edit work.

3. derived state: none
`zone_hill` is static pack data loaded at pack/grid init; the per-zone speed vectors ([kernel.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel.rs#L909), [mode.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/mode.rs#L354), [everyday.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/everyday.rs#L1419), [cross.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/cross.rs#L219)) and `Pace` steps ([bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L1575)) already exist and rebuild on their existing paths.

4. visible: as asked; controls: none new
Anita approved the softer `/30` factor including buses on 01-01 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L23-L24), [T-7723-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7723-plan.md#L10-L12)). No UI controls are added.

5. limits: ok
Stop rules compare against master (`edit-work.mjs` no worse than master; flat ground and non-steep lines on the two player saves unchanged), no penalties/refusals/test limits are removed, and 0 track rule rows change (the new demand rule row after M76 in [demand-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/demand-rules.md#L193) is 24 words).

6. gaps: missing production file (`intercity.rs`) and `ride_zones` wiring, missed callers (`t1056_ceiling.rs`, `frontier.rs`, and track tests), missing docs heading for new tests, bus-floor vs hill-divisor order unspecified, and `edit-work.mjs` only measures track WASM.
   - **Missing production file & wiring**: [intercity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity.rs#L224-L295) (`ZoneRaw`/`ZoneIn`) deserializes `.market.json` and defines `Streets` ([intercity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity.rs#L986-L990)), which must carry the hill/highway figure for `local_drive` ([costs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/costs.rs#L112-L114)) — add `intercity.rs` to Production files. Also clarify how [intercity/api.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/api.rs#L147-L170) `ride_zones` gets `zone_hill` onto its 2 km `g.kz` zones when the market pack only stores `zone_hill` per 6 km market zone.
   - **Missed callers / readers**:
     - [t1056_ceiling.rs](file:///C:/Users/anita/projects/maps/trainworld/checks/ceiling/t1056_ceiling.rs#L143-L187) calls `place_min_per_km` (:143, :173) and `drive_min_f` (:162, :187); update it (or keep a flat wrapper) if `drive_min_f`'s signature changes.
     - Changing `add_pack_streets` / `StreetGrid::from_zones` signatures in the bus half breaks [frontier.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/frontier.rs#L116) (production binary), [bus_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/bus_tests.rs#L544-L1160) (7 sites), [streets_rework_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/streets_rework_tests.rs#L19-L79) (3 sites), [util.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/util.rs#L315), [bus/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus/tests.rs#L318), and [streets/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/streets/tests.rs#L57-L100).
     - `Zones { ... }` literals in [gravity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/gravity.rs#L196-L935), [kernel/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/tests.rs#L1258-L1307), and [routes.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/routes.rs#L1046) need the new field; minor line drift: plan cites `trip.rs:708`, now [trip.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/trip.rs#L724).
   - **Bus floor interaction**: [bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L1707-L1732) clamps moving speed at `lane` (25 / 35 km/h) via `bus_kmh_at`. State whether the hill factor divides the car speed *before* the `lane` floor (can leave buses faster than cars on steep dense main roads) or divides the resulting bus speed *after* it.
   - **Docs heading for new tests**: Name the docs headings the new tests' comments will cite (e.g. `docs/demand-rules.md` "Roads, water and parking" M75–M76 + new row; `docs/track-and-service.md` for the bus test).
   - **Master claims & commands**: Verified `pack.rs:294-296` ignores unknown arrays, `joint_gravity`/`joint_solve`/`joint_balance` don't read drives, and `slope60.npy`/`grip4.npz` exist in `trainworld/data/built/market_drives/`. Note [edit-work.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/edit-work.mjs#L21) instruments `app/src/wasm/track/sim_bg.wasm` (track WASM only), so it checks the bus half, not the demand hot path; both `edit-work.mjs` and `agent_cargo.py test` are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L63-L90).

## Goals
No `{goal:...}` tag on T-7723 in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L23).
goals: none further away

CHECK: PASS WITH FIXES
END OF ANSWER
No change to the review above (the background directory listing of `trainworld/data/work` completed as expected; `slope60.npy` and `grip4.npz` are in `trainworld/data/built/market_drives/` as noted).

CHECK: PASS WITH FIXES

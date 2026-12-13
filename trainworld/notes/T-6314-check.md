VERDICT: simplest
The plan touches only two functions in [spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L215-L301) (`lanes_around_in` and `lane_shifts`) and adds no new stored state or repair pass (`Station::spread` is already stored once). The problem below is not excess complexity, it is that I1 as specified breaks on existing spreads.

2. edit time ok
`spread_push_at` ([drawn.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/drawn.rs#L171-L173), [drawn.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/drawn.rs#L141-L155)) reads the lazily cached `spread_all()` per-piece index ([spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L1581-L1625)), and `lane_shifts` stays linear in the run's lanes. No whole-world scan inside a loop or whole-save work on edit/preview.

3. derived state: none
No new derived state is added; `spread_index` already exists and is invalidated when `Station::spread` changes.

4. visible: a double drawn 8 m beside a station no longer moves when the station's island pushes its own tracks 3 m (and adding platforms on the beside tracks re-spreads the whole station from its new middle, so the first tracks' S-curves can shift); under I1 as written, a separate parallel line laid 9–11.5 m away would also join a spread station on click.
Stated in [T-6314-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6314-plan.md#L73-L77); the separate-line join follows from `beside_level` ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L1230)).

4b. limits: ok
No stop rule uses a fixed speed or memory number, and `LANE_GAP_M` (8.5 m) is not removed (though I1 inadvertently bypasses it for separate lines at 9–11.5 m; see gaps).

5. gaps: two concrete bugs in I1 that break existing spread stations and `t5088`, neither listed under what breaks.
- **I1 splits every already-spread island station in half:** `TRACK_PITCH_M + PLATFORM_STRIP_M` is `4.0 + 6.0 = 10.0 m` ([params.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/params.rs#L54-L70)), which is wider than `lane_gap_max` = `LANE_GAP_M` = `8.5 m` ([corridor.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/corridor.rs#L14), [corridor.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/corridor.rs#L335-L342)). Comparing drawn offsets against `gap_max` in `lanes_around_in` ([spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L289-L296)) breaks the run between the two tracks of piece `e` itself (`+5 m` vs `-5 m`), dropping `e`'s right track into `out[1]` and failing the plan's own test assertion #1.
- **I1 breaks `t5088_two_spreads_past_lane_gap_cannot_squeeze_gap_below_pitch` ([spread_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/spread_tests.rs#L1185-L1198)):** `e1` and `e2` are parallel doubles laid 13 m apart (9 m inner gap, `> 8.5 m` so separate runs). After Island A spreads `e1` by ±3 m, the drawn gap from `e1`'s south track (`-5 m`) to `e2`'s north track (`-11 m`) is `6.0 m <= 8.5 m` — closer than a jogged beside piece's `8.0 m`. Even if the first bug were patched with `min(laid, drawn) <= gap_max`, `e2` would still enter `e1`'s run and join/coordinate instead of refusing `NoRoomToSpread`.
- **Readers, done command, fixture, pricing:** every `lanes_around` / `lane_shifts` caller in `trainworld/sim/` matches the plan's readers table; the done command and fixture ([beside_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/beside_tests.rs#L113-L172)) are valid; no new post-edit pricing/charging step is added.

CHECK: FAIL

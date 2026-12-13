VERDICT: simplest
Reuses `edge_bundle` already written once by `beside_bundle` ([route.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L153-L176)) and saved in `LBN1`, touching only `lane_gap_max` ([corridor.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/corridor.rs#L335-L342)) and `lane_shifts` ([spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L769-L825)). No new stored state, no derivation from `Station::spread`, and no repair pass.

2. edit time ok
`lane_gap_max` already reads `edge_bundle` for both lanes ([corridor.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/corridor.rs#L336)); I1 adds no lookup, and I2 stays linear in the run's lanes.

3. derived state: none
No new derived state; `edge_bundle` and `bundle_members` are already maintained together ([store.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/store.rs#L582-L604)).

4. visible: a double drawn 8 m beside a station no longer moves when the station's island pushes its own tracks 3 m, adding platforms on the beside tracks re-spreads the whole station from its new middle (shifting the first tracks' S-curves), and a 3+ track route drawn beside a spread station still does not join (not bundled at [route.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L222)).
All three are stated in [T-6314-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6314-plan.md#L54-L58) and [T-6314-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6314-plan.md#L137-L147).

4b. limits: ok
No stop rule uses a fixed speed or memory number. `LANE_GAP_M` (8.5 m) stays intact for unrelated pieces, and removing the gap cap between two pieces of one bundle remains bounded by `reach` (136 m), `LANE_PARALLEL_M`, level, family, and `whole` ([spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L228-L266)).

5. gaps: none
- **All six earlier findings resolved:** I1 reads no drawn offsets (no island split, `t5088` and unrelated 9–11.5 m parallel lines keep 8.5 m), is symmetric in `a` and `b` (`beside_level` / `lanes_at` work from the jogged piece), does not depend on `Station::spread` (no split after re-spread drops zero pushes), and reads no S-curve ends (no `span_e`/`span_f` reach, sign, or loose-end bugs).
- **Implementation detail already covered by plan:** keeping `joined` (same piece / corridor) on the `TRACK_PITCH_MAX_M` pitch branch before returning `f64::INFINITY` for `!joined && ba.is_some() && ba.id == bb.id` ([corridor.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/corridor.rs#L335-L342)) preserves `t5413_deleted_inner_tracks_clamp_lane_gap` ([template_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/template_tests.rs#L175-L189)) even if a 3+ track piece shares a bundle with a beside double.
- **Readers, done command, what breaks, fixture, pricing:** every `lane_gap_max`, `lanes_around(_in)`, and `lane_shifts` caller in `trainworld/sim/` matches the plan's readers table; `beside_curves_round_a_station` ([beside_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/beside_tests.rs#L113-L172)) and `jog_corners` ([beside.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/beside.rs#L322-L340)) give a flat parallel top over `[1900, 2100]`; `t5088`, `t3976`, and `t4941` match the plan's analysis; done command is valid; no new post-edit pricing step.

CHECK: PASS

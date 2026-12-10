### Weighing the `home_at` fallback & T-6062 note (2)
- **What master actually does:** On an unbuilt blueprint piece (`edge_built[e] == false`), every `TrackRec` has `planned: false` ([tracks.rs:167](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/tracks.rs#L167), [crossings.rs:285](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossings.rs#L285): `planned: d.built`). `anchor_laid(piece, along, one, false)` ([net/stations.rs:601](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L601)) therefore **already lays platforms and homes stations on blueprint pieces on master** (confirmed by [platpic_tests.rs:444-450](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platpic_tests.rs#L444-L450), which places a blueprint station on a blueprint piece and has to call `unhome` to make it by-axis).
- **When `home_at` actually returns `None`:** Only when a **constructed** piece (`edge_built[e] == true`) has *all* its `TrackRec`s marked `planned: true` (T-4085/T-4520 planned tracks on a built piece; normal `add_track`/doubling always leaves at least one `!planned` track). T-6062 note (2) conflated `TrackRec::planned` with unbuilt blueprint pieces.
- **Safety of the 1-line fallback (`anchor_laid(.., true)` when `anchor_laid(.., false)` is empty):** Safe and consistent with [docs/track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md) (R14, R15, R54) and T-4849: `on_planned` ([net/stations.rs:368-373](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L368-L373)) skips `r.planned` tracks in `platform_tracks_now`, `station_tracks` ([net/stations.rs:320-335](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L320-L335)) prices them via `anchor_followed(..., true)` (`edge_planned` is true on `edge_built && any_planned`, [compile.rs:323-325](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L323-L325)), `anchor_followed(..., false)` ([net/stations.rs:524-553](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L524-L553)) returns `None` when `usable_n == 0` so it keeps the platforms until Construct, and `entry_built` ([compile.rs:339-342](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L339-L342)) prevents routing on `r.planned` tracks. No reader assumes blueprint pieces have no platforms.

---

### Landing A (T-6099: stations on blueprint track take their home piece)

VERDICT: simplest
Evidence: One 1-line fallback in `home_at` ([net/stations.rs:465-468](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L465-L468)) plus pure deletion of dead by-axis-on-track / `StationClear` paths ([crossings.rs:323-370](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossings.rs#L323-L370), [oneway.rs:509-609](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/oneway.rs#L509-L609), [draw.rs:133-260](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/draw.rs#L133-L260)).

edit time ok
Evidence: Removes `way_station_ops` (which sketched/unsketched on every one-way edit, [oneway.rs:549-589](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/oneway.rs#L549-L589)) and the station loop in `segment_ops` ([crossings.rs:315-346](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossings.rs#L315-L346)). `home_at`'s fallback runs only when `anchor_laid(.., false)` is empty.

derived state: none
Evidence: Platforms are stored once on `StationData::at` (`PlatformAt::On`), no new caches or flags.

visible: as asked
Evidence: Note that blueprint-piece end/joint stations already get their home piece on master (see above), so players will see no change on normal blueprint pieces; only the obsolete `StationClear` joint-move disappears (already unreached since T-5861).

limits: ok
Evidence: No fixed speed/memory thresholds; stop rules compare against master in the same run or cap unexpected test failures.

gaps: fixture/stop-rule mismatch on `t5862_blueprint_end_station_takes_its_home`, plus 3 missed test/code sites:
1. **Fixture will trip its own stop rule:** `straight(2, 3000, &[])` (blueprint) has `r.planned == false` ([tracks.rs:167](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/tracks.rs#L167)), so the station is already homed on master before step 1. To test the `home_at` fallback, build a constructed piece whose tracks all have `r.planned == true` (or drop the "stop if already homed" rule if only verifying the blueprint-piece invariant).
2. **`bundle_ways_tests.rs` Part A also breaks:** [bundle_ways_tests.rs:260-284](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/bundle_ways_tests.rs#L260-L284) (Part A) sets a by-axis station directly and tests `way_station_ops` -> `pinned_at`; the plan only says Part B goes. The whole `t4980_vote_sharing_way_at_by_axis_station_pins_or_moves` test must go.
3. **`platpic_tests.rs:572-579` breaks in A, and `platforms_move` mismatch:** `t5444_drag_targets_match_move_platform_on_every_station_shape` ([platpic_tests.rs:567-606](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platpic_tests.rs#L567-L606)) tests `old_node_station` with `Slot` and by-axis shapes against `move_platform`; drop those `old_node_station` rows in A, and make `platforms_move` ([platpic.rs:501-509](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platpic.rs#L501-L509)) check `self.w.net.home_of(n).is_some()` (not `!d.at.is_empty()`) so it matches `move_platform` while `Slot` still exists until B.
4. **Orphaned helper:** `fresh_nodes` ([draw.rs:263-273](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/draw.rs#L263-L273)) and its three calls ([crossings.rs:34, :54](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossings.rs#L34), [oneway.rs:492](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/oneway.rs#L492)) only existed to release `with_clear`'s joints and can be deleted in A.

---

### Landing B (T-5862: delete slot stations and the station turning code)

VERDICT: simplest
Evidence: Pure deletion of `PlatformAt::Slot`, `slot_station`, `slots_moved`, `plats_renamed`/`plats_moved`, `axis_relay_ops`, `shift_slot_stations`, `removed_slot_stations`, `links.rs` Step 2 fixed point, and `validate.rs` `slots_ok`, leaving one stored platform form on track (`PlatformAt::On`).

edit time ok
Evidence: Deletes branches and the fixed-point loop in `links.rs#plan_removal` ([links.rs:949-980](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L949-L980)); adds no scans or work.

derived state: none
Evidence: Pure deletion; no new state.

visible: as asked
Evidence: Nothing visible changes in normal play; save format unchanged.

limits: ok
Evidence: No fixed speed/memory numbers; `validate.rs` tightens (`slots_ok` removed, [net/validate.rs:295-307](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs#L295-L307)) rather than loosening.

gaps: three small reader/grep/doc omissions:
1. **Re-export missed in readers/files:** `world.rs:31` ([world.rs:31](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world.rs#L31)) re-exports `plats_renamed` (the compiler will flag it).
2. **Done-command grep false-positives:** `git grep -e slot_station ...` will match test name `t6062_old_slot_station_converts_before_runs_are_made` ([save/tests.rs:2441](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/tests.rs#L2441)) unless word-bounded (`-w` or `slot_station(`), and comments naming deleted symbols must be updated ([net/stations.rs:576, :644](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L576), [wasm/platpic.rs:138, :151, :155, :203, :500](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platpic.rs#L138), [wasm/platpic_tests.rs:957](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platpic_tests.rs#L957), [world/impact.rs:149](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/impact.rs#L149), [world/ops.rs:65](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L65), [world/impact_tests.rs:556](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/impact_tests.rs#L556)).
3. **Docs:** Explicitly include [docs/track-and-service.md:357](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L357) (names `removed_slot_stations` and slot-station removal rules) and [docs/architecture.md:738](file:///C:/Users/anita/projects/maps/trainworld/docs/architecture.md#L738) ("its track by slot").

CHECK: PASS WITH FIXES

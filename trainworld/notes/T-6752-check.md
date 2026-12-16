VERDICT: simplest
Reuses the stored platform's `platform_walk` ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L1319-L1323)) under the platform in `station_stretch` ([addtrack.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/addtrack.rs#L343-L391)) instead of `segment_step` + `station_joint`, and extracts `joint_layout` from `station_joint` ([addtrack.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/addtrack.rs#L196-L214)) so `keeps_neighbours` shares one owner of the node's frame. One production file (~50 lines).

2. edit time ok
`platform_walk(n)` runs once per `station_segment` call ([addtrack.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/addtrack.rs#L316-L341)), bounded by platform half-length + 1 m and reused across all `best_windows` trials. `keeps_neighbours` runs only at joints under the platform (two one-piece `station_layout` calls plus at most two `track_on` calls, same order as `station_joint` today). No whole-world scan or whole-save work.

3. derived state: none
Windows are computed on demand from the stored platform; new platforms are written to the home piece as today ([passing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs#L84-L113)).

4. visible: refusing Add passing tracks where a track starts or ends beside the platform on a new track's side (instead of laying tracks that end partway along it) wasn't explicitly asked for by Anita, though the plan flags it for an ack.
Today `station_stretch` returns `Some(wins)` when `segment_step` fails with `direct > 0.0` ([addtrack.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/addtrack.rs#L374-L377)), ending the passing tracks at the joint under the platform. Refusing there with the existing `PassingHere` message is required by R89 and R3 unless a separate design joins onto the third track.

4b. limits: ok
No fixed speed or memory numbers in stop rules; no penalty, rule, or test limit removed (R97 is reworded in place at 30 words, 0 rules removed).

5. gaps: one fixture detail in test 2 (and one minor `store_joins` note on 3-port nodes).
- Readers table matches master (`git grep` confirmed `station_stretch`, `station_segment`, `segment_step`, `station_joint`, `station_layout`, `fits`, `platform_walk`, `PlatformHop`, and R97). Done command matches `CLAUDE.md` ("Trip figures, sim" without `--full`). Pricing matches: both `passing_quote` ([passing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs#L65-L68) -> `station_add_quote` [addtrack.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/addtrack.rs#L393-L426)) and `passing_ops` ([passing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs#L74)) call `station_segment`, and `station_add_quote` already prices each piece by its own `edge_kind` and `tracks_share` delta. No new off-by-default setting.
- **Fix for test 2 fixture (`t6752_passing_tracks_cross_a_count_change_on_their_far_side`, [T-6752-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6752-plan.md#L129-L131)):** setting only "both double tracks" one way leaves the third track on the east piece with its laid way; if that way includes the opposite direction, `passing_sides` ([passing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs#L16-L32)) on the east piece asks for two new tracks while the west piece asks for one, so `keeps_neighbours` will refuse. Set all tracks on both pieces (including the third track) to the same one way.
- Minor note (not blocking 2-port count/kind joints): in `store_joins` ([conns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L651-L722)), step 1 (`side_fresh`) and step 2 (free fresh tracks joining a single or within `LEAD_M`) run inside the same `(pa, pb)` port-index loop; on a 3-port node under a platform where a third piece has a lower port index than `next_e`, step 2 can run before step 1 pairs `(cur_e, next_e)`.

6. goals: none further away
`T-6752` has no goal tag in its head line ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L838)). New R97 is 30 words, adds 0 rows and no "except"/"unless", and reduces special-casing under platforms (T8 not further away); all other goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) are unaffected or improved.

CHECK: PASS WITH FIXES

# T-5603 survey: join platform joints wherever an edit is applied

Read-only survey (no code changed, nothing run). Paths under `trainworld/sim/src/track/`.

**1. Invariant.** After every applied edit, and after loading, no joint that can be joined lies within half a platform
+ 1 m of an anchor's middle along its platform tracks: exactly the reach `check_anchor` refuses as `PlatformJoint`.
Any other joint stays where the player put it. Rows: R7 (a join concatenates profiles), R3 (it moves no rail), R32
(follow-ups go in the same edit), R36 (preview = edit), R14/R15; precedence 1 over 3 (a player's cut is never auto-joined).

**2. The one place.** `world/reroute.rs` `apply_rerouted_inner`, under `rerouted`. Every forward edit passes through it
(`apply`, `apply_priced`, `commit_local`, and every `trial*` via `apply_checked_core`, checked = rerouted = true). So
does loading: `loops.rs` `lay_old_loops` calls `apply_rerouted(.., true)`, which fixes T-5602. Put the join after
`anchor_follow_ops` (anchors already on their rebuilt tracks) and before `apply_spread_updates` (a spread sees the
joined piece), as a loop like the other follow-ups: `unjoin_near` → `apply_and_derive_with` → `merge_derived` → fold the
inverse into `inv`.
- Undo/redo: `restore` runs with rerouted=false and the inverse holds the joins, so both replay exactly.
- Previews: trials run the same step, so the preview shows the same join (R36). `sketch*` skips it (planning only).
- Pieces to look at (wider than today's): live `der.edges`, pieces at live `der.nodes` (a deleted branch or crossover
  leg leaves a 2-port node), their plain-joint neighbours, and the anchors the edit itself sets (`t.stations`).
- `wasm` is behind the `track-api` feature and `world` is not, so the join family moves to a new `world/join.rs`:
  `unjoin_near(_after)`, `joined_pis`, `joined_eases`, `heights_kept`, `concat_part_pis`, `plain_joint` (wasm/edits.rs),
  and `vertices_of` (wasm/stroke.rs:6). They only read the network.
- Watch: `plan_spread_edits` is made before the op applies and lists `resized_edges` by piece id. A join deletes
  neighbouring pieces, so filter on `edge_ok`.

**3. Production files.** world/reroute.rs, world/join.rs (new) + world/mod.rs, wasm/edits.rs, wasm/stroke.rs,
wasm/links.rs, wasm/stations.rs, wasm/draw.rs, wasm/crossovers.rs + wasm/route.rs (call sites), net/stations.rs, loops.rs.
- Own join calls deleted: `construct_batch`'s `platform_joins` call and `platform_joins` itself (links.rs:231-268), and
  `with_loops`'s call (stations.rs:825-827). `construct_cost` (wasm.rs:643) and the blueprint quote (money.rs:555) then
  get the joins from `trial`/`trial_with`.
- Kept, switched to the shared reach: placement's pre-join (stations.rs:653; it needs the joined chainage before the
  anchor is placed), `anchor_clear_of` (:883), `lengthen_op` (:1408), draw.rs:163. Not changed: dead-end and node
  reaches (stations.rs:643, 867), `extend_loop_op`, crossovers.rs:1810, links.rs:813.
- Cleanup: the `right` flag on `loop_tracks` and the T-5574/T-5579 comments (loops.rs:194, net/stations.rs:1168,
  links.rs:236, stations.rs:825).

**4. Reach.** `check_anchor` (net/stations.rs:1034) refuses a plain joint when `covered - half < 1.0`, so under
half + 1 m. `unjoin_near` joins while `gap < reach`, and reach is half + 2 m, so it erases a player's cut that the check
allows between half + 1 and half + 2 m. Fix: one `Network::platform_clear(n) = platform_len/2 + 1.0`, used by
`check_anchor` and every anchor join reach above. Same strict boundary on both sides.

**5. Structural?** It changes no field of Network, Tracks/TrackRec, LineSvc or Cycle, and doesn't touch the router or
cycle writer. So it is not structural unless it adds a scene to `wasm/tests/scenes.rs` (a shared helper). But
world/reroute.rs and wasm/stations.rs overlap most track fixes, so in practice it runs alone.

**6. Scenes** (docs/test-scenes.md). `single_curve`: T-5601's lengthening near the eased joint. `double_line`: Mid's
reach (a cut at half + 1.5 m stays), and a joint under the platform made joinable by a speed limit, blueprint toggle,
one-way/two-way or track-count rebuild. `y_junction`: deleting the branch leaves a far plain joint, nothing joins.
`eased_joint`: a joint that can't be joined stays.
Missing: T-5602's shape. A built double 0..1500 meets a single 1500..3000 kept off the centre line (T-5544's 2 → 1),
with a two-platform station on the single 60 m from the joint and its loop only drawn. Today it is the test-local
`offset_single_at_double` (wasm/lanes_tests.rs). Moving it into scenes.rs makes the task structural; keep it local.
T-5601 by the rules: join. Lengthening is a player act, the joint is the station tool's, and the join moves no rail.
Expect all four lengths to meet; one still refused means its joint can't be joined (eases or ramp), which is correct.

**7. Size.** About 120-150 min of one Opus agent (move ~250 lines, the step, the shared reach, deletions, 4-6 tests on
scenes, the full cargo test, an NYC figure diff since load changes), plus one Neon round. The token log has no minutes
for T-5579/T-5596/T-5544, so this is judged from T-5579, which took two runs for a narrower step.

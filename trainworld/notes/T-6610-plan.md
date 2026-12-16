# T-6610 plan: adding or removing a track at a station moves only that track

Rewritten 12-16 on master 5e156dc5b (T-6578, T-6580, T-6611, T-6634 landed), replacing the 12-15 plan and folding in
notes/T-6610-check.md's gap (Construct). Paths under `trainworld/sim/src/track/` unless they start with `trainworld/`.
Found by T-6519 (notes/T-6519.md, "Sorting the four isolated failures"). Nothing was run. **One landing, Astra, about
55 min.** No field of Network, Tracks/TrackRec, LineSvc or Cycle; no save level. Rules enforced: R3, R8, R90;
precedence 2 (placed rails stay) over 4 (looks).

## What happens on master
t4941 step 3 (blueprint island, `route(2)` + `TEMPLATE_ISLAND`): reduced to one track, the station keeps its platforms
on the surviving track k0, which keeps its +6 m push. Add a track on the right: `apply_raw` (`pushes_for_tracks`) copies
k0's +6 onto the new track k1, laid 4 m beside k0. `anchor_follow_ops` then relays one platform onto k1
(`anchor_followed`, "doubled"), so the station is in `followed_stations`. `apply_spread_updates` puts it in `soft`, and
`soft` gets a plain `compute_station_spread` with no `before` (`was` holds only player edits): a whole solve. The island
needs 10 m between k0 and k1; the solve splits the 6 m short evenly (`solve_shifts`' centre split), so k0 goes +6 to +3.
The same happens at Construct when k1 was added in the blueprint beside a built single: `anchor_followed` counts only
usable tracks, so the relay, and the 3 m move of a built rail, waits for Construct's planned-to-built flip.
T-6578's `spread_delta` alone does not fix it: with the platforms before the relay the solve's centre is k0, after it
the centre is between k0 and k1, so the delta still moves k0 3 m.

## Model and invariant
**Invariant: a relay the game makes (a followed station) never changes the push of a track that was usable at that
station before the edit; only a track the edit made usable (a new key, or a blueprint key built by Construct) gets its
push from the station's solve, set from its nearest kept track: that track's push plus the room the solve puts between
the two.** In t4941: k0 keeps +6, k1 gets 6 + (-3 - 3) = 0, so the rails are 10 m apart at the platform and k0 stays.
- A followed station is solved with T-6578's `before` path, `before` being its store and platforms as they are when the
  spread step runs (after the relay). Old solve then equals new solve, so every kept lane is pinned to its stored push,
  0 where it has none. The added-lane rule is the only new arithmetic.
- The removal half needs no new code: a pure loss is skipped already (`only_lost_gone_tracks`), and a station cut to a
  passing place (2 to 1) has no added track, so its one kept track keeps its push.
- Whole solve stays only where nothing is kept: a group with no kept lane, a stored push on a piece no longer live, or a
  result that leaves two lanes closer than the platform rule asks (`deficit`). An empty store is not a reason: a
  followed station with no push keeps its kept tracks at 0.
**Why nothing simpler works.** Skipping the spread for followed stations (as pure losses do) leaves k1 4 m from k0
inside an island platform. Laying k1 10 m out in `apply_raw` (dropping `needs_platform_strip`'s single-track
exception) holds 10 m along the whole piece, not only at the platform, and runs before the relay knows the faces.
Copying k0's stored record verbatim and solving only k1 would hide a solve that disagrees with the store instead of
letting I3 see it. Pinning kept lanes in the solve that already exists is one rule in one place.
**Track rules: rows added 0, wording changed 0, removed 0; 85 rows before and after.** R3 already says it ("A placed
rail moves only in an edit of that rail ... or an edit of its own station"), and R90's "(at least 10 m beside an outward
platform)" already gives k1's room. Only R90's code cell gains `net/spread/lanes.rs` `spread_delta`, and its test cell
the new Construct test.

## Changes
1. **world/ops.rs `plan_spread_edits`** (and `SpreadPlan`): the existing op walk also records, for each `Op::Edge` with
   data on a live piece, the `(piece, key)` pairs the edit makes usable: keys not on the piece before, and keys planned
   before and built in the new data. New field `SpreadPlan::added`, read before the edit like the rest of the plan.
2. **world/ops.rs `apply_spread_updates`**: followed stations leave the plain whole solve. Each is solved with
   `before` = `spread_before(sn, owner)` as the network stands at the start of the function and `added` from the plan,
   not strict (as `soft` is today). `surviving_nodes` keep today's whole solve.
3. **net/spread.rs `SpreadAsk`**: new field `added: Option<&[(u32, u8)]>` (None by default; the one explicit literal in
   `planned_spread_with` gets None). `spread_groups` passes it to `spread_delta`.
4. **net/spread/lanes.rs `spread_delta`**: with `added` Some, the empty-store early return does not apply; a stored
   push on a dead piece returns false (whole solve). An added lane takes the final shift of the nearest lane in the same
   `LaneShifts` whose track is not added, plus its own new shift minus that lane's; it never reads the copied push. No
   kept lane in the group: return false. The deficit check stays as it is. `station_track_shift`'s held call passes
   None and is unchanged.
5. **Docs**: track-and-service.md, the anchors paragraph, after "(a passing loop spreading onto two tracks)": "Such a
   relay keeps the push of every track the station already had; a track the edit added or built is set beside its kept
   neighbour with the room its platforms need (R3)." track-rules.md R90 code and test cells as above.

## Readers (search of master 5e156dc5b)
```
followed_stations   world/reroute.rs:142 (owner) 145 160; world/ops.rs:176 203
only_lost_gone_tracks world/reroute.rs:649 (owner) 145          (kept)
anchor_follow_ops   world/reroute.rs:263 (owner) 141; world/history.rs:507 (sketch_followed, no spread)
anchor_followed     net/stations.rs:504 (owner) 307 478; reroute.rs:281 288; 6 test calls (unchanged)
SpreadPlan          world/ops.rs:910 (owner) 955 175; built only by plan_spread_edits
plan_spread_edits   world/ops.rs:922 (owner); world/reroute.rs:58; world/history.rs:481; ops.rs:1074 (test)
apply_spread_updates world/ops.rs:173 (owner); world/reroute.rs:160; world/history.rs:483 499 (followed = [])
soft solve          world/ops.rs:203-204 245-262 (compute_station_spread, before from `was` only)
SpreadAsk literals  net/spread.rs:737 (all fields, gets added: None) 750 756 789 1148 1668; world/ops.rs:260 274
spread_delta        net/spread/lanes.rs:80 (owner); net/spread.rs:1046 (held shift, None) 1159 (spread_groups)
spread_before       net/spread.rs:723 (owner) 736 1046; world/ops.rs:1001
pushes_for_tracks   net/beside.rs:11 (owner); world/ops.rs:472; addtrack.rs:413   (unchanged; copy stays a default)
apply_rerouted via lay_old_loops  loops.rs:520 531 538 563 (old-save loops are followed stations too)
```
Owners after: a kept track's push, its station's store, written only by an edit of that track or of the station (R3);
an added track's push, the followed station's solve in the same edit, from its kept neighbour.

## Deletes
- The plain whole solve for followed stations in `apply_spread_updates`' `soft` loop.
- The `moves_placed_rails("T-6610", ..)` wrapper in t4941. About 10 lines out, 45 in.
## What the player will see
Adding a track at a single-track station whose platforms then go onto both tracks (an island cut to one track and given
its second back, or a passing place made double), the track that was there stays where it is, and the new track bends
out at the platform to make room. Before, both bent half the way, so the old one moved about 3 m, also at Construct when
the new track was in the blueprint. Changelog (track, fix): "Adding a track at a station no longer moves the track that
was there". No new or changed text.

## Not asked for
Nothing in the build. One question: the doubled island ends lopsided (old track bent 6 m out, new one straight). Fine,
or would she want a way to re-centre a station on purpose someday?

## Edit time and derived state
`added` rides the walk `plan_spread_edits` already does: O(tracks) per Edge op. Per followed station, one extra
`spread_before` (the platform gather the solve does anyway) and the same `lane_shifts` per group. Followed stations
occur only on pieces whose track set changed. No whole-world scan in a loop, no cache skipped, no whole-save work per
edit or preview. **Derived state: none new.** `SpreadPlan::added` lives for one edit; the copied push on an added track
is overwritten by the followed solve in the same edit, as the whole solve overwrites it today.

## Tests (wasm/spread_tests.rs; fixture t4941 step 3: `route(2)`, `place(.., TEMPLATE_ISLAND, 3, ..)`, `lay_piece`,
`keep_one`; rails: `offset_tests::snapshot_rails`, `assert_rails_kept`; money: `paid`)
- **t4941_add_and_remove_track_preserve_island_faces_and_spread**: the `moves_placed_rails` wrapper goes, step 3's add
  passes I3. Add `assert_rails_kept` (1 mm, the added track left out) around the 2 to 1 cut and the add. **Planned
  expectation change** (orchestrator's OK at launch): `p2.len() == 2` becomes "k0's push is the +6 m it had, the added
  track has none, and `track_off_at` puts the two rails 10 m apart (`TRACK_PITCH_M + PLATFORM_STRIP_M`) at the platform
  middle"; its message becomes "the island has its room". Faces asserts unchanged.
- **New `t6610_construct_keeps_the_built_single`** (the check's case, fails today): step 3's fixture with
  `construct_all` after `place`, so the cut leaves a built single; Add a track (blueprint); `construct_all`; every rail
  but the added track kept to 1 mm across Construct; 10 m gap at the platform middle. No quote assert: the blueprint
  total prices the copied push until Construct, on master too. If `paid` differs, give the size in the report as a lead.
- **Kept as written:** t4941's other steps, the t6554 and t6578 tests, edit_table_tests.
- **Stop rules:** any other expectation change; an I3 on a kept track in either test (the solve re-curving k0);
  an I3 on the added track at Construct (I3 and the goal disagree); held-saves route changes on loaded old loops.
  Stop and report the test, expected, got.

## Done commands
```
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t4941_add_and_remove_track_preserve_island_faces_and_spread t6610_construct_keeps_the_built_single
venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm
node trainworld/checks/held-saves.mjs
node trainworld/checks/gates.mjs --change fix
```
Budget: "Trip figures, sim" row, no `--full` (no route or capacity rule changes). held-saves because `lay_old_loops`
doubles old passing places through the same follow (expected: no change, their platforms face out, so no room is
needed between the tracks).

## Production files
```
trainworld/sim/src/track/world/ops.rs#apply_spread_updates#SpreadPlan#plan_spread_edits
trainworld/sim/src/track/net/spread.rs#SpreadAsk#spread_groups#planned_spread_with
trainworld/sim/src/track/net/spread/lanes.rs#spread_delta
trainworld/sim/src/track/wasm/spread_tests.rs#t4941_add_and_remove_track_preserve_island_faces_and_spread#t6610_construct_keeps_the_built_single
```
Docs: trainworld/docs/track-rules.md (R90 cells), trainworld/docs/track-and-service.md (anchors paragraph). **Overlap:** none by file with T-6667 (save.rs), T-6614 (refusal deletes), T-6603 (load-time service). t6564 edits
world/ops.rs `apply_raw` only, a different function. T-6617 edits `lay_old_loops` (loops.rs), which calls this follow
step: no shared file, but land them apart so each held-saves run judges one change.

## a-2026-12-15-22 (the diagonal widen)
It came from the 12-15 planner of T-6610 and T-6611 and is about widening a single (end ramps, `ends.rs`), which T-6611
landed without the case being confirmed in notes/T-6611.md. This plan touches no end or ramp code, so it neither needs
nor answers it; the orchestrator can close it unless T-6611's report confirmed the case.

## Goals, estimate
T1: true for adding and removing a track at a station after this. Nearest finished: T-6611 54 min (Astra, +67/-25),
T-6580 31 min, T-6578 54 min (+266/-123). This is about +55/-10 with two tests: **about 55 worker min** (wiring 15,
added-lane rule 10, tests 15, runs and held saves 15). Builder: Astra (codex).

VERDICT: simplest

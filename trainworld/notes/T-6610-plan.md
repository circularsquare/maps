# T-6610 plan: adding a track at a station moves only the added track

Read-only plan, 12-15, on master 20d71f182 (T-6576, T-6577 in) plus T-6578 as notes/T-6578-plan.md writes it (not
built) and T-6634 (in flight). Paths under `trainworld/sim/src/track/` unless they start with `trainworld/`. Found by
T-6519 (notes/T-6519.md, "Sorting the four isolated failures"). Nothing was run. **One landing, Astra, about 60 min.
Local**: no field of Network, Tracks/TrackRec, LineSvc or Cycle; no save level; no shared test helper.
Rules enforced: R3, R8, R90 (docs/track-rules.md); precedence 2 (placed rails stay) over 4 (looks).

## What happens on master
t4941 step 3: an island station reduced to one track keeps both platforms on the surviving track k0 (a passing
place, `anchor_followed`), and k0 keeps its +6 m push. Add a track (right, 1 to 2): `apply_raw`'s
`pushes_for_tracks` copies k0's push onto the new track, laid 4 m beside k0. `anchor_follow_ops` then relays the
second platform onto the new track (`anchor_followed`, "doubled"), so the station is in `followed_stations`, and
`apply_spread_updates` puts it in `soft`: a whole solve (`compute_station_spread_full`). The island needs 10 m between
the two tracks; the whole solve splits the 6 m short evenly (`lane_shifts`' centre split), so k0 goes from +6 to +3:
a placed rail moves 3 m because of a relay the player did not make (R8 says a station spreads again only for platform
changes the player makes).
T-6578's `spread_delta` (stored + new solve - old solve) does not fix it: with the old platforms the solve's centre is
k0 (only it is faced, shift 0) and with the new ones the centre moves between the tracks (k0 +3), so k0 still moves 3 m.

## Model and invariant
**A station whose platforms the game moves after a track-set change on their piece (a followed station) keeps the
stored push of every track that was there; each track the edit added takes the push of the nearest kept track in its
lane group plus the room the station's solve puts between the two (new shift of the added lane minus new shift of
that kept lane).** In t4941: k0 keeps +6; the new track gets 6 + (-3 - 3) = 0, so the rails are 10 m apart at the
platform and k0 does not move.
- In T-6578's terms: a followed station goes through `spread_delta` with `before` = its own pushes and platforms as
  they are when `apply_spread_updates` starts (old = new, so every kept lane keeps its stored push, as T-6578's
  neighbour refresh does), plus the added-lane rule above. The added-lane rule is the only new arithmetic.
- Whole solve stays only where T-6578 keeps it for this station: a stored push lies on a piece the edit removed (a
  followed anchor carried to another piece by a split, join or relay), or the result leaves two lanes closer than the
  platform rule asks (`lane_shifts`' deficit). Not for "no stored push": a followed station with none keeps 0 on its
  kept tracks (a whole solve would move them).
**Why nothing simpler works.** Skipping the spread for followed stations (as `only_lost_gone_tracks` does for pure
losses) leaves the added track at 4 m inside the island platform. Laying the added track 10 m out up front (dropping
`needs_platform_strip`'s single-track exception) needs the relaid faces before the relay runs, and would hold the
10 m along the whole piece instead of at the platform. The solve already knows the faces; pinning the kept lanes in it
is one rule in one place.

## Changes
1. **world/ops.rs `plan_spread_edits`**: while walking the op, record for each `Op::Edge` with data the keys it adds
   to a live piece (`SpreadPlan::added`, `(piece, key)`). Read once, before the edit, as the rest of the plan is.
2. **world/ops.rs `apply_spread_updates`**: followed stations leave `soft`; each is solved in batch 1 (T-6578's
   `before` path) with `before` taken from the station as it is at the start of the function and `added` from the
   plan, not strict (as the soft path is today). `surviving_nodes` keep whatever T-6578 gives them.
3. **net/spread.rs**: `SpreadAsk` (or T-6578's `Before`) gains `added: &[(u32, u8)]`. `spread_delta`'s per-lane step:
   a lane whose track is in `added` takes the final shift of the nearest lane in the same `LaneShifts` whose track is
   not added, plus its own new shift minus that lane's new shift. It reads the kept lane's stored push, never the
   added track's copied one, so the copy in `pushes_for_tracks` stays only a drawing default until the spread runs.
   A group with no kept lane falls back to the whole solve. `station_track_shift`'s held branch is untouched.
4. **Docs.** track-rules.md R90: "Adding a track takes its neighbour's drawn shape and spacing, plus the room a
   platform moved onto it needs; deleting one removes only its own." Code column adds `net/spread.rs`
   `spread_delta`. track-and-service.md (the anchors paragraph, "a passing loop spreading onto two tracks"): add
   "the tracks that were there keep their place; the added one moves out for the platform".

## Readers (search of master 20d71f182; ops.rs and spread.rs lines move with T-6578 and T-6634)
```
followed_stations        world/reroute.rs:142 (owner) 145 160   world/ops.rs:175 202
only_lost_gone_tracks    world/reroute.rs:649 (owner) 145        (kept: pure losses still skip the spread)
anchor_follow_ops        world/reroute.rs:263 (owner) 141  world/history.rs:497 (sketch_followed, no spread)
anchor_followed          net/stations.rs:497 (owner) 300 471  world/reroute.rs:281 288
SpreadPlan               world/ops.rs:925 (owner) 174 942   world/reroute.rs:58 160   world/history.rs:471 473 489
plan_spread_edits        world/ops.rs:942 (owner)  world/reroute.rs:58  world/history.rs:471
apply_spread_updates     world/ops.rs:172 (owner)  world/reroute.rs:160  world/history.rs:473 489 (followed = [])
soft whole solve         world/ops.rs:202-203 245 259 (compute_station_spread_full(sn, false))
pushes_for_tracks        net/beside.rs:10 (owner)  world/ops.rs:475  passing.rs:268   (unchanged)
SpreadAsk / spread_delta net/spread.rs (T-6578 owner; readers listed in notes/T-6578-plan.md)
```
Owners after: a kept track's push, its station's store (written only by the station's own edit, R8); an added track's
push, the followed station's batch-1 solve, from its kept neighbour.

## Deletes
- The followed half of `soft` in `apply_spread_updates` (`followed_stations` no longer feeds the whole solve).
- About 10 lines out, 40 in.

## What the player will see
Adding a track at a single-track station whose platforms then go onto both tracks (an island cut down to one track
and given its second track back, or a passing place doubled): the track that was there stays where it is, and the new
track bends out at the platform to make room. Before, both tracks bent half the way, so the old one moved about 3 m.
The same holds when the single is made double with the rebuild tool. Changelog (track, fix): "Adding a track at a
station no longer moves the track that was there". No new or changed text.

## Not asked for
Nothing. Idea: the island then looks lopsided (the old track bent 6 m out, the new one straight). That is precedence
2 over 4; a later "tidy this station" action could re-centre it on purpose if she ever wants one.

## Edit time and derived state
Per followed station: the same `lane_shifts` per group as today's whole solve, no extra walk; the `added` list is
one pass over the op's pieces. No whole-world scan in a loop, no cache skipped, no whole-save work per edit or
preview. Derived state: none new (the copied push on an added track is overwritten by the batch-1 solve in the
same edit, as the whole solve overwrites it today).

## Tests (wasm/spread_tests.rs; fixture: t4941 step 3, `route(2)` + `TEMPLATE_ISLAND`; rails: `snapshot_rails`,
`assert_rails_kept`)
- **t4941_add_and_remove_track_preserve_island_faces_and_spread**: the `moves_placed_rails("T-6610", ..)` wrapper
  goes; step 3's add passes I3. **Planned expectation change** (orchestrator's OK at launch, so the builder need not
  stop): `p2.len() == 2` becomes "k0's push is the +6 m it had, the added track has none, and the two rails are
  10 m apart (`TRACK_PITCH_M + PLATFORM_STRIP_M`) at the platform middle"; the message "spread returns" becomes
  "the island has its room". Faces asserts unchanged.
- **New, failing today**: the same island cut to one track, then made double with `rebuild_pieces(.., 2)` instead
  of Add a track: every rail kept to 1 mm, gap 10 m at the platform middle.
- **New**: a single-track Side station (passing place, faces outward) given a second track on each side in turn:
  no push written for the added track (no room needed), kept rails to 1 mm.
- **Kept as written**: t4941's other steps, the t6554 tests, T-6578's tests.
- **Least sure of**: which lane the solve treats as "nearest kept" when the added track sits between two kept lanes
  (Add a track only adds outside, so it should not happen; if a test meets it, report it).
- **Stop rule**: any other expectation change, or edit table failures above master's in the same run: stop and report
  the test, expected, got.

## Done commands
```
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test edit_table_tests
node trainworld/checks/gates.mjs --change fix
```
Budget: "Trip figures, sim" row; no figure diff in the tree, no benchmarks.

## Production files
```
trainworld/sim/src/track/world/ops.rs#apply_spread_updates#SpreadPlan#plan_spread_edits
trainworld/sim/src/track/net/spread.rs#SpreadAsk#spread_delta#spread_groups
trainworld/sim/src/track/wasm/spread_tests.rs#t4941_add_and_remove_track_preserve_island_faces_and_spread#t6610_rebuild_double_keeps_the_old_track#t6610_side_passing_place_doubled_writes_no_push
trainworld/docs/track-rules.md
trainworld/docs/track-and-service.md
```

## Goals, order, estimate
- T1 and T2: true for adding a track at a station after this.
- {after: T-6578} (builds on `spread_delta` and its batch-1 `before` path; T-6578 itself is after T-6634). Not beside
  T-6580: both edit `apply_spread_updates`. Can run beside T-6611 (no shared function).
- About 60 worker min (capture and wiring 15, added-lane rule 15, tests 15, runs 15). Nearest: T-6443 84 (spread,
  one rule), T-6578's estimate 100 for the whole step. Builder: Astra.

VERDICT: simplest

**Check findings taken (planner, 12-13, from notes/T-6394-check.md, Neon, PASS WITH FIXES), all four right:**
(1) part 2 re-walks `way_out` and `room_out` to its own search reach, so its room and its carried legs cover the whole
held S (see part 2, step 0). (2) Test 1 draws the double and both singles before placing the station; with the station
first, master already closes the S before the loose end (`Stop::Loose`, 80 m room) and the test would pass on master.
(3) The T-5088 cap loop keeps held sides, with the hold counted in their extent, instead of skipping them: two same-way
tracks can share one leaving double. (4) Readers table re-read on master after T-6395 (d9336738b).
**Orchestrator 6:** the worker builds part 1 and part 2's default (a), adds no track-rules row, and writes the proposed
R82 wording in notes/T-6394.md.

**Mid-build call (orchestrator 6, 12-13 07:40, from notes/T-6394-diag.md):** laid rails stay put (R3; precedence: existing rails over looks). Parts 1 and 2 skip a side whose leaving leg (that piece and slot key) already holds a push in `stored_spread(owner)`, so drawing a second single never re-lays the first. t6183, t6115 and t6197 stay unchanged. Test 2 checks the outward rule only for a single drawn after the node already parts, plus a fresh re-spread (a platform edit) with both singles present. A single drawn before the parting keeps master's shape until the station re-spreads.

# T-6394 plan: tracks leaving a station's tracks never bend back toward them

From notes/T-6304-diag.md form 3 (Nanjing, Discord 1581225260601315479, 1581228630481313872). Written 12-13 against
master 17bf271c2, re-checked against d9336738b (T-6395 landed: `Push::throat`, no function shared with this plan).
Read only, nothing run. Paths are under `trainworld/sim/src/track/` unless they start with `trainworld/`. One landing;
a split line is given at the end in case part 2 surprises.

## What happens now
- A station's S is laid by `net/spread.rs` `spread_group`. Each moved track walks out from its platforms with
  `way_out`, which steps through any node where the track has one mutual partner (`track_on_past_crossover`).
  `pushed_legs` then stores the same push on every piece the S reaches, so the S runs onto whatever the track
  continues on.
- Where a double parts into two singles (or a quad into two doubles), each track still has one partner, so the walk
  goes on and the station's S (push to 0 over 100-170 m) is laid onto each single, pulling its rail from the pushed
  place toward the single's own line. The singles' own lines diverge slowly at first, so each rail first moves toward
  the other single, then away: the dip. Placing platforms (`set_station_spread`) and drawing the singles
  (`ends.rs` `opened_spreads` -> `world/ops.rs` `apply_spread_updates` -> `compute_station_spread_in`) both end in
  `spread_group`, so both make it.
- The other half of the Nanjing dip (singles laid on the centre line with an 80 m end ease) is T-6396/T-6397, not this.

## Simplest model and invariant
- **Invariant: past a node where a station's pushed tracks carry on onto two or more pieces (a parting), no leaving
  rail moves toward the station's tracks.** Where the S fits before the parting (room for at least the 40 km/h S plus
  `SPREAD_CLEAR_M`), it closes there, as before a junction, and no push reaches a leaving piece. Where it doesn't fit
  (the default of her ask a-2026-12-13-19, answer (a)), the tracks carry on from where the platforms pushed them, and
  the S on each leaving track is placed and sized so its rail only moves outward.
- **Pushes stay stored once, in the station's spread** (T-5880's invariant: no stored ease or base offset holds a push).
  So deleting or re-spreading the station still moves both sides of every joint together. What changes is only where
  `spread_group` lets an S run, decided in the one function that already lays it.
- **One predicate** names a parting: `Network::parts_at(e, end)`, true when the tracks of `e` that carry on at that end
  (`track_on_past_crossover`, crossover singles skipped) reach two or more pieces. A double carrying on as one single
  with the other track ending (R66) is one piece, not a parting, so t6115/t6183/t6197's one-to-one carry is unchanged.
- **Why nothing simpler:**
  - Treating a parting as a hard stop always (refuse when no room) adds refusals to edits that work today, against the
    precedence "player act > looks", and is neither answer of her ask.
  - Laying the leaving track's own line at the pushed rail (base offset, as `route_end_targets` sets) breaks T-5880:
    deleting the station leaves it 3 m off. Easing its end onto the pushed rail is the same copy.
  - A carried S always eases toward the leaving track's own line, so "only outward" can't come from the S's shape alone:
    it needs where the S starts (held to the parting) and how long it is (longer than full is gentler and faster, never a
    new speed limit). Both are `Push` fields that exist (`s`, `l`), so no new stored shape.
  - Storing rails per track (T-5489) is about 50 landings, someday.

## Changes
**Part 1, the parting stops the S where it fits (needs no answer from her)**
- **net/conns.rs:** new `Network::parts_at(e, end) -> bool` beside `track_on_past_crossover`, one doc line.
- **net/spread.rs `Leg`:** new field `parted: bool`, "entered across a parting". **`way_out`:** set it on a leg entered
  across a node where `parts_at(previous piece, its end)` holds. The walk itself is unchanged, so `spread_affected_by`
  and the `own_way` list keep master's reach.
- **net/spread.rs `spread_group`, per-side loop:** after `room_out`, take the first parted leg's distance `d_part`. When
  `d_part` comes before the stop `room_out` found and `d_part - SPREAD_CLEAR_M >= least`, the side is
  `fit_room(d_part - SPREAD_CLEAR_M)`, exactly as the `Stop::Hard` arm. `pushed_legs` then never reaches the leaving
  pieces (their legs start at `d_part`, beyond the S), so no other change is needed. Otherwise master's match runs.

**Part 2, no room: carry on from where pushed (her ask's default (a))**
- **net/spread.rs `spread_group`, same place, the no-room case** (`d_part` first, room below `least`), only when master's
  arm gives a side that closes (not `open`: a loose end or a seam keeps master):
  0. Re-walk once: `way_out` from the same start to `d_part + 4 * full + SPREAD_CLEAR_M` (4x `full` is the longest S
     tried), then `room_out` on that way. Its stop is "the stop" below, and its legs are `ways[side]`, so `pushed_legs`
     stores the held S on every piece it reaches. The first walk's `station_reach` (about 2x `full`) is too short.
  1. Keep master's S if the leaving rail already moves only outward past the parting (the sharp partings of t6183 and
     t6197 should land here, unchanged).
  2. Else hold the push at full `d` to the parting (`hold[side] = d_part`, kept in `Moved` beside `open_len` and added
     to the span the same way) and lay the S on the leaving track from there, at length `full` and then 10% longer each
     try up to 4x `full`, while `hold + l` fits before the stop from step 0 less `SPREAD_CLEAR_M`. The first length whose rail moves only
     outward wins; its speed is the track's own (`vt`), since it is at least `full`.
  3. If none fits, master's S (never a refusal master doesn't make).
- **"Moves only outward"**, one closure used by both checks: the leaving rail (piece position plus `track_laid_at` plus
  the candidate push, in ground metres via `k_at`) sampled every 5 m from the parting to the S's end, measured from the
  line through the station track's rail at the parting along its heading, on the push's side; never down by more than
  1 mm from one sample to the next.
- The candidate push on a leaving leg is built by the same mapping the emit loop uses (`at(x)` over `pushed_legs`):
  move that mapping into one small helper both call, so there is one copy. `pushed_legs`' reach becomes `hold + ls`.
- **T-5088 cap loop:** a held side stays in the loop, with `hold` added to its extent (`ext`), so an inner held S never
  outlasts its outer neighbour where two same-way tracks share one leaving double (a quad parting into two doubles).
  Same-way tracks at one parting get the same hold and heading, so the cap rarely bites; `spread_clear` stays the guard.

**Docs (part of this landing):** docs/track-and-service.md, the S paragraph around "keeps 20 m from what it cannot pass":
add "a node where the station's tracks part onto different pieces"; one sentence after it: where the 40 km/h S doesn't
fit before such a node, the tracks carry on from where the platforms pushed them, and each leaving track's S starts at
the parting and is lengthened until the track never moves back toward the station's tracks.
**docs/track-rules.md:** the worker adds no row (it waits on her ask) and writes the proposed wording, Code and Check
into notes/T-6394.md. Proposed row R82, for the orchestrator to add once she answers: "A station's tracks close up before parting onto different pieces where they fit; past the parting, a
leaving track never bends back toward them." (25 words.) Code: `net/conns.rs` `parts_at`, `net/spread.rs`
`spread_group`, `way_out`. Check: the two new tests. If she picks (b), part 2's arm becomes `fit_room` clamped below
`least` on the station's own track (no hold), and the row's second clause becomes "...even as a short slow curve".

## Readers, from a search
| Thing | Readers (file:line) | One owner after |
|---|---|---|
| `way_out` | net/spread.rs:599 (`spread_affected_by`, ignores `parted`), :1145 (`own_way`, ignores), :1176 (per lane, reads it; part 2 adds its re-walk here), :1429 (`pushed_pieces`, test helper) | net/spread.rs |
| `Leg` | built only at net/spread.rs:1443; read by `room_out` :1478-1534, `pushed_legs` :1423, `spread_group` :1191, :1273-1286, `spread_affected_by` :600-603 | net/spread.rs |
| `room_out` | net/spread.rs:1177 (unchanged; part 2 calls it once more on the re-walked way) | net/spread.rs |
| `pushed_legs` | net/spread.rs:1276 (emit), :1430 (test helper) | net/spread.rs |
| `track_on_past_crossover` (new reader `parts_at`) | net/corridor.rs:83, :147; pair_walk.rs:18-19; wasm/crossovers.rs:625, :1599, :1966 | net/conns.rs |
| Stored pushes (fewer on leaving pieces, held ones longer) | `Push::throat` readers net/spread.rs:582, world/ops.rs:503, wasm/draw.rs:1075; `pushes_price` net/spread.rs:1742 (priced after `apply_spread_updates`, world/history.rs:261-276, so no gap); loops.rs:216; passing.rs:179; wasm/stations.rs:1665; drawn.rs:145 (`Rail` pushes); net/spread.rs:1633 (`track_limits`, S speed caps) -> service/build.rs:104; compile.rs:327, :334 (drawn by track); ends.rs:295 (`opened_spreads`); wasm/draw.rs:627, :1037 (`branch_end`, T-6395's throat); wasm/beside.rs:229; wasm/across.rs:514; wasm/move_plan.rs:608; world/history.rs:271; world/load.rs:258, :283 | `Station::spread`, unchanged |
| `opened_spreads` (unchanged; its recompute now stops at partings) | world/reroute.rs:106; world/load.rs:263, :273, :286; wasm/mend.rs:165 | ends.rs |

**Saves:** nothing new is written. Stored spreads keep their shape until the station is worked out again (R8: a platform
or track-count edit, a one-to-one carry, a save without `LSS1`).

## Deletes
- None in code: no branch or helper goes; the emit loop's per-leg mapping moves into a helper (one copy, two callers).
- docs/track-and-service.md: no sentence goes; the list of things an S keeps 20 m from grows by one.

## What the player will see
Where a station's tracks part into separate tracks (two singles off a double, two doubles off a quad) a little past
its platforms, the leaving tracks no longer bend in toward each other before they part. If the parting is about 60 m
or more past the platforms, the station's tracks come back together before it, as they already do before a junction;
that curve can be shorter there than before, with the lower speed limit a short curve has. If the parting is closer,
the leaving tracks start where the platforms pushed them and curve back to their own line only once they are heading
away, with no new speed limit. Layouts already built keep their shape until the station is edited or the tracks are
redrawn. No new text, no new refusal. Changelog (one item, area track, `--fix`): "Tracks parting just past a station's
platforms no longer bend back toward each other first."

## Edit time
No new scan. `parts_at` runs per `way_out` step, one partner lookup per track of that piece, the same lookup the step
already makes. Part 2's search runs only for a moved track whose way hits a parting with no room: at most about 15
lengths times a few dozen 5 m samples, inside a spread compute that already samples every 10 m (`room_out`'s beside
scan). No whole-save work per edit or preview.

## Derived state
None. Pushes stay stored once in `Station::spread` and are read through the `spread_all` index as today.

## Production files (for --files)
- trainworld/sim/src/track/net/conns.rs#parts_at
- trainworld/sim/src/track/net/spread.rs#Leg#way_out#spread_group
- trainworld/sim/src/track/wasm/spread_tests.rs (two new tests)
- trainworld/docs/track-and-service.md
- trainworld/notes/T-6394.md (the proposed R82 row; not a production file)

**Overlap:** T-6395 has landed (d9336738b); nothing in this list is in flight elsewhere. t6396/T-6397 edit
wasm/route.rs only. Since T-6395, a held S widens that station's throat along the leaving track, so `branch_end` slides a
branch past it: that is the throat rule working, not a conflict.

## Done command, tests, fixtures
**Step 0, about 10 minutes, on master before any change:** write both tests and run
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6394`. Each must fail on master as said below. If one
passes on master, stop and report the shape: the cause is not the carried S.
- **Fixture** for both: copy `t6183_fewer_tracks_carry_on_off_a_quad_end_past_a_station`'s `make_fixture` and case B
  (wasm/spread_tests.rs:3781, :3895 on master after T-6395), with a double (`add_route(..., 2, false)`) instead of a quad and an island placed
  with `add_station_as(3, e1, mid, ..., TEMPLATE_ISLAND, 2, mid, 0.0)`; two singles drawn off node `j` with
  `set_route_pick` on slots 0 and 1, to `(jx + 600, jy +- y_far)`.
1. `t6394_a_station_closes_up_before_its_tracks_part`: draw the double and both singles first, then place the island
   with its platform end 100 m before `j` (station first would close the S before the loose end on master too), `y_far`
   60. Must show: no push of
   the station on either single piece; the station's S on the double ends at least `SPREAD_CLEAR_M` before `j` and is
   at least the 40 km/h length; each single's rail meets the double's rail at `j` within 1 mm. Then delete one single
   and redraw it: the same. On master the station's spread holds both singles.
2. `t6394_tracks_parting_right_past_platforms_carry_on_outward`: station placed first (form 3's dead-end island, push
   open to `j`), then the singles one at a time; platform end 30 m before `j`, `y_far` 15 (a gentle
   parting, so master's S pulls each rail in). Must show: each single's rail meets the double's pushed rail at `j`
   within 1 mm; sampled every 5 m from `j` to 400 m out, each rail's distance from the double's line through `j` never
   drops by more than 1 mm; the station's spread holds the pushes on both singles; no S on a single is slower than the
   double's own speed (`track_limits`). Then `remove_station`: every rail at `j` meets within 1 mm (T-5880). On master
   the distance drops.
- **Stop rules:** after the change, any existing test that fails (t6115, t6183, t6197, t5127, t5880, t6070, branch_tests,
  mend_tests): stop at the first, report test, expected and got, and which is right. Don't edit any expectation.
  If part 2 can't make test 2 pass in two tries, stop, report the sampled distances, and land part 1 alone (below).
- **Done:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`; `node trainworld/checks/gates.mjs --change fix`.
- **Budget:** "Trip figures, sim", without `--full` (no routes or capacity move; S speed caps move only near partings, so
  the orchestrator's NYC figure diff at landing is worth running beside it). No WASM build, no game run, no benchmark.

## Split line
If part 2 stops it, land part 1 with test 1 (about 30 min) and file part 2 as its own task {after:T-6394}, "Tracks
parting right past a station carry on from where pushed", waiting on a-2026-12-13-19.

## Estimate
Builder Astra (codex_agent.py). About 80 production lines, two tests of about 70 lines each, one doc paragraph. Similar
Astra runs on this code: T-6197 27 min (+96/-99, the one-to-one carry), T-6391 26 min, T-6395 about 20 min per run.
The cargo suite is the long pole. **About 60-75 min** with step 0; part 1 alone about 30.

VERDICT: simplest
edit time ok
derived state: none
visible: leaving tracks no longer dip toward each other past a station; S closes before a parting 60 m+ out (possibly a
slower curve), held and lengthened when closer
gaps: R82 waits on her ask; a leaving track that turns back toward parallel after its S starts can still move inward a
little; old layouts keep their shape until re-spread

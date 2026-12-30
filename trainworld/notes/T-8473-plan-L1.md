# T-8473 landing 1: a network keeps its running side in a game of the other side

**Call made mid-build, 12-30 16:17 (orchestrator, to t8473):** Your plan is checked, not a draft: notes/T-8473-check-L1.md passes (the tool looked for another file name). Build landing 1 as the plan's settled text says.

Track lead, 2026-12-30. Design: `real-network-join-design.md` "The running side", option A. **Measured** = run today on master's WASM and the
shipped saves (scripts at the end), **read** = from the code, **guess** = neither.

**Check: passed with fixes** (`T-8473-check-L1.md`), all worked in below.

## The four answers
1. **Yes: a stored direction per track is the one model, for joined networks and for T-8405.** Storing needs no new code: `Tracks::ways(their side)` written
   to the records, then `repair(our side)`, as reading a save already does. What is missing is in the readers.
2. **Loading, routes, trains and Settings' side switch already work. Edits and drawing do not.** Table below.
3. **New track:** drawn from existing track, at either end, it copies that track's direction (R68, works today). A second track beside a single, and
   Automatic on a double, take the side of the double track they connect to. On open ground: the game's side. No rule by country or by distance:
   the player couldn't see why two empty spots differ. A track that joins two networks of different sides shows today's red warning (R58).
4. **The planner's check is right but not enough.** A loaded save keeps its settled train rates, so trains would have compared equal whatever the
   tracks did; and it loads without editing or drawing, which is where the faults are.

## Measured
- **All 61 networks (22 left, 39 right; 2,223 lines), each as shipped against its directions stored and the game's side turned over**, train rates worked
  out afresh on both: every line has the same path, round trip, trains, stops and platforms. Same again after the last stop of 4 lines a network
  was taken off and put back (488 edits). The one difference, Moscow's two ring lines' return path, is only the pair drawing below: the call leaves
  the path out when the way back mirrors the way there.
- Settings' side switch, 5 networks (Singapore, The Hague, Brussels, Dubai, Hiroshima): same lines moved, same figures either way.
- **Automatic breaks lines.** On Brussels with its directions stored, Automatic on 3 doubles, one after another, leaves 1, 3, then 4 lines broken; as
  shipped, none (The Hague: none either way). The button shows on every such double, since `canMakeAuto` compares with the game's side.
- **Drawing changes.** A line on a double is one stroke for both ways; with stored directions it becomes one stroke on each rail (`line_run_rows`
  gives pair -1 on every such piece). London would look different in a New York game than alone. The design didn't have this.

## The model
**Invariant: whatever asks "which side do trains keep to here" asks the track there, and the game's side only where no track answers.**
One owner, in `tracks.rs` and `net/` beside `slot_way`:
- `Tracks::laid_side(game) -> Option<bool>`: the game's side on two or more tracks with every way 0 (the common case, answered at once). Else right where the leftmost track runs b to a and the rightmost a to b, left where the reverse. None for a
  single, a track the player set (`TrackRec::set`), or any other pattern.
- `Network::side_of(e) -> bool`: `laid_side`, else the game's. A few compares, for hot reads.
- `Network::side_near(e) -> bool`: `side_of` if the piece answers, else the first double reached along the track from its ends (through plain nodes
  and stations, at most 64 pieces, end b first), else the game's. Only for a click, never in a search or a hover loop.
No saved field, no new rule row: R55 ("2+ tracks keep their laid direction") and R68 already say it. Rows added 0, removed 0.

## Every reader of the game's side (grep `right_hand`, tests left out)
| Reader | Now | Change |
|---|---|---|
| `Tracks::way`, `ways`, `run_ways`, `repair`, `without`, `default_way`, `save/*`, `bundle_ways.rs`, `ways.rs` 563, `corridor.rs`, `turn_end.rs`, `edit.rs`, `impact.rs`, `reroute.rs` | read the stored direction first | none |
| `compile.rs` `drawn_by_track` | any own direction = track by track | a double with a `laid_side` stays a pair. Trains are placed by the signed `side` of `run_samples` since T-6480, not by the game's side (read) |
| `platgoal.rs` `running_rank` | nearest the game's side | `side_of`: on a quad with two platforms one way, it aims at the inner one |
| `wasm/flyover.rs` 469 `crossing_out` | game's side | `side_of(fwd)`: else the wrong leg goes over the main |
| `net/conns.rs` `clicked_window`, `bundle_pick` (1277, 1316, 1385), `nearest_pairs`; `wasm/draw.rs` 1161; `wasm/end_join.rs` 109, 149, 194 | a tie between two tracks goes to the game's side | `side_of` the wider piece being joined, passed in as `right_hand` is today |
| `wasm/oneway.rs` 410 (`quad_ways`, `set_slot_way_with_auto` with way 0) | Automatic = the game's default | the default for `side_near(piece)`, read before the edit; one side for the whole traced stretch |
| `addtrack.rs` `added_track_way` with one track (`crossings.rs` 141, 491), `passing.rs` 25 `passing_sides` | second track, passing loop: the game's side | `side_near(piece)` |
| `wasm/platpic.rs` 454, `wasm/platforms.rs` 1829 | the drawn loop, the picture's two halves | `side_near`, so the picture shows what gets built |
| `net/conns.rs` `pair_window` (the taper, `high`) | which side an odd extra track goes when track counts differ and no join is stored | `side_of` the wider piece |
| `stations.rs` 228, 608 | where a two-way track or a new station's platforms go | `side_of`. 608 already searches by direction and only ties differ |
| `passing.rs` 162 | a tie that can't occur on a double or quad | none |
| `quad_ways` as `draw.rs` 711 and `end_join.rs` 112 call it (a new quad), `links.rs` 1416 (`without`), `compile::span_slot`, `wasm/snapshot.rs`, `crossovers.rs`, `flip_right_hand` | new track on open ground, or both sides turned | none |

App (one helper, `sideOf(edge, rightHand)` in `game/trackShare.ts`, same rule as `laid_side`, from the row's `ways` and `setSlots`):
- `map/networkEdges.ts` `isApart` (read by `clockPatch.ts` 98 too): the app's own copy of `drawn_by_track`, splits every double that has `ways`. It must
  change in the same build as the sim's, or the track is drawn as two and its lines as one.
- `game/blueprintPick.ts` `canMakeAuto`: a track nobody set on a double with a side of its own already is automatic, so no button: `sideOf` goes into
  `defaultWayFor` in place of the game's side, for quads too.
- `map/network.ts` `keep` becomes one value per station (its home piece's side), built and kept with `stationAxis` (`networkStations.ts`
  `StationArrCache`, `networkTypes.ts`, `clockPost.ts` `SAME_FIELDS`), read by `platformCrowds.ts` 176 and `stationLife.ts` 133 (waiting riders;
  this was T-8405's step 5).
- The rail stops' half dots (`stopMarkers.ts` 981, `LineInspector.tsx` 772 and 786, `RelatedStops.tsx` 202) read the game state, not the map's buffers:
  one helper `stationSide(world, id)` beside `sideOf`, from the station's home edge. The map's `keep` is filled by the same helper.
- `trackWay` and its callers already read `ways` first. Ferry dots keep the game's side; buses have their own (`busRightHand`).
- Left as it is: `stationSide.ts`, which side a one-track station's platform is drawn on. Looks only, and either side is true.

## T-8405's sim part: its own landing, right after
Not simpler together. T-8405 turns track round and lets kinds of line vote (its steps 1 to 4, unchanged); this landing changes who reads the result, and
is judged by "nothing differs", which turning would blur. T-8405 drops its step 5 (riders), done here. Its networks need this landing first: without it
Automatic breaks Rome's trams the same way.
Landing 2 (`add_network`) stores the directions while it renumbers. If the sides are equal, nothing is stored.

## What the player sees
Today: one thing. On a double that a player drew off reversed track, a line is one stroke, not two. A double the player turned with the direction tool
looks as today (its tracks are `set`). Everything else shows only in a game with networks of both sides, and there each looks and behaves as it does alone.
Not asked for: nothing. Strings: none. Changelog: none (no such game can be started yet).

## Edit time and state
No derived state. `side_of` is a few compares on a piece already at hand. `side_near` runs once per click. `edit-work.mjs --saves typical` must be level;
**stop** at over 1% more.

## Production files
- `trainworld/sim/src/track/tracks.rs#laid_side#set_slot_way_with_auto`
- `trainworld/sim/src/track/compile.rs#drawn_by_track`
- `trainworld/sim/src/track/platgoal.rs#running_rank`
- `trainworld/sim/src/track/addtrack.rs#added_track_way`
- `trainworld/sim/src/track/passing.rs#passing_sides`
- `trainworld/sim/src/track/net/conns.rs#side_of#side_near#clicked_window#bundle_pick#pair_window`
- `trainworld/sim/src/track/net/stations.rs#platform_one_way#anchor_laid_on`
- `trainworld/sim/src/track/wasm/oneway.rs#oneway_plan`
- `trainworld/sim/src/track/wasm/draw.rs#quad_ways`
- `trainworld/sim/src/track/wasm/end_join.rs#end_join`
- `trainworld/sim/src/track/wasm/crossings.rs#platform_track_plan#segment_ops`
- `trainworld/sim/src/track/wasm/flyover.rs#lay_flyover`
- `trainworld/sim/src/track/wasm/platpic.rs`, `trainworld/sim/src/track/wasm/platforms.rs`
- `trainworld/app/src/game/trackShare.ts#sideOf`, `trainworld/app/src/game/blueprintPick.ts#canMakeAuto`
- `trainworld/app/src/map/networkEdges.ts#isApart`
- `trainworld/app/src/map/networkStations.ts`, `trainworld/app/src/map/networkTypes.ts`, `trainworld/app/src/workers/clockPost.ts`, `trainworld/app/src/game/trackShare.test.ts`
- `trainworld/app/src/map/network.ts`, `trainworld/app/src/map/platformCrowds.ts`, `trainworld/app/src/map/stationLife.ts`, `trainworld/app/src/map/stopMarkers.ts`
- `trainworld/app/src/ui/inspector/LineInspector.tsx`, `trainworld/app/src/ui/inspector/RelatedStops.tsx`
- `trainworld/docs/world.md` "Running side" (it still says the sim reads the side only in the compile and ways modules), `trainworld/docs/track-and-service.md` "One track of a double"

## Deletes
- `Network`-wide `NetworkBuffers.keep`, replaced by the value per station.
- The comment at `Tracks::own_ways` that says keeping to a side would put trains on the wrong track.

## Tests
No new test: R12, R55 and R68 each have their five. Extend `t3297_flip_keeps_a_flyover_grade_separated` in `wasm/flip_tests.rs` in place (its `flyover_game`,
plus a quad and a single between doubles laid the game's way): saved, the side byte turned over, loaded:
a. every line has the same path, round trip, trains and row pairs; b. Automatic changes nothing and breaks nothing; c. the single doubled, and a passing
loop on it, run on the side of the doubles it joins; d. a flyover lays the same legs up; e. a double the player turned gets back,
with Automatic, the side of the doubles it connects to, and the game's side where it stands alone. a's path and trains and the second half of e pass on master today; the rest should fail there.
`trackShare.test.ts`: `sideOf` for a double, both quad orders, a set track, no ways. At landing, by name, the orchestrator's (a worker can't run scratch scripts): `fresh.mjs` on all 61 with `WASM=<tree>` (two halves side by side, about 6 minutes), `act.mjs bru`: 0 broken. `fresh.mjs` also compares the line rows now, so on master it reports `rows` on every network and after this landing nothing.
One picture, the builder's: `artifacts/trainworld/scratch/track-lead/sides/sin-turned.save` (Singapore with its directions stored, right-hand game, ready made)
opened with `play.mjs start` at zoom 15, beside `trainworld/data/packs/real/sin.save`: no difference to see. If it doesn't open or show in 2 runs, stop and report.
**Stop and ask me** if a running line on the player saves changes path or trains, or if a pair on stored directions puts a train on the wrong rail.

Builder: Opus or Astra, 60 to 90 minutes (the design guessed 40 to 60, before the edits and drawing). Order: after T-8472, before `add_network` (landing 2 can be built
beside it, but shipped only after).
Scripts, from the maps root: `artifacts/trainworld/scratch/track-lead/sides/` `load.mjs`, `fresh.mjs`, `act.mjs`, `flip.mjs`, `more.mjs`.

VERDICT: simplest. Simpler still is storing alone, and it was measured: lines run, but the first click on Automatic breaks them.

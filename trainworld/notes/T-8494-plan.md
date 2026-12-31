# T-8494: select some tracks of a bundle and change only those

**Track lead, 12-30 night: splitting is right, with two changes. The parts join again once they are alike, and a part of one track waits until trains can turn between two pieces of a bundle.**
Where the plan below says otherwise, this counts. Landing 1 and T-8493 stay as they are.

**1. Side-by-side track in two pieces doesn't work like one piece yet, against R1.** Run on master (`artifacts/trainworld/scratch/track-lead/t8494/`, `pair2.mjs`, `pair3.mjs`, `xo.mjs`): the same two one-way tracks as one double,
and as two single pieces of one bundle, a line between two stations.

| | One double | Two singles |
|---|---|---|
| Automatic crossovers on | laid, 15 trains/h | none laid, line refused (`OneWayReach`) |
| Crossovers by hand before the stations | 15/h | not read as crossovers, line refused |
| Crossovers by hand past the stations | 15/h | not read as crossovers, 3/h |

Two doubles beside each other (2 + 2) gave 15/h with automatic crossovers, as the quad did. These pieces have their own end nodes; the split's share them, so the numbers can differ there, but the cause is the same: the code asks how many
tracks the *piece* has. Read: `compile.rs` `host_run`, `net/propose.rs` `build_cands`, `shunt.rs` (144, 263, 289), `stubturn.rs` (`stub_track`, 388), `throat.rs` (152, 179), `net/xo_room.rs` 1082.
So one track of a double rebuilt, given a speed limit or constructed first would take away the line's turns.
- **A landing before the split:** one read, "the tracks side by side here", over the pieces of one bundle with the same line and end nodes. Those places ask it instead of the piece's own count, and a crossover may have its two ends on two
  such pieces. Automatic ones only between types that may join (R109). This takes the place of "check first" 2.
- *Test:* a double split 1 + 1 and a quad split 3 + 1 and 2 + 2: the line, its turns and its trains per hour as before the split, with crossovers automatic, by hand before the stations, and by hand past them.
- If that landing is late, the split may go out first for parts of two or more tracks, with a crossover between the parts refused. One track alone waits: Anita asked for it, so it belongs in the same release if it can.

**2. The parts join again.** After an edit, two pieces of one bundle with the same line and end nodes, and the same type, level, speed limit, built and enabled state, become one piece. Same remap, the other way round.
Without it, constructing two of four tracks and then the other two, or setting a speed limit and taking it off, leaves a bundle that costs more, and that + and - along a selection treat differently, for good, and the player can't see why.
Where only one end node is still shared (a branch was laid on one part since), they stay apart.
*Test:* each of those two edits there and back gives the network from before, saved bytes included.

**3. Directions.** Both parts keep the directions they run. The middle two of a default quad then run the other way round for a pair, so the split is one more place for T-8473's rule (top of `T-8473-plan-L1.md`): each part is compared with the piece it came
from. A part of one track stores its direction, or it may turn two-way. When the parts join again, marks the split added go and marks the player set stay.

**4. One more "check first": the joint where a bundle splits isn't a switch.** It has three piece ends, but every track carries straight on. It must not become a new place to turn (R27), and `joint_other`, which wants two ends, should walk through it: the
running side (`side_near`) and level ramps read it.

Track lead's planner, 2026-12-30. **Read** = from the code on master, **counted** = grep, **guess** = neither. No game, build or test was run.
First half (more types to rebuild as): `T-8493-plan.md`.

Her words, 12-30: "ideally we should be able to rebuild like just one track as a different rail type out of a bunde, or just two. this can split the bundle
into separate bundles if we can't handle bundles with multiple track types." "currently theres no way to lik select 2 parallel tracks of a quad track
for instance. ideally by shift clicking in the map we should be able to expand the selection of tracks in a bundle so that we can like rebuild 2 tracks of
a quad as high speed, for instnace."

## What the player sees
- Click track: all tracks there. Click again: the one under the pointer. As today.
- **With one or more tracks picked, Shift+click another track of the same bundle: it is added. Shift+click a picked one: it goes.** Along a longer selection
  this follows that track through all the selected track, as clicking an arrow in the panel's picture does.
- Shift+click further along the line: every picked track is extended to there (today only one can be).
- With all tracks picked, Shift+click works as today: it adds or takes out the whole place. Adding the last missing track makes the selection "all tracks" again.
- The panel's picture shows every picked track bold. Its own Shift-click keeps meaning one-way/two-way, so tracks are added on the map only.
- Type, level, speed limit, Construct, Enable/Disable, Copy, direction and Remove act on the picked tracks only. The rest stays exactly where and how it is.
- Afterwards the bundle still looks and selects as one: a click picks all of it, + and - still work on a single place.

## Is it possible now (read)
- **Selecting two of a quad: no.** A selection holds one track per piece (`blueprintPick.ts#unionPicked`), and Shift+click on a piece already selected takes the
  whole piece out (`blueprintBox.ts#shiftAdd`, `toggle`). So trying it today removes the selection.
- **What acts on one track today:** direction and Remove. Type, level, speed limit, Copy, Construct and Enable/Disable take the whole piece even when one
  track is picked.
- **A piece holds one type**, one level profile, one speed limit and one built state, shared by all its tracks.
- **A bundle can already be several pieces side by side**, of different types, with one station across them (R14; test
  `t6318_tram_beside_train_joins_one_station_and_shared_strip`), and crossovers may join pieces of two types.

## Mixed types in one piece, or split: split
| | Mixed types in one piece | **Split into two pieces of one bundle** |
|---|---|---|
| Size | The type is read in about 128 + 129 places in the sim and 167 in the app (counted); level, limit and built state would each need the same | One new operation; every existing action then works on the new piece |
| Level | One piece can't have two level profiles without a second model | Each piece has its own |
| Saves | New level, 63 real networks rebuilt | **No change** |
| Stations | Two types on one platform row in one piece: new | Exists: one station across pieces |
| Crossovers | New rules inside a piece | Exist between pieces; one case to check, below |
| Joints at the ends | Per track | Per track already, by end ids; the type check is per node, landing 4 |
| Room and curves | Same | Same: no rail moves. The new type's minimum curve is checked by what exists |

**Main reason:** type, level, speed limit, price and built state all belong to a piece, so splitting gives all of them at once and mixing gives one of them.
R1 already says a piece is only a way of grouping tracks.

## The split
One sim operation, "take these tracks into their own piece":
- The new piece has the same line and the same two end nodes. Each track keeps its key, distance from the line, end ids, direction and joins. **No rail moves**
  (R3, R7). Both pieces get one bundle id and different slots.
- The picked tracks are one piece and the rest are the other, inner tracks too: a quad with its middle two taken leaves the outer two as one piece with a gap,
  as removing the middle two does today.
- It happens inside the edit that needs it. If that edit is refused, nothing was split. Undo puts the bundle back (blueprint and speed limit; a built rebuild has no
  undo, as today).
- Everything that names a track by piece and key follows it: line paths, stops, waypoints, platforms, station spread, planned moves, planned junctions. That is
  a new kind of `TrackRemap`, since none moves tracks to another piece today. This is the risky part: a missed one breaks a line quietly.
- The edit answers with the new piece ids, and the selection moves onto them. Otherwise a second click on the speed stepper would split again.
- Copy splits inside the temporary copy, never in the game.

**What it costs the player:** a piece costs 0.2 plus 0.4 per track (read, `tracks_share`), so a split quad counts 2.0 where it counted 1.8: about 11% more upkeep on
that stretch, the same as laying two doubles side by side. Rebuilding two of four costs what a double costs.

**Check first, before building landing 2** (all three are my reading only):
1. Two pieces with one line and the same two nodes pass every check. `lies_on` compares rails, so they should.
2. A crossover between a picked and a staying track is still seen as one. `host_run` wants a host of two or more tracks, so a double split into 1 + 1 loses it.
   If so, a side-by-side pair in one bundle counts as the host.
3. Pushes that make room at a station are stored by piece and key and must come along unchanged.

## Left out
- Joining the two pieces again when they end up the same type, level and limit. They still select together. The price stays 0.2 higher.
- Dragging only the picked tracks: a drag moves the whole place.
- Adding tracks from the panel's picture. Shift is taken there and nobody asked.
- + and - along a long selection of a split bundle: single places only, as for any two pieces side by side today.

## Landings
1. **Selecting** (app only, about 200 lines, guess; Sonnet). Several tracks of a piece in a selection, Shift+click, extending, drawing. Direction and Remove act on all
   of them. The other buttons are disabled while only some tracks of a piece are picked, with the hover below, until landing 2: today they would
   change the whole piece.
2. **The split, with type, level, speed limit, Construct, Enable/Disable** (sim about 500 lines plus tests, guess; Opus). For plain track, and stations
   whose platforms are all on one side of the split. Other stations are refused. **This gives her example** where the stations allow it.
3. **Stations with platforms on both parts** (about 250 lines, guess; Opus). The station gets a second stop node on the new piece, as a station across two
   pieces has. Most quad stations are like this (guess), so 2 and 3 go out in the same release.
4. **Types that join only their own, and Copy** (about 150 lines, guess; Opus). `check_node_with` judges joins track by track, so two of a quad can become monorail beside
   the other two if no switch or crossover connects them. R109's wording stays. `node_kind` and the speed bound in `aims.rs` are checked for a node with two types.

After 2, levels need one look: picked tracks ramp within their own pieces, and a ramp can't go past an end where the bundle splits into four piece ends (`beyond` wants two).

## Production files
Landing 1
- `trainworld/app/src/game/blueprintPick.ts#unionPicked`
- `trainworld/app/src/game/blueprintPick.ts#withoutPicked`
- `trainworld/app/src/game/blueprintPick.ts#pickedTracks`
- `trainworld/app/src/game/blueprintPick.ts#trackPathTo`
- `trainworld/app/src/map/blueprintBox.ts#shiftAdd`
- `trainworld/app/src/map/blueprintBox.ts#refreshHighlight`
- `trainworld/app/src/map/trackPick.ts#clickTracks`
- `trainworld/app/src/ui/TrackPicture.tsx`
- `trainworld/app/src/ui/Blueprint.tsx#BlueprintBar`

Landing 2
- `trainworld/sim/src/track/world/remap.rs#TrackRemap`
- `trainworld/sim/src/track/wasm/carve.rs` (new)
- `trainworld/sim/src/track/wasm/rebuild.rs#plan_edges`
- `trainworld/sim/src/track/wasm/rebuild.rs#rebuild_pick`
- `trainworld/sim/src/track/wasm/links.rs#set_edges_kind`
- `trainworld/sim/src/track/wasm/links.rs#set_edges_level`
- `trainworld/sim/src/track/wasm/links.rs#change_blueprint`
- `trainworld/sim/src/track/wasm/limits.rs#set_edges_limit`
- `trainworld/sim/src/track/compile.rs#host_run`
- `trainworld/sim/src/track/net/spread/push.rs#Push`
- `trainworld/app/src/workers/protocolEdits.ts`
- `trainworld/app/src/workers/clockEdits.ts#rebuildArgs`
- `trainworld/app/src/game/rebuild.ts`
- `trainworld/app/src/game/blueprintPick.ts#kindPicked`
- `trainworld/app/src/game/blueprintPick.ts#levelPicked`
- `trainworld/app/src/game/blueprintPick.ts#switchPicked`
- `trainworld/app/src/game/blueprintPick.ts#runOf`

Landing 3
- `trainworld/sim/src/track/wasm/carve.rs`
- `trainworld/sim/src/track/wasm/across.rs`

Landing 4
- `trainworld/sim/src/track/net/validate.rs#check_node_with`
- `trainworld/sim/src/track/net/edit.rs#node_kind`
- `trainworld/sim/src/track/net/aims.rs`
- `trainworld/sim/src/track/wasm/copy.rs#clip`
- `trainworld/app/src/game/clips.ts#copyPickTo`

Docs: `docs/ui-building.md` (Select), `docs/track-and-service.md` (Rebuilding), with the landing that changes each.

## Tests
Landing 1: typecheck and one game run: quad, two tracks picked by Shift+click, Remove leaves the other two.

Landing 2, Rust, laid the game's way, named in the rows of R1, R3 and R7:
- Two outer tracks of a built quad become high speed: every rail of all four at the same place before and after, the other two still regular, one bundle.
- The same with the middle two.
- Lines on picked and staying tracks keep their paths, stops and waypoints.
- A refused rebuild leaves the network as it was, unsplit.
- Two steps of the speed limit split once. One undo each.
- A crossover between a picked and a staying track still works, on a quad and on a double.
- Save and load after a split give the same network. This is a save check near no format change, so it is one Rust test and no standing check.

Landing 3: a quad station with four platforms: two tracks become high speed, one station, same name, both lines still stop.
Landing 4: two of a quad become monorail beside train track with no switches between them; with a crossover between them, refused with `JoinsOwnOnly`.

## Player text
| Key | Where | Old | New |
|---|---|---|---|
| `trackInspector.shiftTip` | hover of the track's name in the panel | Shift+click to add to selection. | unchanged, and now true for single tracks too |
| `blueprint.wholeOnly` | hover of the disabled buttons, landing 1 only | none | Select all tracks to change this |
| `issues.stationBothParts` | landing 2 only, a station with platforms on both parts | none | This station has platforms on the other tracks too. |

Both new texts are temporary: the first goes in landing 2, the second in landing 3. With 1 to 3 in one release no player sees either.
Changelog, landing 1: "Shift+click to select more tracks of a bundle". Landing 2: "Rebuild some tracks of a bundle".

## Checked by a person
- Shift+click on a dense quad at the zoom she plays at: does it hit the track she meant.
- A quad with two high-speed tracks: the map and the panel's picture still read as one bundle.
- A built quad station after landing 3.

## Order
- Landing 1 after T-8473 landing 1, which changes `blueprintPick.ts` and `oneTrack.ts`.
- Landing 2 after T-8493, after T-8473 landing 1 (`compile.rs`, `stations.rs`, `conns.rs`, `tracks.rs`, `reroute.rs`) and after T-8476 (`links.rs`, `edits.rs`, `turns.rs`, `paths.rs`).
- T-8460 (`cycle.rs`, `propose.rs`, `vias.rs`) and T-8484 (`service.rs`, `schedule.rs`, `settle.rs`) share no function with this; only docs.
- T-8438 changes `links.rs`, `net.rs` and `save.rs`: if it comes back first, landing 2 starts from it.

## For Anita
Nothing. She allowed splitting herself, and no rule or goal changes.

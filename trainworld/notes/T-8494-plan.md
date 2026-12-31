# T-8494: select some tracks of a bundle and change only those

Track lead's planner, 2026-12-30, with the track lead's two changes (78fcb8f8f) and the right gaps of `T-8494-check.md` in the text. **Read** = from the code on master, **counted** = grep,
**run** = the track lead's game runs, **guess** = neither. First half (more types to rebuild as): `T-8493-plan.md`.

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
- The bundle still looks and selects as one: a click picks all of it. When its tracks are alike again, it is one piece again and costs what it did.
- **One track of a double** works like two of a quad once landings 1 to 4 are in. Until then the buttons that would change the whole double are greyed, with the hover
  "Select all tracks to change this". Nothing is refused after a click.

## What is there now
- **Selecting two of a quad isn't possible (read).** A selection holds one track per piece (`blueprintPick.ts#unionPicked`), and Shift+click on a piece already selected takes the
  whole piece out (`blueprintBox.ts#shiftAdd`, `toggle`).
- **Only direction and Remove act on one track (read).** The other buttons take the whole piece even when one track is picked.
- **A piece holds one type**, one level profile, one speed limit and one enabled state, shared by its tracks. Built or not is already kept per track on a built piece (`TrackRec::planned`).
- **A bundle can already be several pieces side by side**, of different types, with one station across them (R14; `t6318_tram_beside_train_joins_one_station_and_shared_strip`).
- **But two pieces don't run like one yet, against R1 (run).** The same two one-way tracks, as one double and as two single pieces of one bundle, a line between two stations:

| | One double | Two singles |
|---|---|---|
| Automatic crossovers on | laid, 15 trains/h | none laid, line refused (`OneWayReach`) |
| Crossovers by hand before the stations | 15/h | not read as crossovers, line refused |
| Crossovers by hand past the stations | 15/h | not read as crossovers, 3/h |

  Two doubles beside each other gave 15/h, as the quad did. Those pieces had their own end nodes; the split's share them, so the numbers can differ, but the cause is the same: the code asks how
  many tracks the *piece* has. Scripts: `artifacts/trainworld/scratch/track-lead/t8494/` `pair2.mjs`, `pair3.mjs`, `xo.mjs`.

## Mixed types in one piece, or split: split
| | Mixed types in one piece | **Split into two pieces of one bundle** |
|---|---|---|
| Size | Type is read in about 257 places in the sim and 167 in the app (counted); level, limit and enabled would each need the same | One new operation and its opposite; every existing action then works on the new piece |
| Level | One piece can't have two level profiles without a second model | Each piece has its own |
| Saves | New level, 63 real networks rebuilt | **No change** (bundle and each track's distance are saved already, read) |
| Stations | Two types on one platform row in one piece: new | Exists: one station across pieces |
| Crossovers and turns | New rules inside a piece | Landing 2, which R1 wants anyway |

**Main reason:** type, level, speed limit and price belong to a piece, so splitting gives them all at once and mixing gives one of them.

**Not taken from the check: splitting for type only.** Its reasons were the lasting upkeep, which goes now that the parts join again, and levels, which get their own landing. Leaving the others out would
have a button that changes two tracks beside one that changes four.

## Landing 1: selecting
App only, about 200 lines (guess), Sonnet. A selection can hold several tracks of a piece; Shift+click, extending, drawing. Direction and Remove act on all of them.
The other buttons are greyed while a piece is only partly picked, with the hover above. Today they change the whole piece, so with one track of a double picked a player now clicks once more to select all before using them.
Rebuild chooses nothing in that state. If this landing is published alone, that is what players see.

## Landing 2: side-by-side pieces run as one
Sim, about 500 lines (guess), Opus. The largest unknown of the six. No split yet and nothing new to click.

**One read: "the tracks side by side here"**: a piece and the pieces of its bundle that share its line and both end nodes, their tracks in order. Built from `Network::across`, so nothing new is stored. For a
piece that shares nothing it is the piece itself, so today's networks give today's answers. These ask it instead of the piece's own count (read):
- **Crossovers**: `merges_tail`, `host_run`, `crossovers_between` and `crossed_slots` in `compile.rs`, `crossover_pair_exempt` in `net/derive.rs`. `merges_tail` matters most: between a split and an unsplit double it takes a
  crossover for two tracks merging into one. A crossover may have its two ends on two such pieces.
- **Turns**: `net/propose.rs#build_cands`, `shunt.rs` (144, 263, 289), `stubturn.rs` (`stub_track`, 388), `throat.rs` (152, 179), `net/xo_room.rs` (1082). Automatic crossovers only between types that may join (R109).
- **Joints**: where a bundle splits, the node has three or four piece ends though every track carries straight on. 94 tests on `port_count` and 34 on a node's own count (counted) would see a junction there, or
  no loose end. So `port_count` itself counts side-by-side pieces as one end: no new place to turn (R27), and a loose end stays one. It looks past the plain count only at a node with bundled pieces, so other nodes cost nothing. The 34, and the places that then take "the other piece",
  are gone through one by one: `plain_joint_other` (8 callers) gives the piece this one's tracks carry on to, and ramps and the running side (`side_near`, T-8473's) read through it. `edit-work.mjs` counts this step before the rest is built.
  *Not taken:* own end nodes for each part. Joints would read right by themselves, but dragging one would pull the bundle apart and a crossover between the parts would lose its shared ends. Only a change of level needs them (landing 5).
- **Passing tracks (R82)**: `station_passing_state` and `fed_by` compare the station's own piece with the track feeding it; a 4-track station split 2 + 2 would count 2.
- `is_quad_twin` is left alone: it pairs old side-by-side doubles, which have their own nodes.

**Planned junctions**: a planned branch or crossover on built track belongs to one piece (`bp_hosts`). When it touches tracks of both parts, the piece holding the track it joins keeps it, and the read above finds the other.

If this landing is late, 3 and 4 can go out first where **both parts can still turn trains by themselves**: two or more tracks each, running both ways between them, with no crossover from one part to the other. A default quad's outer two and
middle two qualify; its first and third track, which run the same way, don't. The rest stays greyed with the same hover. She asked for one track alone, so it should be in the same release.

## Landing 3: the split and the join
Sim, about 600 lines (guess), Opus. For type, speed limit and Enable/Disable, for blueprint and built track. The app's buttons stay greyed until landing 4, so no temporary refusal is ever seen.

**The split.** "Take these tracks into their own piece": same line, same two end nodes. Each track keeps its key, distance, end ids and joins, so **no rail moves** (R3, R7). Both pieces get one bundle id and different slots. The picked tracks are one piece and the
rest the other, inner tracks too: with the middle two taken, the outer two are one piece with a gap, as when the middle two are removed today. It is part of the edit that needs it: if that is refused, nothing was split.
- **Everything that names a track by piece and key follows**: line paths, stops, waypoints, platforms, station pushes, planned moves (`move_plan`), planned junctions. `TrackRemap` gets this case and its opposite. Eight files besides `world/remap.rs` read only its `Split` case today and
  skip the rest silently: `ends.rs`, `invariants.rs`, `net/propose.rs`, `net/spread.rs`, `world/impact.rs`, `world/ops.rs`, `world/reroute.rs`, `world/history.rs` (counted). They get one shared method, "where did this track go", instead of a second case each, so a missed one can't happen quietly.
- **Station pushes** can belong to a station further along (R59, R85). One pass over the stored pushes per edit, for all split pieces together with a set lookup; never one pass per piece.
- **Directions.** Unset directions are read from a track's place in its piece (`tracks.rs#way`), so the middle two of a default quad would turn round. Each part keeps the directions it ran: where they aren't the new piece's defaults they are stored, by T-8473's rule (top of
  `T-8473-plan-L1.md`), each part compared with the piece it came from. A single track always stores its direction, or it may turn two-way. Marks the split added go when the parts join; marks the player set stay.
- **The selection** moves to the new pieces, whose ids the edit returns. After an undo that removes them it is empty.

**The join.** After an edit, two pieces of one bundle with the same line and both end nodes, and the same type, level, speed limit, built and enabled state, become one piece again. Only pieces the edit touched are looked at. Where only one end node is still
shared, because a branch was laid on one part since, they stay apart. Loading joins nothing, and old side-by-side doubles have their own nodes, so old saves come out as before.

**Construct needs no split.** The picked tracks become built and the others stay blueprint on the same piece, as after Add a track. Two of four and then the other two cost what four cost at once.

**What it costs the player**, only while the parts differ (`tracks_share`: 0.2 per piece plus 0.4 per track, read):

| Split | Upkeep on that stretch |
|---|---|
| Double 1 + 1 | 1.2 for 1.0: 20% more |
| Quad 2 + 2 or 3 + 1 | 2.0 for 1.8: 11% more |

This is what two pieces beside each other cost today, before the new type's own rate. Set back to the same type and limit, it is gone.

**Check first:** two pieces with one line and the same nodes pass every check. `lies_on` and `find_crossings` compare rails, so they do by reading (the check agrees). One test before the rest is built.

## Landing 4: stations with platforms on both parts, and the buttons open
Sim and app, about 350 lines (guess), Opus. Most quad stations are like this (guess), so her example needs it.
- The station gets a second stop node on the new piece, as a station across two pieces has, in the same station with the same name and upgrades. When the parts join, the two become one again.
- **Every line stopping on moved platforms names the new node**: `RunStop.node`, `LineData::stops`, circuits, one-way stops, exact stops and terminals, in both directions. This goes with the split's own remap, so a stop is never carried twice.
- The type, speed limit, Construct and Enable/Disable buttons open for some tracks. `blueprint.wholeOnly` stays on the level buttons until landing 5, and on Copy until landing 6.

**With this in, two tracks of a quad can become high speed, and one track of a double too.**

## Landing 5: level
Sim, about 300 lines (guess), Opus. The split alone isn't enough: a joint moves only when all its track does (`rebuild.rs#movable`), and the parts share every joint, so the picked tracks would dip back at each one.
- At each joint where picked tracks carry on only to picked tracks, the picked part gets its own node at the new level. It keeps the shared node where a track joins one that stays, and ramps to it inside its own piece, as today at the end of a selection.
- A station's stop node on the picked part takes the new level. A platform that serves tracks of both parts can't be on two levels, so that piece is refused, in red, as one side of a station is today.
- Back on the same level, two such nodes at one place become one again, and then the parts join.
- **Check first:** two nodes at one place on different levels, and one station with stop nodes on two levels. Neither is confirmed by reading.

## Landing 6: types that join only their own, and Copy
Sim and app, about 200 lines (guess), Opus. Needs T-8493.
- `check_node_with` judges joins track by track instead of node by node, so two of a quad can be monorail beside two train tracks when no branch or crossover connects them. R109's wording stays.
- `node_kind` then has two answers at one node. Its readers are in 11 files (counted): the speed bound in `aims.rs`, `conflict_s` and platform margin in `net/edit.rs` (150 s for monorail, 120 s for train), `stop_family`, platform limits in `net/stations.rs`, station price in `net/store.rs`, `net/costs.rs` and
  `wasm/money.rs`, `passing.rs`, `perdir.rs`, `wasm/layout.rs`, `wasm/onetrack.rs`, `wasm/upgrades.rs`. A station's readers ask the piece its platforms are on; the others ask the track.
- Copy splits inside the temporary copy (`copy.rs#clip`), never in the game.

## Production files
- `trainworld/app/src/game/blueprintPick.ts#unionPicked`
- `trainworld/app/src/game/blueprintPick.ts#withoutPicked`
- `trainworld/app/src/game/blueprintPick.ts#pickedTracks`
- `trainworld/app/src/game/blueprintPick.ts#trackPathTo`
- `trainworld/app/src/map/blueprintBox.ts#shiftAdd`
- `trainworld/app/src/map/blueprintBox.ts#refreshHighlight`
- `trainworld/app/src/map/trackPick.ts#clickTracks`
- `trainworld/app/src/ui/TrackPicture.tsx`
- `trainworld/app/src/ui/Blueprint.tsx#BlueprintBar`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/docs/ui-building.md`

## Files of the later landings
**Landing 2:** in `sim/src/track/`: `compile.rs` (`merges_tail`, `host_run`, `crossovers_between`, `crossed_slots`, `station_passing_state`, `fed_by`), `net/derive.rs` (`crossover_pair_exempt`), `net/conns.rs` (`plain_joint_other`), `net/propose.rs` (`build_cands`), `net/store.rs` (beside `across`), `shunt.rs`, `stubturn.rs`,
`throat.rs`, `net/xo_room.rs`, and the `port_count` tests that mean "loose end" or "plain joint".

**Landing 3:** `wasm/carve.rs` (new), `world/remap.rs`, the eight readers named above, `net/spread/push.rs`, `net/move_plan.rs`, `wasm/rebuild.rs` (`plan_edges`, `rebuild_pick`), `wasm/links.rs` (`set_edges_kind`, `change_blueprint`, `construct_ops_with_moves`), `wasm/limits.rs` (`set_edges_limit`); in the app `workers/protocolEdits.ts`,
`workers/clockEdits.ts`, `game/rebuild.ts`, `game/blueprintPick.ts` (`kindPicked`, `switchPicked`, `runOf`); `docs/track-and-service.md`.

**Landing 4:** `wasm/carve.rs`, `wasm/across.rs`, `world/remap.rs`, `runs.rs`, `net/stations.rs`, `app/src/ui/Blueprint.tsx`.

**Landing 5:** `wasm/carve.rs`, `wasm/rebuild.rs` (`movable`, `beyond`), `wasm/links.rs` (`set_edges_level`), `app/src/game/blueprintPick.ts` (`levelPicked`), `app/src/ui/Blueprint.tsx`.

**Landing 6:** `net/validate.rs` (`check_node_with`), `net/edit.rs` (`node_kind`) and its readers above, `wasm/copy.rs` (`clip`), `app/src/game/clips.ts` (`copyPickTo`).

## Tests
A rule row holds five tests. R3, R7, R14, R27, R82 and R92 are full; R1 and R55 have one free place each and R34 has three (counted). So there are three new tests, and the rest are rows in them or in tests that exist.

**1. R1, `edit_table_tests.rs` `tracks_in_two_pieces_run_as_one`** (new, landing 2, a table each landing adds rows to):
- Landing 2, pieces laid by the test: a double as 1 + 1, a quad as 3 + 1 and 2 + 2, with crossovers automatic, by hand before the stations and by hand past them. The line, its turns and its trains per hour are those of the unsplit track. A 4-track station split 2 + 2 keeps its passing tracks.
- Landing 3: the same shapes, and the middle two, split by a type change. No rail moves (`snapshot_rails`), paths, stops and waypoints are the same, and save and load give the same network. There and back: a type change and back, a speed limit set and taken off, two of four constructed and then the other two; each gives the network from before,
  saved bytes included. A branch laid on one part in between keeps them apart.
- Landing 4: a quad station with four platforms, two tracks high speed: one station, same name, every line still stops, exact and one-way stops too. And back.
- Landing 5: two of a quad up one level over three pieces: flat through the joints. And back.
- Landing 6: two of a quad monorail with nothing connecting them; its neighbor, with a crossover between them, still refused (`JoinsOwnOnly`).

**2. R55, `split_tracks_keep_their_direction`** (new, landing 3): the middle two of a default quad, one track of a double, and a track the player set; after the join, only the player's mark is left.

**3. R34, `a_refused_part_leaves_the_bundle_whole`** (new, landing 3): a rebuild that is refused, and undo of one that isn't: nothing split, same lines.

`r3_track_count_edits_keep_placed_rails` gets a split row. Edit speed: the count of edit work once for landings 2 and 3 (`edit-work.mjs`, typical, then big), since landing 2 is read by every line.
Landing 1: typecheck and one game run: a quad, two tracks picked with Shift+click, Remove leaves the other two. Landing 4: one game run of her example. On master neither can be done, so there is no master figure to compare.

## Player text
| Key | Where | Old | New |
|---|---|---|---|
| `trackInspector.shiftTip` | hover of the track's name in the panel | Shift+click to add to selection. | unchanged, and now true for single tracks too |
| `blueprint.wholeOnly` | hover of a greyed button while some tracks are picked | none | Select all tracks to change this |

`blueprint.wholeOnly` goes when landing 6 is in.
Changelog, area track. Landing 1: "Shift+click to select more tracks of a bundle". Landing 4: "Rebuild some tracks of a bundle".

## Left out
- Dragging only the picked tracks: a drag moves the whole place.
- Adding tracks from the panel's picture. Shift is taken there and nobody asked.
- \+ and - along a long selection of a bundle while its parts differ: single places only, as for any two pieces side by side today.

## Checked by a person
- Shift+click on a dense quad at the zoom she plays at: does it hit the track she meant.
- A quad with two high-speed tracks: the map and the panel's picture still read as one bundle.
- A built quad station after landing 4.

## Order
- Landing 1 after T-8473 landing 1, which changes `blueprintPick.ts` and `oneTrack.ts`.
- Landing 2 after T-8473 landing 1 (`compile.rs`, `conns.rs`, `stations.rs`, `side_near`), T-8476 (`stubturn.rs`, `propose.rs`, `turns.rs`, `paths.rs`) and T-8460 (`propose.rs`). T-8487 also changes `shunt.rs`.
- Landing 3 after 2 and after T-8493, whose planner it uses. T-8484 shares only docs.
- T-8438 changes `links.rs`, `net.rs` and `save.rs`: if it comes back first, landing 3 starts from it.
- **Release:** 1 to 4 together give her example. 5 belongs in the same release, or the level buttons are the only grey ones. 6 can follow.

## For Anita
Nothing. She allowed splitting herself, and no rule or goal changes.

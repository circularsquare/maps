
# T-8405: metro, trams, main trains and buses each on their own side

**Anita's yes, 12-30:** "yes, though ideally we support buses too". Real networks only; a new game keeps one side for all (hers, 11-12).
Three parts that don't wait for each other: tracks in the sim (with the riders in the app), the pipeline after it, and **buses**, which can go first.

## Can the game hold two sides in one network?
**Yes, already, with no save change.** The network has one side (`Network::right_hand`), and each track of a double can store its own direction (`TrackRec::way`, 0 = the network's side). A player can already mirror a double in the track picture. Routing, platforms, crossovers and saves read the stored direction.
**The limit:** two doubles that meet join left to left and right to right (`net/conns.rs`, `pair_window`). If their sides differ, no train gets through. So track that trains run through from piece to piece must all have one side.
**A player who draws there later:** track drawn from a tram line's end or a branch copies its direction (R68). Added tracks follow the piece. Track on open ground gets the network's side, as today.

## The rule
All track joined together is one group, and a group has one side. Each line votes for its kind's side with its trains an hour, and the side with more trains wins; a tie keeps the network's side. With two kinds this is world data's rule, applied to the whole group instead of each piece. Per piece would cut lines where shared track ends.
The network's own side stays the metro's, as now. A kind the map gives no majority for (monorail, Buenos Aires trams) keeps it too.

## Sim part (Astra)
1. `sim/src/track/tracks.rs`: `Tracks::turn_round(right_hand)` stores the opposite direction on every track of a piece, then runs `repair`. `set` stays false, since no player chose it.
2. `sim/src/track/world/load.rs`: `TrackWorld::turn_pieces(pieces)`. Move the middle of `flip_right_hand` (clear the returns, reload, put each line on the track now running its way) into one function both use.
3. `sim/src/real_finish.rs`: `keep_sides(w, lines)` groups pieces that share a node, counts the votes and turns the groups that lose the network's side. It prints each turned group, and each line whose kind lost the vote.
4. `sim/src/bin/realsave.rs`: `--other-side tram,light_rail` names the kinds that run opposite to the network, matched to each line's stored `kind`. Call `keep_sides` after `merge_old_stations` and its reload, before `store_initial_joins`. Earlier, stations would not merge into their track (`Unmerged::Ways`); later, crossovers would be laid for the wrong side. Without the flag, saves are the same to the byte.
5. App: waiting riders are placed by the network's side (`platformCrowds.ts:176`, `stationLife.ts:132`), so at a turned station they would stand on the wrong platform. A player's mirrored double has this fault today. `network.ts` lists the stations on turned doubles from the pieces' stored directions, and both files read it through one helper.
6. Docs: `docs/world.md` "Running side", `docs/architecture.md` "Real networks".

## Pipeline part (world data, after T-8395)
It is about 10 lines, not one: `running_side` stops at the first kind with votes (the per-kind table in notes/T-8073.md came from a separate script), and `realauto.py` has 3 lines of room.
- Count every kind. `side()` also returns the kinds that differ, as line kinds (subway = metro, train = commuter), and `build_one` passes them as `--other-side`. The report keeps the votes per kind.
- A stated `left` in `realauto.json` still wins for every kind. Madrid and Taiwan have one, so they change only if it is removed, once their metro measures right without it.
- Rebuild Rome, Lisbon, Stockholm, Brussels, Rio and Busan. Compare running lines with the last build **before** shipping, because the build drops a line that stops running and carries on.

## Buses part (app, a small landing of its own)
**What the side does for a bus today.** Read through the code: a bus route follows the roads and already takes one-way streets only the way they run. Buses, their route and their stops are drawn on the middle of it, both ways. Travel times, stops, U-turns at the ends, busway lanes and capacity never read the side, and one-way loop arrows sit on the middle too. The side shows in one thing only: **which half of a one-way stop's dot is filled**, on the map, in the stop tool and in the line's stops list.
So the sim and the save need nothing. Drawing buses on their half of the road would be a new feature for every game, not part of this.

**Where it matters:** the seven networks that keep left in countries where roads keep right: Cairo, Taiwan, Madrid, Rome, Lisbon, Stockholm, Buenos Aires. No shipped network has it the other way round.

**The rule:** in a game started from a real network, buses keep to the country's road side; everywhere else to the game's side. It is stored nowhere: it is worked out from which network the save began as (`lineage.real`, already in the save), so games already started get it too. Saves from before that was kept stay as they are.
1. `game/runningSide.ts`: the one list splits into its two halves that are there as comments, `ROADS_LEFT` and `RAIL_LEFT_ONLY`, plus Indonesia, whose roads keep left and railways right. `countryRightHand` answers as today. New `busesOpposite(realId)`: the network's row says it keeps left, and its start's country doesn't on the road, or the reverse.
2. `game/realNetworks.json` gets `"left": true` for a network whose shipped save keeps left. `write_app_list` in `pipeline/realauto.py` writes it from the build's report, else keeps the row's (no new lines needed). First fill: a scratch script opens the 63 shipped saves and reads `right_hand()`.
3. `workers/clockMain.ts` sends `busRightHand` beside `rightHand`: the same, turned over where `busesOpposite`. Switching the side in Settings turns the trains, and buses with them, so they stay opposite.
4. `game/world.ts` gets the signal `busRightHand`. It is read in `map/busLayer.ts` (1144), by the bus stop tool (`map/busStops.ts` 285) and by the stops lists of bus lines (`BusInspector.tsx`, `RelatedStops.tsx`). `halfFill` in `map/halfDot.ts` and `runSide`, `oneWaySide` and `SplitStopDot` in `stopOnly.tsx` take the side as an argument, so no caller can forget which one it means. Ferries keep the game's side.
5. `map/platformCrowds.ts` `place`: a queue of a bus line at a BRT station uses the buses' side. I couldn't tell by reading whether that station's two sides are ever drawn apart; if not, leave this out.

**Can go wrong:** a network rebuilt later on another side: games begun on the old one would then fill the wrong half. Rare, and only the dot.
**Tests:** one check beside `runningSide.ts`: `busesOpposite` is true for exactly those seven ids, and `countryRightHand` answers as before for every country in the list and Indonesia.
**Budget row:** UI: typecheck and one screenshot, a one-way bus loop in a Rome sandbox, its stops filled on the right. About 30 minutes of work.
**Docs:** `docs/world.md` "Running side", `docs/ui-map.md` 550 ("the half on the right of the way the buses go"). No strings. Changelog draft (bus): "In Rome, Madrid, Lisbon, Stockholm, Cairo, Buenos Aires and Taiwan, one way bus stops are filled on the side buses drive on there".

## What a player sees
- Rome, Lisbon and Stockholm trams run on the right; Brussels, Rio and Busan main trains on the left. Games already started keep their track.
- Settings still shows one side, the metro's. Switching it turns everything round, so the kinds stay opposite.
- In the seven networks above, one-way bus stops have the half filled that buses really pass.
- "Back to automatic" on a turned track gives it the network's side, and lines there move or break as with any direction change.

## What can go wrong
- **Kinds share track:** the smaller kind keeps the group's side, and the build names its lines. No line is cut at a change of side, because there is none inside a group.
- **Kinds only cross or stand side by side:** they share no node, so each keeps its side. A linked station can hold both.
- **A line loses its way:** not expected, as a group is laid like a whole network of that side. If one does, the city is not shipped and its old save stays. No automatic fallback.
- **A player joins two groups of different sides:** no train passes. They must turn one group round first.
- **Few votes:** Busan's trains rest on one line, so look at it on the map.

## Tests
- New, `real_finish.rs`: `t8405_each_group_keeps_its_kinds_side` (metro and tram apart: opposite sides, both run, both turn back at their ends); `t8405_shared_track_takes_the_side_with_more_trains` (a tie keeps the network's side).
- New, `wasm/flip_tests.rs`: `t8405_turned_track_survives_reload_and_switch` (also: a double drawn from its end copies its side).
- New, `test_realauto_places.py`: `test_each_kind_has_its_own_side`, and a stated `left` gives no differing kinds.
- Unchanged: `t3297_flip_keeps_a_flyover_grade_separated`, `t6108_wide_track_keeps_its_way_after_edits`, `t6188_t6189_branch_joins_picked_pair_and_copies_its_ways`.

## Budget row: Trip figures, sim
`agent_cargo.py test --full`. For step 5, the App logic row: typecheck and one game run on a rebuilt Rome, showing a tram and its waiting riders.

## Is it worth it?
Yes, at P3: the game already stores all of this, so the sim part is small. Smaller version: leave out step 5, and riders at turned stations wait on the wrong platform. I'd keep it.
Anita said yes on 12-30, so nothing here waits for her.

## World data's additions, 12-30 (they win over "Pipeline part")

1. A kind counts as different only with at least two votes and two thirds of them on its side; below that it keeps the network's. Busan's trains rest on one line, so they get their side by a stated entry.
2. `left` in `realauto.json` takes the kinds too, for example `{"metro": true, "train": false}`; a plain true or false stays the word for every kind.
3. Measured: Rome, Lisbon, Stockholm (trams), Brussels, Rio (main trains). Madrid is not. The 20 new cities ship without waiting for this and get their sides at a later rebuild.

## Production files
- trainworld/sim/src/track/tracks.rs
- trainworld/sim/src/track/world/load.rs
- trainworld/sim/src/real_finish.rs
- trainworld/sim/src/bin/realsave.rs
- trainworld/sim/src/track/wasm/flip_tests.rs
- trainworld/app/src/map/network.ts
- trainworld/app/src/map/networkTypes.ts
- trainworld/app/src/map/platformCrowds.ts
- trainworld/app/src/map/stationLife.ts
- trainworld/docs/world.md
- trainworld/docs/architecture.md
- trainworld/pipeline/realauto.py
- trainworld/pipeline/test_realauto_places.py

Buses part:
- trainworld/app/src/game/runningSide.ts
- trainworld/app/src/game/realNetworks.json
- trainworld/app/src/game/world.ts
- trainworld/app/src/workers/clockMain.ts
- trainworld/app/src/workers/protocolState.ts
- trainworld/app/src/workers/clockClient.ts
- trainworld/app/src/map/halfDot.ts
- trainworld/app/src/map/busLayer.ts
- trainworld/app/src/map/busStops.ts
- trainworld/app/src/map/stopMarkers.ts
- trainworld/app/src/map/platformCrowds.ts
- trainworld/app/src/ui/inspector/stopOnly.tsx
- trainworld/app/src/ui/inspector/BusInspector.tsx
- trainworld/app/src/ui/inspector/LineInspector.tsx
- trainworld/app/src/ui/inspector/RelatedStops.tsx
- trainworld/pipeline/realauto.py
- trainworld/docs/world.md
- trainworld/docs/ui-map.md

VERDICT: simplest

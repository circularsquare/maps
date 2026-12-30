
# T-8405: metro, trams and main trains each on their own side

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

## What a player sees
- Rome, Lisbon and Stockholm trams run on the right; Brussels, Rio and Busan main trains on the left. Games already started keep their track.
- Settings still shows one side, the metro's. Switching it turns everything round, so the kinds stay opposite.
- Buses follow the network's side, so a bus a player adds in Rome still runs on the left. Not fixed here.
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
Ask Anita: on 2026-11-12 you chose one running side per game for all vehicles (T-3367). May real networks differ by kind, with new games as they are?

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

VERDICT: simplest

# T-8098 plan: a junction only counts trains as crossing when their rails do

Track lead, 12-28, from `notes/T-8098.md` and master's code. Read only, nothing run. One landing, one run, Opus. Paths are under
`trainworld/sim/src/track/`.

## The fault

A player's Nagoya: Tokaido and Chuo trains, on tracks that never touch, wait for each other past the platforms, and the card sells a flyover for it.

**Rule (R84, wording stays): two moves cross only if their drawn rails swap sides.** `build_node_tracks` (`compile.rs`) can't always say that. It
gives every track end **one** position across the node. If any two pieces on a side touch or cross within 200 m, it gives up on the drawn places and
sets the pieces side by side by `rank`. Both ways this goes wrong are in the code; which one Nagoya has isn't known:

1. **Rank compares pieces at different distances** (`derive_node`): each centre line at 200 m, or at its end if shorter. In a curved throat a 35 m
   piece is compared with where its neighbour is after 200 m of curve.
2. **Two scales are mixed:** a crossover's end takes the position of the track it leaves, on the other side of the node, while the pieces beside it have
   been moved along by the 4 m rule.

Both come from forcing one number on ends that can only be ordered two at a time. So neither gets a patch.

## The model

**Each pair of ends on one side is ordered by its own two rails.** No order for the whole node, no rank, no made-up places.

- **Where they start:** the drawn place at the node (`place_of` on `node_rail`, without station pushes, as now). Nearer than half a pitch: the side they
  part to, at the first point where they are half a pitch apart.
- **Then swapped** once for every place the two rails cross within the first 200 m of each (`chord_hits`, as now). Touching at the node itself, or where both
  pieces end at one node, is meeting and not crossing.
- **Never apart:** no order, so no crossing.
- **Two tracks of one piece:** their stored order, as now.
- **A linked crossover end** (`linked_onto`): the drawn place of the track it leaves, against the other end's drawn place at the node, no crossings
  counted. Its crossing of other tracks is already counted as a diamond.

`notes/T-6421-design2.md` shows why this is safe: two rails keep their order exactly when they don't cross, so nothing is sampled at a chosen distance.
Its four Tallinn nodes come out the same here by reading (623 and 560 no mark, 433 and 561 a mark).

**Why not simply correct `pos`:** it also decides how tracks are joined automatically (`net/conns.rs`) and which way is straight on. Changing it could
join track differently in a save on load. `pos` and `rank` stay as they are for those; they stop deciding what crosses.

**One owner:** `Network::moves_cross(node, move, move)`, a move being its two track ends. Today the same product of positions is written out in five places.

## Steps

1. **First show the fault**, on master's code. Extend `t6416_four_singles_between_quads_cross_nothing` with the scene from `notes/T-8098.md` "The test"
   (steps 1 and 2): a seven-track piece with a station, a quad on from tracks 4-7, singles from 1 and 2 joining 35 m out, one from 3 joining 110 m out.
   No move on tracks 1-3 may cross one on 4-7. Print which of the two causes it is. If it passes, bend the throat so the quad curves towards the singles'
   side. **If that passes too, stop and report**: then I ask for the player's save.
2. Work out the pair order in `build_node_tracks` and keep it in `NodeTracks`, only for nodes with three or more pieces.
3. Move the readers below to `moves_cross`. In capacity's junction part, moves are still put together by equal position pairs, as today, so nothing is
   counted apart that was counted together; only the crossing question changes.
4. **Count on the held saves**, old answer against new, for every pair of moves lines use: junctions and lines that stop waiting, the three longest waits
   that go, and **every pair that crosses now and didn't before**. Look at each of those: do the rails cross? One that doesn't is a fault in the model:
   stop and report. The probe goes afterwards.
5. Delete the five products and `node_move_places`, `move_at` and `d_move_at` where nothing reads them any more.

## Readers

Crossing, all to `moves_cross`:
- `capacity.rs:363` `junction_crosses` (map mark, `wasm/draw.rs:358`, `wasm/flip.rs:27, 41`, `wasm/flyover.rs:647`, `wasm/snapshot.rs:720`)
- `capacity.rs:493, 506` and the junction loop at 558-592 (waits, room, spacing)
- `capacity.rs:882` `move_conflicts`
- `net/stations.rs:1735-1753` (room beside a station) and `net/stations/shift.rs:51-59`

`pos`, staying: `compile.rs:224, 840, 1444-1452`, `net/conns.rs:168, 868, 1090, 1236, 1420`, `net/derive.rs:761`, `wasm/end_join.rs:175`,
`wasm/flyover.rs:387`, `wasm/oneway.rs:394`, `wasm/route.rs:1262`. Test: `wasm/conns_tests.rs:509`.

## What the player will see

At a wide station throat, trains on tracks that never touch stop waiting for each other. The junction mark, its card and the flyover offer go where nothing
crosses. Lines there run a little quicker, so some need fewer trains or fit more. A flyover already bought stays and does no harm. Real crossings
keep their mark.

No rule wording changes, no new text. One changelog item.

**Not in this plan**, small and on the same card: the compass words are English in every language, both ends can read "southeast", a row shows only the first
wait found, and "5 tracks meet" counts pieces of track. Their own small task.

## Edit time and stored state

- Rails are already sampled for these pieces (`chords`); the pairs add a crossing test for pairs the grouping skipped. Only touched nodes, no scan. `edit-work.mjs`
  once each on typical and big; more than 1% more work in any step: report it.
- The order is worked out with the node, like `pos`, and the test comparison in `derived.rs:224` covers it. Nothing is saved.

## Tests

- The scene above. `t3103_badge_only_where_moves_cross`, `t5186`, `t6081` and the bundle and lane preview tests keep their results.
- `agent_cargo.py test --full` once. Every changed expected result is listed, old and new, and not changed without my yes.
- `docs/track-and-service.md`: the sentences on how a node orders its tracks. `docs/track-rules.md` R84: only its code column.
- The landing's figure diff shows the shift in riders.

## Deletes

The five written-out products, and the move position functions with no reader left.

## Production files

- `trainworld/sim/src/track/compile.rs#NodeTracks#build_node_tracks#move_at#node_move_places#moves_cross` (new: `moves_cross`)
- `trainworld/sim/src/track/derived.rs#d_move_at`
- `trainworld/sim/src/track/capacity.rs#junction_crosses#build_nodes#move_conflicts`
- `trainworld/sim/src/track/net/stations.rs#continues_across`
- `trainworld/sim/src/track/net/stations/shift.rs#bp_branch_touches_keys`
- `trainworld/sim/src/track/wasm/connect_tests.rs#t6416_four_singles_between_quads_cross_nothing`
- `trainworld/sim/src/track/wasm/conns_tests.rs#*`
- `trainworld/docs/track-and-service.md`
- `trainworld/docs/track-rules.md`

VERDICT: simplest

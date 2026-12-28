# T-8098 plan: a junction only counts trains as crossing when their rails do

Track lead, 12-28, from `notes/T-8098.md` and master's code. Read only, nothing run. One landing, one run, Opus. Paths are under
`trainworld/sim/src/track/`.

## Revised after its first check (12-28)

`notes/T-8098-check.md` was right on all four points, checked in the code. The first model lost real crossings at gentle branches and on short pieces; those
now keep today's answer (whole pieces, by the side they part to). The sixth reader, `wasm/kept.rs`, is in. Moves are grouped by their track ends, so
the position functions really go. The work has a bound and a count. **Losing a real crossing is worse than a false wait: where the two rails don't settle it,
today's order stands.**

**After its second check** (`notes/T-8098-check2.md`, passes with fixes), both design points are settled in cases 1 and 2 below, and the two test readers are in.
No third check.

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

**Two ends on one side are ordered by their own two pieces, never by what a third piece does.** Three cases, taken from the rails as drawn, without station
pushes (`node_rail`, as now):

1. **The pieces share a starting track** (some rail of one starts within half a pitch of a rail of the other): one branches off the other. The whole piece goes on
   the side it parts to, as today. That side is read from the two rails that start together, at the same distance along both: the shorter piece's length, at most
   200 m. **How:** take the straight from each rail's own start to its point at that distance; the rail whose straight points further left is the left one. No node
   heading and no rail direction, so a tight curve can't flip it and the two pieces can't disagree. Where several rails start together, use the pair that has parted
   most. However little they have parted, down to 1 cm, the side counts. So a gentle branch and a 50 m piece keep their crossing.
2. **They start apart:** the order they start in, swapped once for every place those two rails cross within the first 200 m of each (`chord_hits`, as now). Where
   both pieces end at one node, touching there is meeting and not crossing. **Past 200 m** the junction also counts the crossings `find_crossings` leaves to it: where
   the two centre lines cross and `parts_across` holds, the rails are read over the whole of both pieces, and a hit past 200 m counts if `parts_across` holds there and
   both rails are on one level there (the height test of `find_crossings`). So a gentle curve over the neighbour keeps its crossing at 240 m or 415 m, and a branch
   that has climbed over by then has none.
3. **Neither settles it** (the rails never part, or a piece has no shape): today's `rank`.

`find_crossings` and `parts_across` don't change. I didn't take the other way, letting `find_crossings` pick these up: it would store new flat crossings in old saves, some
of them on ramps (`CrossKind::Bad`), and `wasm/bridges.rs:214` leaves the same places to the junction.

Two tracks of one piece keep their stored order. A linked crossover end (`linked_onto`) takes the drawn place of the track it leaves, as today, now against
the other end's drawn place at the node. `drawn` is filled today only for a side with several pieces; fill it for that track too.

**What changes against today:** in case 2 a third piece that touches or crosses no longer throws the drawn places away, and in case 1 both pieces are
read at one distance. Those are the two causes above. Nagoya's Tokaido and Chuo pieces start apart and never cross, so they are case 2. The four
Tallinn nodes in `notes/T-6421-design2.md` come out the same by reading (623 and 560 no mark, 433 and 561 a mark).

**Why not simply correct `pos`:** it also decides how tracks are joined automatically (`net/conns.rs`) and which way is straight on. Changing it could
join track differently in a save on load. `pos` and `rank` stay as they are for those; they stop deciding what crosses.

**One owner:** `Network::moves_cross(node, move, move)`, a move being its end on side 0 and its end on side 1. Today the same product of positions is written out
in six places.

## Steps

1. **First show the fault**, on master's code. Extend `t6416_four_singles_between_quads_cross_nothing` with the scene from `notes/T-8098.md` "The test"
   (steps 1 and 2): a seven-track piece with a station, a quad on from tracks 4-7, singles from 1 and 2 joining 35 m out, one from 3 joining 110 m out.
   No move on tracks 1-3 may cross one on 4-7. Print which of the two causes it is. If it passes, bend the throat so the quad curves towards the singles'
   side. **If that passes too, stop and report**: then I ask for the player's save.
2. **Hold the real crossings**, also on master's code, in `t3103_badge_only_where_moves_cross`: a double branching off a double at the 320 km/h radius (its rails
   cross about 240 m out), and a branch whose first piece is 50 m long. Both should be marked today and stay marked. And a third, tracks that start apart: from a quad, a
   double straight on from tracks 1-2 and a double from 3-4 curving over it at that radius. By reading, no mark today: write it to expect one. If one of the first two
   isn't marked on master, say so in the report and go on.
3. Work out the pair order in `build_node_tracks` and keep it in `NodeTracks`, only for nodes with three or more pieces. `ends_seen` and `same_end`
   (`net/derive.rs`) compare it too, so an edit that changes only the order counts as a change for the lines there.
4. Move the readers below to `moves_cross`. `build_nodes` puts moves together by their two ends and no longer by equal positions. A crossover's move and the one
   straight on from the same track then count apart; each still waits for everything it crosses.
5. **Count on the held saves**, old answer against new, every pair of moves lines use:
   - junctions and lines that stop waiting, and the three longest waits that go;
   - **every pair that stops crossing:** run `rail_hits` over the whole of both pieces. A place where the two rails meet and no stored crossing has it is a real
     crossing lost: **stop and report**;
   - **every pair that starts crossing:** do the rails cross? If not, stop and report;
   - calls to `chord_hits` while the big save loads, before and after. More than twice as many: report before going on.
   The probe goes afterwards.
6. Delete the six products, `node_move_places`, `move_at` and `d_move_at`.

## Readers

Crossing, all to `moves_cross`:
- `capacity.rs:363` `junction_crosses` (map mark, `wasm/draw.rs:358`, `wasm/flip.rs:27, 41`, `wasm/flyover.rs:647`, `wasm/snapshot.rs:720`)
- `capacity.rs:493, 506` and the junction loop at 558-592, `build_nodes` (waits, room, spacing)
- `capacity.rs:882` `move_conflicts`, and `wasm/kept.rs:937` `pairs_at`, which keeps the same pairs live and must give the same answer
- `net/stations.rs:1735-1753` (room beside a station) and `net/stations/shift.rs:51-59`
- tests: `wasm/conns_tests.rs:509-526`, which calls `node_move_places`, and `has_crossing_move` (:128); `wasm/lane_preview_tests.rs` around 473

`pos`, staying: `compile.rs:224, 840, 1444-1452`, `net/conns.rs:168, 868, 1090, 1236, 1420`, `net/derive.rs:761`, `wasm/end_join.rs:175`,
`wasm/flyover.rs:387`, `wasm/oneway.rs:394`, `wasm/route.rs:1262`.

## What the player will see

At a wide station throat, trains on tracks that never touch stop waiting for each other. The junction mark, its card and the flyover offer go where nothing
crosses. The other way round, a line curving very gently over its neighbour now gets a mark and waits it was missing. Lines freed of false waits run a little quicker, so some need fewer trains or fit more. A flyover already bought stays and does no harm. Real crossings
keep their mark.

No rule wording changes, no new text. One changelog item.

**Not in this plan**, small and on the same card: the compass words are English in every language, both ends can read "southeast", a row shows only the first
wait found, and "5 tracks meet" counts pieces of track. Their own small task.

## Edit time and stored state

- Pieces that share a starting track run no `chord_hits`, as today, so an ordinary branch adds two points read off the rails. Pieces that start apart
  run it once per pair of rails, over more than 200 m only where their centre lines cross as they part. A side with two pieces costs what it does today; only sides with three or more add pairs, and only at touched nodes.
- Step 5 counts the load. `edit-work.mjs` once each on typical and big; more than 1% more work in any step: report it.
- The order is worked out with the node, like `pos`, by `compile_node`. Nothing is saved.

## Tests

- The scenes in steps 1 and 2. `t5186`, `t6081`, the conns, bundle and lane preview tests keep their results.
- `agent_cargo.py test --full` once. Every changed expected result is listed, old and new, and not changed without my yes. A wait that shifts at a junction with a
  crossover is expected from step 4; a mark that goes is not.
- `docs/track-and-service.md`: the sentences on how a node orders its tracks. `docs/track-rules.md` R84: only its code column.
- The landing's figure diff shows the shift in riders.

## Deletes

The six written-out products, `node_move_places`, `move_at` and `d_move_at`.

## Production files

- `trainworld/sim/src/track/compile.rs#NodeTracks#build_node_tracks#move_at#node_move_places#moves_cross` (new: `moves_cross`)
- `trainworld/sim/src/track/derived.rs#d_move_at`
- `trainworld/sim/src/track/capacity.rs#junction_crosses#build_nodes#move_conflicts`
- `trainworld/sim/src/track/net/derive.rs#ends_seen#same_end`
- `trainworld/sim/src/track/wasm/kept.rs#pairs_at`
- `trainworld/sim/src/track/net/stations.rs#continues_across`
- `trainworld/sim/src/track/net/stations/shift.rs#bp_branch_touches_keys`
- `trainworld/sim/src/track/wasm/connect_tests.rs#t6416_four_singles_between_quads_cross_nothing`
- `trainworld/sim/src/track/wasm/flyover_tests.rs#t3103_badge_only_where_moves_cross`
- `trainworld/sim/src/track/wasm/conns_tests.rs#*`
- `trainworld/sim/src/track/wasm/lane_preview_tests.rs#*`
- `trainworld/docs/track-and-service.md`
- `trainworld/docs/track-rules.md`

VERDICT: simplest

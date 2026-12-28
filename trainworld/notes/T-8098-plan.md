# T-8098 plan: a junction only counts trains as crossing when their rails do

Track lead, 12-28, from `notes/T-8098.md` and master's code. Read only, nothing run. One landing, one run, Opus. Paths are under
`trainworld/sim/src/track/`.

## Settled after the counts (track lead, 12-28 evening). This replaces cases 1 to 3 as first built

The counts (`T-8098-pairs.txt`) gave as many new waits as they took away, 30 of them where no rails cross. **What decides a doubtful pair: an answer only
changes from master's where the two pieces themselves show why.** Either they start on tracks of their own, or their rails cross. Where neither holds,
master's answer stays, right or wrong: no player gets a new wait that nothing on the map explains, and no branch with a short first piece loses its mark.

The three questions:
1. **The 22:** they go back to master's answer. The two pieces don't show which way the branch goes, and a 3 cm parting after 20 m is just what a real gentle branch
   has too, so no threshold can tell them apart. Not following the rails onto the next piece: a node's order would then depend on pieces that don't touch it, and an edit
   there would have to work this node out again.
2. **The 8 at exactly 2.0 m:** they count as sharing a start, for the order only. The test `pos` is worked out with stays as it is, or tracks could be joined differently in a save on load.
3. **Sydney:** no level test. It shares a start and both pieces are over 200 m, so it is master's answer again: no crossing.

**Much smaller than what is built.** These go again: the side read from two straights (`straight`, `PARTED_M`), and everything past 200 m (`far_hits`, the height test, `parts_across` here, `EndRails`'
`pieces` and `end` if nothing else reads them). Past 200 m gave nothing on 20,289 pairs, and master misses those crossings too. Its scene in `t3103_...`, the quad with tracks 3-4 curving over 1-2, goes
with it; one line in `notes/T-8098.md` says it is a known miss.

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

**Two ends on one side are ordered by their own two pieces, never by what a third piece does.** From the rails as drawn, without station pushes (`node_rail`, as now):

1. **They start apart** (no rail of one starts within half a pitch, 2 m and 1 cm of slack, of a rail of the other): the order they start in, rail by rail, swapped once for every place those two
   rails cross within the first 200 m (`chord_hits`, as now). Where both pieces end at one node, touching there is meeting and not crossing.
2. **They share a starting track:** the order their `pos` gives, which is master's answer to the letter. One exception: where either piece is shorter than 200 m, `rank` (and so `pos`)
   compares them at different distances, so there the rails go first. If two of their rails that start at least half a metre apart cross an odd number of times, the whole piece lies on
   the side that crossing takes it to.
3. **Rails that lie on each other, or a piece with no shape:** the order of `pos` too.

So `pos` is the one fallback, and nothing here reads `rank` itself.

`find_crossings` and `parts_across` don't change.

Two tracks of one piece keep their stored order. A linked crossover end (`linked_onto`) takes the drawn place of the track it leaves, as today, now against
the other end's drawn place at the node. `drawn` is filled today only for a side with several pieces; fill it for that track too.

**What changes against today:** in case 1 a third piece that touches or crosses no longer throws the drawn places away, and in case 2 a short piece whose rails do
cross goes to the right side. Nagoya's Tokaido and Chuo pieces start apart and never cross, so they are case 1. The four
Tallinn nodes in `notes/T-6421-design2.md` come out the same by reading (623 and 560 no mark, 433 and 561 a mark).

**Why not simply correct `pos`:** it also decides how tracks are joined automatically (`net/conns.rs`) and which way is straight on. Changing it could
join track differently in a save on load. `pos` and `rank` stay as they are for those. `pos` only answers what crosses where the two pieces' rails don't.

**One owner:** `Network::moves_cross(node, move, move)`, a move being its end on side 0 and its end on side 1. Today the same product of positions is written out
in six places.

## Steps

1. **First show the fault**, on master's code. Extend `t6416_four_singles_between_quads_cross_nothing` with the scene from `notes/T-8098.md` "The test"
   (steps 1 and 2): a seven-track piece with a station, a quad on from tracks 4-7, singles from 1 and 2 joining 35 m out, one from 3 joining 110 m out.
   No move on tracks 1-3 may cross one on 4-7. Print which of the two causes it is. If it passes, bend the throat so the quad curves towards the singles'
   side. **If that passes too, stop and report**: then I ask for the player's save.
2. **Hold the real crossings**, also on master's code, in `t3103_badge_only_where_moves_cross`: a double branching off a double at the 320 km/h radius (its rails
   cross about 240 m out), and a branch whose first piece is 50 m long. Both are marked on master and stay marked.
3. Work out the pair order in `build_node_tracks` and keep it in `NodeTracks`, only for nodes with three or more pieces. `ends_seen` and `same_end`
   (`net/derive.rs`) compare it too, so an edit that changes only the order counts as a change for the lines there.
4. Move the readers below to `moves_cross`. `build_nodes` puts moves together by their two ends and no longer by equal positions. A crossover's move and the one
   straight on from the same track then count apart; each still waits for everything it crosses.
5. **Count on the held saves**, old answer against new, every pair of moves lines use:
   - junctions and lines that stop waiting, and the three longest waits that go;
   - **Run it once more after the change above.** Expected: about 8 pairs start (nodes 921, 970, 1348 and Korea's 1747 and 6408), each with a rail crossing 55-90 m out on its two pieces. The
     junctions at Sao Paulo 1084 and New York 2324 wait as on master, and so may Sao Paulo 1083 (343 s);
   - **stop and report** only if a pair starts crossing though no two rails of its pieces cross and they share a start, if a pair stops though two of its rails that start half a metre or more apart cross
     once, or if the Nagoya scene or either branch scene goes wrong, or a junction's wait changes on the two players' saves (typical swaps one pair for its mirror at node 921, which is right).
     Anything else goes in the report and the work goes on;
   - `chord_hits` calls while the big save loads: a figure for the report, no limit. `edit-work.mjs` decides (below).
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
crosses. The other way round, a few short branches that do cross their neighbour now get a mark and waits they were missing. Lines freed of false waits run a little quicker, so some need fewer trains or fit more. A flyover already bought stays and does no harm. Real crossings
keep their mark.

No rule wording changes, no new text. One changelog item.

**Not in this plan**, small and on the same card: the compass words are English in every language, both ends can read "southeast", a row shows only the first
wait found, and "5 tracks meet" counts pieces of track. Their own small task.

## Edit time and stored state

- An ordinary branch whose pieces are over 200 m runs no `chord_hits`, as today. New are pieces that share a start where one is shorter than 200 m (over that short length only), and pairs on
  sides with three or more pieces. Only at touched nodes.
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

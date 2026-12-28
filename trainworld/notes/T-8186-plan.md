# T-8186 plan: tracks that pass over each other beside a junction don't wait for each other

Track lead, 12-28. [M] = measured on Anita's save by the orchestrator's agent, [R] = read, [I] = inferred. I ran nothing.

**Hers, 12-28**, Tong Mi, Hong Kong: "it also says theres a junction when there isn't." And on the rule: "ideally i would have liked this to not be allowed but now that we allowed it idk what to do considering people have already built stuff like this. if its not on live id liek to disallow it. if it is i guess we can have the new rule." It is live, so the new rule.

## Cause
- [M] Red (double 25) passes under yellow's single 37, 98 and 111 m north of the mouth (node 35), 5.3 and 6.0 m lower. A level is 8 m.
- [R] T-8098 (2ee934121, this morning) works out which of two track ends lies left by whether their rails cross within 200 m (`compile.rs` `rail_pairs_hit`, `order_ends`). It never looks at heights, so a pass underneath counts as the two swapping sides at the node, and `moves_cross` makes their trains wait.
- [M] Line 2's trains wait 304 s there in the high period, at 100% use. Those two pairs are the only ones at the node.
- [R] The crossing isn't in the list of flat crossings: `find_crossings` leaves a branch's crossing beside its own junction to the node (`parts_across`). So it is counted once, at the node, and nobody looks at its height. That is also why less than a full level was allowed there, against R11: the center lines cross 5.71 m apart, which is refused anywhere else.

- [R] How it came in: until T-7617 (80fbad913, 12-24; live since 0.5.2, 12-26) such a crossing was refused as less than a level apart. T-7617 leaves a branch's crossing beside its own junction to the junction, so that a flat branch isn't refused, and that test never asked for heights. An accident, not a decision.

## Rule
R84, her yes 12-28. New: "Two moves through a node cross only where their tracks' drawn order swaps less than half a level apart, so side-by-side tracks carrying on never mark a junction."
Old: "Two moves through a node cross only where their tracks' drawn order swaps, so side-by-side tracks carrying on never mark a junction."
Such track is not refused, new or built: a refusal would also stop edits beside track people already have.

## Change
`compile.rs`: `RailHit` also says whether the two pieces are half a level (4 m, half of `LEVEL_H`, one named constant) or more apart where the rails meet (`geom::height_at` of each piece at the hit; mind that the chords start at the node, so a piece's chainage may run the other way). **`order_ends` leaves such hits out; nothing else does.** The grouping of ends that run together (`together`, which sets `pos`) keeps reading all hits, as today: `pos` also decides how tracks join, and a save's joins must not change on load.
With the hit left out, two ends that start apart keep the side they start on, which is right: neither changes sides on the other's level.
Not dropping the swap for all ends that start apart: a level crossing beside a junction would then be counted nowhere, and Tallinn node 561 (all at 8 m) would lose a mark that is right. The comment on `parts_across` ("whose moves count it already") gets the exception.

## Count first, on the held saves
Every pair of moves lines use whose order comes from a hit: the height difference there, and the wait. **Stop and report** if more than a handful lie between 2 and 6 m, or if any pair 4 m or more apart is a crossing a player would call one.

## Check
- One test beside `t6416`/`t3103` in the node tests, on R84's row: a double that dives under a branch beside its own junction, 5.7 m apart at the crossing: no pair crosses; the same at 3 m and on one level: both cross. Fails on master for the first.
- `t6416_her_niigata_parallel_tracks_cross_nothing` by name (it is `#[ignore]`), as on master.
- Held saves after: the pairs that go and the waits that go; none comes; every track joined as before. Anita's save: node 35 crosses nothing, line 2's wait there goes from 304 s to 0.
- The riders comparison at landing: waits change, so trips do.
- One picture of Tong Mi's north mouth: no junction mark. Changelog, area track, a fix: "Fixed trains waiting for track that passes over or under theirs beside a junction".

Edit time: two height reads a hit, only at nodes of three or more pieces. Size: under an hour, Opus. After T-8185.

## Production files
trainworld/sim/src/track/compile.rs#*, trainworld/sim/src/track/net/rail_end.rs#parts_across, trainworld/sim/src/track/params.rs#*, trainworld/docs/track-rules.md, trainworld/docs/track-and-service.md

## Verdict
VERDICT: simplest (one test where the order is read; no new data kept)
derived state: none
visible: no waiting and no junction mark where tracks pass 4 m or more apart beside a junction
goals: none further away

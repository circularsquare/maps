# T-8186 plan: tracks that pass over each other beside a junction don't wait for each other

Track lead, 12-28. Draft: waits for Anita's answer on R84. [M] = measured on Anita's save by the orchestrator's agent, [R] = read, [I] = inferred.

**Hers, 12-28**, Tong Mi, Hong Kong: "it also says theres a junction when there isn't."

## Cause
- [M] Red (double 25) passes under yellow's single 37, 98 and 111 m north of the mouth (node 35), 5.3 and 6.0 m lower. A level is 8 m.
- [R] T-8098 (2ee934121, this morning) works out which of two track ends lies left by whether their rails cross within 200 m (`compile.rs` `rail_pairs_hit`, `order_ends`). It never looks at heights, so a pass underneath counts as the two swapping sides at the node, and `moves_cross` makes their trains wait.
- [M] Line 2's trains wait 304 s there in the high period, at 100% use. Those two pairs are the only ones at the node.
- [R] The crossing isn't in the list of flat crossings: `find_crossings` leaves a branch's crossing beside its own junction to the node (`parts_across`). So nothing is counted twice, and nobody else looks at its height. That is also why less than a full level was allowed there, against R11.

## Rule, if she says yes
R84, new: "Two moves through a node cross only where their tracks' drawn order swaps less than half a level apart, so side-by-side tracks carrying on never mark a junction."
Old: "Two moves through a node cross only where their tracks' drawn order swaps, so side-by-side tracks carrying on never mark a junction."

If she wants a full level there instead: `parts_across` leaves a crossing to the node only where the two are on one level, and `CrossKind::Bad` refuses the rest. Built track in saves stays; R84 then says a full level. Another plan.

## Change
`rail_pairs_hit` leaves out a hit where the two pieces' heights differ by half a level or more (`geom::height_at` at both chainages). It is the one place both callers get their hits from, so the order (`order_ends`) and the places of ends that run together agree. Half of `LEVEL_H`, one named constant.

## To count first, on the held saves
Every pair of moves lines use whose order comes from a hit: the height difference at the hit, and the wait it causes. If many lie between 1 and 4 m, or between 4 and 8 m, tell me before building.

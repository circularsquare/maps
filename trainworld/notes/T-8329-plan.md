# T-8329 plan: a one-way single starts on the rail its ring marks

**Track lead, 12-29 night: yes, a picked rail is the rail the track joins, also one that runs the other way.** Goal Track 5 ("Drawing or extending track starts and ends on the track you actually clicked") and R5 ("whatever ways they run") both say it. The player picked the rail and the direction; keeping both and marking a join trains can't use is right, moving one of them without a word isn't.
- **Approved:** `t7227_branch_construct_keeps_auto_joins`, Layout B, `Some(1)` becomes `Some(0)`, in both copies.
- **In the game run, also:** after the click, the red mark shows at the join of a picked rail that runs the other way. If it doesn't, stop and tell me: without it the player gets a join that doesn't work and no sign of it.
- A single drawn where the ring marks no rail keeps today's swap.
- **At a station too (12-30, on fault 1 of `T-8329-review.md`): the join stays on the picked rail, and this lands without waiting for a mark.** No swap at stations and no exception in R5. The likely way there is a second single
  drawn from the loose rail with the direction forgotten. On the picked rail, turning that single's direction round makes it right. After today's swap both singles hang on one rail, and turning it round doesn't help. Until the mark
  comes, the direction arrows on the two tracks are the sign. My "stop and tell me" above is answered by this.
- The mark at stations is a task of its own, `T-8401-plan.md`: it changes R58, which needs Anita's yes and a count first.
- One more test row: a pick on a rail that runs the other way, laid as a tail merge, drawn each way round. The join is on the picked rail both times.


Read on master (15dda7a96 and later) on 12-29; nothing was run. The fault comes from T-8183's game look (report r-f8589bf0). **Worth doing, small.**

**The rule afterwards:** the rail the ring marks is the rail the track joins, at its start and its end, whatever direction is set. Only where the ring marks no single rail does the direction choose it.

**Rule row: R5 covers it already.** "A new track and its ghost, a refused one too, start exactly at the clicked end and finish exactly on the drawn rail they join, whatever ways they run." No wording changes. R6 and R68 stay true.

## The cause
- **The ring:** `trackSnap.ts` picks the rail nearest the pointer (`joinPoint` at a node, `railHit` along a piece), and `toolMarks.ts` draws the ring there. The same pick goes to the sim with every preview and click (`joinReq`, `RouteAsk.pick`).
- **The rail:** the sim's `end_join` takes that pick (`link_pick`) and aims the curve at it. So far both agree.
- **Then a second step moves it.** `finish_single_way` (draw.rs, T-6080) runs when a single has a direction set. It calls `way_conns` (oneway.rs), which looks for a rail of the double running that way. If the joined rail runs the other way, it swaps the join to the other one,
  and never asks whether the player picked the rail. This was on purpose: "ends move onto the double track carrying that way". It breaks R5.
- **A player sees it in the preview too:** `preview_drawn` and `add_route` both call it. The ghost laid on the page starts on the ring's rail (`onRails`), and the sim's answer then shows the other rail, so the ghost may jump sideways.
- It only shows where the double's rails are drawn apart. Drawn as one, there is no pick and the direction chooses. The swap there is useful and stays.

**The other way round, moving the ring to the rail that fits, can't work:** from the middle of a double, which rail fits depends on which way the track leaves, and that is known only once the end is pointed at.

## Steps
1. route.rs: note beside `route_end` which of the two ends was laid by a pick, in `route_op_as` once `branch_end` has settled both (one is dropped where the end slides to another piece), and in `drawn_tail_merge`. Don't overwrite
   `self.pick_at`: a route is laid again with other ramps and needs the first picks. It is per route, set each time one is laid out, like `route_end`.
2. draw.rs, `finish_single_way`: hand `way_conns` the ends the player picked: the route's first end for pick 0, its last (`route_end`) for pick 1. Go by node, as a tail merge (`drawn_tail_merge`) may lay its single the other way round.
3. oneway.rs, `way_conns`: leave those ends alone. Its other caller, deleting tracks until one is left (links.rs), passes none and stays as it is.

One owner: `end_join` decides the rail of a picked end, `way_conns` only that of an unpicked one. Nothing new is saved or kept between edits, no app change. About +12 production lines.

**What a player gets for picking a rail that runs the other way:** the join they clicked, and trains can't pass there. The red junction mark (R58) shows it, as after any such join. No new text.
Today's silent swap goes for that case. Waypoints and stops aren't touched.

## Proof
- **One expected result changes, needs the track lead's yes:** `answer_tests.rs` `t7227_branch_construct_keeps_auto_joins`, Layout B, picks rail 0 with the direction of rail 1 and expects the join on 1. New: `Some(0)`, in both the blueprint and the split twin. Its comment changes too.
- Same test, one more row: the same single without a pick still lands on rail 1. Also compare the preview's first point with the laid one for the picked case. No new test.
- Must stay the same: `conns_tests.rs` `t7286_laying_oneway_single_links_to_carrying_track` (no pick), `t6188_t6189_branch_joins_picked_pair_and_copies_its_ways`, `bundle_ways_tests.rs`, `offset_tests.rs`.
- **Look out for:** the test scenes `legs` and `pick_leg` pick a rail and set a direction. If one of them leaned on the swap, correct the scene's pick to the rail that carries the direction and list it. Any other changed result: stop and ask.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (routes change), then `... agent_cargo.py wasm` and one game run (`checks/play.mjs`): zoomed in on a double, a single with a direction, from each rail in turn, both directions, from the middle and from its end. Ring, ghost and laid track start at one point.
- Docs: R5's row gets `draw.rs` `finish_single_way` and the test; `ui-building.md` "Which track single track joins" gets one sentence. Nothing in the wiki.
- Changelog, a fix, area track: "fixed one-way single track sometimes starting on the other track of a double than the one you clicked".
- About 45 min, Astra. Waits for nothing on master. Tree t8181 also changes `route.rs` and `draw.rs`, t4248 `draw.rs`: whichever lands second merges.

## After the check (this wins over the steps)

- R5's Check cell stays as it is (it has its five tests, and the changed scene is a helper, not a test). Only the Code cell gets `finish_single_way` and `way_conns`.
- Two more scenes in `scenes.rs` lean on the swap: `one_way_legs` (`legs(..., [1, 2])`) and `teardrop` with one loop track. Give them the pick for the rail that runs the right way; no expected result changes there.
- The track lead's yes and the red mark to see in the game run are at the top.

## Production files
- `trainworld/sim/src/track/wasm/draw.rs#finish_single_way`
- `trainworld/sim/src/track/wasm/oneway.rs#way_conns`
- `trainworld/sim/src/track/wasm/route.rs#route_op_as`
- `trainworld/sim/src/track/wasm/links.rs#post_split_removal_ops`

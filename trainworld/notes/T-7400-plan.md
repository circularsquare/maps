# T-7400 plan: a crossover and a junction at one spot connect

I read master and the diagnosis but ran nothing. Paths are under `trainworld/sim/src/track/` unless whole. My tools here can't write files, so this message is the only copy of the plan.

## Context
A branch and a crossover that end at the same point of a double have no move between them, whichever was drawn first. A line from the branch to two stops on the double then breaks with "No route". The crossover is stored as linked to the one track it leaves (W). The branch is stored as linked to the track carrying on from W (H). Nothing joins the two.

- **Goals:** no refusal or rollback is added. Track 3 (trains run only on visible track) and Track 7 (every crossover mark is a real crossover) stay true.
- **Difference from the task:** the diagnosis suggests a fix in each drawing order. This plan changes neither, and puts one rule where the moves are made.

## Simplest model and invariant
**Invariant: a crossover's end lies on the track it leaves, so at that node trains can go between it and everything that track is joined to there.**

- **Stored fact:** the crossover's one link to W, as today. No new field or pair, and no load step.
- **Where it applies:** `build_node_tracks`, the only place moves are made. It already knows W for each crossover end (`onto`) and already gives the crossover W's place.
- **The rule:** crossover end X also joins an end Y across the node when a track H on X's side, on a piece of 2 or more tracks, is joined to both W and Y. It reads stored joins only, never positions or drawing order.
- **Same answer for:** both drawing orders, blueprint and built nodes, a double branch, a later third branch, deletes, undo, and junctions already in saves.

**Why nothing simpler works**
- **Storing a crossover-to-branch pair:** four laying paths would write it (`wire_crossover_end`, `nearest_pairs`, `bundle_ends`, `link_end`), and old saves would need a repair. About 15 readers take a crossover's first or only link, `host_run` among them, so a crossover could stop being recognised (Track 7).
- **Putting the rule in `connector`:** `carried_partner` and its cousins need exactly one partner. A second one loses the direction a new track copies (R68).
- **Dropping the `!y.onto` filter in `nearest_pairs`:** a branch could then join a crossover that lies on a different track.

**Track rules:** 0 rows added, 0 removed, 0 reworded. R9 and R13 already read this way.

## Step 1, before any fix (about 10 minutes)
One point is unexplained. With the branch drawn first, the diagnosis found the two singles one-way and no move at all for the crossover. From `run_way` and `link_vote` I would expect the crossover to be two-way. T-7227 has changed this code since.

1. Write the test below and run it on unchanged code, for both orders.
2. Print the junction's stored pairs, the way of the branch and the crossover, `crossover(X)`, and the moves.
3. Go on if, in both orders, X is a crossover linked to W, X can run toward the junction, and the branch can run away from it. X being one-way toward the junction is fine: that is the direction a train to the branch needs.
4. If one order differs from the other on those points, fix that cause in the laying code and name the function in the report. If the cause is not in `wire_crossover_end` or `pair_route_ends`, stop and report.

## Changes
- **`compile.rs`, `build_node_tracks`:** in the loop that makes moves, two ends across the node are joined if `connect` says so, or if one is a crossover end and the invariant joins them. It must work with X on either side of the pair. The ways, same-side turns and sorting that follow stay as they are.
- **Nothing else**, unless step 1 finds a laying fault.

## What the player will see
A line can run from the double over a crossover straight onto a branch that starts where the crossover ends, whichever was drawn first. A line that broke there gets a route the next time it is routed. Junctions of this shape in existing saves connect on load. A running line keeps its route until something touches it (R33). Two crossovers meeting end to end on the same track also connect, by the same reading of R9. No new text in the game.

Changelog item (track, `--fix`): "Trains can go from a crossover onto a branch that starts at the same spot."

## Not asked for
- Should a branch with no station at its end become two-way when a crossover reaches its junction? Today such a branch follows the one track it joins, so it can be one-way toward the double (R55), and the player has to set it two-way. This is not in the build.

## Readers, from a search
**Moves made:** `compile.rs:757-774`. Owner: `build_node_tracks`, called at `compile.rs:653` and by the stored-equals-rebuilt check at `derived.rs:221`.

**Moves or compiled node read.** All get the new moves with no edit:
- `compile.rs`: 1135, 1142, 1174-1176, 1300-1302, 1410-1411, 1425, 1438, 1444, 1449, 1514-1522, 1533, 1553
- `ends.rs`: 441, 480, 566, 679
- `net/conns.rs`: 1316, 1500
- `net/derive.rs`: 172, 257, 682
- `net/stations.rs`: 1729
- `wasm/lines.rs`: 1348, 1374-1377
- `wasm/flyover.rs`: 417

**`linked_onto` read.** Unchanged:
- `compile.rs`: 666, 1111
- `net/conns.rs`: 1510
- `wasm/crossings.rs`: 523
- `wasm/draw.rs`: 1202
- `wasm/route.rs`: 1507, 2062, 2352

**A crossover's link read as the first or only one.** Unchanged, and the reason no second pair is stored:
- `compile.rs`: 873, 1093
- `stubturn.rs`: 88-96
- `ends.rs`: 448
- `ways.rs`: 379
- `drawn.rs`: 230, 301, 560
- `net/edit.rs`: 213
- `net/xo_room.rs`: 379-380
- `net/turn_end.rs`: 376
- `world/impact.rs`: 311
- `wasm/turns.rs`: 1149
- `wasm/crossovers.rs`: 960, 1858
- `wasm/manual_crossover.rs`: 145-146

**What to watch in these readers:**
- **Junction conflicts** (`compile.rs:1443-1449`): X has W's place, so a train from X to the branch conflicts with one from W to H. That is right, since they share the point.
- **Unusable-end badge** (`compile.rs:1513-1553`, R58): it reads moves, so it clears by itself.

## Deletes
None. No system is replaced, and no old path is kept beside a new one.

## Edit time and derived state
- **Edit time ok.** The work covers only the ends at a node being compiled, and only when one is a crossover end. No whole-world scan, skipped cache or whole-save work.
- **Derived state: none new.** Moves are already rebuilt from the stored pairs whenever a node changes.

## Tests and done command
**Fixture:** copy the setup of `t7227_crossover_from_joint_to_mid_piece_both_orders` (`wasm/tests/answer_tests.rs`) and the `moves` helper in `wasm/crossover_tests.rs`. Leave the double's tracks one-way each.

**Shape:** double (0,0) to (4000,0), branch from (1000,-400) to the junction at x=2000, crossover from there to the north track at x=2150. Stations at the branch's end, x=2500 and x=3500. If it doesn't reproduce in 2 runs, stop and report the shape you need.

**One new test, `t7400_crossover_and_branch_at_one_node_connect`, must show:**
- For both drawing orders, on an unbuilt double and on a built one, before and after Construct: there is a move from the crossover to the branch.
- A line over all three stops routes with no `LinePath` issue, and its westbound run uses the crossover, then the branch.
- A branch on the north track at that node gets no move to a crossover that leaves the south track.
- Deleting the branch, or the crossover, leaves the moves the node has when that piece was never drawn. Undo brings them back.
- Saving and loading keeps the moves.

It goes in `wasm/crossover_tests.rs`, which R13 already names as a file, so no rule row changes.

**Existing tests:** if one lists exact moves at a node with a crossover and gains one, stop and report the test with old and new. The likely cases are crossovers end to end, scissors and tail merges.

**Commands:**
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t7400`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
- `node trainworld/checks/gates.mjs --change fix`

**Budget row:** "Trip figures, sim", full suite because routes can change. The orchestrator runs the NYC figure comparison at landing.

## Production files
- `trainworld/sim/src/track/compile.rs#build_node_tracks`
- `trainworld/sim/src/track/wasm/crossover_tests.rs#t7400_crossover_and_branch_at_one_node_connect` (new function)
- `trainworld/changelog/next.json` (through `tools/changelog.py add`)

Only if step 1 finds a laying fault:
- `trainworld/sim/src/track/wasm/manual_crossover.rs#wire_crossover_end`
- `trainworld/sim/src/track/wasm/route.rs#pair_route_ends`

**Overlap:** t7359, t7380, t7381 and t7389 are running. I did not check whether they edit `compile.rs`; check before launch.

## Estimate
**45-60 minutes**, one landing. T-7354, a small track fix, took 15.5 minutes in one run. Opus track-rework runs mostly took 40-90. The code here is small, and most of the time is step 1, the test and the full suite.

**Builder:** Gemini Neon, as the brief says. The task entry says Opus, so the orchestrator should pick one before launch.

## T-7401 after this (not part of the build)
**The gap:** a single drawn off a one-way double joins one track. Trains off the branch get on, but trains coming back run on the other track and can't reach it.

**Simplest way:** when a line needs it, the game lays one ordinary crossover that ends at the junction node, the same piece a player can draw by hand. T-7400 then connects it to the branch. No new kind of track or join.

**Where:** `Pass::build_cands` in `net/propose.rs` skips the other track because it runs the opposite way. It needs one more kind of candidate: from the track the train is on, across to the junction, then onto the branch. It would be laid through `plan_manual_crossover`, which can already end at an existing node.

**Against the rules:**

| Rule | Fits? | Wording change |
|---|---|---|
| R13, crossovers are deletable pieces | Yes, it is an ordinary crossover | None |
| R66, new tracks join one to one | Yes, the branch still joins one track | None |
| R33, a new station lays the crossovers lines need | Yes, and a built line keeps its route until Construct | None |
| R80, turnback crossover within 450 m of the platform | Doesn't apply: no train turns back here | None |
| D1, only with no round trip, or to save over 20 s | Yes | None |

So there is no old and new wording to approve.

**What a player would see:**
1. They draw a single off a double. Nothing extra appears.
2. They place a station on the branch and two on the double, and make a line.
3. A blueprint crossover appears beside the junction, with its price, like other automatic crossovers.
4. After Construct, trains run out on one track and back on the other, through the crossover to the branch.
5. With only one stop on the double, the line already runs by going the wrong way. It gets the crossover only if that saves over 20 s.

**The other choice:** lay the crossover as soon as the single is drawn. That is less router work, but it charges for track no line may need, and it needs D1 changed (22 words):
- **Old:** "The game lays new crossovers only where the line has no round trip on existing track, or where one saves more than 20 s."
- **New:** "The game lays new crossovers only where a two-way single leaves a double, a line has no round trip, or one saves 20 s."

I recommend the first. It is on the edge: a second kind of candidate in the router is real complexity, and I have not checked how the placer handles an end fixed at a node. Plan that before any build.

**Question for Anita before T-7401:** should the crossover appear when a line needs it (recommended), or as soon as the single is drawn?

VERDICT: simplest

# T-7401 plan: a single drawn off a double serves both ways

**From the check (12-21, T-7401-check.md, passed with these fixes; they win over the steps below):** (1) Fold the new tests into one or two and name them in R63, which has room (R33 filled up with T-7359); docs/track-rules.md is a production file for that, no wording changes. (2) `lay_join` passes `built` on as `lay_on_part` does (`built && net.edge_built[e]`), so a built crossover replaced after a station is resized stays built and is priced so; `apply_offer_inner` finds the piece with `net.ports_at(j)`, so a blueprint junction on a built double is found too. (3) Drop the edit-work.mjs line. **Order:** T-7396 (one owner for whether a crossover fits) lands first: `join_room` then uses its `fit` and adds no clearances of its own. T-7401b is T-7406. No mending on load: a broken line gets the crossover at its next stop edit.

I read master and ran nothing. Paths are under `trainworld/sim/src/track/` unless whole. I have no write tool, so this message is the only copy.

## Say first
- **It doesn't fit one 90-minute run, so split it by landing:**
  - **T-7401 (this plan):** a line with no route gets the crossover. This is HWTra's three-stop case.
  - **T-7401b (short, at the end):** a line that already runs gets it when it saves over 20 s.
- **T-7401 alone does less than the brief asks.** A running two-stop line keeps today's route whatever the saving, unless the existing crossover offer applies (1.5 times shorter, or 2 minutes quicker).
- **No second search is needed.** It is one more step in the same search, with the same candidate type.
- **Correction to T-7400's design note:** the missing direction depends on the running side and on which side the branch leaves. Both directions are needed.
- **Goals:** no refusal or rollback is added. Track 3, 4, 7 and 9 stay true.

## Context
A two-way single drawn off a double joins only the nearer track. That track runs one way, so trains can use the junction in one direction only. With three stops the line has no route. Since T-7400, a crossover ending at the junction connects to the branch, but the game never proposes one.

## Simplest model and invariant
**Invariant: where a two-way branch exchanges trains with one track of a double in one direction only, the other direction is offered as one crossover that ends at that node.**

- **Read from:** the node's stored moves. No positions, no drawing order, nothing new stored.
- **Names:** H is the double's track the branch joins. N is another track of the same piece. J is the node.
- **Onto the branch:** N runs into J, H runs out of J, the branch has a move onto H, and N has none onto the branch. The crossover goes from N to H and ends at J.
- **Off the branch:** the mirror. H runs into J, N runs out, and the crossover starts at J.

**Why nothing simpler works**
- **No new step:** `build_cands` skips tracks running the other way. Dropping that check puts the crossover at the wrong end of the part and leaves the train running against its track.
- **Joining the branch to both tracks when drawn:** this changes R66 and lays track no line may need.
- **A crossover on every new branch:** already turned down (D1).

**Track rules:** 0 rows added, 0 removed, 0 reworded. D1, R13, R33 and R66 already read this way.

## Step 1, before any change
Write the first test below and run it on master with the crossover missing. It must show `LinePath` with three stops, for both hands. If it doesn't reproduce in 2 runs, stop and report the shape you need.

## Changes
**`net/propose.rs`**
- `Candidate`: `far` becomes one place field with three values: on its part, past stop n, or ending at node n. No second optional field.
- New `join_cands`: for an entry arriving at a node, the steps the invariant names, cached per entry like `cands`.
  - The candidate's span touches J.
  - Two branches on H at one node share one candidate.
  - It is offered only where it fits, including in the `any_room` search, so "no room" messages don't change.

**`net/cycle.rs`, `search`**
- Take these steps only when mid-run crossovers are allowed anywhere (`MidPieces::Anywhere`). Load repairs (`Only`) and lines that already close (`Nowhere`) stay as today.
- The step passes through a node, so it adds the next entry's running time. `XO_TIE_S` is charged as for any candidate.

**`net/xo_room.rs`, new `join_room`**
- Returns the free length from J along the piece for two tracks. The proposer and the placer both use it.
- It uses the clearances `plan_manual_crossover` refuses by: platforms, ramps, split room at the far end, other blueprint nodes.
- `xo_room` can't be used, because it keeps split room clear at J.
- The crossover stays on one piece and part. A joint or platform closer than the shortest S means none is offered.

**`wasm/turns.rs`**
- `crossing_at`: a junction candidate is a step at node n, with N on one side, that the node has no move for. Without that last test, a train running straight on would match.
- `lay_candidate`: handle the junction case before reading both slots off one piece.
- `realize_candidate_throat`, `no_room_stops`: a junction step is not a reversal, whatever the two directions say.
- New `lay_join`:
  - Length from `AUTO_XO_V` down to the shortest that fits, and half the room when another candidate shares the part.
  - Lay with `plan_manual_crossover`, one end at J and one mid-piece, then `lay_plan`.
  - Then sketch `planned_splits` for its two nodes. Automatic crossovers are real splits today, so cleanup, `finalize_line_crossovers` and Construct see the shape they already handle.

**`wasm/manual_crossover.rs`, `plan_manual_crossover`:** return `PlannedCrossover`, including `single_end0`. Its planning doesn't change. It already takes a node at either end, both ways along the piece, on curves, and with J built or blueprint.

**`wasm/route.rs`, `drawn_crossover`:** move the part that builds a node end (`corridor_step` and the inverse map, or identity maps on a blueprint host) into one helper that `lay_join` also uses.

**`wasm/crossovers.rs`**
- `CrossoverSpec` also carries J when there is one.
- `apply_offer_inner` finds the piece among J's own ends, by the spec's other point, and lays it through `lay_join`.
- This can't wait: `find_piece_for_spec` needs both ends mid-piece, so without it a stop click that needs this crossover would fail.

## What the player will see
You draw a single off a double and nothing extra appears. When a line needs to run both ways through the junction, a blueprint crossover appears beside it with its price, like other automatic crossovers. It works on either hand and whether the single was drawn before or after the line. A broken line gets it at its next stop edit. With automatic crossovers off, a stop click that used to leave the line without a route now asks to build the crossover, as it does elsewhere. With no room beside the junction, the player gets what they get today. Doubles drawn on past a single's end don't change.

Changelog item (track, `--fix`): "A line from a single onto a double gets a crossover where they join, so it can run both ways."

## Not asked for
- Should a line already broken at such a junction in an old save be mended on load? This plan waits for the next edit.

## Readers, from a search
| Thing | Read or built at | Owner |
|---|---|---|
| `Candidate.far` | `net/cycle.rs:905, 911`; `net/propose.rs:16, 167, 222, 239, 268`; `wasm/turns.rs:102, 346, 348, 362, 364, 586`; test `net/cycle_tests.rs:113` | `net/propose.rs` |
| `Candidate` built | `net/propose.rs:167, 222, 239, 271` | `net/propose.rs` |
| `off.mid.allows` | `net/cycle.rs:1052` | `search` |
| `propose_cycle` | `net/cycle.rs:1300`; `wasm/detour.rs:96`; `wasm/platforms.rs:961, 988`; `wasm/turns.rs:390, 616`; `wasm/vias.rs:354`; tests `wasm/mend_tests.rs:332`, `wasm/stubturn_tests.rs:55`, `wasm/tests/reach_tests.rs:464, 465, 548` | `net/propose.rs` |
| `Proposal.laid` | `net/cycle.rs:1366, 1376, 1509`; `net/propose.rs:292, 309, 335-336`; `wasm/platforms.rs:962, 989`; `wasm/detour.rs:96`; `wasm/turns.rs:355, 391, 633`; tests `net/cycle_tests.rs:66-70, 112, 124-125`, `wasm/wrongway_tests.rs:36-37`, `wasm/tests/reach_tests.rs:466` | `net/cycle.rs` |
| `CrossoverSpec` | `wasm/crossovers.rs:1436, 1480, 1496, 1503, 1539, 1661, 1699, 1701, 1765-1775, 1903`; `wasm/detour.rs:120-121`; `wasm/turns.rs:33, 38, 300, 321` | `wasm/crossovers.rs` |
| `plan_manual_crossover` | `wasm/route.rs:660` | `wasm/manual_crossover.rs` |
| `PlannedManualCrossover` | `wasm/manual_crossover.rs:39, 116, 648` | deleted |
| `lay_plan` | `wasm/turns.rs:416, 503, 514`; `wasm/crossovers.rs:1775` | `wasm/turns.rs` |
| `planned_splits` | `wasm/links.rs:485`; `wasm/turns.rs:564`; `world/ops.rs:648`; test `wasm/addtrack_tests.rs:815` | `world/ops.rs` |

**Watch:** a proposed path now has a step the node has no move for. `wasm/wrongway_tests.rs:36` checks that proposals are continuous. I did not read how `wasm/vias.rs:354` uses the proposed path, so the builder reads it first.

## Deletes
- `PlannedManualCrossover`, replaced by `PlannedCrossover`.
- No other system is replaced, and no fallback is kept.

## Edit time and derived state
- **Edit time ok.**
  - New steps appear only at a node where a branch joins one way: at most (tracks minus 1) times the branches there.
  - They are cached per entry, and room is worked out once per pass.
  - There is no whole-world scan, and the offer looks only at J's ends.
  - Run `node trainworld/checks/edit-work.mjs <tree>` once and put its comparison with master in the report.
- **Derived state: none.**

## Tests and done command
**Fixture:** the `double` and `draw_branch` helpers inside `t7400_crossover_and_branch_at_one_node_connect` (`wasm/crossover_tests.rs`), shared rather than copied. Double (0,0) to (4000,0), branch from (1000,-400) to x=2000. No scene in `wasm/tests/scenes.rs` has this shape.

New tests go in `wasm/crossover_tests.rs`, which R13 names as a whole file.

1. **`t7401_line_through_a_one_way_join_gets_its_crossover`**, three stops, automatic crossovers on, for both hands, a built and an unbuilt double, and the single drawn before and after the line:
   - Drawing the single lays nothing.
   - The line then runs, with one crossover ending at the junction node, and its path uses that crossover and the branch.
   - It still runs after Construct, and after save and load. One undo removes line edit and crossover together.
   - Removing the crossover from the line's proposals keeps it away (R63).
   - The same holds with the double on a curve.
2. **`t7401_join_crossover_through_the_offer`**, automatic crossovers off: the stop click offers it, and accepting lays the same crossover and the line runs.
3. **`t7401_no_room_or_no_need_changes_nothing`**:
   - A platform too close to the junction gives the same result and issue as master.
   - A two-stop line near the junction keeps its route.
   - A double drawn past the single's end gets no junction crossover.
   - Loading a save with a running line and a broken one lays nothing.

In test builds, `lay_join` asserts that whatever it lays passes `join_room`, as `lay_on_part` does for `xo_room`.

**Stop rule:** if an existing test gains a crossover or changes route, stop and report it with master's result beside it.

**Commands**
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t7401`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
- `node trainworld/checks/gates.mjs --change fix`

**Budget row:** "Trip figures, sim". The orchestrator compares NYC figures at landing.

**HWTra's save:** the notes give no path for it, so the test shape stands in.

## Production files: code, tests and docs
- `trainworld/sim/src/track/net/propose.rs#Candidate#build_cands#far_cand#into_cands#join_cands` (`join_cands` new)
- `trainworld/sim/src/track/net/cycle.rs#search#next`
- `trainworld/sim/src/track/net/xo_room.rs#join_room` (new)
- `trainworld/sim/src/track/net/cycle_tests.rs` (the `far` field only)
- `trainworld/sim/src/track/wasm/turns.rs#crossing_at#no_room_stops#lay_plan#lay_candidate#realize_candidate_throat#lay_join` (`lay_join` new)
- `trainworld/sim/src/track/wasm/manual_crossover.rs#plan_manual_crossover`
- `trainworld/sim/src/track/wasm/route.rs#drawn_crossover#crossover_ops`
- `trainworld/sim/src/track/wasm/crossovers.rs#CrossoverSpec#apply_offer_inner`
- `trainworld/sim/src/track/wasm/crossover_tests.rs` (three new tests, shared helpers)
- `trainworld/changelog/next.json` (through `tools/changelog.py add`)

**Overlap:** t7403 and t7350 are running. I did not check their files against this list, or whether T-7380 and T-7389 have landed. Check before launch.

## Next landing: T-7401b, running lines
- **Change:** `MidPieces` gets a value meaning "junction crossovers only". `propose_cands` returns it for `UntilClosed` once a cycle closes. The 20 s charge per crossover then decides.
- **Load:** `relay_load_lines` in `wasm/mend.rs` passes `UntilClosed` today, so it must pass `OwnTrack`, or loading could lay crossovers for running lines.
- **Test:** near and far two-stop lines. The crossovers are laid only when the round trip drops by more than 20 s for each. A far line may need two: one at the junction and one to turn back.
- **On the edge:** other mid-run crossovers on running lines go through the offer, so junction ones would follow a different rule. D1's words support it. Skipping T-7401b is simpler, but far two-stop lines then keep running against their track.

## Estimate
- **T-7401: about 90 minutes**, at the limit. T-7400 took 53 minutes for 12 changed lines, including the full suite. This is more code in the same files. Opus track-rework runs mostly took 40-90.
- **T-7401b: about 40 minutes.**
- **Builder:** Opus for both.

VERDICT: simplest

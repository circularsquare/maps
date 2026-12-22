# T-7438 plan: one reversing distance per line, worked out from both runs' stops

Paths are under `trainworld/sim/src/track/` unless they start with `trainworld/`. Everything comes from reading the code: nothing was built or run, including the network below.

**To know first**
- **From the check (follow these over the text below):** `held-saves.mjs` leaves the builder's Done list; the orchestrator runs it at landing. "Never too short for the train" has one exception to name: on an exact line whose way back uses a shorter stand-in platform, `rail_line` leaves that platform out of the train's length. Leave it as it is and say so in the comment.
- **Order:** after T-7436 lands, and not beside T-7229 or T-7339 (net/cycle.rs, wasm/turns.rs).
- **This differs from the task's wording, "one length stored once per line".** The line's runs are already stored once. This plan works the metres out from them in one function that everyone calls the same way. A stored number would need refreshing after every platform change, and the router works on drafts that have no stored line yet.
- **Goals:** no new refusal, no new rollback, and no goal made less true.
- **Track rules:** 0 rows added, 0 removed, 0 reworded. R27 already says "a train length plus 40 m past a branch".

## Can a player reach it?
Yes, by reading. The router uses the platforms of run 0 (the way out). The last check, service and drawing use the platforms of the whole line. They disagree when only the way back stops at the shortest platform.

**Shortest network, laid the game's way** (auto crossovers off):
- Double track in two strokes, 0 to 4320 and 4320 to 6000, one-way on each track. This leaves a plain joint at 4320.
- W at 2100 and E at 3900, with 200 m platforms on both tracks.
- M at 3000, with one 80 m platform on the westbound track, so only the way back stops there.
- PE at 5600, which the line does not serve.
- Crossovers drawn (1940, +2) to (1830, -2) and (4060, -2) to (4170, +2). Everything is constructed.
- The line is clicked W, M, E.

| | Reversing distance | At the east crossover (150 m to the joint) |
|---|---|---|
| Router | 240 m (200 m platforms) | runs 150 m to the joint, then 90 m past it |
| Last check | 120 m (M's 80 m platform) | never needs the second piece, so it refuses the route |

- **With PE:** the only route is refused, so the line has none.
- **Without PE:** the track ends bare at 6000. The check reads the leg as a turn at the track end and passes it. The router priced 240 m, but trains run about 1.8 km to the end of the track.
- **Where one piece past the switch fits both lengths:** the price is a few seconds off and nothing else shows.
- **A second way in:** a stop that uses a stand-in platform (R44) shorter than the served station's makes the router's length the shorter one.

## Simplest model and invariant
**How far a line's trains run past a switch before reversing comes from `Network::shunt_m`, given both runs' own stops. The router, last check, service and drawing all pass it those same two runs.**

- `shunt_m` takes the pair of runs, not one list, so a caller cannot choose the wrong list.
- "Own stops" are what `run_stop_nodes`, `line_run_stops` and `CycleRuns::runs` already hold since T-7435.
- **Why nothing simpler works:** giving the router the line's rows (`d.stops`) fails. Rows name the served station and not the stand-in used, they leave out return-only stops on exact lines, and `CycleRuns` does not carry them.
- **Never too short for the train:** service sizes trains from a set of stops that includes every own stop (`rail_line` in service/build.rs).

## What the player will see
A line whose way back stops at a shorter platform gets its route where it was refused before. Its trains reverse just past the switch and no longer run on to the end of the track. There is no new text in the game. One changelog item, area track, `--fix`: "Fixed lines failing to find a route, or trains running too far past a switch, when only the way back stops at a short platform."

## Not asked for (not built)
- Train length is also limited by a served station's platform when the trains actually stop at a stand-in. Should only the platforms they use count?

## Changes
1. **shunt.rs**
   - `shunt_m` takes both runs' stops and uses the shortest platform across them. An empty run adds nothing. Rewrite its comment to state the invariant.
   - `line_windows` passes `line_run_stops(l)`, which it already reads for the spans.
2. **net/cycle.rs**
   - `route_reach`, `route_cycle_search`, `for_each_past_step` and `cycle_cost` pass both runs.
   - Loops still work the length out once for the whole line and hand it to each lap. Do not work it out again inside a lap.
   - `route_cycle_search` and `search_one` stop filling `Proposal.shunt_m`.
3. **net/propose.rs:** `Proposal` loses `shunt_m`.
4. **net/validate.rs:** `check_route_with` uses the own stops it already has for both runs. `far_end_turns` passes both runs.
5. **service/build.rs:** `build_run` passes the line's own runs.
6. **wasm/turns.rs:** `lay_candidate` asks `shunt_m` using the runs it already holds. `lay_far_end` passes both.
7. **wasm/route_search.rs:** `turn_nodes` passes the own runs it already reads.
8. **wasm/reach.rs:** `reach_from` passes two empty runs. It has no line yet, so its answer stays the same.
9. **trainworld/docs/track-and-service.md, "Reversals and loops":** the distance is the longest train that the platforms of both runs' own stops take, plus 40 m.

## Readers, from a search of master
Owner of the distance: `Network::shunt_m` (shunt.rs:94). The task counted five router calls. There are six now, because T-7404 added validate.rs:955.

| Caller | Reads today | After |
|---|---|---|
| net/cycle.rs:1277 `route_reach` | run 0 | both runs |
| net/cycle.rs:1405 `route_cycle_search` | run 0 | both runs |
| net/cycle.rs:1595 `for_each_past_step` | run 0 | both runs |
| net/cycle.rs:1688 `cycle_cost` | run 0 | both runs |
| net/validate.rs:955 `far_end_turns` | run 0 | both runs |
| wasm/turns.rs:499 `lay_far_end` | run 0 | both runs |
| net/validate.rs:656 `check_route_with` | the line's rows | both runs |
| service/build.rs:146 `build_run` | the line's rows | both runs |
| shunt.rs:513 `line_windows` | the line's rows | both runs |
| wasm/route_search.rs:332 `turn_nodes` | the line's rows | both runs |
| wasm/reach.rs:11 `reach_from` | no stops | no stops |

No call disappears. What disappears is each caller's choice of list, and the copy kept on `Proposal`.

- **`Proposal.shunt_m`:** field at propose.rs:104, written at cycle.rs:1428 and :1563, read only at turns.rs:379. All go.
- **Handed the finished number, unchanged:** cycle.rs:805, 836, 885, 901, 926, 1194; steps.rs:19, 90, 102; shunt.rs:46, 301-302; validate.rs:601, 628; build.rs:147, 158.
- **Drawing, through `line_windows`:** wasm/lines.rs:621, wasm/polylines.rs:1037, wasm/snapshot.rs:415.
- **Callers of `check_route_with`:** validate.rs:559; perdir.rs:643, 646; save/migrate_runs.rs:117; world/load.rs:113, 120, 149, 209, 371, 391, 436; wasm/onetrack.rs:236, 284.
  - load.rs:120 checks the outward run alone, so a two-way loop there gets run 0's length only. The worst result is one extra route search at load.
- **Tests that call it:** trainworld/sim/src/track/her_cases_tests.rs:132, 214, 383; trainworld/sim/src/track/tests.rs:1460; wasm/order_table_tests.rs:90; wasm/tram_tests.rs:502; wasm/turns_tests.rs:162, 291, 327, 1270, 1319, 1349. Only the argument changes, never an expected result.

## Deletes
- `Proposal.shunt_m` and both places that fill it.
- The six run-0 choices and the four whole-line choices of list.
- Comments saying the length comes from run 0's stops, or from the line's own stops alone.

No old length, switch or fallback stays, and the save format does not change.

## Edit time and derived state
- **Edit time: ok.** A few more platform lookups per search. No whole-world scan, no skipped cache, no whole-save work per edit or preview.
- **Derived state: none.** One copied field goes away.

## Held saves
- **No route should move for ordinary lines.** The check's length stays the same for them, and loading keeps a stored route that passes.
- **Possible movers:** lines with a stand-in stop, exact lines with a return-only stop, and lines re-routed at load whose way back has the shortest platform.
- **A stored route that already runs to a track end** stays until the player next edits that line. No load repair is added.
- **Proof at landing:** `held-saves.mjs` on all 40 saves, for master and for the tree. Its path filter does not match these files, so the landing will not start it by itself: ask for it.
- **Any line that differs from master** is reported with its seconds on both before anything is pinned.
- **New York figures:** needed only if a New York line moves in that run.

## Tests
R27 already names five tests, the limit. The new scenes go in a helper called from `t7435_a_run_shunts_onto_a_piece_ending_at_a_stop_it_skips`, as `t7359_planned_cycle_past_agrees_with_search` does with its scenes.

- **Fixture:** `jointed_double` with the joint at 4320, and `draw_xo`, both in use in wasm/turns_tests.rs. Place the 200 m stations and one-platform M with `add_station_as`. The nearest existing scenes are `t7359_shunt_before_an_unbuilt_station` and `her_t5348_shunt_through_plain_joint`.
- **First, confirm the setup:** only run 1 stops at M.
- **With PE, show that:**
  - the line has a route and runs;
  - it turns 120 m past the east switch, inside the first piece;
  - a fresh search and the stored route cost the same.
- **Without PE, show that:** the train's furthest point and the drawn track both end 120 m past the switch, not at the track end.
- **Write the test before the fix, and see both scenes fail on master's code.**
- **Stop rules:**
  - If neither scene fails on master in 2 runs, stop and report the shape. The task then becomes only the simplification.
  - If only one scene fails, keep that one and report the other.
  - If any existing test's expected result would change, stop and ask.

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t7435 --nocapture`, failing and then passing
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, once, because routes can change
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/held-saves.mjs`
- `node trainworld/checks/gates.mjs --change fix`

**Orchestrator, before launch:** I did not confirm that the worker allowlist permits `held-saves.mjs`. If it doesn't, run it at landing. I also could not find `trainworld/docs/plan-check.md`, so its question 6 is not checked against this plan.

## Order with the other tasks
| Task | What this plan needs from it |
|---|---|
| T-7435, T-7443 | Landed. Their own-stops lists are what this uses. |
| T-7436 | Land it first. It changes `cycle_cost` and nearby lines. Its new stand pricing is handed the length, so this needs only a rebase. |
| T-7229 | Nothing, and no shared function. I'd land this one before it, since this is small. |
| T-7339 | Goes after. It also edits `route_cycle_search`. |
| T-7352 | Goes after. It also edits `lay_far_end` and `reach_from`. |

## Production files
- trainworld/sim/src/track/shunt.rs#shunt_m#line_windows
- trainworld/sim/src/track/net/cycle.rs#route_reach#route_cycle_search#search_one#for_each_past_step#cycle_cost
- trainworld/sim/src/track/net/propose.rs#Proposal
- trainworld/sim/src/track/net/validate.rs#check_route_with#far_end_turns
- trainworld/sim/src/track/service/build.rs#build_run
- trainworld/sim/src/track/wasm/turns.rs#lay_candidate#lay_far_end
- trainworld/sim/src/track/wasm/route_search.rs#turn_nodes
- trainworld/sim/src/track/wasm/reach.rs#reach_from
- trainworld/docs/track-and-service.md

No new files or production functions. Test files: trainworld/sim/src/track/wasm/turns_tests.rs (one new helper), trainworld/sim/src/track/her_cases_tests.rs, trainworld/sim/src/track/tests.rs, trainworld/sim/src/track/wasm/order_table_tests.rs, trainworld/sim/src/track/wasm/tram_tests.rs.

## Estimate
**60-75 minutes, Opus, one landing, no split.** Similar finished work: T-7441 took 53 min (+22/-28 lines). T-7435 took about 100 min from launch to landing (+98/-91), review included. This is closer to T-7441, plus the two scenes and about 14 min for the tree's held saves. Master's held-saves run is another 14 min and can go beside it.

VERDICT: simplest

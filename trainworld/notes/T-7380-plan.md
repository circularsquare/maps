# T-7380 plan: switching the driving side keeps running lines on built track

**Call made mid-build, 12-21 18:40 and 19:15 (orchestrator, to t7380):** plan change from the code review's finding 1, approved. The re-split (`resplit`, `resplit_routed`, `autofill_in` in runs.rs) searches with the view it is passed (`PathHint::Search`), and the last loop of `flip_right_hand` re-splits a line that ran, on built track first, before routing it. No test of its own: the fault needs a stop only one run can serve plus a quicker blueprint route on one side, on a Settings action few use; the three scenes and held saves cover the loop it sits in.

Written 12-21 by a read-only planner from master's code. Nothing was built, run or measured. Code paths are under `trainworld/sim/src/track/` unless they start with `trainworld/`.

**At the top**
- **Goals:** none gets less true. Nothing new is refused, undone or saved.
- **Track rules:** 0 rows added, 0 removed, 0 reworded. R33 and R56 already say this.
- **Different from section 10 of notes/T-7352-plan.md.** That section passes a list of running lines down through four load functions. This plan checks the result once, at the end of the switch. It is smaller, and it also catches a case that section misses (cause 2 below).
- **One effect outside the switch:** `settle_lines` also runs when a save opens. A running line it routes again there will also prefer built track. That is the same fault, so I count it as consistency work. T-7334 kept load's old choice only so that held saves would open the same, so `held-saves.mjs` is the guard.
- **Order: it can land before T-7381.** Details are under "Order".

## 1. What is wrong today
`flip_right_hand` (world/load.rs) turns the ways round, clears every stored return, reloads, moves path entries to the partner track, reloads again, then routes the lines that are still broken. There are three ways onto blueprint track:
1. **The last loop.** A line whose turnback now belongs to the other run is broken at this point. With its return cleared, `line_constructed` says no, so it is routed as `Planned`, where drawn track is as good as built. A quicker blueprint bypass wins. This is the common case.
2. **The partner track.** `rekeyed` picks a partner without asking whether it is built. On a built one-way leg with a second track still in blueprint, the line can end up on the blueprint one. It isn't broken, so nothing routes it again.
3. **Settling.** `settle_lines` splits stops between runs again and routes as `Planned` or `Quickest`. Both ignore whether track is built. It runs in every reload, the last one included.

## 2. Simplest model
**Invariant: after the switch, every line that ran before it is on built track, if any built way serves its stops.**

- **One fact, read once:** which rail lines were running (`line_constructed`), read at the top of `flip_right_hand` before anything changes.
- **One check, at the end:** the existing last loop takes a line if it is newly broken, as now, **or if it ran before and is no longer constructed**. It routes with `View::of_built(ran before)`.
- **`settle_lines` stops undoing it:** its three searches use `of_built` where they use `of_quickest`. By the last reload the line is constructed again, so it is settled on built track.

The two earlier reloads may still put a line on blueprint track for a moment. That doesn't matter, because the end check reads the result, whatever the cause.

**Why nothing simpler works**
- **Only changing the last loop's view:** by then `line_constructed` already says no, so the fact must be read first. Cause 2 would also stay.
- **Leaving `settle_lines` alone:** the last reload could move the line back onto the bypass (cause 3).
- **Keeping the stored returns instead of clearing them:** they run the wrong way after the switch, and their partners may be unbuilt, so "constructed" would still be wrong.
- **Sending the switch through the normal edit pass (`rederive_ops`):** it already reads "was built" first, but the final reload would still settle lines its own way. It is a bigger change for the same result.

**What stays as today**
- With no built way, `AsBuilt` treats blueprint track as a last choice, so the line moves there and waits for Construct.
- A line that isn't running before the switch is routed as now. That includes one waiting only on a crossover the game has just drawn.
- **On the edge, not covered:** a waypoint whose track turns round is moved to the partner track. If that partner is blueprint, the waypoint forces the line onto it. The player's pick wins, so this counts as "no built way".

## 3. What changes
- **world/load.rs `flip_right_hand`:**
  - Read the running rail lines beside `was_broken`, before the ways turn. Skip buses and ferries.
  - Widen the last loop's condition and change its view, as above.
  - A line that is taken but not broken is written and listed as moved only if its routed data differs from what it has. If no route is found, it stays as it is and is not listed as broken.
- **world/load.rs `settle_lines`:** `of_quickest` becomes `of_built` in its three searches. The view handed to `resplit_routed` is one of them, so its comparison and its route still ask the same thing.
- **net.rs `View`:** the comment on `Quickest` lists load among its users. Narrow it to load's one-time repairs.
- **`reload_with`, `drop_no_track_stops`, `settle_net`: no change.** `drop_no_track_stops` runs only on load. The search in `reload_with` keeps a route only if run 0 is unchanged; if its return uses blueprint track, the end check catches it.

## 4. Readers, from a search (master)

| Thing | Owner | Readers |
|---|---|---|
| `flip_right_hand` (world) | world/load.rs:936 | wasm/flip.rs:30; wasm/conns_tests.rs:1328 |
| `flip_right_hand` (API) | wasm/flip.rs:24 | `trainworld/app/src/workers/clock.worker.ts:1101`; `trainworld/app/src/workers/clockSaveOpen.ts:368`; runs_tests.rs:502; wasm/flip_tests.rs:60, :75; wasm/onetrack_tests.rs:135; wasm/real_start_tests.rs:69; wasm/vias_tests.rs:885 |
| `settle_lines` | world/load.rs:322 | world/load.rs:220 (`settle_net`) |
| `settle_net` | world/load.rs:216 | world/load.rs:152, :211; wasm/mend.rs:158; wasm/saves.rs:307, :318, :323 |
| `View::of_quickest`, changed here | net.rs:50 | world/load.rs:340, :359, :409, :983 |
| `View::of_quickest`, not changed | net.rs:50 | world/load.rs:123, :180; wasm/saves.rs:84, :143; wasm/route_search.rs:126; world/impact.rs:58, :320 |
| `resplit_routed` view | its caller | world/load.rs:360; world/impact.rs:338, :382; runs_tests.rs (T-7334's list) |
| moved and broken lists | wasm/flip.rs | `trainworld/app/src/ui/SideSwitch.tsx:68-74` (kinds 2 and 3) |

`reload()` also runs mid-game when water arrives (wasm/world_data.rs:269) and when game periods change (world/load.rs:622). Both get the new `settle_lines` view, which is right for them too.

## Deletes
- `of_quickest` in `settle_lines` and in `flip_right_hand`.
- No old path is kept beside the new one, and saves hold nothing that changes, so nothing is converted.

## What the player will see
After switching the driving side, a running line stays on built track and keeps running, even with a quicker route drawn beside it in blueprint. The drawn route stays blueprint. If the only way left is blueprint, the line waits for Construct, as now. A line put back on built track appears in the switch's list with the existing text "{name} rerouted". Opening a save follows the same rule in the rare case where a running line's stops are settled again. No new text.

Changelog (track, `--fix`): "Switching the driving side no longer moves a running line onto blueprint track when built track serves its stops".

## Not asked for
None in the build. One idea:
1. **Lines that stop after the switch.** If the only way left is blueprint, the line waits, and the list says only "rerouted". Should the list say it is waiting for Construct? About 15 minutes, with one new string.

## 5. Tests
Add them as plain helper functions called from the existing test `t7334_built_route_first_through_construct_and_delete` (wasm/tram_tests.rs), which already groups its cases that way. R33 has four named tests and the limit is five. T-7359's plan needs the last place, so this adds no new test name.

1. **Bypass (must fail on master).** Copy the scene of `t7334_construct_keeps_running_line_on_built_route_over_quicker_blueprint_bypass`, up to the deleted middle piece. Before the switch, show that the line runs on the slower built arc and that `Quickest` takes the bypass. After the switch, show that:
   - the side changed and the line isn't broken;
   - both its runs are all built, and it runs;
   - the bypass is still blueprint;
   - the line is in the moved list and not in the broken list.

   Then switch back and show the same.
2. **Blueprint second track (cause 2).** Two built one-way legs between doubles (`scenes::one_way_legs`), a running line over both, and a second track added to each leg in blueprint. After the switch the line is on built track and runs.
3. **Only a blueprint way left.** Use the scene of `t7334_only_blueprint_way_left_waits_and_construct_starts`, switched after the line starts waiting. It isn't broken, it waits, and constructing it starts it. This should pass before and after.

If scene 1 doesn't reproduce in 2 runs, stop and report the shape needed. If scene 2 doesn't fail on master in 2 runs, take it out and say so in the notes; the end check covers it either way.

These must pass unedited: `t3297_flip_keeps_a_flyover_grade_separated`, `a_flip_keeps_the_platform_on_its_track`, `t6488_a_side_switch_keeps_each_waypoint_on_its_run`, `t7155_reload_syncs_and_routes_unjoined_line`, and every `t7334_*` and `t7360_*` test.

## 6. Edit time
Edit time ok. No edit or preview calls the changed code. The switch already works through the whole network; this adds one pass over lines at the start and one yes-or-no question per line at the end. `settle_lines` makes the same searches as before. Where no built way exists, a search looks through all reachable built track first, as T-7334 made it.

## 7. Derived state
None. The list of running lines lives inside one call.

## 8. Production files
- trainworld/sim/src/track/world/load.rs#flip_right_hand#settle_lines
- trainworld/sim/src/track/net.rs#View (comment only)
- trainworld/sim/src/track/wasm/tram_tests.rs#t7334_built_route_first_through_construct_and_delete#t7380_side_switch_keeps_running_line_on_built_route#t7380_side_switch_avoids_blueprint_second_track#t7380_side_switch_waits_where_only_blueprint_is_left (the three `t7380_` helpers are new)
- trainworld/docs/world.md ("Switching a game's side": one sentence saying that a line that was running takes built track first)
- trainworld/docs/track-rules.md (R33's code column adds `world/load.rs` `flip_right_hand`; rule text unchanged)

## 9. Done command and stop rules
Budget row: "Trip figures, sim", with the full suite because routes can move, plus the save check because `settle_lines` runs on load.

    venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full
    venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm
    node trainworld/checks/held-saves.mjs --landing --new trainworld/app/src/wasm/track
    node trainworld/checks/gates.mjs --change fix

No benchmark and no game run: the tests make the same call as the Settings switch. I did not run `held-saves.mjs` on master, so if it fails, get master's result first.

**Stop and report** if:
- an existing test's expected result changes;
- a held save's route changes against master. Don't pin it. Give the save, the line and both routes. If the old route used blueprint track, say so, since that would be this fault fixed on load.

## Order
- **T-7381 (tree t7381): this can land before it.** T-7381 edits `reload_with` and `store_missing_ends` in load.rs. This plan edits `settle_lines` and `flip_right_hand`. There are no shared lines and no shared logic. The second to land should rerun `held-saves.mjs`, since both affect loading. T-7381 is P1 and nearly done, so don't hold it for this.
- **T-7360 and T-7334:** both landed. `AsBuilt` preferring built track comes from T-7334.
- **T-7352, T-7339, T-7227:** not needed. T-7352 and T-7359 also touch R33's row, so expect a one-line rebase there.

## 10. Estimate
**About 40 minutes, Claude Opus:** code 10, scenes 15, full suite and held saves 15. Two similar small track fixes took about 50 to 60 minutes from launch to landing (T-7354, 41 lines added; T-7342, 37 lines added), with about 16 minutes of agent work each. The scenes are the risk: T-7334 needed several reruns to build its own, which is why these copy them.

VERDICT: simplest

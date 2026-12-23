# T-7487 plan: Construct builds the drawn crossovers a running line can't do without

Written 12-23 by a read-only planner from the code on master. Nothing was built or run. Test results marked "expected" are by reading, and minutes are estimates. Paths are under `trainworld/sim/src/track/` unless given in full.

**Settled by the orchestrator (12-23):** built now, beside T-7503's landing: start from master, then rebase once T-7503 is on it and run the last full suite after that. Report "Code written" before the full suite, as the runner asks for a review first. The check's two fixes are in below.

**At the top**
- One landing, about 50 minutes, in two production files. The simulation decides everything, so there is no app change.
- No track rule is added or reworded. R33 already says a built line keeps its route until its crossovers are constructed, and R33's scenes check this.
- Nothing new is saved or refused, and there is no new text.
- `stub_stop` is not a test. It is the helper in `wasm/turns.rs:970` that does the filtering. No test has that name.

## 1. The rule

**Construct builds a drawn crossover only if a running line whose turn passes a station being built has no way round without it, once the station is there.**

The game already knows that route at that moment:
- `construct_batch` sketches the act, so its stations count as built (`sketch_act`, `wasm/links.rs:246`).
- On that sketch, `needed_crossovers` (`wasm/turns.rs:1040`) first looks for a round trip on built track alone.
- If there is none, it finds the quickest one where crossovers are the only unbuilt track.

The right crossover is therefore already on the route found. It is then thrown away by the filter in section 2.

**The new step: keep only what the line can't do without.** Take the unbuilt crossovers on that quickest route.
- If there is one, it is needed, because there was no way round without it.
- If there are several, try each in turn. Search again with only the others counted as built, and drop it if the line still gets round.

The search can already count a named list of crossovers as built (`LineView::own`, `net/cycle.rs:92`), so nothing is added to the search.

**Why nothing simpler works.** Removing the filter alone fixes the joint, but it also builds a quicker drawn crossover at the other end that the line doesn't need. Storing which end a crossover belongs to would add saved state that every cut, join and move must maintain.

## 2. Why the joint stops it today, and what goes

`stub_stop` ties a crossover to a turning station in two ways: by following the wrong-way moves of a turn, or by the crossover being the very next piece to the station.

When trains turn beyond the station, they run from it to the crossover on ordinary track. Only the second way can match, and a joint puts another piece in between. The crossover is then tied to no station and is dropped.

**The same fault is in a second place.** `waited_ends` uses `stub_stop` to decide which lines Construct looks at at all. Take a line that turns at a track end beyond its last station, with a blueprint station between the crossover and that end. It is noticed only when no joint lies between the last station and the crossover. The fix is to ask the line's stored trip directly whether it passes a station this act builds.

**What goes**
- The `stub_stop` test inside `needed_crossovers`.
- The "very next piece" fallback at the end of `stub_stop` (lines 995-996) and its words in the comment. Only `waited_ends` still calls it, on wrong-way moves, which it follows across joints.

`waited_ends` stays for one job: saying which Terminal's scissors legs to build. The player bought both legs, so they are built even when the line could turn on one.

## 3. The other end's crossover

What tells them apart is whether the line gets round without it.

| Case | What happens |
|---|---|
| One end's station is built, the other end still turns on built track | The other end's crossover is dropped, however quick it is |
| The other end has a blueprint station of its own, not in this act | It is in nobody's way yet, so that end still turns and its crossover stays blueprint |
| Stations at both ends in one act, both turns lost | Both crossovers are needed and built |
| Stations at both ends in one act, one turn lost | Only that end's is built. Today the other's can be built too (T-7339's plan, section 9) |

**T-7338 stays open.** There, one end has no room for a crossover, so no full round trip exists and nothing is found for either end. This plan doesn't change that.

## 4. What the player sees and pays

- Constructing the station also builds the drawn crossover beyond it when a running line needs it, wherever the joints lie. The line keeps running.
- A drawn crossover the line can do without stays blueprint and isn't charged.
- **The price shown is the price charged.** The quote (`construct_cost`, `blueprint_quote`) and the act both go through `construct_with`, then `construct_batch`, then `sketch_act`. The terrain the app loads first (`build_ground`) uses `sketch_act` too. The change is below all three.

**Unchanged:** if two drawn crossovers would each do, the one on the quickest route is built, which may not be the cheapest.

Changelog (track, `--fix`): "Constructing a station also builds the drawn crossover a running line needs to turn back, when the two are on different pieces of track". Check first whether T-7339's item is unpublished, and fold this into it if so.

## 5. Steps

**`wasm/turns.rs`**
1. `needed_crossovers(l, ends, view)` keeps its signature.
   - `way` takes the list of crossovers to count as built. It passes `LineView { view, own: [&own, list] }`, where `own` is `edit_from(l).own`: the crossovers the line already runs over while its stops are being edited.
   - First search: `planned_crossovers: false` and an empty list. If it finds a way, nothing is needed for the route.
   - Second search: `planned_crossovers: true`. Collect its unbuilt `laid_crossover` pieces that aren't in `own`, without repeats.
   - If there are two or more, go through them once in route order. Drop each one whose absence still leaves a way, searching with `planned_crossovers: false` and the rest as the list (without those already dropped, so two alternatives are never both dropped).
   - The Terminal legs step at the end stays as it is, still limited to `ends`.
2. Add `rests_on(l, only_stations: Option<&[u32]>)`: the body of `rests_on_unbuilt`, using `for_each_past_step` and the station filter `waited_ends` has. `rests_on_unbuilt(l)` becomes `rests_on(l, None)`.
3. `waits_for`: return nothing when the line isn't running or `!rests_on_unbuilt(l)`. Otherwise call `needed_crossovers` with `waited_ends(l, None)`, which may be empty.
4. `stub_stop`: delete the fallback.

**`wasm/links.rs`**

5. `turned_past`: keep the lines where `rests_on(l, Some(&built))`, each with its `waited_ends`, which may be empty. `sketch_act` doesn't change.

**Cost.** A Construct no line turns past still makes no search. Where one crossover is needed, the count stays at two searches. Each line with two or more adds one search per crossover.

**Other readers of `waits_for`** (`crossover_users`, `run_remove_line_turnbacks`, `plan_terminal_scissors_ops`, `run_move_nodes`, `apply_removal`) use it to keep or clean up automatic blueprint crossovers. They now also keep one that lies past a joint, which is right.

## 6. Scenes and tests

All go in `wasm/tram_tests.rs`, called from `t7334_built_route_first_through_construct_and_delete` (R33 is at its limit of tests). Write 1 to 3 first and see them fail.

1. **`t7487_crossover_past_a_joint_is_brought`.** Start from `t7339_scene(false)`. Add built double track west from x = 0 to -700, which leaves a joint at 0. Turn automatic crossovers off, draw a crossover at -520 to -600, and place Mid at 460. Assert the joint is there. Construct Mid alone: the ground list names the crossover, it is built, the quote equals the charge, and the line runs on built track.
2. **`t7487_the_other_ends_crossover_stays_blueprint`.** The same scene, but Second turns on a built crossover at 1100-1180, with a quicker one drawn at 1420-1500. Assert first that the `Quickest` route uses the drawn one. Construct Mid: the crossover beyond First is built. Second's stays blueprint, and the charge equals the same scene without it. This fails today, and would also fail if the filter were only removed.
3. **`t7487_a_turn_at_a_track_end_is_noticed_past_a_joint`.** A line that turns at the track end at -700 over a built crossover at -520 to -600, with a blueprint station at -655. `turned_past` names the line. Construct the station: the line runs.
4. **`t7339_ground_lists_a_crossover_for_a_line_in_the_same_act`.** Put the joint at x = 0 back, as its first version had. This changes the setup only.

**Expected results that change: none.**
- T-7339 avoided the joint in its scene, so no test records the old behaviour.
- `t7319_both_ends_waited_crossovers_independent` must pass unchanged. It is the main guard for section 3.
- The `waited_ends` checks in `t7359_*` must pass unchanged. They guard step 4.
- `t7352_new_end_past_a_blueprint_station_keeps_running` guards the use of `own`.

## 7. Done command, stop rules, minutes

    venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t7334_built_route_first_through_construct_and_delete
    venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full
    venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm
    npm run check --prefix trainworld/app
    node trainworld/checks/gates.mjs --change fix

Then one game run with a screenshot: scene 1 in a New York sandbox, with the price before the click and the money spent. No benchmark. The load path isn't touched, so no held-saves run.

**Stop and report** if:
- any existing expected result changes;
- a `t7359` check fails after step 4 (put the fallback back and say which case needed it);
- a scene needs more than two tries at its geometry.

**About 50 minutes:** code 12, scenes 18, full suite and WASM 12, game run 8.

## 8. Order

- **After T-7503.** It edits `lay_input` and `MidRun` in the same `wasm/turns.rs`, but none of these functions, so expect a plain rebase.
- **T-7447 and T-7517:** no shared production file. T-7447 changes how shunts are measured in `net/cycle.rs` and `shunt.rs`, which `waited_ends` reads, so run the full suite on whichever lands second.
- **T-7460** may run beside this one. The handoff pairs them over `net/cycle.rs`, which this plan doesn't edit.

## Production files
- trainworld/sim/src/track/wasm/turns.rs#needed_crossovers#waits_for#rests_on#rests_on_unbuilt#stub_stop (`rests_on` is new)
- trainworld/sim/src/track/wasm/links.rs#turned_past
- trainworld/sim/src/track/wasm/tram_tests.rs#* (tests only)

VERDICT: PASS - simplest: read the needed crossovers from the line's own route and drop any it can do without

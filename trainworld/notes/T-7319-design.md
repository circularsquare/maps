# T-7319 design round: a blueprint station changes nothing for a running line until Construct

Written 12-21 by a read-only designer from tree t7319 (base cfd65184c) and its review (artifacts/trainworld/review/t7319-opus-review.md). Nothing built, run or measured; minutes are estimates.
Paths are under `trainworld/sim/src/track/`. Where this differs from landing 11b0 in notes/T-7231-plan.md, this wins. R33 stays word for word.

**Calls (orchestrator 1, 12-21, after the Neon check, notes/T-7319-check.md). These win over the text below.**
- **No last-choice price.** Routes are ordered by (past, cost): `Cycle` carries `past: bool` and `Pass::search` takes every route without a past step before any with one. `cost_s` stays real seconds, `LAST_CHOICE_S` is not added, and `cycle_cost` and `lap_price` stay as they are. This closes the two whole-save searches the price would have caused (wasm/order_table.rs `prepare_with`, wasm/route_search.rs `turn_offers`).
- **`HopTable` (wasm/order_table.rs) runs its own search** outside `train_steps`: `stub_steps` takes `View`, so it can't be forgotten there either. Check the other direct readers too: validate.rs `turnless`, stations.rs `first_stop_point_as`, platgoal.rs `stub_arrivals`, and `Pass::run`'s `shunt_walk`.
- **`apply_removal` asks who waits** when `plan.stations` holds an unbuilt station, so a deleted piece of track that carries one counts.
- **A new line that only passes the blueprint station, with no room for a crossover, goes through**, as a running line there does, and stops at Construct if there is still no turn. One that stops at the station is refused with "No room for crossovers", as on master. Test both.
- **Plan change 6 (lengthening) needs no refusal and no new wording of E32:** the built crossover stays until Construct, which then moves it and prices it, as the check shows. That is R33 read plainly. Its own task, not this landing.

## 1. The findings, checked in the code
1. **Real, regression.** `lengthen_op` re-lays for `crossover_users()`, which reads stored paths. A waiting line's path isn't on the crossover.
2. **Real, all three cases.** `stub_walk` passes Mid for every asker and `lay_input` finds a free closed round trip, so nothing is laid. Same fault in two places the review didn't name:
   - `far_turn_run` now measures through an unbuilt station. All its callers place new crossovers, so one can be laid whose turn the station cuts at Construct.
   - `turn_step_clear` skips a blueprint crossover for planned lines too, so they can run the wrong way past it instead of using it.
3. **Real, and wider.** `throat_walk_dfs` stops at any station. Also, `crossover_at_node_info` takes unbuilt crossovers: the one laid ahead can be found before the built scissors, and `end_turn` then drops the second platform because its way isn't built.
4. **Real.** `apply_removal` calls `waiting_crossovers` with nothing in front of it, and the delete preview goes the same way.
5. **Real** (`move_node` and `move_nodes` call plain `run`). 6. **Real**, and master's. With no room to re-lay, it also breaks the running line at that click. 7. **Real.** 8. **Real.**
9. **Real, left to T-7312** (planned there: throats count built cuts only). Until then a click can change a running line's delay where its wrong-way leg is over 450 m.

## 2. One view, asked in one place
**Invariant: a running line sees only what is built. A line being made or edited must work whether or not the blueprint station gets built.**

`enum View { AsBuilt, Planned }` in net.rs. It is a required argument, so a reader that forgets doesn't compile.
- **Route searches have one gate already:** `Network::train_steps` with `StepRules`, used by `Pass::next` and the reach tool. `View` goes on `CycleRuns` and `StepRules`. `CycleInput::of` takes it in place of its unused `_routed`, and `line`, `filled`, `route*` and `on_track*` take it too.
- **The table keeps one set of turns and marks some.** `StubTurns` gains `past`: moves offered only by a walk that has already gone past an unbuilt station or an unbuilt crossover, on built track. `stub_walk` is the one writer (it knows when it passed); the merge drops a move that an unmarked walk also offers.
  `Step` gains `past`, also set where a shunt's legs cross an unbuilt station's cut.
- **What a `past` step costs:** AsBuilt, nothing. Planned, `LAST_CHOICE_S` (1e6 s), which ranks it below every other route. Either way it is refused at a station the line itself stops at, since the line's own Construct builds that one. `cycle_cost` and `lap_price` add the same, or `assert_price` fails.
- **Why a price and not a ban:** a 20 s crossover always wins where one fits. Where none fits, editing a running line isn't refused because of a station that isn't built; it keeps its turn until Construct, as R33 says.
  In `lay_input` a last-choice round trip doesn't count as closed for mid-run crossovers, and a crossover the placer refuses doesn't refuse the edit while one stands.
- **Who asks as what.** Planned: everything a player's line edit reaches (`turns.rs`, `crossovers.rs`, `platforms.rs`, `lines.rs`, `vias.rs`, `route_search.rs`, `plain_cycle`). AsBuilt: the reach tool, `detour.rs`, whose saved seconds are shown, and `turn_offers` for a running line, or placing Mid would bring up loop offers on it. Reroutes and load: AsBuilt for a line that was constructed before the edit, else Planned. `Frozen::capture` notes that before the op.
- **Throats:** `throat_walk` and what sits on it (`crossover_at_node_info`, `crossover_on_side_info`, `throat_crossover`, `throat_scissors`, `throat_branch`) take `View`. AsBuilt skips unbuilt stations and unbuilt crossovers; Planned is today's walk. `end_turn` passes AsBuilt when `built_only`, and asks again as Planned only for `missing_crossover`. `line_scissors` uses the line's own view.
- **Placers** see every station, as on master: `shunt_next` takes `View`, and `far_turn_run` passes Planned.
- **No view needed in checks** (`check_line`, `steps_on_at`, `path_runs`): they ask whether trains can run the path on track as it stands, and that is AsBuilt for every line. `turn_point` stays as the tree has it: nobody turns at a platform that isn't there, unless they stop at it.
- Not picked: sketching all unbuilt stations as built around each edit (re-derives track per edit and preview, and later reroutes would forget it); two whole tables (every check of a stored path would then need the view).

## 3. Who waits for a crossover: worked out, not stored
**Pick: work it out in one function, `waits_for(l)`.** If `l` is constructed and its stored path takes a `past` step (`rests_on_unbuilt(l)`, a table lookup), it is the crossovers on `l`'s Planned round trip, plus its Terminal scissors in that view; none if that trip is a last choice. No sketch.
- **`crossover_users()` adds it**, so it is the only answer to "who wants this crossover". `lengthen_op`, `droppable`, the cleanup, `finalize_line_crossovers`, line delete and station delete all read it. That makes finding 1 impossible.
- **Asked only when it can matter:** the cleanup returns at once when none of the crossovers it was given is a blueprint automatic one, and `apply_removal` asks only when it takes an unbuilt station. An ordinary delete or its preview asks nothing (finding 4).
- **Price of storing it on the record:** a flag and the line's index per crossover in the save, a new save level, about 40 minutes and a held-saves run. Not worth it. `placed_turnbacks` isn't part of undo, and the note would need repair on move, second station, line edit, delete, Construct and undo. With two blueprint stations sharing a crossover, deleting one would drop what the other still needs.

**One way to lay, `relay(lines)`** (today's `relay_broken`): if the line's own path still runs, lay and leave the line alone; else lay and rewrite it. `relay_station_ops` picks lines that stopped joining or rest on something unbuilt and have no Planned round trip better than last choice. The station isn't flipped to built in a sketch any more.

## 4. The three plan changes
- **5, moving: in this landing, about 15 min.** The placing code "commit with the crossovers laid, or without them if that is refused" becomes a helper that `move_node` and `move_nodes` also call, only for an unbuilt station on built track. It also drops a waited crossover the move made pointless. Without it the player slides a station to where a crossover fits, sees none, and the line breaks at Construct.
- **6, lengthening a blueprint station over a built crossover: its own task, about 35 min, after Anita's answer.** Pick: treat it like placing one that long there, which R42 refuses today; Construct the station first, then lengthen. In `lengthen_op`, a built crossover under an unbuilt station isn't dropped, so `resize_op` refuses with today's junction message.
  - E32 now: "With automatic crossovers on, lengthening removes the crossovers its platform reaches and re-lays the lines that used them."
  - E32 new (25 words): "With automatic crossovers on, lengthening removes the crossovers its platform reaches, but a blueprint station only blueprint ones, and re-lays the lines that used them."
  - **It adds a refusal a player doesn't meet today.** Goal Track 9 allows it ("its platform runs into another station, a junction or the end of the track"), but she should know. Waiting until Construct to move the crossover would need a stored plan for it, over 120 minutes.
  - Until then, as in 0.5.0.5: the crossover moves and is charged at the click. The line keeps running if a new one fits, and breaks if not.
- **7, load: no more repair, no task.** A line master already moved onto a blueprint crossover looks the same in the save as a new line the player drew and hasn't paid for. Moving it off would break (b). The player sees what they saved: the line waits, and its Construct builds that one crossover. Lines left broken with their old path run again by themselves.

## 5. The tree
**Finish in t7319, don't start again.** Since its base, master changed only links.rs and saves.rs among these source files.
- **Kept:** validate.rs, mend.rs, saves.rs; walking on past unbuilt stations in `stub_walk`, `shunt_next` and `shunt_walk`, `push_shunt_legs` by part, the longest slow stretch in the merge; `run_and_clean`; the T-7002 and t7198 test changes; `t7231_a_blueprint_station_leaves_running_lines_alone`; lifecycle tests (a) to (e); the load test; R33, R56 and R78.
- **Changed:** `stub_walk` marks `past`; `turn_step_clear` goes back to master and `stub_walk` alone decides to pass a blueprint crossover; `relay_broken`, `relay_station_ops`, `turnbacks_unwanted`, `apply_removal`, `run_remove_line_turnbacks`; the "Reversing partway" text in docs/track-and-service.md; R33's code column.
- **Thrown away:** `waiting_crossovers`, `lay_ahead`, `stations_as_built`, the `far_turn_run` changes and their half of `t7319_oneway_double_shunt_and_far_turn_run`, the working notes in test (f).
- **Files it adds to the launch line:** net.rs#View; net/cycle.rs#CycleRuns#CycleInput#next#cycle_cost#lap_price#plain_cycle; net/steps.rs#StepRules#Step#train_steps; net/xo_room.rs and net/turn_end.rs (the throat functions above); wasm/stations.rs#station_ops_with#lengthen_op; wasm/edits.rs#move_node#move_nodes; world/impact.rs#Frozen#rederive_ops; wasm/reach.rs, wasm/detour.rs, wasm/route_search.rs#turn_offers; and one-word view arguments at the other `CycleInput` callers.

## 6. Tests (each must fail on the tree as it is, except where noted)
- **Finding 1:** place Mid, lengthen First over the waited crossover, and in a second case Mid. One blueprint crossover stands clear of the longer platform, the line's route and round trip are unchanged, and it runs after Construct all.
- **Finding 2:** built double track, one crossover about 420 m from First, Mid placed, then four lines: First to Second passing Mid; First, Mid, Second (the line that stops at Mid and goes on); a running line that gains Mid as a stop; a planned line ending at Mid. The first three get a blueprint crossover at once. Construct the line, then the station: each still runs, on the same crossover.
- **No room:** a running line past Mid with no room for a crossover takes a stop edit elsewhere and keeps its turn. A new line stopping at Mid and going on is refused with "No room for crossovers", as on master.
- **Finding 3:** a running Terminal line with built scissors some way out, Mid between, once with room for a laid-ahead crossover and once without: `end_places` stays 2, `missing_crossover` stays false, runs equal.
- **Finding 4:** with a waited crossover in the save, deleting unrelated track and its preview do no route search (`scans`).
- **Finding 5:** Mid placed where nothing fits, moved to where one does: one blueprint crossover, one undo takes back both, and the line runs after Construct all.
- **Finding 8, test (f):** remove a planned line with the raw op, which skips cleanup, so its crossover is really unwanted. `finalize_line_crossovers` removes that one and keeps the waited one.
- Done when: these pass, `agent_cargo.py test --full` changes no other expected result, then `agent_cargo.py wasm`, `held-saves.mjs`, `npm run check --prefix trainworld/app`, `gates.mjs --change fix`.

## 7. What builds on this
- **T-7326:** its `built_only` is `View::AsBuilt`. The throat functions, the skip of unbuilt crossovers and the second look for `missing_crossover` are done here, so about 100 minutes instead of 115. `stretch_from` and `host_run` take `View`. Its note about `stub_walk` and `part_field` still holds.
- **T-7227 (notes/T-7227-plan.md):** no change in design or minutes. Its rebase meets `lay_input`, `lay_turn`, `drop_turnback_ops` and `stub_for_walk`. Its tests that new lines use a drawn crossover rest on Planned.
- **T-7312, 11b2b, T-7231:** same design. 11b2b's list of stub turn readers gains `past`, read with path parts; running lines never store it. Finding 9 closes with T-7312.

## 8. Cost, rules, time
- **Edit time:** no scan over all lines on placing, moving or an ordinary delete. One route search per waiting line, only when a blueprint automatic crossover's fate is asked. `Frozen::capture` already walks every line's return; it gains one check per line.
- **Derived state:** `StubTurns::past`, written with the table it belongs to. Nothing saved. Track rules: 0 rows added, removed or reworded here.
- **Minutes left: about 115, Neon** (20 marks, 25 the view through the searches, 15 laying and who waits, 15 throats, 15 moving, 25 tests). The first round took about 105.
- **Riskiest:** `LAST_CHOICE_S` reaching a number a player sees. By reading, costs are only compared, except in `detour.rs` (shown) and `turn_offers` (also a search limit); both ask AsBuilt. The builder checks each reader of `cost_s`, `cycle_cost` and `line_cycle_cost` first; if one is shown, stop and report.

VERDICT: simplest

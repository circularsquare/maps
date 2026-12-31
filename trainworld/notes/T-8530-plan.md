# T-8530: very short lines get both crossovers at a Terminal

Builds on tree t8503's code (line numbers from there, 12-31): start once it is on master. One landing, sim only, about an hour. [run] = seen in `scratch/t8515` (`scenes.mjs`, `short.mjs`, `f3.py`, on t8503's WASM and programs), [R] = read.
## Rule
**At a Terminal a line gets the crossovers its platforms need on the route its trains end up taking.** Exceptions: none new. It is D1 as written ("can't turn back on a platform it uses without them"); no rule row changes its words.
## Today
1. 777 m apart, the first route uses one crossover and one track both ways: a second would save 12.6 s (493.8 to 481.2) and an unbuilt one has to save 20 (`XO_TIE_S`). From about 1 km the first route has two, and nothing goes wrong. [run]
2. The platforms' crossovers are laid for that route: one, which serves both ways. Now that it exists the 20 s no longer count, so the line moves onto it. On the new route each second platform lacks the opposite crossover, and nobody asks again. [run]
3. Until c428247a8 (T-7911) every Terminal got both directions whether used or not, which hid this. [R]

So one end uses one platform: a turn every 240 s where 120 is possible.
## Why the order alone can't do it
The crossovers depend on the route and the route on the crossovers. Three ways without asking again, each worse:
- **Both directions always:** what T-7911 took out; D1 forbids it, and longer lines would get crossovers nobody uses.
- **Keep the first route:** both ways on one track, a train every 340 s. [run]
- **Put the platforms' crossovers in the route search:** the platforms are picked from the route's own (`free_platforms`), so it is the same circle inside the most expensive search we have.

So it asks again, but only after the line has moved, and it ends by itself: a round that lays nothing, or leaves the route as it was, is the last. Each further round needs a crossover just laid and a quicker route over it. One repeat was enough in every scene. `LAY_ROUNDS` (exists, `lay_input`'s) is the guard.
## Steps
1. `wasm/turns.rs`, new `lay_end_turns(l, built, view, out, known)`: `lay_lit_turns` on the stored route; if it laid something, `write_cycle_runs(l, true, view, ..)`; if that changed the stored paths, again. The one place that lays a Terminal's crossovers and lets the line take them.
2. `lay_line`, last block (1162): the first ask stays `lit_turns` (it looks at the quickest route there is, and so lays nothing for a running line that needs nothing). Where it laid something, the line is written as today, and then `lay_end_turns` if its paths changed. The call at the top of `lay_line` stays: the search and the write come after it anyway.
3. `wasm/crossovers.rs#plan_terminal_turns_ops` (639): `lay_lit_turns` becomes `lay_used(l, built, ..)` around `lay_end_turns`, whose second laying (`again`) only writes the route. View: `View::of_built(was_built(l))`, so a running line isn't put on unbuilt crossovers. Today the line is moved by the commit's own pass (`apply_rerouted_inner`, `rederive_ops`), after the last ask; with this the commit finds it where it belongs.
## Which paths go through it
| Path | |
|---|---|
| New line, stop edit, copy, paste, accepted offer with automatic crossovers on (`lay_edit`) | yes, by `lay_line` |
| Track joined after the stops, broken line (`relay_broken`, not running); load repairs (`mend_one`, `try_turns`); `realsave` (`cycle_line_from`) | yes, by `lay_line` |
| Terminal turned on, blueprint or built | yes, step 3 |
| Running line that waits for a blueprint station (`relay_broken`, running) | no: it keeps its route until Construct, so there is no new one to ask about. A 2.3 km line cut to 777 m came out right after Construct. [run] |
| Construct | lays none of its own except through `relay_broken`; it builds what the blueprint has |
| Automatic crossovers off: offers (`offer_way_to_platform`, `plan_crossovers_for_edit_inner`) | no: each offer is one the player takes, at the price it shows, and nothing is laid beyond it. Unchanged |
| `lay_way_out` | no: it routes the line itself (`move_end`), and `lay_line` comes after |

**Price.** No price is worked out anew. A Terminal costs its fixed price with its crossovers in it (75 for the two, [run]), so its label stays right. In the blueprint the crossovers are pieces like any other: the total shown and Construct both add them up. A 777 m line's blueprint costs two crossovers more, as a 1 km line's does today.
**Saves.** A short line already built with one crossover keeps it until the player edits it or turns its Terminals off and on. No repair on load.
## T-8492: not in this build
Its plan no longer touches `lay_line`: "`|| moved`" was tried and left out. What is left lays nothing (automatic crossovers off) and adds route searches when drawing. It shares only the file, and this one holds up the rebuild. It waits for T-8530 now, not only T-8503.
## Tests
No new `#[test]`, no row over budget. If any other expected result changes, stop and report it.
- `wasm/turns_tests.rs`, `short_lines_get_both_ways`, a function called from `t6215_any_two_platforms_of_four_get_their_crossovers` (row D1). `scenes::straight(2, 1377.0, &[(300.0, "W"), (1077.0, "E")])`: Terminals then line; line then both Terminals; built, then both; built, then one and the other. Each: `places()` 2 and `why` None at every Terminal, 4 crossovers (3 after the first of two). Built cases also: cash falls by exactly `station_upgrade_cost` of the ends. Terminals then line, at 2,000 m: still 4. On master 2 crossovers and `MissingCrossover` in the first three.
- In the same function, for the Terminal case: the line's paths in the plan equal its paths after the commit.
- `real_finish.rs#new_lines_turn_on_both_platforms_of_a_terminal`: the same with stations at 1,000 and 1,777 m. On master one place per end.
- If the scene doesn't reproduce in 2 runs, stop and report the shape you need.
## Edit time
Extra per edit: nothing where no crossover is laid for a platform. Where one is: one ask on the stored route (`turn_ways`, no search), and one route search for each round that laid a crossover and moved the line, so never more searches than crossovers laid. Turning a Terminal on searches once for each line that got one, the lines the commit reroutes today; lines that find theirs there search nothing. No whole-save work, no stored state.
Row "Edit speed": `node trainworld/checks/edit-work.mjs <tree> --saves typical`, then `--saves big`; more work than master in any edit that lays no crossover: stop. Count the rounds once with a temporary print over the full suite: more than 3 anywhere, stop and report the scene.
## Done
Worker, in the tree: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, `agent_cargo.py wasm`, the two counts, `node trainworld/checks/held-saves.mjs --new <tree's WASM folder>` (only failures master doesn't have count), and `agent_cargo.py cargo build --bin realsave --features demand,track-api`.
Orchestrator, at landing (a worker is refused these): `venv/Scripts/python.exe artifacts/trainworld/scratch/t8515/f3.py t8530=<full path of realsave.exe> <city>`, seconds each:
- `ist` F3 7.31 now, about 14.6 after. `ngo` K (the 719 m one of the two) 7.63, about 22.7. `tai` Xinbeitou 6.77, about 20.3. `diff.py <city> t8503 t8530`: no line lower.
- `sha`: both Line 4 rows with a longest hop of 2,125 m (t8503's result; the fault was 32,851).
## Xinbeitou's other train
Found, by the figures: 55697c313 made it a metro train, and its round trip went from 535 to 532 s. One platform allows 13.5 trains an hour (15.0 x 0.9); two trains are 13.46 an hour at 535 s and 13.54 at 532, so `fit_trains` rounds down to one. Nothing is wrong there; with both platforms 3 trains fit again.
## Changelog and docs
One item, area track, a fix: "fixed lines with two stops under about 1 km apart getting one crossover instead of two at a Terminal, so only one platform was used". `docs/track-and-service.md`, "Crossovers", after "asked again after it": the line then takes its quickest way over them, and what is missing on that way is laid too (`lay_end_turns`). Row D1's code cell: add `lay_end_turns`.
## Production files
- `trainworld/sim/src/track/wasm/turns.rs#lay_line`, new `#lay_end_turns`
- `trainworld/sim/src/track/wasm/crossovers.rs#plan_terminal_turns_ops`
- `trainworld/sim/src/track/wasm/platforms.rs#turn_stop` (added 12-31, below)
- `trainworld/docs/track-and-service.md`, `trainworld/docs/track-rules.md` (D1, code cell), `trainworld/changelog/next.json` through its tool

## After the check (this wins over the steps)
1. `lay_end_turns` gives `lay_lit_turns` the view `View::of_built(view.built_only && built)`, as `lit_turns` does. With the raw view, a running line with a blueprint Terminal wouldn't see the blueprint crossover it just laid and would take it up again. Add that case to the test helper.
2. The held saves are the landing's: the worker doesn't run them.

## Added while it was built (the orchestrator, 12-31; Neon reviews both on the final code)
1. A loop has no end to pick a platform for: `turn_stop` in `platforms.rs` says so once, for all its callers. A waypoint on a loop does 9% less work for it.
2. A running line waits for a new crossover only when the player edits that line's own stops. An edit to a station or to another line never moves it onto something unbuilt (`Laid::lent` in `turns.rs`).

# T-8203, last landing: one word for a bus line, one place that says "runs on track"

**After the check (01-01, T-8203-check.md: pass with fixes):** one more reader, `bus_stop_marks` in `trainworld/sim/src/track/wasm/bus.rs`, reads `l.bus.as_ref()`; it changes with the others.

2027-01-01, by reading master at 58aec6d9e. No build, test or game run. Rust paths without a folder are under `trainworld/sim/src/track/`. This replaces `T-8203-2-plan.md`. What was built before: `T-8203-plan-landed.md`.

## Where T-8203 stands
- **On master:** each track line stores its mode, every mode included (`LineData::pick`, `Network::line_pick`, save level 138, 5f01fce53). `Network::line_type` and `line_tram` read it. `run_type` is asked for stops a line doesn't have yet, by trial searches that need the answer before there is a route, and by the one store that decides the mode (`store_type`). Old saves get their mode once, on load (`save/decode.rs` `give_types`).
- **So the goal's first half is met**, and no reader of a stored line guesses its mode.
- **Left, all inside the sim, nothing a player sees:** a line's worked-out service (`LineSvc`) says "bus" where it means "bus or ferry". Four readers add "and no ferry" by hand; one that forgets would treat ferries as buses. And "a live line that is no bus and no ferry" has three private copies under three names.

**This differs from the plan that passed its check on 12-31** (`T-8203-2-plan.md`, 45 files, 80 minutes, a new `Mode` type). It is cut to the part that removes something:
- **No `Mode` type.** `LineSvc::train` already names boats (`Boat::kind`) and is None for a bus, so with the plan beside it the mode is all there. A new type would add a second way to say the same.
- **The roughly 50 places that write out "live, not a bus, not a ferry" stay**, in about 30 files. They read the stored routes and can't be wrong. Swapping them would conflict with every track tree running now. Use `rail_line` when a task edits one anyway.
- **`stops_tram` and `newCars` stay.** They ask about a line that doesn't exist yet, which has no stored mode. Moving the question into a new `add_line` trades one function for another. Its one odd case (a first stop on rail, the next at a tram stop out of reach: a train line with 2 cars) can hardly be met since T-8495 hides such stops.
- **`pick` keeps its name** and the three stored fields stay three, as decided on 12-31.

## The rule
**On a line's service and on the network, `is_bus` means a bus line and nothing else; a line off track is one whose service has a plan; `Network::rail_line(l)` is the one test for a live line on track.**

Nothing simpler: leaving it keeps a name with two meanings. Nothing new is stored, one stored field goes (`LineSvc::ferry`). No save change, no level. Track rules: none added, none removed. Stops and waypoints: neither is touched.

## Steps, the crate compiling after each
1. **Rename** `LineSvc::bus` to `plan` and `LineSvc::is_bus` to `off_track` (still "has a plan"). Both old names are gone at this point, so the compiler names every reader. Give each the meaning in the table. One that isn't there is new on master: decide by the rule and name it in the report.
2. **Add** `LineSvc::is_bus`: has a plan and `train` is None. Only now, or a missed reader would compile with the new meaning.
3. **Delete `LineSvc::ferry`.** Its readers move as in the table. `same_build` takes the struct apart by name, so it has to follow; the boat's type in `train` is compared there already.
4. **`Network::rail_line(l)`** in `net/store.rs` beside `is_bus` and `is_ferry`: live, no bus route, no ferry route. The three copies go and their callers ask it. `DecodeCtx::live_rail(i)` keeps its `n_lines` test and calls it. `Network::rail_lines` (T-8438 brings it) filters by it.
5. **Three functions leave the game's WASM** (from T-8544's close check; same file). `stop_departures` and `full_track` have only test callers: `cfg(test)`, outside the `wasm_bindgen` block. `markers` is called by `real_finish.rs` now too, so it stays an ordinary method, only no longer exported.

## Readers of a line's service
From a search on 58aec6d9e. Owner of the service: `service/build.rs` (`build_bus`, `build_ferry`, `rail_line`).

| Becomes | Places |
|---|---|
| `off_track()`, same answer as today | `service.rs:341` `stale`, `:359` `run_stop_count`, `:790` `end_places`, `:812` `untimed`; `service/build.rs:502` `build_line` (drop its "or ferry"); `wasm/crossovers.rs:529`; `wasm/crowding.rs:73`; `wasm/demand.rs:170`; `wasm/kept.rs:305`, `:433`; `wasm/lines.rs:879`; `wasm/money.rs:261`, `:423`; `wasm/service.rs:989`, `:1046`, `:1051`; `wasm/snapshot.rs:597`, `:610`, `:617`; `wasm/touched.rs:141`; `world/history.rs:1861` |
| the new `is_bus()`, was "bus and no ferry" | `boarding.rs:1076` `pulses`; `boarding/hour.rs:225` `line_platforms`; `service.rs:488` `waiting_cap`; `wasm/service.rs:1231` `count_slot` |
| not `is_bus()`, was `ferry`, with the plan already in hand | `service.rs:475` `stop_node`; `wasm/lines.rs:888` `service_stop_ways` |
| two bits, `off_track` and `is_bus`, in a number kept for this session only | `boarding/hour.rs:102` `share_key`; `wasm/kept.rs:264-265` `line_money` |
| `plan`, the field itself | `inactive.rs:60`; `service.rs:473`, `:1718`; `service/build.rs:747`, `:802`, `:1137`, `:1146`, `:1158`; `wasm/bus.rs:482`, `:529`, `:582`, `:602`; `wasm/keeps.rs:37`, `:42`; `wasm/lines.rs:882`; `wasm/saves.rs:461`; `wasm/service.rs:264`, `:787`, `:1080` |

`bus_stops` (`wasm/bus.rs:529`) answers for a ferry too and the app's `ferryRow` relies on it: it asks for the plan, never for a bus line.

Unchanged: `LineSvc::train` (`service.rs:349`, `:353`, `:464`, `:544`; `boarding/hour.rs:193`) and `LineSvc::brt` (`service.rs:491`).

A bus or ferry route with fewer than two stops has no plan, so it is neither `off_track` nor `is_bus`, exactly as today.

## Callers of the three copies
- `rail_line` (`runs.rs:1655`): `runs.rs:1670`, `:1678`, `:1687`, `:1703`
- `live_rail` (`save.rs:871`): `save/blocks.rs:67`; `save/blocks/late.rs:111`, `:245`, `:354`, `:395`, and one more there from T-8438; `save/blocks/mid.rs:923`
- `is_rail_parent` (`world/impact.rs:184`): `world/impact.rs:87`, `:115`, `:366`, `:374`, `:382`, `:437`, `:490`, `:525`, `:628`

## Deletes
`LineSvc::ferry`; `LineSvc::bus` and the old meaning of `LineSvc::is_bus`; the private `rail_line` of `runs.rs`, `live_rail` of `save.rs`, `is_rail_parent` of `world/impact.rs`; the WASM exports `stop_departures`, `markers`, `full_track`. No old path stays beside the new one.

## What the player will see
Nothing. No strings, changelog, wiki or docs (`docs/` names none of what goes). **Not asked for:** nothing.

Edit time: no scan, search or cache is added. Derived state: none new, one field fewer. Goals: none gets less true.

## Order
| Work | Shares | So |
|---|---|---|
| T-8438 (tree t8438) | `net/store.rs`, `save.rs`, `late.rs`, and a dozen `wasm/` files; it moves `rail_lines` onto `Network` | **this waits for it** |
| T-8694 (planned) | `service.rs`, `service/build.rs`: a method over `cars`, `car_crush`, `train`, `brt`, all kept here | **T-8694 first**, it fixes something a player meets |
| T-8165 (ringclose), then T-8713 | `runs.rs`, `wasm/lines.rs`, `save.rs`, `late.rs`, other functions | those first, both are for players |
| T-8690 (platarrows) | `wasm/touched.rs`, another function | either way |
| T-8651 (t8651) | `save.rs`, one level line | either way |
| T-8716, T-7973, T-8680, wayback, takingturns | no file in common | either way |

Land it on a day with few track trees, and search again for the old names after the last rebase.

## Done when
- A search finds no `LineSvc` use of `bus`, `ferry`, `live_rail(net`, `is_rail_parent`, and no "bus and no ferry" on a service.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py check`, then `test --full` with no expected result changed; `agent_cargo.py wasm`; the typecheck; `node trainworld/checks/gates.mjs --change refactor`.
- `node trainworld/checks/edit-work.mjs <tree> --saves typical`: no changed line and no more work than master in the same run. A changed line means one reader got another meaning: find it, don't adjust.
- No game run and no new test: the compiler and the ferry, bus and boarding tests cover it. Four tests change only how they ask: `a_ferry_line_runs_its_boats_at_its_speeds_and_pays_ports_and_boats` (off track and no bus), `t6118_her_single_used_one_way` and three places in `wasm/scope_tests.rs` (`off_track`), `service/edge_use_tests.rs:167` (`plan`).
- If it doesn't work in 2 runs, stop and report the shape you need.

## Production files
- `trainworld/sim/src/track/net/store.rs#rail_line` (new)
- `trainworld/sim/src/track/net/planned_xo.rs#rail_lines`
- `trainworld/sim/src/track/runs.rs#*`
- `trainworld/sim/src/track/save.rs#live_rail`
- `trainworld/sim/src/track/save/blocks.rs#live_rail`
- `trainworld/sim/src/track/save/blocks/late.rs#*`
- `trainworld/sim/src/track/save/blocks/mid.rs#*`
- `trainworld/sim/src/track/world/impact.rs#*`
- `trainworld/sim/src/track/world/history.rs#lines_touched`
- `trainworld/sim/src/track/service.rs#*`
- `trainworld/sim/src/track/service/build.rs#*`
- `trainworld/sim/src/track/service/edge_use_tests.rs`
- `trainworld/sim/src/track/boarding.rs#pulses`
- `trainworld/sim/src/track/boarding/hour.rs#share_key#line_platforms`
- `trainworld/sim/src/track/inactive.rs#line_inactive`
- `trainworld/sim/src/track/wasm/bus.rs#bus_stop_marks#bus_reach#bus_stops#bus_catches#bus_street`
- `trainworld/sim/src/track/wasm/keeps.rs#bus_stop_keep#bus_stop_keeps`
- `trainworld/sim/src/track/wasm/crossovers.rs#alt_ends_in`
- `trainworld/sim/src/track/wasm/crowding.rs#line_follow_segments`
- `trainworld/sim/src/track/wasm/demand.rs#demand_islands`
- `trainworld/sim/src/track/wasm/kept.rs#line_money#line_units#units_key`
- `trainworld/sim/src/track/wasm/lines.rs#service_stop_ways`
- `trainworld/sim/src/track/wasm/money.rs#upkeep_shares_of#line_water_m`
- `trainworld/sim/src/track/wasm/saves.rs#open_save`
- `trainworld/sim/src/track/wasm/service.rs#*`
- `trainworld/sim/src/track/wasm/snapshot.rs#line_back_stops#line_back_run_stops#line_fwd_stops`
- `trainworld/sim/src/track/wasm/touched.rs#line_stamp`
- `trainworld/sim/src/track/wasm/ferry_tests.rs`, `trainworld/sim/src/track/wasm/mend_tests.rs`, `trainworld/sim/src/track/wasm/scope_tests.rs`

## Estimate
45 minutes, a guess: T-8204 was the same kind of work and size (24 files, 116 lines in, 134 out). Builder: Sonnet or Gemini Neon, every meaning is settled above. One short reading of the service table's part of the diff.

VERDICT: simplest

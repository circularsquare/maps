# T-7334 plan: Construct never sends a running line onto unbuilt track

**Call made mid-build, 12-21 09:16 (orchestrator, to t7334):** You are past three scene fixes and four of six new tests pass, so this is setup, not the change. After the run you are on: any new test whose scene still can't be built comes out, with one line in your notes on what it was to show and which code covers it. Then stop at Code written as the brief says; the review reads the rest. Don't spend more runs on scenes.

**Call made mid-build, 12-21 09:33 (orchestrator, to t7334):** Opus review: artifacts/trainworld/review/t7334-opus-review.md (it also judged the two Helium reads). Fix 1, 2, 3 and 5. Finding 4, a plan change, is accepted as written: when the built-first search hits its limit with nothing found, search once more as Quickest, and only then, so a line whose only way left is blueprint waits as it does today; one comment on why. Finding 6 is a task of its own (T-7352), leave it. For finding 1 the test must show the task's goal: a running line beside a quicker blueprint bypass keeps its built route through Construct of something else; use the scene of your test 1, which works. If a scene needs more than 2 tries, ask with question.py. Then the closing steps.

**Call made mid-build, 12-21 10:00 (orchestrator, to t7334):** Your three failures are all in the new tests' own scenes (the unwrap on None at tram_tests.rs:42), not in the fix: 19 others pass. Stop guessing at the geometry. Build each scene from one that already passes in tram_tests.rs or scenes.rs (scenes::straight plus draw_xo), and before rerun 8 add temporary prints of the edges and nodes near the spot the unwrap looks up, so that one run shows what was really laid. Remove the prints after. If rerun 8 still fails in a scene's setup, stop there and report with the printed layout; don't make a ninth try. Production code stays as it is unless a scene shows a real fault.

**Call made mid-build, 12-21 10:00 (orchestrator, answering t7334's question 1):** Yes, apply all three scene fixes and rerun tram_tests once; print the laid edges in the same run as my earlier note says. For (1) use the delete-middle-piece scene the review suggested if it is as short, else the loop behind First. Each scene must still show the fault: keep the assertion that Quickest takes the blueprint and AsBuilt does not. Changing scenes is fine; don't change what the tests expect of the running line. If they pass, go on to --full, wasm, held-saves, gates and the game run. If one still fails in setup, stop and report. Question: "Three test scenes failed on try 2 with clear 1-line causes: (1) Construct bypass test: stub_walk does not branch onto a bypass at n860, so Quickest also took xo_slow; fix by making the blueprint alternative a quicker 1-track blueprint loop behind First (not a crossover, so waits_for_stations ignores it) or a delete-middle-piece scene like Opus suggested. (2) Delete-station test: station_at(1200, 220) missed the smoothed curve apex (y ~ 150); fix by saving Mid via last_stations()[0]. (3) Blueprint-platform test: north platform had 0 wrong-way vs south had 120m wrong-way, so Quickest picked buil"

**Call made mid-build, 12-21 10:16 (orchestrator, answering t7334's question 2):** Option A: check the new assertion only for c.view.built_only, which is what this task owns, and leave paths_past alone. Put the reason in one comment line at the assertion. In the report, describe (B) under follow-ups with a line saying what a player could see because of it (which comparison reads the wrong past in the Planned view, and the shape that shows it), read from the code only. This is a call by the orchestrator, not a loosened old check: the assertion is new in this task. Then rerun --full once, and go on to wasm, held-saves, gates and the game run. No further scene changes. Question: "Stop rule hit on agent_cargo.py test --full: 1240 passed, 6 failed, all 6 failing ONLY on our new test-only assertion in route_cycle_search (net/cycle.rs:1388) for View::Planned (built_only=false, planned_stations=true): prop.cycle.past is false while cycle_past (paths_past) is true. Failing tests: t5249_remove_platform_with_stopping_lines, t5199_explicit_platform_pick_never_overrides_terminus_or_other_picks, t6073_ring_clicked_in_order_keeps_its_order, t6283_click_order_does_not_change_the_round_trip, a_ring_clicked_once_each_stays_open_until_closed_and_then_stops_once_each, waypoint_row_inse"

**Calls from the second plan check (12-21, orchestrator 3), both in L1:**
- `Pass::search`'s two candidate steps (`cands`, `into_cands`, net/cycle.rs) pass `false` as the step's `past`: they ask `waits_on` for the track they land on, like every other step.
- The three tests for `view == View::AsBuilt` in net/xo_room.rs (two) and shunt.rs (one) ask the fact they mean (is unbuilt track free to use) once `View` holds two facts, so `Quickest` can't read as `Planned`.

Written 12-21 by a read-only planner against master; revised the same day after the plan check and three reads (notes/T-7334-check.md, -read-undo.md, -read-saves.md, -read-readers.md; what held is in section 9).
Nothing was built, run or measured; minutes are estimates. Paths are under `trainworld/sim/src/track/`. Line numbers are master 82275fb48.

**At the top**
- **Two landings.** L1 (this task, about 70 min): a running line routed again takes a built route if there is one. L2 (new task, about 75 min, after T-7329): Construct brings a waiting crossover only when the line needs it. L1 alone meets this task's goal and leaves nothing worse.
- No goal gets less true, nothing new is refused, nothing is saved. **Track rules: 0 rows added, removed or reworded** (R33 and R56 already say it); only R33's code and check columns change.
- **Wider than the task's words in one way:** the same search answers when a running line's track is deleted, so there too it takes a built way first. Limiting it to Construct would need an extra flag.
- **Item 4 of the fourth review is not in** (T-7338).

## 1. What is wrong today
- `rederive_ops` (world/impact.rs) runs after Construct's ops have applied, so "built" there already means built before plus built in this act, and it asks as `View::AsBuilt`. **But `AsBuilt` never looks at whether track is built.** The quickest way over any track wins, and the line stops.
- `waits_for_stations` (wasm/turns.rs) picks the crossovers Construct brings along on the network **before** Construct, over any track. So it can miss a crossover the line needs (a blueprint bypass hides the need), and bring one it doesn't (a quicker blueprint crossover beside a built turn).

## 2. Simplest model and invariants
**I1 (L1): when a running line is routed again, anything not built is a last choice. Any fully built route wins, however slow.** This uses the `past` ranking T-7319 added; nothing else in the search can skip unbuilt track.
**I2 (L2): Construct brings a blueprint crossover only if, on the network with this act's pieces built, the line has no built route. Then it brings the ones that close the gap.**

**`View` becomes two plain facts instead of a list of cases:** which unbuilt track is free to use (any, crossovers, none), and whether unbuilt stations count as there. The names in use stay as constants, so callers and tests don't change:

| Name | Free to use | Unbuilt stations | Who asks |
|---|---|---|---|
| `Planned` | any track | count | a line being made or edited, as today |
| `AsBuilt` | built only | don't count | a running line routed again |
| `Quickest` (what `AsBuilt` does today) | any track | don't count | what must keep today's answer: a drawn crossover or loop, detour and loop offers, load |

- **One owner for "is this not built":** `Network::waits_on(view, entry)` and its twin for a stop's platform, both in net/cycle.rs. The search asks them step by step, `cycle_past` asks the same two over a stored path. A test-only check in `route_cycle_search`, beside `assert_price`, compares the two answers on every search the suite makes.
- **Commit, quote and preview agree without extra work:** all apply the same batch through `apply_rerouted_inner` and `rederive_ops`; the batch comes from `construct_batch` for quote and commit alike.
- **A last choice, not a ban:** when only a blueprint route is left, today the line moves onto it and waits, and its own Construct builds it. A ban would leave it broken with nothing to construct.

**I2 needs one question, asked twice:** is there a route over built track only; if not, is there one with crossovers free too? The unbuilt crossovers on that second route are the ones needed.
- **"This act's pieces count as built" comes from the network itself.** `construct_batch` sketches the Construct ops, asks there, and takes the sketch back. T-7329 already sketches them there for its own case; both use the one sketch. It is the network the commit will make, so bypasses, platforms and other stations in the same act are right with no list to carry.
- **Before Construct** (which crossover to lay, keep or clean up when a station is placed, moved or deleted) there is no act, and a sketch per edit is what T-7319 threw out. The same function asks with unbuilt stations counted. That is why stations are a fact of `View`.
- **No third rank or third search kind.** A three-step `past` would give both answers in one search, but turns a yes or no into a number in `RouteCost`, the search, `HopTable` and the proposer.

## 3. What a running line does at Construct
1. Its route still runs: nothing changes (R32).
2. It breaks and a built route exists, counting this act: it takes the quickest such route and keeps running (R33).
3. Only a route over blueprint track is left: it moves there and waits as a planned line (R56), as today.
4. No route: Construct applies, the line keeps its stops and shows why it isn't running, and runs again once track gives it a route, as today.

## 4. L1, T-7334: built routes first
- net.rs `View`: the two facts, the three names, and a helper for a line's view where today's answer is kept (`Quickest` if running, else `Planned`).
- net/cycle.rs `waits_on` and its platform twin (`stop_point_as` with built only, asked only where `has_blueprint_platforms`).
- net/steps.rs `train_steps`: every step it emits is marked by `waits_on`. **A shunt is marked if any of its legs is**, in or back, since the search sees only the first and the rest are put in afterwards (`shunt_track` doesn't look at a track still in blueprint on a built piece either). Station marks follow the station fact (`stub_steps` too).
- net/cycle.rs `Pass::search`: **the start label takes its own `waits_on`** instead of "no"; a stop at an unbuilt platform marks the step that leaves it. `cycle_past`: both functions over the runs and their stops (`serve_walk`), plus `paths_past` where stations count.
- world/impact.rs: `rederive_ops` asks `AsBuilt` for a running line, except `Why::Bridged` and `Frozen::capture`'s `cycle_s`, which ask `Quickest`. Otherwise a running line would never take a crossover the player drew, not even after Construct (T-7337).
- runs.rs `resplit_routed`: takes the view from its caller instead of working one out, so its comparison and its route always ask the same.
- wasm/detour.rs, wasm/route_search.rs `turn_offers`: `Quickest` for a running line; `turn_offers` reads `cycle_past` instead of its own test.
- world/load.rs, wasm/saves.rs: `Quickest` for a line that counts as running.
- Docs: docs/track-and-service.md, the "Reversing partway" lines that name `View`; docs/track-rules.md R33's columns.

**Load, point by point.** Load's own eight calls keep today's ranking, so they give today's routes. `line_constructed` does answer yes for an unrouted one-way line whose stations are built; with load kept as is, that changes nothing there. In an edit it means such a line, when track gives it a route again, takes a built one first; an unrouted two-way line counts as planned, as today.
Load also runs a few edits (`loops.rs`, `passing.rs`) through `rederive_ops` and `outer_plat_ops`, which now rank built first. `held-saves.mjs` is the check: **no held route may change; if one does, stop and report the save and line, don't pin it.**

**Tests** (wasm/tram_tests.rs, setup of `t7319_construct_station_alone_builds_waited_crossover`; each fails on master unless noted)
- Mid's Construct takes a line's turn; a slower built turn is left and a quicker blueprint bypass is drawn: the line runs, its path is all built, the bypass is unbuilt and uncharged, quote equals charge.
- The same through constructing another line, and with the bypass constructed in the same act (it may use it: passes before and after).
- A two-piece shunt whose second leg is a track still in blueprint on a built piece: not taken.
- A quicker platform still in blueprint at Second: the line keeps to a built one, also after `resplit_routed`.
- A start on unbuilt track beside a built start: the built one wins.
- Only a blueprint way left: the line waits on it, and constructing the line starts it (before and after).
- Kept (before and after): a running line moves onto a drawn crossover that saves it a second; a running line is offered a turn around a blueprint loop; the detour tests.

**Files:** net.rs#View; net/cycle.rs#waits_on#search#cycle_past#route_cycle_search; net/steps.rs#train_steps#StepRules; stubturn.rs#stub_steps; runs.rs#resplit_routed; world/impact.rs#capture#rederive_ops; wasm/detour.rs#check_detour_offer; wasm/route_search.rs#turn_offers; one argument each in world/load.rs, wasm/saves.rs, runs_tests.rs; wasm/tram_tests.rs; docs/track-rules.md; docs/track-and-service.md (all under trainworld/sim/src/track/ or trainworld/).

## 5. L2, new task: Construct brings only the crossovers a running line needs
- wasm/turns.rs `needed_crossovers(line, ends, stations count or not)`: the one function for I2. `waits_for` calls it with stations counted; `construct_batch` calls it on the sketch without. It keeps T-7319's limit to the ends whose own turn passes such a station (`waited_ends`, read before the sketch).
  - A Terminal's two legs are a need of their own (the player bought it): at such an end, a leg with no built one is needed, as today. Same two questions, asked of the throat.
  - "Crossover" is `Network::crossover`, not `path_crossover`: that one also accepts a single-track bypass whose ends join other track.
- wasm/links.rs `construct_batch`, for the stations its ops build:
  1. find running lines whose turn passes one (`waited_ends`, no search). None, and nothing in T-7329's way: return as today, no sketch;
  2. sketch the ops;
  3. read which lines are running (`line_constructed`). **Here and not earlier**, so a line constructed in this act counts; **not later**, since clearing a crossover makes the answer no;
  4. for each line from 1 whose runs no longer join, build its `needed_crossovers` (through `construct_ops`, on the sketch, so blueprint nodes are cut too);
  5. T-7329's `clear_crossovers`, then `relay_broken`; take the sketch back.
- wasm/turns.rs `relay_broken`: each line comes with whether it was running. A running line asks `AsBuilt` when what is laid is built at once, else "crossovers free, stations counted"; a planned one `Planned`. `lay_line`, `write_cycle_runs` and `terminal_scissors` take the view; other callers pass `Planned`. `relay_station_ops` reads "running" before its sketch, and its test for a clean trip uses the same view.
- wasm/stations.rs `lengthen_op`: reads "running" once with `crossover_users`, before the first drop, not inside the loop over crossovers.
- net/xo_room.rs, shunt.rs: three tests for `AsBuilt` become tests of one of the two facts.

**Tests** (each fails on master unless noted)
- **Bypass in the same act:** Mid and the bypass constructed together, once by Construct all with the crossover's row off, once by constructing a line over both: the crossover is not built or charged, and the line runs over the bypass.
- **A drawn crossover at First's end beside a slower built turn:** the line now turns past Mid; the drawn one is slower than that (or the line would move at the draw) and quicker than the built one behind First. Constructing Mid leaves it unbuilt and uncharged, and the line runs on the built turn.
- **Bypass left in blueprint,** drawn before Mid and after it: one crossover waits near First, Construct Mid builds and charges it, the line runs.
- A single-track blueprint bypass touching First, and a drawn crossover that only leads to a platform still in blueprint: neither is brought.
- T-7329's case with a bypass drawn: Construct moves the crossover and the line runs on the new one. Again with the line itself constructed in the same act.
- Lengthening a built station over the crossover a running line uses, bypass drawn: the line stays on built track.
- All `t7319_*` tests pass unchanged. With `scans`, constructing a station no running line turns past does no sketch and no route search.

**Files:** wasm/turns.rs#waits_for#waits_for_stations#planned_cycle_ok#lay_line#write_cycle_runs#terminal_scissors#try_turns#relay_broken#relay_station_ops#line_scissors; wasm/links.rs#construct_ops_with_plan#construct_batch; wasm/stations.rs#lengthen_op#clear_crossovers; net.rs#View; net/xo_room.rs#anchor_obstacle#crossover_at_node_info; shunt.rs#shunt_next; one argument in wasm/crossovers.rs, wasm/mend.rs, wasm/saves.rs; wasm/tram_tests.rs; docs/track-rules.md; docs/track-and-service.md.
**Riskiest:** the sketch leaves out follow-ups of the real edit (moved platforms, spreads). If a line's answer differs between sketch and commit, stop and report the scene.

## 6. Readers, from a search
**`View::of_built` / `AsBuilt` in route searches.** Built first: world/impact.rs:319 (:236 test check); passing.rs:229. Keep today's answer (`Quickest`): world/impact.rs:58; wasm/detour.rs:94, :112; wasm/route_search.rs:126; world/load.rs:120, :176, :332, :353, :400, :967; wasm/saves.rs:84, :143. From the caller: runs.rs:1091 (`resplit_routed`: world/impact.rs:337, :381; world/load.rs:352; runs_tests.rs:434).
**Answer can't change:** service/build.rs:507, wasm/mend.rs:189 (no search); wasm/gap.rs:925 (whether a route exists); wasm/route_search.rs:23, :30 (price of a path); wasm/reach.rs:40 (ignores marks); net/turn_end.rs:415, stubturn.rs:264, shunt.rs:319, :351, wasm/turns.rs:1030.
**`cycle_rank`:** runs.rs:1093, :1097; wasm/order_table.rs:515; world/impact.rs:328. **`stub_steps`:** net/steps.rs:78; wasm/order_table.rs:88, :199.
**`waits_for`:** wasm/crossovers.rs:1264, :1378; wasm/edits.rs:725; wasm/links.rs:865; wasm/turns.rs:261. **`waits_for_stations`:** wasm/links.rs:306 (moves to `construct_batch`).
**`construct_batch`:** wasm/links.rs:190; wasm/money.rs:588, :593; wasm/spread_tests.rs:180. **`construct_ops` without the batch,** which stop listing a waiting crossover: wasm/ferry.rs:86, wasm/joins_tests.rs:33, wasm/lines.rs:623 (a station op already answers it), wasm/world_data.rs:158-166 (terrain; the crossover lies on the same track).
**`lay_line`:** wasm/crossovers.rs:1189, :1761; wasm/mend.rs:314; wasm/turns.rs:680, :733. **`write_cycle_runs`:** wasm/crossovers.rs:1390; wasm/saves.rs:315; wasm/turns.rs:682, :704, :709. **`relay_broken`:** wasm/stations.rs:1527; wasm/turns.rs:777; T-7329. **`crossover_users`:** wasm/stations.rs:1494; wasm/turns.rs:1193.

## Deletes
- L1: `turn_offers`' own `past` test; `resplit_routed`'s own choice of view.
- L2: the waiting-crossover block in `construct_ops_with_plan`; the separate `Planned` searches in `planned_cycle_ok` and `waits_for_stations`. No old path is kept beside the new one.

## What the player will see
A running line keeps running when you construct a station or another line on its track, even with a quicker route drawn in blueprint nearby. It takes the quickest built way, including what you just constructed; the drawn route stays blueprint and isn't charged. Deleting track works the same way. If only a blueprint way is left, the line moves there and waits, as now.
After L2, Construct also builds the crossover a line needs even when a bypass is drawn, and stops charging for one it doesn't need. No new text.
Changelog (track, `--fix`): L1 "Constructing a station no longer sends a running line onto blueprint track when it can still run on built track"; L2 "Constructing a station no longer builds a crossover that running lines don't need".

## Not asked for
1. **A warning before Construct stops a line.** With no built route and no room for a crossover, a running line still stops. Should the game name those lines before the click, as it does before deleting track? Not in this build.

## 7. Edit time and derived state
- **No new pass over lines.** L1: one built-flag lookup per step; the same lines are searched. When no built route is left, all reachable built track is searched before blueprint track, as T-7319 does for planned lines.
- L2: Construct and its quote sketch their ops once more only when a running line turns past a station being built (or in T-7329's case), then search at most twice per such line. Every other Construct does what it does today.
- **Derived state: none.**

## 8. Order, done command, estimate
| Landing | Relation |
|---|---|
| T-7326 | Before L1 only to avoid a rebase (net/cycle.rs `mirror_of`, stubturn.rs, shunt.rs). L1 needs none of its code. |
| T-7329 | **Before L2, required:** its sketch in `construct_batch`, `clear_crossovers` and `relay_broken` call. L1 doesn't wait for it. Until L2, its Construct can still put a line whose crossover moves onto a bypass. |
| T-7227 | Either order, not at the same time as L2 (both edit wasm/turns.rs). |

Each: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, `agent_cargo.py wasm`, `held-saves.mjs`, `npm run check --prefix trainworld/app`, `gates.mjs --change fix`, one game run with a screenshot. No benchmark. **Stop rule:** no existing test's expected result changes; report the test, what it expected and what it got. That includes the new search-against-path check firing on an old scene.
**L1 about 70 min** (60-85): ranking and views 30, callers 10, tests 20, suite and saves 10. **L2 about 75 min** (65-95): `needed_crossovers` and Construct 25, laying 15, tests 25, suite and saves 10. Gemini Neon. Nearest: T-7002 (+110/-26, 60 min). As one landing it would be about 145, so it is split.

## 9. The findings
**Held, and in the text:** unneeded crossovers (all four files; a waiting crossover is now judged on the sketch), multi-leg shunts, `cycle_past` and platforms, the start label, when "running" is read, the single-track bypass taken for a crossover, crossovers leading to a blueprint platform.
**Didn't hold as written:**
- `turn_offers` judged as a running line's own reroute: that would hide the offer to turn around a loop still in blueprint, which players get today and choose by clicking. It uses the shared function, with `Quickest`.
- "Load can change routes": true of the first version. Load now keeps its ranking, so only the shared edit code can.
- Reading "running" before the ops are sketched (check, step 1): right only for lines already running; the check says so itself.

## 10. Follow-ups
1. **To file: Construct brings only the crossovers a running line needs** [P2] {L:track-rework} {after:T-7329 and T-7334}. Context: L2 here. With a bypass drawn, the crossover a running line needs isn't built at Construct, so it stops; and one it doesn't need can be built and charged. Goal: Construct builds and charges a waiting crossover exactly when a running line has no built route without it.
2. **T-7338** (filed; item 4 of the fourth review): should wait for L2, not only for T-7334, since L2 rewrites the function it changes. `past` is one yes or no per trip, so it needs turns counted one by one: about 75 min, for a rare case.
3. **T-7337** (filed; a drawn crossover moves a running line at the draw): unchanged by the split. It removes the `Bridged` use of `Quickest`.

VERDICT: simplest

**Settled after the first review, 12-22 (orchestrator; wins over the text below).**
1. `needed_crossovers` looks for a built leg with `View { planned_stations: view.planned_stations, ..View::AsBuilt }`, then as `Planned`. A blueprint station is not looked past, so the leg waiting for it stays. `line_scissors` keeps plain `AsBuilt`.
2. The ground list and Construct ask one question in one place: a single helper, on the sketch of the act's ops, says which crossovers the act brings; `construct_batch` and `build_ground` both call it. The sketch is made only when `turned_past(ops)` finds a line. So what the app fetches ground for is what Construct builds and charges, also for a line built in the same act and with another unbuilt station in between.

# T-7339 plan: Construct brings only the crossovers a running line needs

Written 12-21 by a read-only planner against master fe9aec8d1 (T-7334, T-7329 and T-7326 landed). Replaces section 5 of notes/T-7334-plan.md.
Nothing was built, run or measured: faults are read from the code, minutes are estimates. Paths in the text are under `trainworld/sim/src/track/`.

**At the top**
- **Track rules: 0 rows added, removed or reworded.** R33 ("a built line keeps its route until they are constructed") already says it; only its code and check columns change.
- No goal gets less true, nothing new is refused, nothing new is saved. It does what the task asks.
- **T-7352 uses the same rule and is a landing of its own, after this one** (section 9).

## 1. What is wrong today
- `waits_for_stations` (wasm/turns.rs) picks the crossovers Construct brings along by searching as `View::Planned` on the network **before** Construct. `Planned` counts any drawn track as built. So a blueprint bypass can hide the need (nothing is brought, the line stops), and a quicker blueprint crossover beside a slower built turn is brought and charged for nothing.
- `relay_broken`, `lay_line` and `write_cycle_runs` search as `Planned` too. When Construct or a longer platform moves a crossover, a running line can be put on a bypass this act doesn't build. `relay_broken` reads "is it running" only after the crossover is dropped, when the answer is always no.
- Placing a station near a line's end asks the same question the same way (`planned_cycle_ok`), so no crossover is laid to wait when a bypass is drawn.

## 2. Simplest model
**Invariant: Construct brings a blueprint crossover only if, on the network this act leaves, the running line has no built route. Then it brings the crossovers on the quickest route where they are the only unbuilt track used.**

**The rule shared with T-7352: a running line's search puts unbuilt track last. The only unbuilt track it may count as built is a crossover, and `Network::waits_on` is the one place that decides.** Today `waits_on` knows "built only" or "anything". This landing adds one fact to `View`:

| Name | built_only | crossovers count as built | unbuilt stations count | Who asks |
|---|---|---|---|---|
| `Planned` | no | (all track does) | yes | a line being made |
| `Quickest` | no | (all track does) | no | as T-7334 left it |
| `AsBuilt` | yes | no | no | does this line have a built route |
| `Waiting` (new) | yes | yes | yes | before Construct: what a running line will run on once the stations near its ends are built |

The second question on the sketch is `Waiting` with stations not counted: this act's stations are built there, and other unbuilt ones are in nobody's way yet.

**One function, two questions:** `needed_crossovers(line, ends, view)`:
1. A route with crossovers not counted as built. Found, and not a last choice: nothing is needed.
2. Otherwise the same with crossovers counted. Found, and not a last choice: the unbuilt crossovers on it at `ends` are needed. Else nothing: no crossover would help.
3. At a Terminal among `ends`, a scissors leg with no built one is needed, as today (the player bought it). Look for the leg the way `line_scissors` does: `throat_crossover` as `AsBuilt`, and only when that finds none, as `Planned`. Not with `view`: a view that ignores unbuilt stations walks past the nodes of a drawn leg on unsplit track (`stretch`, compile.rs) and never sees it.

"Crossover" is a new `Network::laid_crossover` (compile.rs, beside `crossover`): what `host_run` says where it has an answer (a tail merge isn't one), otherwise the mark every laid crossover carries (`edge_recs[e].is_crossover()`). `crossover` alone misses a turnback laid between two single tracks past a split (`lay_past_split`), which Construct brings today. `path_crossover` also accepts a single-track bypass whose ends join other track; it stays as it is for cleanup.

**Why nothing simpler works**
- Switching `waits_for_stations` to `AsBuilt` alone finds that a crossover is missing, not which one.
- Asking before Construct needs a list of what this act builds. The sketch is that network, and `construct_batch` already makes one for T-7329.
- A three-step rank in one search turns a yes or no into a number in `RouteCost`, the search, `HopTable` and the proposer.

## 3. What changes
**net.rs `View`:** the new fact and `Waiting`. `Planned`, `Quickest`, `AsBuilt`, `of_built`, `of_quickest` give the same answers as now.
**net/cycle.rs**
- `waits_on`: an unbuilt entry on a crossover doesn't wait when the view counts crossovers as built. Look `laid_crossover` up only for entries already found unbuilt.
- `waits_on_stop` is unchanged, so a crossover leading only to a blueprint platform is still a last choice.
- `route_cycle_search`: the test-only comparison with `cycle_past` stays limited to views that ignore unbuilt stations. `Waiting` counts them, and there the two answers are known to differ (T-7359 owns that).

**compile.rs `laid_crossover`** (new, section 2). `stretch` and net/xo_room.rs don't change: no throat walk is asked with `Waiting`.

**wasm/turns.rs**
- `needed_crossovers` (new). `waits_for` calls it with `Waiting`. `waits_for_stations` goes.
- `planned_cycle_ok` asks `Waiting`. Both its callers ask it about constructed lines only.
- `waited_ends`: unchanged. Construct reads it before its sketch.
- `relay_broken`: each line comes with two facts, whether what is laid is built at once (as now) and whether the line was running. One helper gives the view: not running `Planned`; running and built at once `AsBuilt`; running otherwise `Waiting`.
- `lay_line`, `write_cycle_runs`, `terminal_scissors` take the view. `lay_input` needs no new argument: its input carries the view. Callers not named here pass `Planned`, as now.
- `cycle_has_terminal_scissors` and `ensure_terminal_scissors` take a view for finding the legs that are there. `terminal_scissors` gives them `AsBuilt` when the line's view is built-only and what is laid is built at once, otherwise `Planned`. So a drawn leg no longer stands in for the built one a running line lost, and where only blueprint legs would be laid, a blueprint leg still counts and no second one is laid. `plan_terminal_scissors_ops` passes `Planned`, as now.
- `relay_station_ops`: reads "running" with its candidate filter, before the sketch.

**wasm/stations.rs `clear_crossovers`:** notes whether a line was running when it first adds the line, read **before** the drop that adds it. `construct_batch` and `lengthen_op` both go through it, so there is one place.

**wasm/links.rs**
- `construct_ops_with_plan`: the block that adds waiting crossovers goes.
- `construct_batch`, in this order:
  1. For the stations its ops build, find the lines over their track whose turn passes one (`waited_ends`, no route search), in a small function of its own, `turned_past(ops)`. None, and nothing for T-7329 to clear: return as today, no sketch.
  2. Sketch the ops.
  3. For each such line that is constructed **on the sketch**, so a line built in this same act counts: if its runs no longer join, or it ends at a Terminal among those ends, ask `needed_crossovers`.
  4. Build those through `construct_ops`, called on the sketch so blueprint nodes are cut too. Sketch them and add them to the edit. Do this before `b0` is read, or T-7329's price per station would include them.
  5. T-7329's clearing and `relay_broken`, as now. Take the sketch back.

**wasm/world_data.rs `build_ground`:** the app waits for the terrain, water and roads this lists before it charges a Construct. Its list comes from `construct_ops`, which no longer names a waiting crossover, and for a station constructed alone it would name no track at all. So for each line `turned_past(ops)` finds, add the unbuilt crossovers `waits_for` gives. One place covers Construct, Construct all (a crossover switched off included), a line and the quotes. Listing one Construct then doesn't need only loads its ground early.

## 4. Readers, from a search (master)
**`waits_for`:** wasm/crossovers.rs:1281, :1407; wasm/edits.rs:725; wasm/links.rs:916; wasm/turns.rs:261; and now `build_ground`. Owner: `needed_crossovers`.
**`waits_for_stations`:** wasm/links.rs:357; wasm/turns.rs:908. Both go.
**`waited_ends`:** wasm/turns.rs:917.
**`planned_cycle_ok`:** wasm/turns.rs:728, :772.
**`construct_batch`:** wasm/links.rs:190; wasm/money.rs:546, :609; wasm/spread_tests.rs:180.
**`construct_ops` without the batch** (they stop listing a waiting crossover): wasm/ferry.rs:86, wasm/joins_tests.rs:33, wasm/lines.rs:623 (a station among the ops already answers it), and the ground reads wasm/world_data.rs:158 (through `construct_blueprint_ops`), :162, :166, which `build_ground` makes good. wasm/links.rs:185, :742 and wasm/money.rs:438, :603 hand their ops on to the batch.
**`blueprint_piece_costs` (wasm/money.rs:546)** runs the batch only where a built crossover is in the way, so ordinary quotes don't change.
**`relay_broken`:** wasm/links.rs:259; wasm/stations.rs:1598; wasm/turns.rs:777. **`clear_crossovers`:** wasm/links.rs:250; wasm/stations.rs:1579.
**`lay_line`:** wasm/crossovers.rs:1206, :1790; wasm/mend.rs:314; wasm/turns.rs:680, :733. **`write_cycle_runs`:** wasm/crossovers.rs:1419; wasm/saves.rs:315; wasm/turns.rs:682, :704, :709. **`terminal_scissors`:** wasm/turns.rs:699, :707, :723. **`cycle_has_terminal_scissors`:** wasm/turns.rs:669. **`ensure_terminal_scissors`:** wasm/turns.rs:670; wasm/crossovers.rs:1418.
**`throat_crossover`:** wasm/turns.rs:663, :988 (take the view); :948 (goes with `waits_for_stations`, step 3 replaces it); :1030, :1031, :1043 (unchanged).
**`view.built_only`:** net/cycle.rs:1389, :1483, :1486, :1534, :1539, :1560; net/xo_room.rs:353 (unchanged).
**`view.planned_stations`:** net/cycle.rs:1557; net/steps.rs:86, :104; stubturn.rs:570; shunt.rs:308; compile.rs:819, :848; net/xo_room.rs:304. All unchanged.
**`crossover_users`:** wasm/links.rs:236; wasm/stations.rs:1524; wasm/turns.rs:1193.

## Deletes
- The waiting-crossover block in `construct_ops_with_plan`.
- `waits_for_stations`, and the separate `Planned` searches in it and in `planned_cycle_ok`.
- No old path is kept beside the new one. Saves hold nothing that changes.

## What the player will see
Constructing a station near the end of a running line builds and charges the crossover the line needs, even with a bypass drawn beside it, so the line keeps running. If the line can turn on built track anyway, the blueprint crossover stays blueprint and isn't charged. The price before the click and the charge agree. When a longer platform moves a crossover, the line stays on built track. No new text.
Changelog (track, `--fix`): "Constructing a station no longer builds a crossover that running lines don't need, and builds the one they do need when a bypass is drawn".

## Not asked for
Nothing new. The warning before Construct stops a line is already raised in notes/T-7334-plan.md.

## 5. Tests
In wasm/tram_tests.rs, from the setup of `t7319_construct_station_alone_builds_waited_crossover` (First 200, Second 1600, crossovers at 640-720 and 1420-1500, Mid at 460). Each fails on master unless noted.
1. **Bypass left in blueprint:** drawn before Mid, and again after it. One crossover waits near First. Constructing Mid builds and charges it, quote equals charge, the line runs, the bypass is unbuilt.
2. **Built turn beside a quicker drawn crossover at First's end:** constructing Mid leaves the drawn one unbuilt and uncharged; the line runs on the built turn.
3. **Bypass in the same act:** Mid and the bypass constructed together, by Construct all with the crossover's row off, and by constructing a line over both. No crossover built or charged; the line runs.
4. A drawn crossover that only leads to a blueprint platform isn't brought.
5. T-7329's scene (`t7329_scene_at`, wasm/tests/reach_tests.rs) with a bypass drawn: Construct moves the crossover and the line runs on the new one. Again with the line constructed in the same act.
6. A built station lengthened over a running line's crossover, bypass drawn: the line stays on built track. Again with the station a Terminal and one leg drawn in blueprint further out, room left beside it: the leg laid again is built, and the drawn one stays unbuilt.
7. From T-7329's second review (may pass on master): two blueprint stations beside a built crossover, one constructed alone, then the other shortened, and again deleted. The line runs throughout.
8. With `scans`: constructing a station no running line turns past does no route search and no second sketch.
9. In test 1's scene, `selection_ground` for Mid alone lists the waiting crossover's track, and so does `blueprint_ground` with that crossover switched off (passes on master, fails without the `build_ground` step).
10. `laid_crossover` says yes for the single in the scene of `t6889_turnback_laid_across_split_singles` (wasm/turns_tests.rs) and for a drawn crossover, no for a tail merge and for a single-track bypass.

All `t7319_*`, `t7329_*` and `t7334_*` tests pass unchanged.

**Scenes cost T-7334 nine runs, so keep them straight.** For the bypass, continue the double track in blueprint west of First from the end node at x = 0, with a drawn blueprint crossover on it. The turn beyond First hides the need, and it is track, so it is a last choice for a running line. If a scene needs more than 2 tries, ask with question.py.

## 6. Edit time and derived state
- Construct and its quote sketch a second time only when a running line's turn passes a station being built, or in T-7329's case. Then at most two route searches per such line. Every other Construct does what it does now.
- `waits_for` runs inside `crossover_users`, a pass over all rail lines. It still searches only for lines whose turn passes an unbuilt station: one search as now, a second where no built route is found. No new pass.
- `build_ground` searches for the same lines `construct_ops` searches for today, so a quote costs what it does now, plus the second search where no built route is found.
- No cache is skipped. **Derived state: none.**

## 7. Production files
- trainworld/sim/src/track/net.rs#View
- trainworld/sim/src/track/net/cycle.rs#waits_on#route_cycle_search
- trainworld/sim/src/track/compile.rs#crossover#laid_crossover (`laid_crossover` is new, beside `crossover`)
- trainworld/sim/src/track/wasm/turns.rs#needed_crossovers#waits_for#waits_for_stations#planned_cycle_ok#lay_line#write_cycle_runs#terminal_scissors#cycle_has_terminal_scissors#ensure_terminal_scissors#try_turns#relay_broken#relay_station_ops (`needed_crossovers` is new)
- trainworld/sim/src/track/wasm/links.rs#construct_ops_with_plan#construct_batch#turned_past (`turned_past` is new)
- trainworld/sim/src/track/wasm/world_data.rs#build_ground
- trainworld/sim/src/track/wasm/stations.rs#clear_crossovers#lengthen_op
- trainworld/sim/src/track/wasm/crossovers.rs#run_line_turnbacks_core#apply_offer_inner#plan_terminal_scissors_ops (one argument each)
- trainworld/sim/src/track/wasm/mend.rs#cycle_line (one argument; a test fixture)
- trainworld/sim/src/track/wasm/saves.rs#load (one argument, at the `write_cycle_runs` call)
- trainworld/sim/src/track/wasm/tram_tests.rs#* (new tests only)
- trainworld/sim/src/track/wasm/tests/reach_tests.rs#* (new tests only)
- trainworld/docs/track-rules.md (R33's code and check columns)
- trainworld/docs/track-and-service.md ("Reversing partway", the lines that name `View`)

## 8. Done command, stop rules, estimate
    venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full
    venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm
    node trainworld/checks/held-saves.mjs --landing --new trainworld/app/src/wasm/track
    npm run check --prefix trainworld/app
    node trainworld/checks/gates.mjs --change fix

Then one game run with a screenshot: construct a station near a running line's end with a bypass drawn. No benchmark.
**Stop and report** if an existing test's expected result changes, if a held route changes, or if a line's answer differs between the sketch and the commit (the sketch leaves out follow-ups of the real edit, such as moved platforms and spreads: this is the riskiest part).
**About 100 min**, Gemini Neon: the question, Construct and its ground 35, laying and "was it running" 20, tests 35, suite and saves 10. T-7334 landed +134/-61 but took nine test runs; T-7329, which wrote the sketch this extends, took about 120.

## 9. What it waits for
- **T-7227, required.** It rewrites `lay_input` and adds two helpers beside it in wasm/turns.rs, and changes `reached_crossovers` in wasm/stations.rs. It moves none of the functions this plan edits, so what is needed is a rebase, not a redesign. This plan relies on two of its results: `Network::crossover` recognises a drawn crossover on a host that isn't split (it does on master since T-7326), and `construct_ops` cuts the host at its blueprint nodes (`planned_splits`, already there).
- **T-7360:** no shared code. Both edit docs/track-rules.md and docs/track-and-service.md, so whoever lands second rebases those.
- **T-7352 after this one.** It needs `lay_line`, `write_cycle_runs`, `terminal_scissors` and `relay_broken` to take a view, and uses `laid_crossover` and `waits_for`. As one landing the two are about 200 minutes, and they can be reviewed apart, so one landing isn't simpler.
- **T-7338 after this one.** Until it lands: when stations are built at both ends of a line in one act and only one end lost its turn, the other end's waiting crossover can still be built, because "last choice" is one yes or no for the whole trip.

VERDICT: simplest

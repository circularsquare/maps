# T-7334 plan: Construct never sends a running line onto unbuilt track

Written 12-21 by a read-only planner against master 1897a4acc (T-7319 landed as 560ec3957). Nothing was built, run or measured; behaviour is from reading, minutes are estimates.
Paths are under `trainworld/sim/src/track/`. **Starts after T-7329 lands**, and best after T-7326 (section 9).

**At the top**
- No goal gets less true, nothing new is refused. Goal Lines 4 and Track 3 are untouched; P1 gets slightly truer.
- **Track rules: 0 rows added, removed or reworded.** R33 already says a built line keeps its route until things are constructed, and R56 that a line on unbuilt track doesn't run. Only R33's code and check columns change.
- **Wider than the task's words in one way:** the same search answers when a running line's track is deleted, so there too it takes a built way before a blueprint one. Limiting it to Construct would need an extra flag.
- **Item 4 of the fourth review is not in.** It needs a different model (section 10 has the task).

## 1. What is wrong today
- `rederive_ops` (world/impact.rs) already does the right thing at the right time: it runs after Construct's ops have applied, so "built" there means built before plus built in this act, and it asks as `View::AsBuilt` for a line that ran before the edit.
- **But `AsBuilt` doesn't look at whether track is built.** It only makes passing an unbuilt station free. The search takes the quickest way over any track, so a quicker blueprint bypass or crossover wins, and the line stops.
- **The question asked before Construct has the same hole.** `relay_station_ops`, `relay_broken` and `waits_for_stations` (wasm/turns.rs) ask as `Planned`. With a quicker blueprint bypass drawn, that trip needs no crossover: none is laid when the station is placed, one laid earlier counts as unwanted, and Construct doesn't bring it. Fixing only the first half would then leave the line with no built route.
- **T-7329 makes a third place:** its Construct calls `relay_broken` for lines whose crossover it moves, and that writes the line onto the quickest `Planned` trip.

There is no existing way to skip unbuilt track in the route search. There is a way to rank a step last (`past`, from T-7319), and this plan uses it.

## 2. Simplest model and invariant
**I: when a running line is routed again, a step onto anything not built is a last choice. Any fully built route wins, however slow. "Built" is read after the edit's own ops, so it includes what is being constructed in that act.**

**One owner: `Network::waits_on(view, entry)`** (new, net/cycle.rs), asked by the route search for every step and by `cycle_past` for a stored path. `View` says what is a last choice:

| View | Who asks | Last choice |
|---|---|---|
| `AsBuilt` | a running line routed again | any unbuilt track or crossover; a stop at a platform still in blueprint |
| `Waiting` (new) | crossovers laid or kept in blueprint for a running line | unbuilt track other than a crossover; turning past an unbuilt station |
| `Planned` | a line being made or edited | turning past an unbuilt station (as today) |

- **Commit, quote and preview agree without extra work.** The commit, `construct_quote` and every dry run apply the same batch through `apply_rerouted_inner`, and all of them reach `rederive_ops`. Which crossovers the batch brings comes from `construct_ops_with_plan` for quote and commit alike.
- **Why a last choice and not a ban:** when no built route is left but a blueprint one exists, today the line moves onto it and waits, and its own Construct builds it. A ban would leave it broken with nothing to construct, change what load, delete and the "why isn't it running" reasons answer, and break expected results.
- **Why `Waiting` is needed:** the crossover being laid or kept is itself unbuilt, so `AsBuilt` would rank it last, and `Planned` lets a bypass hide the need for it.
- **Storing instead:** nothing to store. Built is already stored on each piece; the fault is a search that doesn't read it.
- **Not picked:** sketching the station as built to ask what is needed (T-7319 threw that out: it re-derives track per edit); a check after Construct that puts the line back (repair after the fact).

## 3. What a running line does at Construct
1. Its route still runs: nothing changes (R32).
2. Its route breaks and a built route exists, counting what this Construct builds: it takes the quickest such route and keeps running (R33).
3. Only a route over blueprint track exists: it moves there and waits as a planned line until that is constructed (R56), as today.
4. No route at all: Construct still applies, the line keeps its stops, shows why it isn't running, and runs again once track gives it a route (the text above Part A of docs/track-rules.md; `Why::Broken`), as today.

## 4. Changes
**The ranking**
- net.rs `View`: add `Waiting`; its comment states the table above. A helper gives the view for laying crossovers: a planned line `Planned`; a running line `AsBuilt` when what is laid is built at once, else `Waiting`.
- net/cycle.rs `waits_on`: new. For "is this a crossover" it uses the test `waits_for_stations` uses today (`path_crossover` in wasm/turns.rs), moved to a `Network` method beside `stub_crossover` in stubturn.rs so there is one.
- net/cycle.rs `Pass::search`: where a step's `past` is joined to its label's, also ask `waits_on` for the entry stepped onto. That one spot sees moves, turns, stubs, shunts and candidate crossovers alike. A stop at an unbuilt platform is marked there too (`stop_point_as` with built only), asked only where `has_blueprint_platforms`.
- net/cycle.rs `cycle_past`: the station half for every view but `AsBuilt`; plus `waits_on` over both runs.
- net/steps.rs `train_steps`, stubturn.rs `stub_steps`: marks that apply "in Planned" apply in every view but `AsBuilt`. The reach tool ignores marks, so it is unchanged.

**Crossovers for running lines (wasm/turns.rs)**
- One function for "the trip this line takes once the blueprint stations are built" (`Waiting` for a running line, `Planned` else). `planned_cycle_ok` and `waits_for_stations` both read it.
- `lay_line`, `write_cycle_runs` and `terminal_scissors` take the view. Every caller passes `Planned` except `relay_broken`.
- `relay_broken`: each line comes with whether it was running **before** the edit. It can't ask `line_constructed` itself: once the line's crossover is dropped, the answer is no. `relay_station_ops` notes it before its sketch; `lengthen_op` and T-7329's Construct note it where they read `crossover_users`.

**Readers that must keep today's answer**
- world/impact.rs, `Why::Bridged` and `Frozen::capture`'s `cycle_s`: a crossover or track the player draws moves a running line that gains 1 s or more, at the draw. Keep it: ask `Planned`, and for a running line compare seconds alone. Otherwise the line would never take the drawn crossover, not even after Construct. Section 10's second task fixes that properly.
- wasm/detour.rs `check_detour_offer`: ask `Planned`, both times. It compares trips over crossovers it has just sketched in blueprint, and its commit asks `Planned`.

**Docs:** docs/track-and-service.md, the "Reversing partway" lines that name `View`: what each view ranks last. docs/track-rules.md: R33's code and check columns.

## 5. Readers, from a search (master 1897a4acc)
**Route again with the line's own view; get the built-first ranking, no edit:** world/impact.rs:319 (`rederive_ops`), :236 (test check); runs.rs:1091 (`resplit_routed`); passing.rs:229 (`outer_plat_ops`, which Construct uses); world/load.rs:120, :176, :332, :353, :400, :967; wasm/saves.rs:84, :143; wasm/route_search.rs:126 (`turn_offers`).
**Name a view, answer can't change:** service/build.rs:507 and wasm/mend.rs:189 (no search); wasm/gap.rs:925 (whether a route exists, not which); wasm/route_search.rs:23, :30 (price of a given path); wasm/reach.rs:40 (ignores marks); net/turn_end.rs:415, net/xo_room.rs:303, :344, shunt.rs:297, :319, :351, stubturn.rs:264, wasm/turns.rs:1030 (test for `AsBuilt` only, so `Waiting` reads as `Planned`).
**Edited:** world/impact.rs:58 (`cycle_s`), :328-331 (`Bridged`); wasm/detour.rs:94, :112; net/steps.rs:86, :103; stubturn.rs:565; net/cycle.rs:1507.
**`cycle_rank`:** runs.rs:1093, :1097; wasm/order_table.rs:515; world/impact.rs:328. **`stub_steps`:** net/steps.rs:78; wasm/order_table.rs:88, :199.
**`lay_line`:** wasm/crossovers.rs:1189, :1761; wasm/mend.rs:314; wasm/turns.rs:680, :733. **`write_cycle_runs`:** wasm/crossovers.rs:1390; wasm/saves.rs:315; wasm/turns.rs:682, :704, :709. **`terminal_scissors`:** wasm/turns.rs:699, :707, :723.
**`relay_broken`:** wasm/stations.rs:1527, wasm/turns.rs:777, and T-7329's Construct. **`relay_station_ops`:** wasm/stations.rs:1471. **`planned_cycle_ok`:** wasm/turns.rs:728, :772.
**`waits_for`, `waits_for_stations`:** wasm/crossovers.rs:1264, :1378; wasm/edits.rs:725; wasm/links.rs:306 (Construct and its quote), :865; wasm/turns.rs:261 (`crossover_users`). No edit; all get the new trip.

## Deletes
- `planned_cycle_ok`'s and `waits_for_stations`' own two `Planned` searches (one function instead).
- `path_crossover` as a private copy in wasm/turns.rs (moved).
- No old path is kept beside the new one, and no save changes.

## What the player will see
A running line keeps running when you construct a station or another line on its track, even with a quicker route drawn in blueprint nearby. It goes the quickest way over built track, including what you just constructed. The drawn route stays in blueprint and isn't charged, unless the line needs a crossover there to turn. If a station you place will take away a line's turn, the game lays the blueprint crossover even with a bypass drawn, and the price of Construct includes it. Deleting track works the same way: a running line takes a built way around first. If only a blueprint way is left, the line moves there and waits, as now. No new text.
Changelog (track, `--fix`): "Constructing a station no longer sends a running line onto blueprint track when it can still run on built track".

## Not asked for
1. **A warning before Construct stops a line.** Constructing a station can still stop a running line when no built route and no room for a crossover are left. Should the game name those lines before the click, as it does before deleting track? Not in this build.

## 6. Edit time and derived state
- **No new pass over lines.** Construct and its quote route the same lines as today, one search each: lines whose route broke, and lines on the pieces of stations being built (`waits_for_stations`, which returns before searching unless the line turns past such a station).
- The new test costs one lookup of a piece's built flag per step; whether it is a crossover is asked only for unbuilt ones.
- A search is usually shorter, since blueprint track is looked at only when built track gives no route. When none does, all the built track that can be reached is searched first. T-7319's ranking already does that for planned lines.
- **Derived state: none.**

## 7. Tests (wasm/tram_tests.rs)
Copy the setup of `t7319_construct_station_alone_builds_waited_crossover`. For the bypass, give the built double a dogleg between Mid and Second and draw a blueprint double straight across it. Each must fail on master first, except where noted.
- **Construct Mid alone, bypass drawn before Mid, and again with it drawn after:** one crossover waits near First; the quote equals the charge and leaves the bypass out; after it the line runs, its path is all built, the bypass is still blueprint.
- **The same through constructing another line that stops at Mid, and through Construct all with the bypass switched off.** With it left on, the line runs and may use it (passes before and after).
- **A drawn crossover elsewhere:** a quicker blueprint crossover the player drew at Second's end stays unbuilt and uncharged when Mid is constructed.
- **T-7329's case:** a blueprint station lengthened over the built crossover a running line turns on, bypass drawn. Construct moves the crossover and the line runs on the new one.
- **A platform still in blueprint** on another track of Second, reached quicker: the line keeps to a built platform.
- **Only a blueprint way left:** no room for a crossover, bypass closes the trip: the line waits on it, and constructing the line starts it (passes before and after).
- **Kept as today** (pass before and after): a running line moves onto a drawn crossover that saves it a second; one turning past an unbuilt station stays when the drawn crossover is slower.
- **No extra work:** with `scans`, Construct of a station on track no line uses does no route search.

**Riskiest:** `Bridged` and the detour offer, which relied on `AsBuilt` ranking nothing. **Stop rule:** no existing test's expected result changes, and no held save's route changes. If one does, report the test or save, what it expected and what it got.

## 8. Done command and files
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, `agent_cargo.py wasm`, `node trainworld/checks/held-saves.mjs` (load routes lines through `AsBuilt`), `npm run check --prefix trainworld/app`, `node trainworld/checks/gates.mjs --change fix`. One game run: Mid constructed beside a drawn bypass, with a screenshot. No benchmark.
- trainworld/sim/src/track/net.rs#View
- trainworld/sim/src/track/net/cycle.rs#waits_on#search#cycle_past
- trainworld/sim/src/track/net/steps.rs#train_steps
- trainworld/sim/src/track/stubturn.rs#stub_steps#stub_crossover
- trainworld/sim/src/track/wasm/turns.rs#path_crossover#terminal_scissors#try_turns#lay_line#write_cycle_runs#relay_broken#relay_station_ops#planned_cycle_ok#waits_for_stations
- trainworld/sim/src/track/world/impact.rs#capture#rederive_ops
- trainworld/sim/src/track/wasm/detour.rs#check_detour_offer
- trainworld/sim/src/track/wasm/stations.rs#lengthen_op#clear_crossovers
- trainworld/sim/src/track/wasm/links.rs#construct_batch
- one argument each: trainworld/sim/src/track/wasm/crossovers.rs, trainworld/sim/src/track/wasm/mend.rs, trainworld/sim/src/track/wasm/saves.rs
- trainworld/sim/src/track/wasm/tram_tests.rs, trainworld/docs/track-rules.md, trainworld/docs/track-and-service.md

## 9. What waits on which landing
| Landing | Relation |
|---|---|
| **T-7329** | **Must land first.** This relies on its `clear_crossovers` (where the running flag is noted) and its `relay_broken` call in `construct_batch`. Built the other way round, its Construct would bring the fault back. |
| T-7326 | Should land first, only to avoid a rebase: it edits net/cycle.rs (`mirror_of`), stubturn.rs (`stub_for_walk`) and call signatures in wasm/turns.rs. Nothing here needs its code. Its `built_only` stays `AsBuilt`. |
| T-7227 | Either order, not at the same time: both edit wasm/turns.rs. |

## 10. Tasks to file
1. **An end with no room for a crossover leaves the other end's crossover waiting** [P3] {L:track-rework} {after:T-7334}
   - Why it is separate: `past` is one yes or no for a whole trip. This needs turns past unbuilt stations counted one by one, and today's marks sit on each move of a turn, not on the turn. That changes `RouteCost`, the search and `HopTable`, about 75 min, for a rare case.
   - Context: from T-7319's fourth review, item 4: with blueprint stations near both ends of a running line and no room for a crossover at one end, the one laid for the other end isn't kept. Constructing the station there stops the line, though its crossover fitted.
   - Goal: constructing a station keeps a running line running wherever the crossover at that end fits, whatever the other end has room for.
2. **Drawing a crossover leaves a running line alone until Construct** [P2] {L:track-rework} {after:T-7227}
   - Context: by reading only: a blueprint crossover (or added track) that saves a running line a second moves the line onto it at the draw, so it stops until Construct. T-7227's plan noted it too.
   - Goal: a running line keeps running when a crossover is drawn on its track, and takes it once it is constructed. (Removes this plan's `Bridged` exception.)

## 11. Estimate
**About 85 minutes, Gemini Neon** (75-100): ranking and views 20, wasm/turns.rs 20, `Bridged` and detour 10, tests 25, full suite and held saves 10. About +100/-50 in code, 180 lines of tests. Nearest: T-7002 (+110/-26, 60 min). The task said about 60; the extra is the crossover question before Construct, without which the line still stops.

VERDICT: simplest

# T-7352 plan: stop edits keep a running line on built track

Written 12-21 by a read-only planner against master fe9aec8d1. Nothing was built, run or measured: faults are read from the code, minutes are estimates.
Paths in the text are under `trainworld/sim/src/track/`.

**At the top**
- **Track rules: 0 rows added, removed or reworded.** R33 and R56 already say it; only R33's code and check columns change.
- No goal gets less true, nothing new is refused, nothing new is saved.
- **Split in two.** This landing covers stops, waypoints and one-way settings. Switching the driving side goes through the load code, not the stop edit code, so it is a follow-up of about 35 minutes (section 10).
- **One side effect needs Anita's answer** ("Not asked for"): a line made a moment ago on built track counts as running, so later clicks keep it on built track too.

## 1. What is wrong today
Every stop edit searches as `View::Planned`, where drawn track is as good as built. Beside a quicker blueprint bypass, any edit to a running line's stops moves it onto the bypass and it stops until Construct. T-7334 fixed this for Construct and for deleting track, stations and platforms, not for edits to the line itself.

## 2. Simplest model
**Invariant: a line that was running when the edit began is routed on built track if any built way serves its stops. The only unbuilt track that counts as built for it is its own crossovers: those it already runs over, and those this edit lays for it.**

**The rule shared with T-7339: a running line's search puts unbuilt track last, and `Network::waits_on` is the one place that decides which crossovers are excused.** T-7339 excuses every crossover, because it asks which one is needed. This task excuses the line's own.

**Why the line's own crossovers count:** the game lays a crossover in blueprint during a stop edit and builds it when the player leaves Edit stops (`finalize_line_crossovers`). If it were a last choice, the line would never use the crossover just laid for it, and extending a line would stop laying useful ones. For the same reason "was running" also holds for a line waiting only on such crossovers: after one click lays a crossover the line isn't fully built, and without this the next click would put it on the bypass.

**When it applies:** the line was running (as above), and everything the player set on the edited line is built: its stops' stations, picked platforms, and the track under its waypoints. Otherwise no built way exists, the line waits for Construct anyway (R56), and today's search stays as it is. This also keeps `t7319_new_and_edited_lines_lay_crossover_with_blueprint_station`, where a running line gains a blueprint stop.

**Why nothing simpler works**
- **`View::of_built` at every call:** crossovers laid in the edit become a last choice (above).
- **Counting every blueprint crossover as built (T-7339's `Waiting`):** a crossover the player drew and hasn't constructed would still take the line and stop it. Leaving Edit stops builds only the game's own.
- **Working out "was running" where the line is laid:** by then the edited line is already on the sketch, often with no path, so the answer is no. It has to be read once, before the edit.

## 3. What changes
**One fact, read once: `EditFrom`** (new, net/cycle.rs), made by `Network::edit_from(line)` before anything is sketched: whether the line was running, and its own unbuilt crossovers. A new line gives "not running".
- net/paths.rs: `line_constructed_with` and `back_built` share their test with `edit_from` through one function that can excuse crossovers, so there is still one definition of "constructed".

**One constructor for stop edits: `CycleInput::edit(net, line, data, from)`** (new). It checks that what the player set is built and picks the view: `AsBuilt` with the line's own crossovers excused, or `Planned`.
- `CycleInput` and `CycleRuns` carry the excused crossovers. `waits_on` and `StepRules` read them. The list is looked at only for entries already found unbuilt.

**Laying: `Laid` (wasm/turns.rs) holds the `EditFrom`** beside its list of crossovers laid so far (`singles`), which are excused too. `existing_cycle`, `lay_input`, `write_cycle_runs` and `terminal_scissors` already receive `Laid`, so no signature grows beyond the view T-7339 adds.

**Callers that move from `Planned` to the new constructor**
- wasm/platforms.rs: `route_on_track`, `price_slots` (reads `EditFrom` once for all slots), the removal branch of `commit_order`. `commit_line_in` reads it before `pre_ops` is sketched and passes it down.
- wasm/crossovers.rs: `cycle_on_track`, `run_line_turnbacks_core`, `build_pending_line`, `plan_crossovers_for_edit_inner`, `apply_offer_inner`.
- wasm/vias.rs `route_via_cand` and the proposing half of `via_slot`; wasm/lines.rs `close_way`, `edited_stops_in`; wasm/route_search.rs `close_offer` (the offer must match its commit, R36).
- wasm/order_table.rs `quickest_runs` and `HopTable`: the choice of view joins the table's key, and its steps are marked by `waits_on`. Without that, stop order would be ranked on track the line won't use.

**Kept as today**
- `turn_end`, marked by `keep_kind`: the player clicked that loop, and a clicked track comes first. `turn_offers` stays `Quickest` (T-7334).
- `check_detour_offer`'s own searches stay `Quickest` (T-7334). Accepting the offer goes through `build_pending_line`, so the line then stays on built track.
- wasm/mend.rs `cycle_line` (a test fixture) and wasm/saves.rs (load repairs).

**A crossover that must wait for a station:** with `AsBuilt`, a new end whose turn passes an unbuilt station keeps its built turn, which is right for a running line. Constructing that station later needs a crossover waiting there. So after `lay_line`, `run_line_turnbacks_core` applies the test `relay_station_ops` uses (rests on an unbuilt station, and has no other way) and calls `relay_broken` for the line as a running one. Same function, no new laying code.

## 4. Readers, from a search (master)
**`View::Planned` in stop edits, moved:** wasm/crossovers.rs:1150, :1204, :1585, :1651, :1683; wasm/lines.rs:42, :46, :1559; wasm/order_table.rs:88, :199, :513; wasm/platforms.rs:704, :718, :931, :952, :960, :986, :1197; wasm/route_search.rs:68; wasm/vias.rs:208, :344; wasm/turns.rs:637, :639, :668, :701 (the view argument T-7339 adds).
**`View::Planned`, not moved:** wasm/turns.rs:806 (`line_cycle_closes`, only whether a route exists); wasm/turns.rs:479, :663, :948, :988, :1024, :1031 and wasm/crossovers.rs:325, :771 (where a crossover fits, or which scissors are there); wasm/mend.rs:307 (test fixture).
**`waits_on`:** net/cycle.rs:912, :991, :1053, :1057, :1563; net/steps.rs:58, :65, :73, :86, :99. **`StepRules` made at:** net/cycle.rs:875; wasm/reach.rs:35.
**`CycleRuns` made at:** net/cycle.rs:168, :1296, :1320 (copies at :1237, :1353, :1486), and in net/cycle_tests.rs, wasm/balloon_tests.rs, wasm/cycle_price_tests.rs, wasm/order_table_tests.rs, wasm/stubturn_tests.rs, wasm/tram_tests.rs (one empty field each).
**`choose_runs*`:** wasm/lines.rs:1157, :1158, :1219; wasm/order_table.rs:490, :498; wasm/platforms.rs:1550, :1658, :1671. **`edited_stops*`:** wasm/lines.rs:62, :95, :1109, :1691; wasm/platforms.rs:641. **`close_way`:** wasm/lines.rs:69, :101; wasm/route_search.rs:113. **`build_pending_line`:** wasm/crossovers.rs:1688, :1782; wasm/detour.rs:108.
**After the commit nothing routes the line again:** `rederive_ops` only settles an edited line's stops (`Why::Edited`, world/impact.rs).
**Stop memos** (`stop_memo.pick`, `.outcome`): the answer depends only on the network and the edit, as now, so their keys don't change.

## Deletes
- The hard-coded `Planned` in every function listed as moved. No second route path is kept for running lines.
- Saves hold nothing that changes, so nothing is converted.

## What the player will see
Adding, removing or reordering stops on a running line, moving a waypoint or making a stop one-way no longer moves the line onto track that is only drawn, as long as built track serves its stops. The line keeps running and the drawn track stays blueprint. The hover before the click shows the same route the click gives. If a new stop, picked platform or waypoint is itself in blueprint, the line waits for Construct as now. The game still lays and charges its own crossovers when leaving Edit stops, and may lay one where before it would have used the drawn track. No new text.
Changelog (track, `--fix`): "Editing a running line's stops no longer moves it onto blueprint track when built track serves its stops".

## Not asked for
1. **Lines you are still making.** A new line whose first two stops are on built track runs at once, so the game can't tell it from an old one. After this, later clicks keep it on built track even beside quicker track you have drawn. To use the drawn track, construct it first or put a waypoint on it. Is that right for a line you are still making, or should it follow the drawn track until you leave Edit stops? I'd keep it simple: running is running. The other answer needs the game to remember which lines were made in this visit to Edit stops, about 20 minutes more.

## 5. Tests
In wasm/tram_tests.rs, from the scene of `t7334_construct_keeps_running_line_on_built_route_over_quicker_blueprint_bypass`, which works: First and Second, a slower built arc at y = 260 and a quicker blueprint bypass at y = 80 between two real nodes. Leave out the straight middle piece, and add Third at about x = 2200 with a built crossover before it. In each, first assert that `Quickest` takes the bypass. Each fails on master unless noted.
1. Add Third, remove it, and move it to another place in the order: after each edit the line runs, its path is all built, the bypass is unbuilt.
2. A waypoint on the built end piece, and a one-way stop at a middle station: the same.
3. The hover's answer equals the click's for 1 and 2.
4. **Two clicks in one visit:** automatic crossovers on, no crossover before Third. Adding Third lays one; the next stop edit still stays off the bypass; `finalize_line_crossovers` builds the crossover and the line runs.
5. **A drawn blueprint crossover** quicker than the line's own turn, by less than the 1 s that would move it when drawn: a stop edit leaves the line on its own turn.
6. **New end past an unbuilt station:** the line keeps running, one crossover waits, and constructing the station keeps it running.
7. A waypoint on the bypass, and a blueprint station added as a stop: the same as on master (passes before and after).
8. A new line made beside the bypass takes it (passes before and after).

All `t7319_*`, `t7334_*`, `t6342_*` and `t5685_*` tests pass unchanged.

## 6. Edit time and derived state
- `edit_from` reads one line's stored path once per edit or preview, and once for all slots in `price_slots`, not once per slot.
- Where no built way exists, the search visits all the built track it can reach before unbuilt track. The check on what the player set avoids that in the common case, a stop on new blueprint track. At its limit the search falls back as T-7334 made it.
- No whole-world pass, no cache skipped. `HopTable` is rebuilt when a line stops or starts counting as running, which only an edit changes.
- **Derived state: none.** `EditFrom` lives for one edit.

## 7. Production files
- trainworld/sim/src/track/net/cycle.rs#EditFrom#CycleInput#CycleRuns#waits_on#cycle_past#plain_cycle (`EditFrom` and `CycleInput::edit` are new)
- trainworld/sim/src/track/net/steps.rs#StepRules#train_steps
- trainworld/sim/src/track/net/paths.rs#edit_from#line_constructed_with#back_built (`edit_from` is new)
- trainworld/sim/src/track/wasm/turns.rs#Laid#existing_cycle#lay_input#write_cycle_runs#terminal_scissors#lay_line
- trainworld/sim/src/track/wasm/platforms.rs#route_on_track#route_on_track_fresh#route_existing#price_slots#commit_line_in#commit_order#commit_order_body#plan_removal_ops
- trainworld/sim/src/track/wasm/crossovers.rs#cycle_on_track#run_line_turnbacks_core#build_pending_line#plan_crossovers_for_edit_inner#apply_offer_inner
- trainworld/sim/src/track/wasm/vias.rs#route_via_cand#via_slot
- trainworld/sim/src/track/wasm/lines.rs#close_way#edited_stops_in
- trainworld/sim/src/track/wasm/order_table.rs#HopTable#quickest_runs
- trainworld/sim/src/track/wasm/route_search.rs#close_offer
- trainworld/sim/src/track/wasm/reach.rs (one empty field)
- trainworld/sim/src/track/wasm/tram_tests.rs#* (new tests), and one empty field in the test files named in section 4
- trainworld/docs/track-rules.md (R33's code and check columns)
- trainworld/docs/track-and-service.md (the stop edit text that names the view)

## 8. Done command, stop rules, estimate
    venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full
    venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm
    node trainworld/checks/held-saves.mjs --landing --new trainworld/app/src/wasm/track
    npm run check --prefix trainworld/app
    node trainworld/checks/gates.mjs --change fix

Then one game run with a screenshot: add a stop to a running line beside a drawn bypass. No benchmark.
**Stop and report** if an existing test's expected result changes (likeliest: a test that edits a running line beside blueprint track; say what it expected and got), or if a held route changes.
**About 90 min**, Gemini Neon: the fact, constructor and `waits_on` 25, callers 25, tests 30, suite 10. That is over the task's 60 because the line's own crossovers must count as built and "was running" must be read before the sketch.

## 9. What it waits for
- **T-7339, required.** It makes `lay_line`, `write_cycle_runs`, `terminal_scissors` and `relay_broken` take a view, and `relay_broken` know a running line. Not one landing with it: together about 180 minutes.
- **T-7227, through T-7339.** It rewrites `lay_input` in wasm/turns.rs and `line_plan_info` in wasm/lines.rs; this plan edits `lay_input` but not `line_plan_info`. Nothing else is needed from it. Once drawn crossovers leave their host unsplit, the excused list still works, since it names the crossover, not the host.
- **T-7360:** no shared code in this landing, only docs/track-rules.md and docs/track-and-service.md. The follow-up below shares world/load.rs `reload_with` with it.
- **T-7337** (drawing a crossover moves a running line): either order. Test 5 holds with or without it.

## 10. Follow-up to file
**Switching the driving side keeps running lines on built track** [P3] {L:track-rework} {after:T-7360}, about 35 min, Neon.
- Context: from this plan, by reading. Switching the driving side clears every line's return and routes it again through the load code, which picks the quickest way over any track. A running line beside a quicker blueprint bypass can come back on it and stop, and the switch can't be undone.
- Goal: switching the driving side never moves a running line onto track that isn't built while a built way exists.
- How: `reload_with`, `settle_net`, `settle_lines` and `drop_no_track_stops` (world/load.rs) are told how to pick a line's view. Loading a save passes today's choice; `flip_right_hand` passes `of_built` from a list of running lines read **before** it clears the returns, since a line with no return already counts as not constructed. Its own last loop uses the same list. `held-saves.mjs` must show no change.

VERDICT: simplest

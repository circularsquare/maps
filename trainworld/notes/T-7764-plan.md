# T-7764 plan: a line only borrows a neighboring platform its trains already pass

Read on master b538aca99, 12-25. One landing. The game runs behind it are in `artifacts/trainworld/scratch/t7764/` (`proof-*.txt`, `cause.mjs`,
`mates-*.txt`), on master's built WASM.

## At the top
- **No line on the two player saves changes** (typical: 44 open two-way lines, 533 middle stops; big: 320 lines, 5,404 middle stops). No
  decision for Anita comes from them.
- **On two shared networks, both 0.4 saves, 8 stops on 6 lines come out differently when the save is converted**: Hong Kong 610;
  St Petersburg trams 14, 16, 28, 29, 33. Today the conversion sends those trains round to stop both ways. After this, the trains
  going the other way pass the stop, or use a platform they already pass. A save already written by a current build keeps its
  lines as they are until the player edits the line's stops.
- **This is what the spec already says.** `docs/track-and-service.md`, "Per-direction stops and smart allocation": the other way takes "the
  nearest station of the stop's complex whose platform its trains pass on their own track". The code doesn't check the passing.
- No goal is made less true, and there is no new refusal or rollback.

## The cause (run)
A stop whose platform serves one way gets a stand-in for the other way: `autofill_in` (`pick_alt`) takes the nearest station of the complex
that faces the right way, wherever it is. If it is on a street the line never uses, the route has to go somewhere to make the stop. A
stand-in also counts as served at the listed station itself (`Stand::matches_node`), so the quickest answer is often to run on, turn round
and come back to the listed station the other way. `settle_auto` then writes that down, and the stop reads as served both ways at one platform.

Test: in memory, set the stop's station apart from its neighbors, take the stop off the line and put it back.

| Line, stop | Nearest stand-in, passed? | Out km now | Out km, no such stand-in | Then stops |
|---|---|---|---|---|
| Hong Kong 610, Leung Choi Lane | 79 m, no | 16.99 | 13.72 | out at Tai Hing (North), 83 m, which it passes; back here |
| tram 16, Lermontovskij prospekt | 104 m, no | 14.76 | 14.36 | back only |
| tram 28, 13-ya Krasnoarmeyskaya | 115 m, no | 18.36 | 18.01 | back only |
| tram 33, Kryukov canal | 120 m, no | 22.32 | 15.08 | back only |
| tram 14, Rizhskiy prospekt (tram 14's rows: one stop after the other) | 106 m, no | 24.64 | 18.62 | out only (back 17.64 to 16.63) |
| tram 14, Staro-Petergofskiy | 99 m, no | 18.62 | 17.39 | back only |

- Tram 29 has tram 16's stop: back 13.85 to 13.45, then out only. The 8th is tram 14's Klinicheskaya ulitsa, whose stand-in is
  really used but not passed: out 24.64 to 17.84, then back only (with the one stop changed).
- The other 4 stand-ins on the two networks are all passed already and stay.
- **T-7764.md was wrong on two points**: the cause is not a failed match against the route, and 610's stop is Leung Choi Lane, not
  Shek Pai (Shek Pai has platforms both ways). TASKS.md's context names Shek Pai too.

## The rule
**A run gets a new stand-in only at a platform its trains already pass on their way, or at another platform of the same station; otherwise
that run passes the stop.**

- "Already pass" is asked of the route found without the stop, which `autofill_in` has already searched (`PathHint::Search`).
- **Same station counts without passing**, since a four-track station with platforms on its inner tracks is one station to the
  player: the run may change pair to reach it (`t4909_tap_on_the_other_nodes_moves_the_forward_run`).
- A stand-in already stored stays, as today: it may be one the player asked for by shift-click (goal Track 6).
- "Unless another listed stop serves that way" is still judged over the whole complex, before the passing test.

Nothing simpler works: dropping stand-ins breaks one-way street pairs, which want one stop on both legs (T-3960). Making a stand-in
count only at its own node (`matches_node`) would send trains down the other street or leave the line with no route.

**Track rules: 0 added, 0 removed, R44 reworded** (30 words):
"An Auto stop whose station can't serve a run's direction uses the stand-in it had, else the nearest the run passes in its complex, unless a
listed stop serves it."

## What changes
1. `runs.rs` `autofill_in`, `pick_alt`: the new-stand-in branch also asks whether run `r` passes the member. One small helper beside
   `stand_at` answers it with `stand_at` itself (R24's owner: right track, right side) over that run's path; `station_of` equal also passes.
2. `runs.rs` `PathHint::Run0` carries both runs' paths, as run 1's stand-ins need run 1's route:
   - `resplit` takes both paths; `resplit_routed` passes `base` and `cy_runs` whole.
   - `impact.rs`: the stale check (`resplit`) and the refill of empty runs pass the return they have (`back_path`, `runs[1]`).
   - `onetrack.rs` passes `back_path`.
   - No return known (`seed_empty_lap1`; `load.rs` filling an old save's return; the test helper `cycle_line`): `autofill_in` searches for one
     with the lists `Search` uses, only when some stop needs a stand-in. The saved way out is kept as it is.
3. `stop_places.rs` `new_ways`: its floor assumes a one-way street's stop always uses the partner. That is no longer certain, so a floor
   could rule out the winning place. It gives "here one way, the other may pass", both ways round.
4. `docs/track-rules.md` R44; `docs/track-and-service.md`, that same paragraph: add "or another platform of the same station" and that a
   stored stand-in stays.

`served_both_ways` (shift-click) keeps the nearest serving station, passed or not: there the player asked. `stop_ways` still offers every
platform of the complex, to pick by hand. Waypoints have no stand-ins, so nothing changes for them.

## Readers (grep, master)
Owner of the stand-in choice: `autofill_in`.
- `serving_members`: runs.rs:801 (owner), perdir.rs:135 (`serving_station`), perdir.rs:519 (`stop_ways`, choices), wasm/stop_places.rs:81 (`new_ways`,
  goes); test runs_tests.rs:756. `serving_station`: wasm/lines.rs:1529 (`served_both_ways`). `one_way_kept`: wasm/stop_places.rs:71
- `PathHint::Run0`: runs.rs:626, 729, 1134; wasm/mend.rs:346; wasm/onetrack.rs:235; world/impact.rs:432; world/load.rs:163; tests runs_tests.rs:440, 743, 768
- `resplit`: runs.rs:1153, 1180; world/impact.rs:298; tests runs_tests.rs:795, wasm/stand_in_tests.rs:115
- `resplit_routed`: world/impact.rs:392, 433; world/load.rs:9; test runs_tests.rs:624
- `seed_empty_lap1`: world/impact.rs:364; world/load.rs:177, 251; no signature change
- Callers with `PathHint::Search` need no edit: net/cycle.rs:217; net/edit.rs:487, 491; wasm/crossovers.rs:873; wasm/gap.rs:540; wasm/lines.rs:69, 100, 240, 818,
  1125, 1482, 1513, 1621; wasm/order_table.rs:584; wasm/platforms.rs:513, 644; wasm/stop_places.rs:97; world/load.rs:249. `Stops`: wasm/route_search.rs:117.

## Deletes
- `new_ways`' partner search (`beside`, `alone`, `partner`) and the parameters only it used.
- `PathHint::Run0` with one path. No second form stays.
- No save format change and no repair on load for lines a current build already wrote.

## What the player will see
- Trains no longer run past a one-platform stop, turn and come back for it. The stop shows as served one way (half dot), or both ways where
  the trains already pass a neighbor that serves the other way.
- A line already carrying the detour comes right at the next change to its stops.
- **Known limit**: if the way back would rather use a third track, that direction now passes the stop, where today it is pulled over to the
  neighbor. The player can click the neighbor to list it too.
- No in-game text changes. Changelog, one raw item: "Trains no longer take a detour to serve a stop that has a platform on the other track only."

## Edit time and derived state
- One walk along a route already in hand, only for a stop that needs a new stand-in. No new search on edits: every edit caller has both
  paths. Loading adds one search per old line whose return is missing and that has such a stop.
- The looser floor in `new_ways` can make hovering a stop on one-way track fill in more places. T-7724 got line 50 on the Boston save
  from 45 places to 1. Count it: `artifacts/trainworld/scratch/t7724/many.mjs connor 50:4991` with the tree's build against master's. If it does
  more work than master, report both counts and stop there for the orchestrator's call.
- `node trainworld/checks/edit-work.mjs <tree> --saves typical`: no more work than master in the same run.
- Derived state: none.

## Tests
Extend `runs_tests.rs` `an_auto_stop_stands_at_the_complex_station_serving_its_way` (R44's row, so no new test). Fixture: its own `double_line()`
scene with E on one track, both running sides. Build the linked neighbor M on a separate double track beside the line, joined to it
further along, so trains could reach it but don't pass it. Show:
1. With only M, E is in one run, and both runs are as long as the same line's without E. On master this fails: say what master gave.
2. With M nearer and W on the line further off, the return stands at W (the 610 case).
3. The same runs come from a new line, a click that adds E, and setting the whole list.
4. A stored stand-in at M stays after another stop is added.

If 1 doesn't fail on master within 2 tries, stop and report the shape needed.

Must stay as they are: `t3348_split_legs_stop_each_way_on_its_own_leg`, `t3348_one_track_pair_on_double_stops_both_ways`,
`t4909_tap_on_the_other_nodes_moves_the_forward_run`, `t5674_resplit_invariant_across_leg_flips`, `t5674_reload_resplits_and_routes_predating_line`,
`t7526_a_04_stop_on_one_way_track_stays_one_way`, `t7661_the_other_lap_closes_at_a_platform_it_can_stop_at`. If one changes, stop and report old and new.
**One may change**: `t7618_a_bound_drops_no_winner` says that on one-way legs only the winner and the line's ends are filled in. A place more
there is the looser floor; its runs and winner must not change. Report the count and wait for a yes.

Then one game run in the tree: `proof.mjs` in the t7764 folder with its WASM folder pointed at the tree's build, for `C22` `61:1527` and `S35`
`59:3263,60:3581,62:3828,64:3491`. Each line's first row (as converted on load) should already be without the detour. Master's figures are in the table above.

## Production files
- trainworld/sim/src/track/runs.rs#autofill_in#resplit#resplit_routed#seed_empty_lap1#PathHint and the pass helper (new)
- trainworld/sim/src/track/world/impact.rs (the two calls)
- trainworld/sim/src/track/world/load.rs (the old-return fill)
- trainworld/sim/src/track/wasm/onetrack.rs (one call)
- trainworld/sim/src/track/wasm/mend.rs#cycle_line
- trainworld/sim/src/track/wasm/stop_places.rs#new_ways
- trainworld/docs/track-rules.md (R44), trainworld/docs/track-and-service.md (one paragraph)
- Tests: runs_tests.rs, wasm/stand_in_tests.rs (call shape only)

Overlap: tree t7744 changes `floors` and `choose` in stop_places.rs, tree t7799 changes track-rules.md. Whichever lands second rebases.

## Done
`agent_cargo.py test --full`, `agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, the two counts and the game run above,
`node trainworld/checks/gates.mjs --change fix`.

## Estimate
About 90 minutes. The closest landing is T-7661 (98 lines added, 50 removed); this should be about that size. Builder: Neon. The one part
to watch is the return search for old saves.

## Not asked for
Nothing.

VERDICT: simplest

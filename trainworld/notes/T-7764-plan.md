# T-7764 plan: a line only borrows a neighboring platform its trains already pass

**Anita's calls, 12-25 about 10:13, in chat:** "yeah that makes sense. lets do the change. in a way that doesnt introduce any weird heavy checks as usual. / for fix on open: i guess so? is that a quick / harmless change?" So: (1) R44's new meaning and wording are yes. (2) Lines that already have the detour are put right on load, as step 3 has it: one extra route search for each such line and nothing for any other; if it turns out to cost more than that, stop and report. (3) No heavy checks: the new test walks only the path the line already has in hand. If the hover count on one-way track goes up, stop and report instead of adding a second way to skip places.

Read on master b538aca99, 12-25, and stop_places.rs in tree t7744, which lands first. One landing. The game runs behind it are in `artifacts/trainworld/scratch/t7764/` (`proof-*.txt`, `cause.mjs`,
`mates-*.txt`, `reload.mjs`: r1.txt, r2.txt, r1f.txt, r2f.txt), on master's built WASM.

## At the top
- **No line on the two player saves changes** (typical: 44 open two-way lines, 533 middle stops; big: 320 lines, 5,404 middle stops).
- **Other saves with the detour do change when loaded, with no edit by the player**, saves from current builds included: loading already
  re-splits lines whose stops serve one way (`settle_lines`, R44). On two shared networks that is 7 stops on 6 lines: Hong Kong 610;
  St Petersburg trams 14, 16, 28, 29, 33.
- **Ask Anita:** when a save is loaded, may a line that runs a detour to serve a one-platform stop both ways be put right, so trains one way no longer
  stop there? Example: St Petersburg tram 33 at the Kryukov canal. Its outward trains run 22.3 km and would run 15.1; they would pass
  that stop, and the nearest platform for their direction is 120 m away on another street. Trains back still stop. I'd say yes. If no: `resplit` leaves such a
  line alone (step 3's condition returns None), and it comes right when its stops are next edited.
- **R44's new wording waits for her yes** (the orchestrator is asking).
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
  really used but not passed: out 24.64 to 17.84, then back only (with the one stop changed). All three of tram 14's together: 16.61 out, 16.63 back.
- **Deciding again from the saved detour can make a line worse.** 610's way back passes the platform and its way out makes the detour. Re-split
  from the stored path with no usable stand-in, it kept the 16.99 km way out and the way back lost the stop. Split from a fresh route without
  the stop, all 6 lines came out right and stayed so through two saves and loads. Hence step 3.
- The other 4 stand-ins on the two networks are all passed already and stay.
- **T-7764.md was wrong on two points**: the cause is not a failed match against the route, and 610's stop is Leung Choi Lane, not
  Shek Pai (Shek Pai has platforms both ways). TASKS.md's context names Shek Pai too.

## The rule
**A run gets a new stand-in only at a platform its trains already pass on their way, or at another platform of the same station; otherwise
that run passes the stop.**

- "Already pass" is asked of the route found without the stop, which `autofill_in` has already searched (`PathHint::Search`).
- **Same station counts without passing**, since a four-track station with platforms on its inner tracks is one station to the
  player: the run may change pair to reach it (`t4909_tap_on_the_other_nodes_moves_the_forward_run`).
- A stand-in already stored stays, as today: it may be one the player asked for by shift-click (goal Track 6). So a saved tram 14 keeps
  Klinicheskaya ulitsa's (about 0.8 km) until that stop is taken off and put on.
- "Unless another listed stop serves that way" is still judged over the whole complex, before the passing test.

Nothing simpler works: dropping stand-ins breaks one-way street pairs, which want one stop on both legs (T-3960). Making a stand-in
count only at its own node (`matches_node`) would send trains down the other street or leave the line with no route.

**Track rules: 0 added, 0 removed, R44 reworded** (30 words):
"An Auto stop whose station can't serve a run's direction uses the stand-in it had, else the nearest the run passes in its complex, unless a
listed stop serves it."

## What changes
1. `runs.rs` `autofill_in`, `pick_alt`: the new-stand-in branch also asks whether run `r` passes the member. One small helper beside
   `stand_at` answers it with `stand_at` itself (R24's owner: right track, right side) over that run's path; `station_of` equal also passes.
2. `runs.rs` `PathHint::Run0` carries run 0's path and either run 1's path or the view to search it in, as run 1's stand-ins need run 1's route:
   - `resplit` takes both paths; `resplit_routed` passes `base` and `cy_runs` whole.
   - `impact.rs`: the stale check (`resplit`) and the refill of empty runs pass the return they have (`back_path`, `runs[1]`).
   - `onetrack.rs` passes `back_path`.
   - No return known (`load.rs` filling an old save's return; the test helper `cycle_line`): `autofill_in` searches for one with the lists `Search`
     uses, only when some stop needs a stand-in. `load.rs` gives the line's own `view` (`View::of_built`), so a built line's return is not
     looked for on blueprint track. The saved way out is kept as it is.
3. `runs.rs` `resplit`: a line where a stop between the ends serves one way (`way_limited`) yet both runs stand at its own node is split with
   `PathHint::Search(view)`, not from its stored path, which has the detour in it. `resplit_routed`'s checks stay: it must route and be no slower.
4. `runs.rs` `seed_empty_lap1`: its `!d.exact` branch goes, in this landing, as it is a `Run0` call with no return. It can't be reached: `impact.rs`
   calls it only for a loop, and `load.rs` only for a loop or an exact line (both read on master). Its `cx` parameter goes too.
5. `stop_places.rs` `new_ways`: its floor assumes a one-way street's stop always uses the partner. That is no longer certain, so a floor
   could rule out the winning place. It gives "here one way, the other may pass", both ways round.
6. `docs/track-rules.md` R44; `docs/track-and-service.md`, that same paragraph: add "or another platform of the same station", that a
   stored stand-in stays, and step 3.

`served_both_ways` (shift-click) keeps the nearest serving station, passed or not: there the player asked. `stop_ways` still offers every
platform of the complex, to pick by hand. Waypoints have no stand-ins, so nothing changes for them.

## Readers (grep, master)
Owner of the stand-in choice: `autofill_in`.
- `serving_members`: runs.rs:801 (owner), perdir.rs:135 (`serving_station`), perdir.rs:519 (`stop_ways`, choices), wasm/stop_places.rs:81 (`new_ways`,
  goes); test runs_tests.rs:756. `serving_station`: wasm/lines.rs:1529 (`served_both_ways`). `one_way_kept`: wasm/stop_places.rs:71
- `PathHint::Run0`: runs.rs:626, 729, 1134; wasm/mend.rs:346; wasm/onetrack.rs:235; world/impact.rs:432; world/load.rs:163; tests runs_tests.rs:440, 743, 768, wasm/balloon_tests.rs:270
  (it has `cy.runs[1]` in hand)
- `resplit`: runs.rs:1153, 1180; world/impact.rs:298; tests runs_tests.rs:795, wasm/stand_in_tests.rs:115
- `resplit_routed`: world/impact.rs:392, 433; world/load.rs:9; test runs_tests.rs:624
- `seed_empty_lap1`: world/impact.rs:364; world/load.rs:177, 251 (all three drop `cx`)
- Callers with `PathHint::Search` need no edit: net/cycle.rs:217; net/edit.rs:487, 491; wasm/crossovers.rs:873; wasm/gap.rs:540; wasm/lines.rs:69, 100, 240, 818,
  1125, 1482, 1513, 1621; wasm/order_table.rs:584; wasm/platforms.rs:513, 644; wasm/stop_places.rs:97; world/load.rs:249. `Stops`: wasm/route_search.rs:117.

## Deletes
- `new_ways`' partner search (`beside`, `alone`, `partner`) and the parameters only it used.
- `PathHint::Run0` with one path. No second form stays.
- `seed_empty_lap1`'s `!d.exact` branch and its `cx` parameter.
- No save format change. Saved detours are put right by the re-split loading already does.

## What the player will see
- Trains no longer run past a one-platform stop, turn and come back for it. The stop shows as served one way (half dot), or both ways where
  the trains already pass a neighbor that serves the other way.
- A line already carrying the detour comes right when its save is loaded (if she says yes), or at the next change to its stops.
- **Known limit**: if the way back would rather use a third track, that direction now passes the stop, where today it is pulled over to the
  neighbor. The player can click the neighbor to list it too.
- No in-game text changes. Changelog, one raw item: "Trains no longer take a detour to serve a stop that has a platform on the other track only."

## Edit time and derived state
- One walk along a route already in hand, only for a stop that needs a new stand-in. Step 3 adds a search on an edit only for a touched line
  still served both ways at a one-way stop, which the player saves have none of. Loading adds one search per such line, and per old
  line whose return is missing and that has a stop needing a stand-in.
- The looser floor in `new_ways` can make hovering a stop on one-way track fill in more places. T-7724 got line 50 on the Boston save
  from 45 places to 1. The worker writes its own count, `C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7764/hover-count.mjs`, against the
  WASM interface, the way `scratch/t7744/loop-hover.mjs` does it: hover (`click_path`) station 4991 for line 50 on
  `C:/Users/anita/projects/maps/artifacts/trainworld/feedback/discord/bug-reports/1585459668912832625-1-trainsworld-boston-day-1287.save`, in master's build and the tree's, printing instructions, `autofill_in` calls
  and whether the answers match. If the tree does more work than master, report both counts and stop there for the orchestrator's call.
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
5. A line saved with the detour (E in both runs) loads as in 1, whichever way the detour runs; the way that passes E's platform never loses E.

If 1 doesn't fail on master within 2 tries, stop and report the shape needed.

Must stay as they are: `t3348_split_legs_stop_each_way_on_its_own_leg`, `t3348_one_track_pair_on_double_stops_both_ways`,
`t4909_tap_on_the_other_nodes_moves_the_forward_run`, `t5674_resplit_invariant_across_leg_flips`, `t5674_reload_resplits_and_routes_predating_line`,
`t7526_a_04_stop_on_one_way_track_stays_one_way`, `t7661_the_other_lap_closes_at_a_platform_it_can_stop_at`. If one changes, stop and report old and new.
**One may change**: `t7618_a_bound_drops_no_winner` says that on one-way legs only the winner and the line's ends are filled in. A place more
there is the looser floor; its runs and winner must not change. Report the count and wait for a yes.

Then one game run in the tree, by full path (`proof.mjs` now takes the WASM folder as its last argument):
- `node C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7764/proof.mjs C22 C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7363/community/5j8mn3wn-r4.save 61:1527 <tree>/trainworld/app/src/wasm/track`
- `node C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7764/proof.mjs S35 C:/Users/anita/Downloads/trainsworld-saint-petersburg-day-5592.save 59:3263,60:3581,61:3263,62:3828,64:3491 <tree>/trainworld/app/src/wasm/track`

Each line's first row (as loaded) should already be without the detour; master's figures are in the table above. The conversion itself could only
be imitated, so a line that still has the detour as loaded, or serves its stop neither way, is a stop-and-report.

## Production files
- trainworld/sim/src/track/runs.rs#autofill_in#resplit#resplit_routed#seed_empty_lap1#PathHint and the pass helper (new)
- trainworld/sim/src/track/world/impact.rs (stale check, refill, `seed_empty_lap1` call)
- trainworld/sim/src/track/world/load.rs (the old-return fill; the two `seed_empty_lap1` calls)
- trainworld/sim/src/track/wasm/onetrack.rs (one call)
- trainworld/sim/src/track/wasm/mend.rs#cycle_line
- trainworld/sim/src/track/wasm/stop_places.rs#new_ways
- trainworld/docs/track-rules.md (R44), trainworld/docs/track-and-service.md (one paragraph)
- trainworld/sim/src/track/runs_tests.rs
- trainworld/sim/src/track/wasm/stand_in_tests.rs (call shape only)
- trainworld/sim/src/track/wasm/balloon_tests.rs (call shape only)

Order: T-7744 lands first. In its tree `new_ways` and every `Run0` call are as on master; only `floors` and `choose` differ. Tree t7799 changes
track-rules.md: whichever lands second rebases.

## Done
`agent_cargo.py test --full`, `agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, the two counts and the game run above,
`node trainworld/checks/gates.mjs --change fix`.

## Estimate
About 100 minutes. The closest landing is T-7661 (98 lines added, 50 removed); this should be about that size. Builder: Neon. The parts to
watch are step 3 and the return search for old saves.

## Not asked for
Nothing.

VERDICT: simplest

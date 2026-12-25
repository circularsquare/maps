# T-7764 plan: a line only borrows a neighboring platform its trains already pass

**Call made mid-build, 12-25 11:19 (orchestrator, to t7764):** The review found two holes in the plan, not in your work; both are settled in notes/T-7764-plan.md, section 'Round 2' (read it in the main tree's copy, it is on master). Build exactly that: loops pass their stored return path along, a both-ways shift-click is stored as a pick, the repair also covers lines with such a pick, and the two texts get the new wording. Review for reference: artifacts/trainworld/review/t7764-T-7764-code-written-20261225110654763607-opus.md. Extend the R44 test with the loop case and the pick case, no new test unless Round 2 names one. The loop stop rule is there too: a hover with the neighbor linked runs no more searches than unlinked. Changed expected results only where the plan approves them. Then rebase onto master, agent_cargo.py test --full, wasm, typecheck, the Boston hover count the plan asks for, gates, and report ready to land. Name in the report what a save opened from before this change looks like for a line with a both-ways stop.

**Call made mid-build, 12-25 12:04 (orchestrator, to t7764):** About t3348's Round 2 B scene: your three failures are its setup, not the fix, so stop tuning numbers in it. Let the running rerun finish. If it fails again: undo turnaround_s = 30, and make the later edit one that can't reorder the line (add a stop past bq at the end of the line, or change its train count, whichever goes through the same refill), so the test says only what it is for: a both-ways choice stays after another edit and after save and load. Before that run, write the order and the ways you expect after each step in your notes, and check them against a print of the line. If that run fails too, take the B part out, keep the rest, and report 'Code written' with what it showed. The existing asserts of t3348 stay untouched.

**Call made mid-build, 12-25 12:48 (orchestrator, answering t7764's question 1):** A for now: not C (a hover 13 times as heavy is out, Anita's own condition), and not B as written: a partner required for every place can drop a real winner at a place where the other run doesn't pass it. The floor has to know this per place, and the plan's author is writing that down now. Meanwhile: leave the code as it is, undo nothing, and write in notes/T-7764.md (1) for Boston 50:4991 which place and platforms master picks and which your tree picks, with the added time of each, and whether the new rule explains the difference, (2) the same for the failing case of t7618_a_bound_drops_no_winner: the winner and why 2, 3 and 4 are filled in. Then report 'Code written'; I resume you with the new floor. Question: "Hit both stop rules from the plan for new_ways looser floor: (1) Boston 50:4991 hover-count.mjs: master 8.324 G instructions (autofill_in=1, plain=0, rcs=5, floor=90) vs tree t7764 108.756 G (+1206.5%, autofill_in=23, plain=60, rcs=125, floor=90), DIFFERENT ANSWER. (2) agent_cargo.py test --full: 1425 passed, 1 failed: t7618_a_bound_drops_no_winner (one-way legs, right hand true: won 0, filled in [0, 2, 3, 4] instead of ends only). Both come from new_ways dropping the partner from [[at, partner], [partner, at]] to [[at, None], [None, at]]. Note: C22 and S35 proof.mjs both passed cleanly (all 6"

**Call made mid-build, 12-25 12:56 (orchestrator, to t7764):** Build Round 3 in notes/T-7764-plan.md (read the copy on master; it replaces step 5, and rounds 1 and 2 stay otherwise). Order matters: FIRST only the floor and the one function both new_ways and pick_alt call, then WASM and the hover counts on Boston 50:4991 and the three other stops the plan names (St Petersburg 60:3581 and 62:3828, Hong Kong 61:1527), against master in the same run. Any count over master's: stop there and report both numbers, before writing tests or docs. If all four are fine: the loop part, the two scenes in t7618, R44's two cases, the R44 wording, docs, then test --full, typecheck, gates, C22 and S35 proof, edit-work typical then big. One part of the rule is still with Anita (a stop neither run passes is filled both ways, as today); build it so, and say in the report that R44 waits for her word.

**Call made mid-build, 12-25 13:07 (orchestrator, to t7764):** Hold after the floor and the hover counts: Anita has just answered, and the rule changes (a clicked one-way station adds only that station's direction; no neighbor is taken on its own). Finish the count you are running, write the numbers in notes/T-7764.md, change nothing more, and report 'Code written'. A new part of the plan comes.

**Anita's calls, 12-25 about 10:13, in chat:** "yeah that makes sense. lets do the change. in a way that doesnt introduce any weird heavy checks as usual. / for fix on open: i guess so? is that a quick / harmless change?" So: (1) R44's new meaning and wording are yes. (2) Lines that already have the detour are put right on load, as step 3 has it: one extra route search for each such line and nothing for any other; if it turns out to cost more than that, stop and report. (3) No heavy checks: the new test walks only the path the line already has in hand. If the hover count on one-way track goes up, stop and report instead of adding a second way to skip places.

Read on master b538aca99, 12-25, and stop_places.rs in tree t7744, which lands first. One landing. The game runs behind it are in `artifacts/trainworld/scratch/t7764/` (`proof-*.txt`, `cause.mjs`,
`mates-*.txt`, `reload.mjs`: r1.txt, r2.txt, r1f.txt, r2f.txt), on master's built WASM.

## At the top
- **No line on the two player saves changes** (typical: 44 open two-way lines, 533 middle stops; big: 320 lines, 5,404 middle stops).
- **Other saves with the detour do change when loaded, with no edit by the player**, saves from current builds included: loading already
  re-splits lines whose stops serve one way (`settle_lines`, R44). On two shared networks that is 7 stops on 6 lines: Hong Kong 610;
  St Petersburg trams 14, 16, 28, 29, 33.
- **Anita said yes to both** (12-25): R44's new wording, and putting such lines right when a save is opened. Example: St Petersburg tram 33 at the
  Kryukov canal, whose outward trains go from 22.3 to 15.1 km and pass the stop.
- **This is what the spec already says.** `docs/track-and-service.md`, "Per-direction stops and smart allocation": the other way takes "the
  nearest station of the stop's complex whose platform its trains pass on their own track". The code doesn't check the passing.
- No goal is made less true, and there is no new refusal or rollback.

## Round 2: after the code review (builder: do these on the tree as it stands)
Both findings hold. Neither needs a new search on a hover, a new saved field or a save level.

**A. A loop's second lap (finding 1).** The line's stored return path is the way without the stop, so use that.
- `PathHint` gets one variant that shares `Search`'s arm and also carries that path: `d.back`'s path where `Network::path_runs` accepts it. The
  callers that change an existing line's stops give it: `slot_cand` (hover and click), `refill`, `set_stops_data` and `one_way_stop_in`'s `keep_in`.
- `autofill_in` reads it only when the new order is closed and only for run 1. It must not take the empty second path a closed `Search`
  or `BackHint::Search` returns as "passes nothing".
- **Where a closed order has no usable stored return** (a new line made from a whole list, a broken loop, a two-way loop from a one-way one), run 1
  takes the nearest serving neighbor, as on master. So a detour can still arise there.
- An open line being closed has its return path stored too, which is lap 1 but for the closing hop.
- Limit: if the whole stop list of a loop is replaced at once, the stored path is of the old list. It can pick or skip a neighbor wrongly there;
  the player can click the neighbor.
- Cost: no search, one walk along a stored path. Stop rule: in one test run, `take_search_counts` gives the same counts for a hover of E on the
  loop with M linked as with M unlinked (where no stand-in is asked for, so the work is master's). If linked costs more, loops keep master's answer
  for lap 1 and this plan is changed to say so.
- Seen in saves: Hong Kong, St Petersburg and the two player saves have 15 loops, 8 of them two-way, and none of the two-way ones lists or passes such a station. No
  hover on a save shows this case, so the test scene is the check.

**B. A stop the player asked to be served both ways (finding 2).** Store the ask as what it is, a pick (`Pin::Pinned`), which saves already hold and
every fill keeps (`pinned_in`, goal Track 6). The stop list's track chip stores its choice this way (`set_stop_pick`).
- `one_way_stop_in`, the branch that adds the missing run through `served_both_ways`: where the station is `way_limited`, build two candidates and commit
  the quicker by `choose_runs_in`, as the branch above it does: the added run stops (1) at the neighbor, or (2) at the listed station itself by the side
  the kept run uses. Both are pinned with their side. That is the same choice the route makes today, now remembered. If neither
  has a price, commit (1) as an Auto stop, as today. An ordinary two-way station stays Auto.
- `resplit`'s fresh-route test (step 3) becomes: a `way_limited` stop between the ends that both runs make, where **both stand at its own node or
  either copy is pinned**. The stored path of such a line has the turn in it and reads wrongly. Seen on master: tram 28 with its other way picked by the
  chip lost its own platform's direction after a save and load (`a1.txt`). With a fresh route the pick stays and the other run is read right (by reading).
- So from now on an Auto stop at its own node in both runs is never a player's ask, and putting it right on load and on edits stays as built.
- **Why not "only once, when an older save is opened"**: a save does say its level (`net` level in `decode.rs`, now 114), so it could be done. It would not be
  enough: adding any other stop to the line fills every stop again and drops the player's direction, with no load involved.
- **Older saves**: a stop on one-way track that the player shift-clicked to both ways, and that trains reach by turning back, looks exactly like the
  fault. It is put right on opening and stops being served that way. The player can shift-click it again, and then it stays.
- Cost: one shift-click prices two ways, not one. One search per load, and per edit touching it, for a line with such a pick. No hover cost.

**C. Texts (finding 3).** `docs/track-and-service.md`, same paragraph: "the run its station doesn't serve goes round by the other station" becomes "the run its
station doesn't serve stops at its stand-in, or passes where it has none"; add that a shift-click to both ways is kept as a pick. The
`resplit_routed` comment: "and the routed runs split the settled candidate the same way".

**Tests for round 2**, in the same two tests' files, no new test name needed:
- R44's test: a loop case on `scenes::double_ring()`, both running sides, with E and linked M each on one track of the ring. A click on E gives lap 0 at one and lap 1 at the other, as
  on master; with M off the ring, lap 1 passes. The hover's search counts are the same linked and unlinked.
- `t3348_split_legs_stop_each_way_on_its_own_leg` keeps its results. Add a shift-click to both ways where turning back to E is quicker than reaching M: both runs
  still make the stop after another stop is added, after an edit touching E, and after a save and load. The same with M picked by the chip.
- If either scene can't be built in 2 tries, stop and report the shape needed.

**Added time**: about 45 minutes. The hover count on the Boston save is still owed before landing.

## Round 3: the floor (replaces step 5; read only, nothing was run for it)
**Decided: a neighbor has to be passed only where the line's trains already pass the stop itself. A stop that neither run passes is filled as on master.**
Then `new_ways` can ask for the partner there again, Boston 50:4991 keeps master's answer and work, and `t7618_a_bound_drops_no_winner` keeps its expected fill.

**Why not an exact floor for each place.** The reading is right: the other run's route is the same for every place, so what it passes is known from the
line's stored paths with no search. But it can't help here. Line C passes neither 34th St nor 35th St, so the exact answer for the other run is "may
pass" at every place, which is the floor the builder already has. The same holds in `t7618`'s one-way legs: the line ends at 1,300 m and the legs start at 2,000 m.
Those places are filled in because one run going out alone is a real, cheaper candidate. By reading, most of the gap from floor to price is that the floor may
run track against its way (`undirected_steps`; it has to, for stub turns and new crossovers). Closing it needs a second way to skip places, which this plan rules out.

**What it means in the game.**
| | 34th St goes | Trip | Served |
|---|---|---|---|
| master, and this round | at the line's end | +7,107 s | both ways |
| rule as worded in rounds 1 and 2 | between 81st and 72nd Street | +2,077 s | way back only, which grows from 34 to 97 km |

The second is quicker, but one way of the line makes a 62 km detour and the other never stops. It costs 108.8 G against 8.3 G per hover. The six lines this task is
about are all of the other kind: one run already passes the stop, so they come out as proved. This keeps a player's click on a one-way street pair the line
doesn't use yet working as it does today: both ways move there.

**What to build**
1. `runs.rs`: one function picks a new stand-in: given the serving members nearest first, the run's path, and whether the stop is unpassed, it gives the first member not
   taken that is of the same station, or that `path_stands` on the path, or any where the stop is unpassed. `pick_alt` and `new_ways` both call it. That is the one owner.
2. Which paths it asks (`SearchWithBack` carries both stored paths, and gets a name that says so; `search_hint` still decides whether they are usable, now by `path_runs` on both):
   - **A stop not on the line yet, with usable stored paths:** the stored ones. Unpassed means `path_serves` is false on both. So hover and fill read one fact, whatever the place.
   - **A stop already on the line, or no usable stored paths** (new line, broken line): the route `search_cycle` finds. Unpassed means it had to send a run there, which its loop
     already works out; it hands that back. No search is added. This keeps a line with such a stop from losing a direction at the next edit.
   - **`Run0` and `Stops`:** the given path has the stop on it, so a new stand-in must be passed, as built.
   - **Closed orders:** a run passes a neighbor if either stored lap does. `slot_orders` also tries a circle's stops reversed, where lap 1 runs as the stored lap 0 did, so
     round 2's "lap 1 asks `d.back`" reads the wrong lap there and could prefer a reversed loop that drops the neighbor (by reading). Platforms serve one way, so asking both laps is safe.
     Unpassed is asked of both laps too. Loops have no floors, so `new_ways` doesn't matter to them.
3. `stop_places.rs` `new_ways` is master's again (`beside`, `alone`, the `leg_heading` partner), with the partner chosen by the function in 1 from the line's stored paths, for each run its own.
   - **The other run may pass (None)** where no member is chosen, for `exact` and `no_pick` (`slot_cand` drops new stand-ins), where the complex already has a stop
     or stand-in on the line, and where the stored paths aren't usable. None is always a true floor, only a looser one.
   - So the list stays one per station. No list per place is needed: the same function with the same paths fills every place.
4. `docs/track-rules.md` R44 (30 words): "A run an Auto stop's station can't serve keeps its stand-in, else takes the nearest it passes (any if neither run passes the stop), unless a
   listed stop serves it." `docs/track-and-service.md`, same paragraph: one sentence saying the same. The changelog item stays true.

Nothing else of rounds 1 and 2 changes.

**Checks**
- `hover-count.mjs` on Boston 50:4991: same answer as master and the same counts of `autofill_in`, `plain`, `rcs` and `floor`. Instructions reported; what is added is a few walks along stored paths.
- The same script for stops a run does pass: `60:3581` and `62:3828` on the St Petersburg save, `61:1527` on the Hong Kong one. The answer may differ (that is the fix). The floor is
  looser there where the neighbor isn't passed, so counts can rise. **If any count is over master's, report both and stop.** I can't tell the number by reading.
- `t7618_a_bound_drops_no_winner`: all its present expectations unchanged. Add two scenes to it, both running sides: the line of `t3348` (one-way legs, both passed) and the R44 test's line with M
  linked but not passed. `same_pick` (bounds on, off, checked) must hold in both; report which places are filled in and what the platform buttons give.
- R44's test gets two cases: a line that passes neither of a linked pair of one-way legs, with a stop beyond them, gets both when one is clicked, as on master, and still has both after another stop is
  added and after a save and load; a two-way loop entered in the reversed order keeps both laps' stops.
- `proof.mjs` C22 and S35 again: same results as the builder's last run.

**Ask Anita:** when you click a one-way station the line doesn't run past in either direction, should trains keep going there both ways, as today? The other choice sends only one direction there. On the
Boston save that adds 35 minutes to line C's round trip where today's answer adds 118, but one direction makes a 62 km detour, and hovering gets 13 times as heavy. I'd keep today's.

**Added time**: about 40 minutes.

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
that run passes the stop.** Round 3 adds: where neither run passes the stop itself, the nearest will do, as on master.

- "Already pass" is asked of the route found without the stop, which `autofill_in` has already searched (`PathHint::Search`).
- **Same station counts without passing**, since a four-track station with platforms on its inner tracks is one station to the
  player: the run may change pair to reach it (`t4909_tap_on_the_other_nodes_moves_the_forward_run`).
- A stand-in already stored stays, as today: it may be one the player asked for by shift-click (goal Track 6). So a saved tram 14 keeps
  Klinicheskaya ulitsa's (about 0.8 km) until that stop is taken off and put on.
- "Unless another listed stop serves that way" is still judged over the whole complex, before the passing test.

Nothing simpler works: dropping stand-ins breaks one-way street pairs, which want one stop on both legs (T-3960). Making a stand-in
count only at its own node (`matches_node`) would send trains down the other street or leave the line with no route.

**Track rules: 0 added, 0 removed, R44 reworded** (30 words; round 3 has the wording to use):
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
3. (Widened by round 2 B.) `runs.rs` `resplit`: a line where a stop between the ends serves one way (`way_limited`) yet both runs stand at its own node is split with
   `PathHint::Search(view)`, not from its stored path, which has the detour in it. `resplit_routed`'s checks stay: it must route and be no slower.
4. `runs.rs` `seed_empty_lap1`: its `!d.exact` branch goes, in this landing, as it is a `Run0` call with no return. It can't be reached: `impact.rs`
   calls it only for a loop, and `load.rs` only for a loop or an exact line (both read on master). Its `cx` parameter goes too.
5. `stop_places.rs` `new_ways`: see round 3.
6. `docs/track-rules.md` R44; `docs/track-and-service.md`, that same paragraph: add "or another platform of the same station", that a
   stored stand-in stays, and step 3.

`served_both_ways` (shift-click) still finds the nearest serving station, passed or not: there the player asked (round 2 B). `stop_ways` is unchanged:
it offers the complex's platforms, but shows no chip where run 0 neither passes the stop nor has a stand-in (as on master). Waypoints have no stand-ins, so nothing changes for them.

## Readers (grep, master)
Owner of the stand-in choice: `autofill_in`.
- `serving_members`: runs.rs:801 (owner), perdir.rs:135 (`serving_station`), perdir.rs:519 (`stop_ways`, choices), wasm/stop_places.rs:81 (`new_ways`,
  stays, round 3); test runs_tests.rs:756. `serving_station`: wasm/lines.rs:1529 (`served_both_ways`). `one_way_kept`: wasm/stop_places.rs:71
- `PathHint::Run0`: runs.rs:626, 729, 1134; wasm/mend.rs:346; wasm/onetrack.rs:235; world/impact.rs:432; world/load.rs:163; tests runs_tests.rs:440, 743, 768, wasm/balloon_tests.rs:270
  (it has `cy.runs[1]` in hand)
- `resplit`: runs.rs:1153, 1180; world/impact.rs:298; tests runs_tests.rs:795, wasm/stand_in_tests.rs:115
- `resplit_routed`: world/impact.rs:392, 433; world/load.rs:9; test runs_tests.rs:624
- `seed_empty_lap1`: world/impact.rs:364; world/load.rs:177, 251 (all three drop `cx`)
- Callers with `PathHint::Search` need no edit, but for the four in round 2 A (wasm/lines.rs:69, 1125, 1513, 1621): net/cycle.rs:217; net/edit.rs:487, 491; wasm/crossovers.rs:873; wasm/gap.rs:540; wasm/lines.rs:69, 100, 240, 818,
  1125, 1482, 1513, 1621; wasm/order_table.rs:584; wasm/platforms.rs:513, 644; wasm/stop_places.rs:97; world/load.rs:249. `Stops`: wasm/route_search.rs:117.

## Deletes
- `PathHint::Run0` with one path. No second form stays.
- `seed_empty_lap1`'s `!d.exact` branch and its `cx` parameter.
- No save format change. Saved detours are put right by the re-split loading already does.

## What the player will see
- Trains no longer run past a one-platform stop, turn and come back for it. The stop shows as served one way (half dot), or both ways where
  the trains already pass a neighbor that serves the other way.
- A line already carrying the detour comes right when its save is loaded or at the next change to its stops.
- **Known limit**: if the way back would rather use a third track, that direction now passes the stop, where today it is pulled over to the
  neighbor. The player can click the neighbor to list it too.
- No in-game text changes. Changelog, one raw item: "Trains no longer take a detour to serve a stop that has a platform on the other track only."

## Edit time and derived state
- One walk along a route already in hand, only for a stop that needs a new stand-in. Step 3 adds a search on an edit only for a touched line
  still served both ways at a one-way stop, which the player saves have none of. Loading adds one search per such line, and per old
  line whose return is missing and that has a stop needing a stand-in.
- Hover: the counts asked for are in round 3. T-7724 got line 50 on the Boston save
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
`t7618_a_bound_drops_no_winner` keeps its present expectations too (round 3).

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
- trainworld/sim/src/track/wasm/lines.rs#one_way_stop_in#served_both_ways#slot_cand#refill#set_stops_data (round 2)
- trainworld/sim/src/track/wasm/stop_places.rs#new_ways
- trainworld/docs/track-rules.md (R44), trainworld/docs/track-and-service.md (one paragraph)
- trainworld/sim/src/track/runs_tests.rs
- trainworld/sim/src/track/wasm/perdir_tests.rs (round 2)
- trainworld/sim/src/track/wasm/stand_in_tests.rs (call shape only)
- trainworld/sim/src/track/wasm/balloon_tests.rs (call shape only)

Order: T-7744 lands first. In its tree `new_ways` and every `Run0` call are as on master; only `floors` and `choose` differ. Tree t7799 changes
track-rules.md: whichever lands second rebases.

## Done
`agent_cargo.py test --full`, `agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, the two counts and the game run above,
`node trainworld/checks/gates.mjs --change fix`.

## Estimate
About 100 minutes, about 45 more for round 2 and 40 for round 3. The closest landing is T-7661 (98 lines added, 50 removed); this should be about that size. Builder: Neon. The parts to
watch are step 3 and the return search for old saves.

## Not asked for
Nothing.

VERDICT: simplest

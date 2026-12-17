# T-6875 plan: a zone keeps a station per line, never per track component

Planner, 12-17, against master dfee40d4e. From notes/T-6875-diagnosis.md. Read from the code; nothing run. Paths are
under `trainworld/sim/src/demand/` unless they start otherwise.

## Simplest model and invariant
- **Invariant: which stations a zone keeps depends only on the lines that stop within its reach, never on how track
  far away joins them.** A train line a zone can walk or ride to keeps one of its stations in the zone's access list
  and rides, unless the extra slots are all taken by longer train lines that each need their own station. Building
  or joining track elsewhere (demi's Narva line closing the loop by St Petersburg) changes nothing.
- **One rule for both layers' extra slots:** past the cheapest (the list's 8 best stations; the rides' 6 cheapest
  lines), the best station of each train line none of the kept stations is on, longest line first, until the cap
  (lists 10, rides 2 extra). A station taken for one line covers every line stopping there. "Train line": no bus,
  trains in some period (today's `on_train` test, per line).
- **It replaces two rules:** the track-component slot (T-1506 lists, T-1511 rides) and the longest-line slot
  (T-4567 lists, T-3483 rides). All three past cases are this rule: T-1506's unlinked inter-city line is uncovered,
  T-4567's high-speed line through a metro stop is uncovered, demi's ferry is uncovered. T-3483's order worry (a
  monorail taking the inter-city slot) is the "longest first".
- **Components stay where they are right:** T-409's served pairs (zones whose stations share a component can have a
  rail trip, `set_access`) keep `station_components`. Only the slot choice stops reading them.

## The open point: do the caps still crowd out a ferry?
- **Yes, in one shape:** a zone with two or more uncovered train lines longer than the ferry, each from a station of
  its own that none of the kept stations is on (a city of several separate long-distance termini, Paris or London
  style), keeps those and drops the ferry, at the rides (2) or the list (10). Demi's Tallinn is not that shape:
  long lines from one terminus share a station, so they take one slot together, and the ferry takes the next.
- **The only rule that cannot crowd out is no cap** (every uncovered train line in reach keeps a station). Rejected
  on cost: T-1506 built a capped version of it (a slot per line not yet listed, at most 10) and measured Tokyo's
  market pass at 1.28x (34.4 to 44.0 s); uncapped, a Tokyo or New York zone near a dozen lines' termini grows past
  10 and the station-pair loop grows with the square. Narrower gates (a line that stops in a market zone or place no
  kept line reaches; a line meeting no kept line at least as long) each add a concept and still need a cap in
  Tokyo, where every private railway is its own terminal and its own way somewhere.
- **So the cap stays and the order decides**, and the residual is written down as a lie in DECISIONS.md (replacing
  the 11-28 line): "a zone near more long lines from separate stations than its 2 extra slots keeps the longest".
  It is local: the zone's own neighbourhood decides it, never far-away joins.

## Changes
- **kernel/subzones.rs**
  - New `LineSlots` (built once per network): per line its length along its stops, as `train_reach` measures it,
    and whether it is a train line; per station its train lines (CSR, a reverse run's own platforms included as
    `on_train` does). One method picks the extra slots: given the kept stations, candidate stations best first, and
    room, it returns the candidates to add by the rule above. Both layers call it (one copy of the rule).
  - `access_options`: `track` becomes `Option<&LineSlots>`. Past `ride_lines`, the candidates are the per-line best
    stations of the remaining `seen` lines in cost order; add the picks with their (cost, metres, minutes).
  - `RIDE_TRACK_MAX` becomes `RIDE_LINE_MAX` (still 2) with its doc rewritten; `farthest` and `on_train` go.
- **intercity/api.rs**
  - `access_list(weights, positive, &LineSlots)`: top `ACCESS_TOP`, then the picks from the rest up to `ACCESS_MAX`,
    extras sorted by weight as now. Doc comment rewritten. `train_reach` goes (moved into `LineSlots`).
- **intercity/setup.rs** `set_access`: build `LineSlots` from `net0` in place of `on_train` and `train_reach`;
  pass it to `access_options` (both ends) and to `lists`. `comp` stays for the served pairs.
- **Tests**
  - intercity/tests.rs `access_lists_reserve_slots_for_unlinked_track` becomes `access_lists_keep_a_station_per_line`:
    past the 8, the stations of the two longest uncovered train lines, longest first; a line already on the 8 takes
    none; a bus-only station never; one station serving two uncovered lines takes one slot; up to 8 unchanged.
  - `rides_reserve_track_components` becomes `rides_keep_a_line_past_the_cheapest`: same scene, lines of differing
    length past the 6 cheapest; the two longest train lines are added, the one without trains passed over; `None`
    gives the 6 alone.
  - Unchanged and must still pass: `an_unlinked_inter_city_station_gets_a_slot`,
    `a_linked_inter_city_station_keeps_its_slot`, `a_ride_reaches_unlinked_track_past_the_cheapest_lines`,
    `a_ride_reaches_a_linked_inter_city_station_past_the_cheapest_lines` (the three old cases).
  - kernel/tests.rs `a_short_bus_between_two_train_stations_is_a_bus` and
    `a_reverse_run_boards_at_its_own_platform_beside_the_stop`: the `on_train` asserts read `LineSlots` (a station
    has train lines) with the same expected values.
  - **New** `a_ferry_keeps_its_slot_once_rail_joins_the_long_way_around` (intercity/tests.rs), see Fixture.
- **Docs:** regional.md 5.2 and 5.3 (the rule, one paragraph each); demand-market.md (the list and rides sentences
  at the access-list paragraph); demand-worldwide.md "A zone's stations" (rule, and "Why it may not carry over"
  becomes the separate-termini residual); DECISIONS.md: the 2026-11-28 (T-4567, T-3483) line replaced by a 12-17
  T-6875 line with the lie. demand-plain.md does not mention access lists: no change.

## Readers, from a search
- `access_list`: intercity/setup.rs:487; tests.rs:2481, :2485, :2493, :2496, :2499, :2503. Owner: intercity/api.rs.
- `access_options` with track: intercity/setup.rs:439, :440; tests.rs:2699, :2702, :2710. Without (unchanged):
  kernel/subzones.rs:383. Owner: kernel/subzones.rs.
- `farthest`: intercity/api.rs:378, kernel/subzones.rs:223. `train_reach`: intercity/setup.rs:410.
- `on_train` (subzones fn): intercity/setup.rs:409; kernel/tests.rs:248, :250, :2874. (fare_zones.rs and search.rs
  `on_train` are local closures, unrelated.)
- `station_components`: intercity/setup.rs:408, then :503-506 for T-409's served pairs (stays).
- `RIDE_TRACK_MAX`: kernel/subzones.rs:125, :231; tests.rs:2661 (doc).
- `ACCESS_MAX` / `ACCESS_TOP` (unchanged, lists stay at most 10): intercity/logsum.rs:107, :121, :151, :166;
  tests.rs:2541, :2542, :2585, :2586. No app reader.
- The lists themselves (shape unchanged): intercity/market_trip.rs (10 reads), pass.rs (9), setup.rs (9), t2216.rs (2).

## Deletes
```
kernel/subzones.rs: farthest, on_train, RIDE_TRACK_MAX (renamed RIDE_LINE_MAX), the component branch of access_options
intercity/api.rs: train_reach, access_list's comp / on_train / reach parameters and the component loop
intercity/setup.rs: the on_train and train_reach passes; `comp` no longer passed to access_options or access_list
docs: the track-component slot wording in regional.md 5.2, 5.3, demand-market.md, demand-worldwide.md
DECISIONS.md: the 2026-11-28 T-4567/T-3483 line (replaced)
```

## What the player will see
Demi's Tallinn - Helsinki ferry keeps its riders after the Narva line closes the loop: zones across Tallinn ride to
the port again, at both ends. In the trip explorer, "Average effective time" comes back near the ferry route's own
"Effective time" (the 933 against 325 was this fault, not a display bug). In cities with many lines, a zone keeps a
station on up to two of the longest lines in its reach, so a little more of the trips between cities board commuter
and inter-city lines directly instead of changing from the metro. No new text or control.
Changelog (fix, area demand): "Ferries and other lines keep their riders when a new line joins them to the rest of the
network the long way around."

## Not asked for
- The explorer's two rows "Effective time" and "Average effective time" read as one number shown twice (demi asked
  "it says 325 but it says 933?"). Rename the second "Effective time, all zones"? A label change only, out of this build.

## Edit time
- `set_access` runs on each edit. `LineSlots` is one pass over every line's stops, replacing the `on_train` and
  `train_reach` passes of the same size. Each list's pick is over its candidates and their lines, as the component
  check is now. `build_graph` + `station_components` stay (served pairs). No whole-world scan inside a loop.
- **The solve does pay:** lists that stayed at 8 in a one-component metro now usually fill to 10 (there is almost
  always some uncovered train line in reach), and the station-pair loop is |A| x |B|: up to 1.56x where both ends
  fill. T-1506 measured the same fill at 1.28x of Tokyo's market pass. The market is part of each edit's calculating
  trips, so expect a few percent on big-city edits; below her 2x step (Performance goals), but goal P2 ("editing
  within 20% of 0.4.7") is worth one `edit_bench` NYC run at landing (the orchestrator's call).
- Windows: adding or deleting a long line changes the lists of zones in its reach, as the longest-line slot does now.

## Derived state
None. Lists and rides are rebuilt from the network on each `set_access`, as now.

## Production files
- trainworld/sim/src/demand/kernel/subzones.rs#LineSlots#access_options#RIDE_TRACK_MAX#farthest#on_train
- trainworld/sim/src/demand/intercity/api.rs#access_list#train_reach
- trainworld/sim/src/demand/intercity/setup.rs#set_access
- trainworld/sim/src/demand/intercity/tests.rs#access_lists_reserve_slots_for_unlinked_track#rides_reserve_track_components#a_ferry_keeps_its_slot_once_rail_joins_the_long_way_around
- trainworld/sim/src/demand/kernel/tests.rs#a_short_bus_between_two_train_stations_is_a_bus#a_reverse_run_boards_at_its_own_platform_beside_the_stop
- trainworld/docs/regional.md, trainworld/docs/demand-market.md, trainworld/docs/demand-worldwide.md, trainworld/DECISIONS.md

## Done command, fixture, budget
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand --full`
- `node trainworld/checks/gates.mjs --change fix`
- **Fixture** (no save from demi): copy `a_ride_reaches_a_linked_inter_city_station_past_the_cheapest_lines`
  (intercity/tests.rs): place A, ten metro homes and stations 0-9 joined by hop lines; a ferry port P beyond every walk
  (as its station 10), a ferry line P to place B's port 80 km east; place B a site by its port. Then add the loop: a
  line from metro station 9 out 150 km and on to B (two or three lines, the first longer than the ferry).
  Assert, with and without the loop: P is in the A zone's rides and access list; with the loop, the ferry line carries
  more A-B rail trips than the loop's first line. Write it first and run it on master's rule: it must fail with the
  loop. **If it passes on master, stop** and report the shape (the scene doesn't reproduce).
- **Stop rule:** if any of the four unchanged slot tests named above fails, stop and report it with what it
  expected and got; their results are not to change.
- **Budget:** "Trip figures, sim", full suite. No figure diff in the tree. At landing the orchestrator's NYC figure
  diff: expected movers are the commuter lines at their Manhattan, Brooklyn and Hoboken terminals (Metro-North New
  Haven, New Canaan, Harlem, Hudson; LIRR Babylon, Ronkonkoma; NJ Transit Northeast Corridor; PATH; the Staten
  Island Ferry if the save has it) up, and the subway into Penn Station and Grand Central (E, 1, 2, 3, 4, 5, 6, 7) a
  little down, as T-4567's diff; most lines within 1%, total rail trips nearly unchanged.

## Rules, goals
- Track rules: none touched; 0 rows added, 0 removed. Demand rules: two slot rules folded into one.
- Goals: no refusal or rollback. Performance P2 as under Edit time, below her 2x rule; no ack needed (this removes a
  demand factor rather than adding one).

## Estimate
- Similar: T-4567 69 min (Opus, with its diagnosis and NYC diff), T-3483 23.5 min (Opus, the same two functions).
- About 150 lines changed plus one new scene test and four docs: **55-70 min, Gemini Neon.**

VERDICT: simplest

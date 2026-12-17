# T-6875 plan: a zone keeps a station per line, never per track component

**Call made mid-build, 12-17 16:45 (orchestrator, to t6875):** Opus code review PASS (artifacts/trainworld/claude/t6875-review.md). Now finish: agent_cargo.py test --full --demand once, agent_cargo.py wasm, npm run check --prefix trainworld/app, gates.mjs --change fix, the changelog item, and report with Fate. Ask before changing a test's expected result, loosening a check or changing a rule; fix everything else and carry on.

Planner, 12-17, against master dfee40d4e. From notes/T-6875-diagnosis.md. Read from the code; nothing run. Paths are
under `trainworld/sim/src/demand/` unless they start otherwise. Revised the same day after the Neon check
(notes/T-6875-check.md, point 2): the line slots now take the last places inside today's sizes instead of adding to
them, so no list or ride set is bigger than today's common case.

## Simplest model and invariant
- **Invariant: which stations a zone keeps depends only on the lines that stop within its reach, never on how track
  far away joins them.** A train line a zone can walk or ride to keeps one of its stations in the zone's access list
  and rides, unless both line slots are taken by longer train lines that each need their own station. Building or
  joining track elsewhere (demi's Narva line closing the loop by St Petersburg) changes nothing.
- **One rule, one constant, for both layers.** `LINE_SLOTS` = 2. A list holds `ACCESS_MAX` = 8 stations: its 6 best,
  then up to 2 line slots, then the next best for any place left. The market's rides take `ride_lines` (6) lines: the
  4 cheapest, then up to 2 line slots, then the next cheapest for any place left. A line slot is the best station of
  a train line none of the kept stations is on, longest line first; a station taken for one line covers every line
  stopping there. "Train line": no bus, trains in some period (today's `on_train` test, per line). The local layers
  (`track` None) keep their 6 cheapest lines as now.
- **It replaces two rules:** the track-component slot (T-1506 lists, T-1511 rides) and the longest-line slot
  (T-4567 lists, T-3483 rides), and both caps above the base sizes (lists 10, rides 6 + 2). All three past cases are
  this rule: T-1506's unlinked inter-city line is uncovered, T-4567's high-speed line through a metro stop is
  uncovered, demi's ferry is uncovered. T-3483's worry (a monorail taking the inter-city slot) is "longest first".
- **Components stay where they are right:** T-409's served pairs (`set_access`) keep `station_components`.

## The open point, and what the revision gives up
- **Demi's case keeps the port.** A Tallinn zone beyond walk rides to its 4 cheapest lines, then the two longest
  uncovered train lines: the Narva line's station (if none of the 4 is on it) and the port. Its list keeps its 6
  best, then the same two. Long lines from one terminus share a station and take one slot together.
- **Caps can still crowd out a ferry:** a zone with two or more uncovered train lines longer than the ferry, each from
  a station of its own (separate long-distance termini, London or Paris style), keeps those and drops the ferry. The
  only rule that cannot is no cap, rejected on cost (T-1506 measured a capped slot per line at 1.28x of Tokyo's
  market pass; uncapped grows with the square). Narrower gates (a line reaching a zone or place no kept line reaches;
  a line meeting no longer kept line) each add a concept and still need a cap in Tokyo. The residual is the lie
  recorded in DECISIONS.md.
- **Given up for the size limit:** where a zone has an uncovered train line in reach (most zones of a big metro),
  its 7th and 8th best stations and its 5th and 6th cheapest ride lines give way to the line slots. Those are mostly
  a second station on lines already listed, so trips lose a little choice of nearby station, not a way to anywhere.
  Today's rare lists of 9-10 (an unlinked or longer line beyond the best 8) shrink to 8: the line still has its
  slot, the 7th-8th best station gives way instead. Figures move more broadly than a slot added on top would.

## Changes
- **kernel/subzones.rs**
  - New `LineSlots` (built once per network): per line its length along its stops, as `train_reach` measures it,
    and whether it is a train line; per station its train lines (CSR, a reverse run's own platforms included, as
    `on_train` does). One method, `pick(kept, candidates best first, room)`, returns the candidates to take by the
    rule; it tracks covered lines in a small per-call vec seeded from the kept stations' lines (as master's `comps`),
    never a per-line array per zone or place. Both layers call it (one copy of the rule).
  - `access_options`: `track` becomes `Option<&LineSlots>`. With it, take `ride_lines - LINE_SLOTS` cheapest lines,
    then the picks among the rest's per-line best stations (with their cost, metres, minutes), then fill to
    `ride_lines` lines by cost. Without it, unchanged.
  - `RIDE_TRACK_MAX`, `farthest` and `on_train` go; `LINE_SLOTS` is the one constant, shared with api.rs.
- **intercity/api.rs**
  - `access_list(weights, positive, &LineSlots)`: lists of up to `ACCESS_MAX` candidates unchanged; else the best
    `ACCESS_MAX - LINE_SLOTS`, the picks, then the next best to `ACCESS_MAX`; the tail sorted by weight as now.
  - `ACCESS_TOP` goes; `ACCESS_MAX` becomes 8 (its logsum.rs readers stay valid). `train_reach` goes (in `LineSlots`).
- **intercity/setup.rs** `set_access`: build `LineSlots` from `net0` in place of `on_train` and `train_reach`; pass it
  to `access_options` (both ends) and to `lists`. `comp` stays for the served pairs.
- **Tests (expected results this plan changes, named so the builder doesn't stop on them)**
  - intercity/tests.rs `access_lists_reserve_slots_for_unlinked_track` becomes `access_lists_keep_a_station_per_line`:
    the 6 best, then the stations of the two longest uncovered train lines, longest first; a line already on the 6
    takes none and the 7th-8th best fill in; a bus-only station never takes a slot; one station serving two
    uncovered lines takes one slot; at most 8 candidates come back as they are.
  - `rides_reserve_track_components` becomes `rides_keep_a_line_past_the_cheapest`: same scene, lines of differing
    length; the 4 cheapest, then the two longest train lines past them, the one without trains passed over; with no
    uncovered train line the 6 cheapest; `None` gives the 6 cheapest alone.
  - `an_unlinked_inter_city_station_gets_a_slot` and `a_linked_inter_city_station_keeps_its_slot`: the asserts
    "the metro fills the best 8" and "longer than ACCESS_TOP" become "the metro fills the best 6" and "the list is 8";
    "the inter-city station is listed" and the trip asserts are unchanged.
  - Unchanged: `a_ride_reaches_unlinked_track_past_the_cheapest_lines`,
    `a_ride_reaches_a_linked_inter_city_station_past_the_cheapest_lines`.
  - kernel/tests.rs `a_short_bus_between_two_train_stations_is_a_bus` and
    `a_reverse_run_boards_at_its_own_platform_beside_the_stop`: the `on_train` asserts read `LineSlots` (a station
    has train lines) with the same expected values.
  - **New** `a_ferry_keeps_its_slot_once_rail_joins_the_long_way_around` (intercity/tests.rs), see Fixture.
- **Docs:** regional.md 5.2 and 5.3; demand-market.md (the list and rides sentences, and "at most 10 x 10" becomes
  8 x 8); demand-worldwide.md "A zone's stations" (rule; "Why it may not carry over" becomes the separate-termini
  residual); DECISIONS.md: the 2026-11-28 (T-4567, T-3483) line replaced by a 12-17 T-6875 line with the lie.
  demand-plain.md does not mention access lists: no change.

## Readers, from a search
- `access_list`: intercity/setup.rs:487; tests.rs:2481, :2485, :2493, :2496, :2499, :2503. Owner: intercity/api.rs.
- `access_options` with track: intercity/setup.rs:439, :440; tests.rs:2699, :2702, :2710. Without (unchanged):
  kernel/subzones.rs:383. Owner: kernel/subzones.rs.
- `farthest`: intercity/api.rs:378, kernel/subzones.rs:223. `train_reach`: intercity/setup.rs:410.
- `on_train` (subzones fn): intercity/setup.rs:409; kernel/tests.rs:248, :250, :2874. (fare_zones.rs and search.rs
  `on_train` are local closures, unrelated.)
- `station_components`: intercity/setup.rs:408, then :503-506 for T-409's served pairs (stays).
- `RIDE_TRACK_MAX`: kernel/subzones.rs:125, :145, :231; tests.rs:2661 (doc).
- `ACCESS_MAX` / `ACCESS_TOP`: intercity/logsum.rs:107, :121, :151, :166 (fixed arrays, valid at 8);
  tests.rs:2541, :2542, :2585, :2586. No app reader.
- The lists themselves (shape unchanged, at most 8 long): intercity/market_trip.rs (10 reads), pass.rs (9),
  setup.rs (9), t2216.rs (2).

## Deletes
```
kernel/subzones.rs: farthest, on_train, RIDE_TRACK_MAX, the component branch of access_options
intercity/api.rs: train_reach, ACCESS_TOP, access_list's comp / on_train / reach parameters and the component loop
intercity/setup.rs: the on_train and train_reach passes; `comp` no longer passed to access_options or access_list
docs: the track-component slot wording and "up to 10" in regional.md 5.2, 5.3, demand-market.md, demand-worldwide.md
DECISIONS.md: the 2026-11-28 T-4567/T-3483 line (replaced)
```

## What the player will see
Demi's Tallinn - Helsinki ferry keeps its riders after the Narva line closes the loop: zones across Tallinn ride to
the port again, at both ends. In the trip explorer, "Average effective time" comes back near the ferry route's own
"Effective time" (the 933 against 325 was this fault, not a display bug). In cities with many lines, a zone keeps a
station on up to two of the longest lines in its reach, so more trips between cities board commuter and inter-city
lines directly instead of changing from the metro. No new text or control.
Changelog (fix, area demand): "Ferries and other lines keep their riders when a new line joins them to the rest of the
network the long way around."

## Not asked for
- The explorer's two rows "Effective time" and "Average effective time" read as one number shown twice (demi asked
  "it says 325 but it says 933?"). Rename the second "Effective time, all zones"? A label change only, out of this build.

## Edit time
- `set_access` runs on each edit. `LineSlots` is one pass over every line's stops, replacing the `on_train` and
  `train_reach` passes of the same size. Each pick is over a list's candidates and their lines, with a small covered
  vec, as the component check is now. `build_graph` + `station_components` stay (served pairs). No whole-world scan
  inside a loop.
- **The solve does not grow:** a list is at most 8 (today 8, or 9-10 in the rare slot cases), so the station-pair
  loop per zone pair is never bigger than today's common case and smaller where today's lists reach 10. Rides are
  at most 6 lines (today 6, or 7-8), so the access maps and wanted stations don't grow either. No benchmark needed
  for edit time; the NYC figure diff at landing reads the solve's time beside it as usual.
- Windows: adding or deleting a long line changes the lists of zones in its reach, as the longest-line slot does now.

## Derived state
None. Lists and rides are rebuilt from the network on each `set_access`, as now.

## Production files
- trainworld/sim/src/demand/kernel/subzones.rs#LineSlots#LINE_SLOTS#access_options#RIDE_TRACK_MAX#farthest#on_train
- trainworld/sim/src/demand/intercity/api.rs#access_list#train_reach#ACCESS_TOP#ACCESS_MAX
- trainworld/sim/src/demand/intercity/setup.rs#set_access
- trainworld/sim/src/demand/intercity/tests.rs#access_lists_reserve_slots_for_unlinked_track#rides_reserve_track_components#an_unlinked_inter_city_station_gets_a_slot#a_linked_inter_city_station_keeps_its_slot#a_ferry_keeps_its_slot_once_rail_joins_the_long_way_around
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
- **Stop rule:** if `a_ride_reaches_unlinked_track_past_the_cheapest_lines`,
  `a_ride_reaches_a_linked_inter_city_station_past_the_cheapest_lines`, or the "inter-city station is listed" and trip
  asserts of the two tests above fail, stop and report what each expected and got.
- **Budget:** "Trip figures, sim", full suite. No figure diff in the tree. At landing the orchestrator's NYC figure
  diff: expected up, the commuter lines at their Manhattan, Brooklyn and Hoboken terminals (Metro-North New Haven,
  New Canaan, Harlem, Hudson; LIRR Babylon, Ronkonkoma; NJ Transit Northeast Corridor; PATH; the Staten Island Ferry
  if the save has it); a little down, the subway into Penn Station and Grand Central (E, 1, 2, 3, 4, 5, 6, 7); also
  some subway lines whose stations were zones' 7th-8th best. Total rail trips should barely move; lines past 1%
  go to her with the diff.

## Rules, goals
- Track rules: none touched; 0 rows added, 0 removed. Demand rules: two slot rules and two caps folded into one.
- Goals: no refusal or rollback; Performance unchanged or better (lists and rides never larger). No ack needed.

## Estimate
- Similar: T-4567 69 min (Opus, with its diagnosis and NYC diff), T-3483 23.5 min (Opus, the same two functions).
- About 150 lines changed, two more tests adjusted, one new scene test and four docs: **55-70 min, Gemini Neon.**

VERDICT: simplest

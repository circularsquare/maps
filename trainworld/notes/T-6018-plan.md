# T-6018 plan: exact mode accepts platforms reached by a stub turn

Written 12-09 against master 08fdc69d1 (T-5978 landed). Paths are under `trainworld/sim/src/track/` unless they start
with `docs/`. Nothing here was run. Sources: notes/T-5978-design.md (the t4860 section), Fable's review
(artifacts/trainworld/review/t5978-design-fable-2026-12-09.md), the two T-5978 code reviews (finding 4 in each:
artifacts/trainworld/review/t5978-code-written-opus-2026-12-09.md, `-run2-`), notes/T-5978.md's slot/home table.

## The fault
- R27 far flavour (stubturn.rs header): a train crosses at X onto a one-way track against its way, runs wrong-way to the
  station R, turns there, and leaves on that track its own way. So it **arrives at R from side s on a track whose way
  does not run toward R from s**.
- The router accepts that arrival: `stand_at` (runs.rs:47) reads the track by `entry_track` (stubturn.rs:234), which
  knows stub legs, and `settle_auto` (runs.rs:592) stores that platform. `set_line_exact` (wasm/lines.rs:147) then pins it.
- The check refuses it: `pinned_open` (net/validate.rs:330) asks `exact_plat_exists` (platgoal.rs:397), which asks
  `side_places` (platgoal.rs:212), built from `side_arriving_tracks` (net/stations.rs:719): own-way tracks only. So
  `check_line` errs `LinePath` and `set_line_exact` refuses.
- Live on master at stations placed mid-track (anchor stations are by-track). t4860 shows it once homed (notes/T-5978.md:
  first failing assert is `set_line_exact`, slot and home alike); T-5861 homes every station, so it must land first.

## Simplest model and invariant
- **Invariant:** for station n and side s, the platforms an exact stop may name are exactly the platforms a train
  arriving from s can stop at by the router's own test (`stand_at`: any entry whose track `entry_track` resolves). One
  named question answers it, `Network::reachable_places(n, side)` ("platforms reachable arriving from this side"):
  `side_places(n, side)` plus the platform of each stub turn's wrong-way last leg that turns at n from that side.
- **Stored once, where stub turns already live.** `StubTurns` gets one more sorted table, `arrivals`:
  (station node R, arrival side, track) for each far-flavour stub turn, pushed in `stub_at`'s far branch beside the
  `(last, flip(last))` turn move it describes. Its one writer is `compile_stub_turns`, which rebuilds the whole struct each
  compile, and derive.rs:180 resets it with the rest, so nothing new must be kept in sync.
- **Why nothing simpler works:**
  - *A bool on `side_arriving_tracks`* (run 2 of T-5978) gives one helper two answers. R17 readers (`platform_ways`,
    `served_ways`, `one_way_by_track`, perdir.rs `side_stops`) ask which way a platform serves normal traffic; adding stub
    arrivals there broke five tests (t5415, t5181, a_flip_keeps_the_platform, t4678, t4772; spin diagnosis #431).
  - *Scanning `stubs.moves` per call* (as `stub_turns_into` does) puts a whole-network scan inside `pinned_open`'s loop
    over every pinned stop of every checked line.
  - *Building each station's arriving entries by hand* and asking `entry_track` needs no table, but repeats
    `side_arriving_tracks`' port/anchor walk with part arithmetic (`enter_part`, cut k / k+1): a second copy of the walk.
  - *Dropping the side test from `pinned_open`* (`station_places` for every stop, as stop 0 has) accepts a pin no train
    can reach from its side; only the next reroute would break the line, and the check would stop saying what R22 says.
- **Boundary:** shunt legs (`push_plain_legs`) reverse partway before a node, so they add nothing. The arrival flavour's
  last leg runs its own way, so it is already in `side_places`.

## Changes
- **stubturn.rs**
  - `StubTurns`: new field `arrivals: Vec<(u32, u8, TrackId)>`, sorted, deduped in `compile_stub_turns`.
  - `stub_at`, far branch (the one pushing `(last, flip(last))` after `(inn, walk[0])`): push
    `(path_nodes(last).1, arrive_side(last), last track)` when `arrive_side` is Some.
  - New reader `Network::stub_arrivals(n, side)`: the tracks of that table at (n, side), by `partition_point` as
    `stub_from` does.
- **platgoal.rs**
  - New `Network::reachable_places(n, side)` beside `side_places`: `side_places`, then `arrive_place(n, side, t)` of each
    `stub_arrivals(n, side)` track not already in it. Empty where `side_places` is (by-axis stations).
  - `exact_plat_exists` reads `reachable_places`; its doc says so. Its one caller, `pinned_open`, needs no edit.
- **wasm/onetrack.rs `adjust_lines_for_platform_change`**: the `stop_valid` closure's by-track branch and the Auto
  stale-place clear below it ask `reachable_places`. Without this, once T-6018 lets such a pin exist, any platform edit at
  that station drops the exact line's stop while its platform is still there (Q1 drops only a stop whose side has
  nothing left).
- **Stays on `side_places`, by intent:**
  - net/paths.rs:1157 `route_exact_hops`' `exact_valid`: the hop router's `Aim` (platgoal.rs:76) cannot reach a
    stub arrival, so refusing there is right ("fixed or broken"); its only caller `route_runs` (wasm/platforms.rs:367)
    goes in T-5916.
  - Picks, aim and counts (2+ serving platforms): platgoal.rs:76, :312, :359, :385, :393, :426, :432; net/paths.rs:658;
    runs.rs:913 `runs_plats`; world/impact.rs:100; wasm/platforms.rs:61, :815, :1246; save/migrate_runs.rs:24, :150.
    These rank the platforms normal traffic runs into or migrate old saves; none checks a pin.
- **docs/track-rules.md R27:** add "Turned at a station by a stub turn, the train stops at the platform of the track it
  came in on, and an exact stop may name it." Code column adds platgoal.rs `reachable_places`. Tests column has
  wasm/stubturn_tests.rs already.

## Readers, from a search
- `exact_plat_exists` (platgoal.rs:397, owner platgoal.rs): net/validate.rs:336 (`pinned_open`), only.
- `side_places` (owner platgoal.rs:212): the "stays" list above; the two switched readers wasm/onetrack.rs:245, :278;
  `exact_plat_exists` itself (platgoal.rs:398). Tests read it directly (runs_tests.rs, exact_tests.rs, plats_tests.rs,
  save/tests.rs, platpic_tests.rs, overtake/tests.rs, stop_edit_tests.rs, turns_tests.rs): unchanged.
- `side_arriving_tracks` (owner net/stations.rs:719, the R17 helper): platgoal.rs:217, net/stations.rs:765, perdir.rs:62.
  Untouched.
- `StubTurns` / `self.stubs` (owner stubturn.rs `compile_stub_turns`): net.rs:1179 field; net/derive.rs:180 reset;
  stubturn.rs:235, :240, :245, :250, :256, :261, :284, :299, :305, :310, :315. The new field has one reader.

## Deletes
- The by-track `side_places` reads inside onetrack.rs's `stop_valid` and stale clear (replaced by the named question).
- Nothing else: T-5978 already removed run 2's `stub` flag.

## What the player will see
On a line with Exact stops that turns back at a station placed mid-track by running past the platform to a crossover
and coming back (or crossing over before the platform onto the other track), turning Exact stops on now works instead
of being refused, and the line keeps the platform it already stopped at. A platform edit elsewhere at that station no
longer drops that stop from an exact line while its platform is still there. Lines without Exact stops are unchanged.
No new text. One changelog item, `--fix` (area: the closest to lines): "Exact stops can be turned on for a line that
turns back through a crossover beside its last station."

## Edit time
No whole-world scan in a loop: `reachable_places` adds one binary search per call on top of `side_places`' port walk.
`compile_stub_turns` adds one push per far stub turn and one sort. No cache skipped, no whole-save work per edit.

## Derived state
`StubTurns.arrivals`, rebuilt with the rest of `StubTurns` by its one writer each compile. Nothing else.

## Tests (each says what it must show)
- **New, wasm/stubturn_tests.rs `t6018_exact_line_keeps_a_stub_turn_platform`**, from `t5415_stub_turn_facing_manual`
  (:137; E is an anchor, so this is master's live shape). Line over [W, E] with `set_line_with_trains`, as
  `t5415_stub_turn_arrival_side` does (:104). Premise asserts first: run 0's stop at E has a place, that place is not in
  `side_places(E, side)` and is in `reachable_places(E, side)`. Then `set_line_exact(l, true)` returns 0, the line is not
  broken, `check_line` is Ok, and the pinned stop at E keeps that place.
- **Same file, the negative:** on `arrival_pair()` (:84), `reachable_places` equals `side_places` at W and at E, both
  sides (arrival flavour only: the question is not "every platform").
- **wasm/conns_tests.rs `t4860_x_junction...` (:839):** call `crate::track::tests::home_stations` after the three
  `add_station` calls; it must pass whole.
- **Stop rules:**
  - If the new test's `set_line_exact` already returns 0 before the change, the premise is wrong for anchor stations:
    stop and report E's stored (side, place) and both sides' `side_places`.
  - If homed t4860 gets past `set_line_exact` but fails a later assert, leave it unhomed, record that assert in
    notes/T-6018.md, and report it as T-5861's (no fix in this landing).
  - If any test outside these three fails in `--full` against master's result in the same tree, stop and report it.

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (check_line runs on every line)
- `node trainworld/checks/gates.mjs --change fix`
- No app change, so no typecheck, WASM build or game run. Budget row "Trip figures, sim". The orchestrator's NYC figure
  diff at landing should show no change (an exact line could only hold such a pin if it was set before stub turns).

## Production files
- sim/src/track/stubturn.rs
- sim/src/track/platgoal.rs
- sim/src/track/wasm/onetrack.rs
- sim/src/track/wasm/stubturn_tests.rs
- sim/src/track/wasm/conns_tests.rs
- docs/track-rules.md (R27)
- changelog/next.json, through `tools/changelog.py add`

## Overlap with T-6017 (planned at the same time)
- **No shared production file.** T-6017 changes net/cycle.rs (the held arms), runs.rs `settle_auto` and `autofill_in`;
  T-6018 reads `stand_at` and `settle_auto` and changes neither. Both edit docs/track-rules.md, different rows (T-6017
  R22 and R23, T-6018 R27): the second lander rebases that file.
- **Linked in behaviour:** T-6017's blank-fill gives a station-click stop on an exact line the side and platform of the
  route that first serves it. Where that route arrives by a stub turn, the filled pin is exactly the platform today's
  check refuses, so the line would show broken until T-6018 lands. Land T-6018 first, or both before the next publish;
  whichever lands second reruns `--full`.
- After both: T-5861 (homes every station, which turns t4860's shape on everywhere).

## Estimate and builder
About 45 min, Gemini Neon (track work). Around 60-90 lines. Similar finished runs: T-5978c 40 min (+114/-52),
T-5647 29 min (+108), T-5970's second run 33 min (+27/-20), launch to landing (launches.jsonl, landings.jsonl).

VERDICT: simplest

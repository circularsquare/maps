# T-6705 plan: no line runs past its last stop to turn back, and no end station lends its turn

Her calls: a-2026-12-15-45 (12-15 21:50, "yes sure we can do this as a fallback": when the 450 m turnback search finds
nothing, a line never runs on past its last stop to reverse; game-day-324 L41 ran 27.7 km) and 12-15 23:55 on the lent
turn point ("lets fold it in and measure how many cases get messed up"). Written 12-16 against master 1370a8fbe
(T-6671 landed as b3091d09d), with T-5951's tree read as `git -C .tw-trees/t5951 diff`. Read, not run. Paths are under
`trainworld/sim/src/track/` unless they start with `trainworld/` or `docs/`.

## Step 0: measure first (builder, about 15 min, read-only)
- **What:** on the held saves, per save: running rail lines; line ends that run more than 450 m past their last stop
  before reversing (line id, station, km); running lines with an end station that can't turn trains (`turnless`), i.e.
  lines that use a lent turn point today, with the km of their turn where it comes back through the stop; lines already
  on v0.4 turning (`line_legacy_ends`) and already broken.
- **Script:** a temporary test-only probe `wasm/t6705_probe.rs` (test `t6705_measure`, `#[ignore]`), hooked in the
  way T-6706's was, cut down from `artifacts/trainworld/scratch/s6706/t6706_probe.rs`: keep `entry_len`, `run_past`,
  the per-save thread loop with `mend_tests::load_real` and the `out-<n>.txt` skip-if-done files; drop `trace_lay`,
  `diag_end`, `diag_walk` (the slow replay). Prints one row per flagged line and a per-save summary line.
- **Saves** (one per game, list file `artifacts/trainworld/scratch/<tree>/saves.txt`, one absolute path per line): from
  `artifacts/trainworld/held-saves/saves/`: game-day-324, game-day-212, world-sandbox-day-73, delhi-day-244,
  seoul-day-26, niigata-day-26, niigata-day-5, niigata-day-1, sydney-day-3, berlin-day-2, new-york-day-1,
  helsinki-day-121, sao-paulo-day-925, shanghai-metro-reality-dalex-day-8, new-york-boblovespi-day-511, then
  a-realistic-united-korea-gloomilktea-day-1737 and polska-day-15922 last (large; T-6706 didn't finish them).
- **Command** (from the tree root):
  `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6705_measure --ignored --nocapture --save ../../artifacts/trainworld/scratch/<tree>/saves.txt`
  `worker_allowlist.py` says allowed for Gemini and Claude in this relative form; the absolute `C:/...` form is refused.
- **Stop at 20 min**: report the saves done (the probe resumes where it left off). Delete the probe and its hook
  before reporting. Results: a table in `trainworld/notes/T-6705.md`; raw rows stay in the scratch folder.
- The orchestrator shows the counts to her with the R27 wording below; the build starts after.

## Simplest model and invariant
- **Invariant: a run's end turn happens at its end station.** After a train leaves its run's first stop without
  reversing (the `FRESH` bit of `TurnState`), its one turn must come within that stop's reach: the switch it reverses
  through, or the track end or platform it reverses at, lies within the platform reach plus 450 m (`THROAT_MAX_M`,
  the same 450 m R80 searches) along built track. Out of reach no reversal of any kind is allowed while the turn is
  owed. Nothing lends a turn: an end station that can't turn trains just has no turn, so the line shows broken.
- Today the owed turn is free anywhere (`TurnState::reverse` returns `RunEnd` for any shunt, track end or platform),
  and a turnless end hands it to a turn point on the next stretch (`Lends`, `Turn::Lent`, `match_lent`). Both become
  one bounded rule in the one place that already owns run-end turns (`TurnState`), read by the router, the line check
  and the service build alike, so the three can't drift.
- **Why nothing simpler:** pruning `FRESH` states that leave the reach would break balloon ends and open ovals, which
  carry on without reversing (R95); a cap only on the free `RunEnd` would let the same run-past back in as a `Bare`
  partway reversal costing one more turnaround. Reusing R80's pair walk as the reach ties two rules to one walk that
  T-5951 is changing; a metres-bounded node walk is a superset of R80's spots, so no turnback R80 lays is refused.
- **Fallback only, as she asked:** where a turnback fits within 450 m the router already prefers it (quicker); the
  bound bites only where nothing turns near the end.
- **Rows: 0 added, 0 removed, 2 reworded (R27, D6).** Lending code and `turnless` go.

## Track rules (to her with step 0's counts)
- **R27**, old (master): "A train turns back only at a stop, a track end, a turn point an end stop lends, or a train
  length plus 40 m past a branch." (Her 12-16 00:30: the junction clause is not a rule; T-5951 leaves R27 unchanged.)
  New, whichever of T-5951 and T-6705 lands first: "A train turns back only at a stop, at a track end, or a train
  length plus 40 m past a branch. At a line's end it turns within 450 m of its last stop's platform." Code column: drop `end_turns_on`'s
  lending role, add `net/validate.rs` `end_reach`, `TurnState::reverse`, `check_route_with`; Check adds the new test.
- **D6**, old: "Loaded lines without crossover space on built track turn at the last stop without added delay under an
  alert, and each new update retries stopped lines and legacy turns once."
  New: "Loaded lines that can't turn back on built track within 450 m of an end turn at that end's last stop without
  added delay under an alert, and each new update retries stopped lines and legacy turns once." Text only: no D6 code
  changes. After T-6668's second landing the retry clause is gone; after its third D6 is gone and there is nothing to
  reword.
- docs/track-and-service.md "Reversing partway" (about :1835): "at a lent turn point" goes; add that a run end's turn
  lies within 450 m of the platform; the T-3595 sentence (a station at a track end turned at without stopping) gains
  "within that reach". The module comment at the top of net/cycle.rs drops its lending sentence.

## Changes
- **net/validate.rs**
  - New `Network::end_reach(stop)`: the nodes within `platform_reach(stop) + THROAT_MAX_M` of station `stop` along
    built track, any direction, through any node; a small bounded Dijkstra, sorted node list.
  - `Turn`: `Lent` becomes `Far` (an owed turn out of reach); `covered` is `RunEnd` only.
  - `TurnState`: `START`, `END`, `SEG`, `lent`, `can_lend` and the `ends` parameters go; `needs_stop` is `FRESH`.
    `reverse` takes `near: bool` and, owing the turn and not `near`, returns `Far`; the lend branch goes. `depart`
    loses `lent`.
  - `Lends` and `turnless`: deleted.
  - `run_turns`, `end_turns_on`, `open_end_turns`: no `lent` threading. `run_turns` works out `near` for a reversal
    only while the turn is owed and off the stop (a shunt's switch from `shunt_span`, else the reversal's node),
    computing `end_reach(stops[0])` lazily once per call. `end_turns_on` returns (covered, far).
  - `check_route_with`: beside `line_gap`, under the same `!cycle_lenient` gate, any `Far` turn in either run gives
    `Issue::NoWayBack` (the app shows "Trains can't turn back at the end of this line. Add a crossover near the end
    station."). The load mend closes the lenient window before it picks failing lines, so old saves' run-past lines
    go to the mend.
- **net/cycle.rs**: `Pass` holds `reach: [Vec<u32>; 2]` (end_reach of stop 0, and of the k0 stop for run 1) instead of
  `lends`; `search` passes `near` (the state's end node in `reach[run]`) to both `reverse` calls; `allowed` refuses
  `Far`; the `point` test is `turn_end(n)` only; `TurnCosts::of` drops `Lent`. `price_visits`, `lap_price`: drop the
  `lent` argument.
- **perdir.rs**: `match_lent` deleted; `match_run_passable` uses `match_kept` alone.
- **runs.rs `reversals_ok`**: takes the far list and refuses any reversal in it (was: allows the borrowed ones).
- **service/build.rs**: `build_run` and `rail_line` drop `lent` (the swap, and the `!lent[r]` term in `end_short`).
- Not touched: `mend.rs`, `saves.rs`, `turns.rs` (the load mend and v0.4 trials work as now), and every file T-5951
  edits (`shunt.rs`, `pair_walk.rs`, `net/propose.rs`, `wasm/turns.rs`).

## Readers, from a search (master 1370a8fbe)
| Thing | Defined | Readers | Owner |
|---|---|---|---|
| `Turn::Lent` | net/validate.rs:10 | validate.rs:21, :100, :736; net/cycle.rs:315 | validate.rs |
| `Lends` | net/validate.rs:32 | validate.rs:749; net/cycle.rs:652 | validate.rs (goes) |
| `can_lend` / `needs_stop` | net/validate.rs:82, :86 | validate.rs:87, :98, :759; net/cycle.rs:836, :849 | validate.rs |
| `TurnState::reverse` | net/validate.rs:90 | validate.rs:765; net/cycle.rs:838, :840 | validate.rs |
| `TurnState::depart` | net/validate.rs:58 | validate.rs:751; net/cycle.rs:807 | validate.rs |
| `turnless` | net/validate.rs:651 | validate.rs:40, :43; perdir.rs:300; tests her_cases_tests.rs:313, wasm/balloon_tests.rs:164, :198, :231, :241 | validate.rs (goes) |
| `turn_point` (stays) | net/validate.rs:643 | validate.rs:98, :661; net/cycle.rs:849; perdir.rs:300 (all go); wasm/mend.rs:81 (stays) | validate.rs |
| `run_turns` | net/validate.rs:742 | validate.rs:734, :779; net/cycle.rs:1281, :1309 | validate.rs |
| `end_turns_on` | net/validate.rs:731 | validate.rs:727; service/build.rs:232 | validate.rs |
| `reversals_ok` | runs.rs:170 | service/build.rs:235 | runs.rs |
| `lent` arrays | net/validate.rs:58, :731, :742, :777 | service/build.rs:69, :232, :511-525 | goes |
| `match_lent` | perdir.rs:294 | perdir.rs:276 | goes |
| `check_route_with` | net/validate.rs:517 | validate.rs:438; perdir.rs:703, :706; save/migrate_runs.rs:117 | validate.rs |
| `THROAT_MAX_M` | throat.rs:29 | shunt.rs:10, :122; stubturn.rs:70, :265, :321 | throat.rs |
| `platform_reach` | net/stations.rs:1042 | shunt.rs:78 | stations.rs |

## Deletes
- `Turn::Lent`, `Lends`, `TurnState`'s `START`/`END`/`SEG` bits, `lent`, `can_lend`, `turnless`, `match_lent`, every
  `lent: &mut [bool; 2]` parameter and its swaps.
- R27's lent clause; "at a lent turn point" in track-and-service; the lending sentence in net/cycle.rs's module doc.

## What the player will see
A line whose end station has no turnback within 450 m no longer runs on to reverse at a far branch, track end or
station (her game-day-324 lines ran 0.5-100 km past). Ending a line there is refused, as it is today where nothing at
all turns. A track edit that leaves a running line no turn within 450 m (removing its crossover) lays one where it fits
(auto crossovers on) or leaves the line broken with "Trains can't turn back at the end of this line. Add a crossover
near the end station." A line ending at a station that can't turn trains (one-way single track, like an airport loop
station such as Heathrow T4) no longer borrows the next station's turn: it shows broken the same way; ending the line
at the station where trains turn makes it run. Building track on from a line's end to a station far beyond no longer
moves the line's turn out there (T-3595 case): it turns at its own end station. Old saves: run-past and lent-turn lines
get a crossover at the end station where one fits, else v0.4 turning there with the existing alert "Trains turn back
at {station} without a crossover." (until T-6668's third landing, then broken). No new player text. Changelog (track):
"Lines no longer run past their last stop to turn back. Where no crossover fits within 450 m of the end, the line
shows broken." This changes how lines route: the orchestrator files the big-design ack.

## Not asked for
- When an edit is refused for want of any turn, the message can be "No way back from this station on one-way track."
  even on two-way track. Reword it to "Trains have nowhere to turn back at this station."?
- Real stations often have a headshunt 500-800 m out. Let a bare track end count up to, say, 800 m?
- The broken alert could name the station: "Trains can't turn back at {station}."?

## Edit time and derived state
- **Edit time ok.** Two bounded walks of about 450 m per router pass, and at most one per `run_turns` call, only when a
  run reverses away from its stop; no whole-world scan, nothing per pair or per line beyond what runs now.
- **Derived state: none.** The reach is worked out when asked, never stored.

## Tests and done command
- **New, turns_tests.rs `t6705_a_line_turns_back_within_450_m_of_its_end`**: `scenes::straight` double track, auto
  crossovers off; A's platform 100 m from the west track end, E's in the middle with track going on 2.4 km to a bare
  end. Shown on the base in the same run: [A, E] runs, turning 2.4 km past E. After: the line is refused (or broken
  with `NoWayBack`). A crossover drawn (`draw_xo`) 200 m past E's platform: the line runs, turning there. Moved to 700 m
  past: refused again.
- **Expected results that change (her 23:55 call; listed here for the close check):** wasm/balloon_tests.rs
  `t5426_tallinn_balloon_first_two_stops`, `t5426_tallinn_two_way_trunk_lent_turn`, `t5426_heathrow_t4` (its
  [T4, T23] half; the half with Hatton Cross in the line still runs), `t5426_lent_reversal_only_from_turnless_end`,
  `t5426_heathrow_bare_west_end_lent_turn`, `t5426_tallinn_line_runs`, and `t5695_run_end_turnaround_counted_once`'s
  Tallinn half: each becomes broken with `NoWayBack` (or no cycle), renamed `t6705_...`, `turnless` asserts dropped.
  If any instead runs within 450 m, keep it running and say so.
- **Guards, unchanged:** her_cases_tests.rs `her_t5348_turn_past_crossover` (layout 5: a fresh shunt after a
  turnless stop 0, near the stop), `t5426_tallinn_dead_end_trunk`, turns_tests.rs (t6390, t6323, t6313, t6671),
  stubturn_tests.rs, wasm/tests/route_tests.rs `blueprint_past_a_headshunt_leaves_the_line_running`.
- `built_past_a_headshunt_to_a_station_leaves_the_line_running` (T-3595): if its far station is more than 450 m past
  the end stop, its expectation changes to "turns within 450 m of the end stop, or broken": stop and report the
  metres first.
- Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`; `agent_cargo.py wasm`; `node
  trainworld/checks/held-saves.mjs`; `node trainworld/checks/gates.mjs --change fix`.
- **Stop rules:** a guard's turn moves or breaks: stop, report it with seconds before and after. held-saves: lines
  that change should be those step 0 listed, each now shorter (a crossover), on v0.4 turning, or broken; any other
  changed line: stop and report (save, line, station, km). The listed ones are the orchestrator's to pin with
  `--why "T-6705: her 12-15 a-45 and 23:55, no run past the last stop, no lent turns"`.

## Production files
- trainworld/sim/src/track/net/validate.rs#Turn#Lends#TurnState#turnless#end_reach#end_turns_on#run_turns#open_end_turns#check_route_with
- trainworld/sim/src/track/net/cycle.rs#Pass#search#of#price_visits#lap_price
- trainworld/sim/src/track/perdir.rs#match_run_passable#match_lent
- trainworld/sim/src/track/runs.rs#reversals_ok
- trainworld/sim/src/track/service/build.rs#build_run#rail_line
- trainworld/sim/src/track/wasm/turns_tests.rs#t6705_a_line_turns_back_within_450_m_of_its_end
- trainworld/sim/src/track/wasm/balloon_tests.rs#t5426_tallinn_balloon_first_two_stops#t5426_tallinn_two_way_trunk_lent_turn#t5426_heathrow_t4#t5426_lent_reversal_only_from_turnless_end#t5426_heathrow_bare_west_end_lent_turn#t5426_tallinn_line_runs#t5695_run_end_turnaround_counted_once
- trainworld/sim/src/track/her_cases_tests.rs#her_t5348_turn_past_crossover (the `turnless` assert only)
- trainworld/docs/track-rules.md, trainworld/docs/track-and-service.md

## How it fits T-5951 and T-6668
- **T-5951** (building, tree t5951): leaves R27 unchanged (her 12-16 00:30) and changes `shunt_walk`, `far_turn_run`, `far_cand`,
  `lay_candidate`; T-6705 touches none of those. It lets more ends turn within 450 m (6 of T-6706's ends), so fewer
  lines fall to T-6705's broken case. Launch the build after T-5951 lands, so its pinned held-save routes are the base;
  step 0 can run now on master. If T-5951 stalls, T-6705 lands first with the same R27 wording.
- **T-6668**: T-6705 adds no load or v0.4 code. Its old-save fallback is D6's existing mend (crossover first, then
  v0.4 turning trials), which T-6668 removes: after T-6668's second landing a current save's run-past line is no
  longer retried on the first load of an update and shows broken; after its third, old saves' lines that would need
  v0.4 turning get a free crossover where one fits and otherwise show broken. So the "Old saves turn at the last
  station by v0.4 turning" in T-6705's Context holds only until T-6668's third landing, and nothing T-6705 builds is
  thrown away by it. Overlap: net/cycle.rs `search` and net/validate.rs `check_route_with` (beside `line_gap`'s ends
  argument), rebase only.

## Estimate and builder
- Step 0: about 15 min, Sonnet builder or the build's own builder.
- Build: about 95 min, Gemini Neon. Similar: T-6537 (+193/-156), T-6671 (+243/-176), T-6390 (+144/-74, about 75 min).
  Here roughly +90/-170 plus seven test flips and one fixture. If it runs long, split at a safe boundary: the lending
  deletes first (mostly deletions and the test flips), then the reach as a follow-up task.

VERDICT: simplest
edit time ok
derived state: none
visible: as asked (no run past the last stop; lent turns go, those lines show broken); three ideas in Not asked for

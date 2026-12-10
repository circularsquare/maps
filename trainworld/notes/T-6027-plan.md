# T-6027 plan: changing ends is priced and counted the same everywhere

Written 12-10 against master f52ae5bf2 (T-6021 landed as 7c5dac1fe). Merge G3 (her 12-10 yes): T-6027's one price,
T-5986 (first turn past a run's end), T-6026 (close stores circle). Paths under `trainworld/sim/src/track/`. Nothing
here was run. One landing, about 115 min; if it runs long, step 3 (T-5986) is dropped first and filed back.

## Which number is real time
The **180 s** one. The sim stands the line's turnaround (`LineData::turnaround_s`: 180 s rail, 120 s tram) at every
change of ends: at a run end (`service.rs` `close_stand`), at a partway stop *instead of* its dwell
(`service/build.rs` `stand_times`, "the turnaround where trains reverse"), and at a bare end partway (`with_ends`,
`run.ends`). Only the router prices it differently: dwell + `TURN_MIN_S` = 90 s at a stop, `TURN_MIN_S` = 60 s at a
bare end, shunt or second turn (net/cycle.rs, net/propose.rs). `TURN_MIN_S` is really the timetable's least stand at
a far end (R28, timing.rs); its use as a route price is the odd old number (her 12-09 rule).

## Simplest model and invariant
- **Invariant:** every change of ends costs the router what the train stands for it in the sim: the line's
  turnaround, which at a stop replaces that stop's dwell. A run's first change of ends before it reaches its next stop
  is its end's turn, paid once. A loop's kind is the act that made it: Close loop stores Circle, turning an end stores
  Balloon; only a loop with no kind is chosen by cost.
- **One price, one owner:** `TurnCosts::change_ends(at_stop)` = `terminus_s`, or `(terminus_s - dwell_s).max(0)` at
  a stop where the train would stand its dwell anyway (the router leaves mid-stop dwells out of every cycle; `.max(0)`
  keeps A* costs non-negative when a player sets turnaround below dwell). Every route price of a reversal reads it.
- **Store, don't count:** the close act writes `loop_kind = Circle`; `route_lap`'s Either key loses its reversal count.
- Nothing simpler: deleting the partway price leaves reversals free (lines zigzag); charging 180 s at a stop
  overcharges the 30 s dwell the train stands anyway; keeping Either's count is the count T-6026 removes.

## Changes
**Step 1, one price (T-6027)**
- net/cycle.rs: `TurnCosts::change_ends`, doc says the invariant. Readers:
  - `Pass::search`: `bare` (non-fresh) and the at-stop partway `turn_s`; the close's second turn (`used0 && rev`)
    is a bare change of ends at stop 0's own end.
  - `Pass::next`: a far-flavour crossover candidate (`cand.far.is_some()`) changes ends at its bare end R, not at
    the platform: it costs `change_ends(false)` where `turn_s` is nonzero, 0 where the turn is free. Near candidates,
    turn moves and `stub_steps(st, turn_s)` keep `turn_s` unchanged (a stub turn's R may be the station itself, where
    the stop price is right, and at a bare end `turn_s` is already the bare price). Today the far turn pays the stop's
    90 s plus 60 s at R; the sim stands once, at R. (Neon check gap 1.)
  - `cycle_cost` and `lap_price`: the mid-stop and bare prices.
  - Module doc, `TurnCosts::dwell_s` doc, `lap_price` doc: the price sentence.
- net/propose.rs: `into_cands` (mid stop) reads `change_ends(true)`; `cands` loses `reverse` and its `end` parameter
  (the caller prices far turns); callers cycle.rs `next`, `search`, propose.rs `into_cands`.
- net/validate.rs `end_turns` doc: the close's "+60 s" becomes "+ the turnaround".
- params.rs `TURN_MIN_S` doc: route price only in the old hop router (paths.rs, goes with T-5687).

**Step 2, close stores circle (T-6026)**
- wasm/lines.rs `set_stops_data`: when the line's stops are open and `order` closes them, `loop_kind = Circle`.
  The close marker's `setStops` and `close_offer` share this function (R36), so preview and edit agree.
- wasm/route_search.rs `close_offer`: drops `ld.loop_kind != Circle` (now always Circle). Its and `turn_offers`'
  partway counts stay: they say a marker goes round (T-6021 plan section 4).
- net/cycle.rs `route_lap`: Either key is real seconds alone, circle `cost_s + dwell_s` (it stands its dwell at
  stop 0) against balloon `cost_s` (its turnaround included), tie to circle. `lap_price` returns cost only.
- wasm/platforms.rs `unset_moved_kind`: unsets only a Balloon (`d.loop_kind == LoopKind::Balloon`), whose first stop
  is its turning end; a Circle has no distinguished first stop and keeps its kind. No other condition: stems grow only
  on balloons (`slot_orders`) and Sort stops skips closed loops (Neon check). Needed: once Either stops counting, a
  long ring losing its first stop would become an out-and-back, against DECISIONS 2026-11-24 (T-4223).

**Step 3, first turn past a run's end (T-5986), done last**
- net/validate.rs `end_turns_on`: a run's first reversal is its end's turn when it comes before the run reaches its
  next stop (`k <= first_in`, `end_bounds` has it), even past or at another of the line's stops: the
  `fresh &= !stops.contains(&node)` line and `off_stop` in the fresh branch go. The sim (`build_run`) follows.
- net/cycle.rs `Pass::search`: FRESH ends on reaching the next stop's node (`aim[ku].0`) or on a reversal, no longer on
  passing any stop node; `bare` is 0 while FRESH except at that node. Router and `end_turns` stay equal (t5695).
- net/cycle.rs `cycle_cost` and `lap_price`: test the end turn (`et[r].contains(&k)`, `end_turns.contains(&(i + 1))`)
  before `is_mid_stop`, so a fresh end turn at another of the line's stops costs 0 as in the router and the sim
  (Neon check gap 3; harmless today, since `end_turns` holds no stop until this step).

## Readers, from a search (master f52ae5bf2)
| Thing | Owner | Readers |
|---|---|---|
| reversal price (`TURN_MIN_S`, `dwell_s + TURN_MIN_S`) in the one router | net/cycle.rs `TurnCosts` | cycle.rs:632, :646, :684, :910, :912, :940, :944; propose.rs:108, :187; docs cycle.rs:7-8, :231, :921-923; params.rs:593-596 |
| `TURN_MIN_S`, other uses (stay) | params.rs | timetables: gap_pass.rs:683, move_train.rs:107, service.rs:412, :940, spacing.rs:352, :354, timing.rs:398, :465, :570; old hop router: paths.rs:867, :987, :1007, :1015 |
| `TurnCosts` (shape kept) | net/cycle.rs:228 | cycle.rs:50, :107, :237, :251; net.rs:1704; 19 test literals in cycle_tests, save/tests, balloon_tests, stubturn_tests, turn_tests, wrongway_tests, impact_tests (no edit) |
| `cands` `end` parameter | propose.rs:65 | cycle.rs:549, :672; propose.rs:188 |
| `stub_steps` price | stubturn.rs:298 | cycle.rs:544 (changes); paths.rs:905, :987 (old router, no edit) |
| `lap_price` | cycle.rs:925 | cycle.rs:824 (`.1`, goes), :883 |
| `LapMode::Either` | cycle.rs:296 | cycle.rs:63, :818, :824-826, :881; cycle_tests.rs:291; save/tests.rs:2176 |
| `partway_reversals` (stays) | validate.rs:689 | cycle.rs:77 (E10), :947 (goes); validate.rs:700, :716; route_search.rs:248; cycle_tests.rs:431, :447, :485, :501, :513 |
| `set_stops_data` | wasm/lines.rs:26 | lines.rs:64; route_search.rs:264; stand_in_tests.rs:114; closing `set_stops` in tests: stop_pass_tests.rs:183, :200; stop_edit_tests.rs:173; route_tests.rs:361 |
| `unset_moved_kind` | wasm/platforms.rs:468 | platforms.rs:479 `settle_edit` <- lines.rs:1137; platforms.rs:543, :563, :581, :663 |
| `end_turns_on` | validate.rs:619 | validate.rs:614 (`end_turns` <- cycle.rs:928, validate.rs:691), :682, :684 (`open_end_turns` <- cycle.rs:898, validate.rs:702); service/build.rs:181; tests balloon_tests.rs:226, :336 |
| FRESH | cycle.rs:339 | cycle.rs:606, :629, :632, :697, :700, :707-709 |

## Deletes
- cycle.rs: every `TURN_MIN_S` read; `lap_price`'s count and the Either key's count; Either's "turnaround left out".
- propose.rs: `reverse` in `cands` and its `end` parameter.
- route_search.rs `close_offer`: the `loop_kind != Circle` test.
- validate.rs `end_turns_on`: `fresh &= !stops.contains(&node)`; `off_stop` in the fresh branch.
- docs/track-rules.md: "(target: T-6027)".

## What the player will see
Reversing partway now costs a line what its trains really stand for it, the turnaround (3 min rail, 2 min tram),
the same as turning back at an end. Lines reverse partway less: going round a loop or on to a turnback wins where it
is up to 150 s longer (rail; was 90 s), and up to 180 s where the reversal is at a bare track end (was 60 s).
**Turn around loop** markers come back at end stops for rail loops up to about 150 s longer than reversing there
(T-6021 cut them to about 90 s; tram unchanged at 90 s). **Close loop** markers: as now; the loop closes as a circle
because the click says so, and a circle whose first stop is removed stays a circle. A train turning past its line's end
through another of its stations stands its turnaround once, not twice, so its round trip is 3 min shorter.
Lines no edit touches keep their route. No new player text. This changes how lines route: the orchestrator files an
ack (her 12-09 rule covers it). Changelog, two raw items (`tools/changelog.py add`, area track): partway reversals
cost a line's turnaround; `--fix` turning past an end through another station is no longer timed twice.

**NYC figures:** load keeps stored routes, so step 1 moves only lines the load reroutes (re-split, ring lap 1, stops
off path) and step 2 none. Step 3 moves every line whose first turn past an end runs through or turns at another of
its stations (round trip down one turnaround). One diff after all three: total rail trips, lines moving most, and
lines whose round trip changed.

## Edit time
No new scan. `change_ends` is arithmetic; `aim[ku]` is stored. Dearer reversals prune A* sooner. `close_offer` routes
once (Circle) instead of circle plus balloon. No whole-save work per edit or preview.

## Derived state
None new. `loop_kind` is stored by the act (close) instead of derived after routing; `unset_moved_kind` clears it in
fewer cases.

## Production files
net/cycle.rs, net/propose.rs, net/validate.rs, params.rs (doc), wasm/lines.rs, wasm/route_search.rs,
wasm/platforms.rs; tests: net/cycle_tests.rs, wasm/turn_tests.rs, wasm/tests/route_tests.rs, wasm/balloon_tests.rs,
wasm/stop_pass_tests.rs, wasm/stop_edit_tests.rs;
docs/track-rules.md (top paragraph; R27 check list), docs/track-and-service.md ("The first reversal after a run
end's stop", "may reverse at a hop's first stop for ... `TURN_MIN_S`", the Loops sentence "never turns a circle into a
balloon"), DECISIONS.md (Track, top: "2026-12-10 (T-6027, her 12-09 rule): a change of ends costs the line's
turnaround everywhere, replacing the dwell at a stop; Close loop stores a circle"), changelog/next.json,
notes/T-6027.md.

## Tests (each shows one claim)
- New `t6027_a_change_of_ends_costs_what_the_train_stands` (balloon_tests.rs, beside t5695): 12 km teardrop
  (`teardrop_tail_len(12_000.0)` + `draw_xo(2200, -2, 2050, 2)` as t6021's), balloon [First, Mid, First] reversing at
  Mid; turnaround 180 -> 300 s raises `cycle_cost` and the sim's `round_trip[0]` by the same 240 s (two changes of ends).
- turn_tests `a_loop_past_the_end_stop_turns_at_the_end_stop`: was 351.49 s reversing at M against 386.94 s around;
  the price adds 60 s at M, so expected: M offers tier 7 and `turn_end(id, m)` succeeds. Rewrite to that claim with
  both costs printed into notes/T-6027.md, only if reversing at M now costs more; otherwise stop and report.
- cycle_tests `t5672_...` part 2: comment "dwell + TURN_MIN_S" -> the at-stop price; asserts unchanged.
- route_tests `a_long_stretch_without_stops_still_closes`: unchanged, must pass (its count is gone). New
  `t6026_a_closed_circle_stays_one_when_its_first_stop_goes`, same fixture plus a station at `ns[3]`, r = 30 km:
  close, remove `ns[0]`, still `line_loop == 1` with no reversal.
- Two tests close an open line with a dead-end first stop through `set_stops`, which now means Close loop (a circle)
  and is refused there (Neon check gap 2). Each reaches its state by the player's balloon path instead, asserts kept:
  - stop_pass_tests `a_loop_whose_way_back_runs_past_its_stops_stops_there_too`: build the line with
    `set_line_with_trains(id, &[a0, b, m, k, a0], ..)` (a new line, kind unset) instead of open line + `set_stops`;
    still `[a0, b, m, k, m, b, a0]`.
  - stop_edit_tests `a_loop_that_only_goes_out_and_back_ends_where_it_turns` (the `set_stops(id, &[a, m, k, m, a])`
    after the cross on K): re-add K with `add_stop(id, k)` (the map click); still `[a, m, k]`, no reversal, no limiter.
  If either rewrite gives other stops, stop and report; don't change the asserts.
- Step 3, new `t5986_first_turn_past_an_end_is_the_ends_turn` (balloon_tests.rs): `ring_of(Tracks::new(2))` as
  T-5685's ring (artifacts/trainworld/review/t5685-ring-reversal-2026-12-09.md): [0,1,2,3] with auto crossovers,
  built, auto off, `set_stops` [0,1,2,3,4]; the turn for 4's end is in `end_turns`, `line_dwell_split[1]` is two
  turnarounds, router cost equals `cycle_cost`. Before editing validate.rs, print the master count: if it is 0 the
  ring doesn't show the bug: drop step 3 and report. balloon_tests.rs:336 (reversal after serving First) stays partway.

## Done command, stop rules
- Before any edit: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture`;
  record NYC and Tallinn running/mended/stopped.
- After step 1: `agent_cargo.py test turn_tests stop_pass_tests balloon_tests cycle_tests`. A failure other than the
  turn_tests rewrite above stops the run with its first failing assert.
- After step 2: `agent_cargo.py test route_tests stop_edit_tests stop_pass_tests loop_tests save`. A test expecting a
  circle to become a balloon after its first stop moved: stop and report.
- After step 3: `agent_cargo.py test --full`. A test asserting a partway count that now counts a first turn before the
  run's next stop as the end's: rewrite to the new count, reason in notes. Any other failure: stop and report. If step
  1-2's full run already needed a rerun, land without step 3 and report it as left.
- End: t5531 again, counts equal the first run's; `node trainworld/checks/gates.mjs --change fix`.
- Budget: "Trip figures, sim", `--full` (routes move). No wasm build, no app typecheck. NYC figure diff is the
  orchestrator's at landing.

## Estimate
Similar: t6021 83 min (+57/-72, launches.jsonl:615, landings.jsonl:426), t6017 70 min (+93/-91), t6019 48 min.
About +115/-50 production and tests, 3 new tests and 3 rewrites, docs, 2 changelog items, 2 full runs: **about 120
min**, Gemini Neon. At the 120-min cap; step 3 (about 35 min) is the part to drop.

edit time ok
derived state: none new (loop kind stored by the close act)
visible: partway reversals cost the turnaround; Turn around loop back up to ~150 s loops (rail); Close loop unchanged; turning past an end through a station timed once
gaps: Neon check's three folded in (far candidates only, two set_stops tests rewritten, end turn before mid stop) plus its simpler `unset_moved_kind`; the offers' partway counts kept on purpose; the old hop router's TURN_MIN_S left to T-5687; `cycle_cost` prices a reversal at an out-of-order stop node at the stop price where the router charges the bare one (today's mismatch, untouched)
VERDICT: simplest

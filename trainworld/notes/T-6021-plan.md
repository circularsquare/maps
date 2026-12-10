# T-6021 plan: normal lines may reverse partway when that is quicker

Written 12-09 against master c28f115ad (T-5684 landed). Builds on top of T-6017 (notes/T-6017-plan.md) and T-6019
(notes/T-6019-plan.md), which land first: T-6019 deletes `fits` (with `moved`, `now`) in `route_on_track_in` for every
line, and the `choose_runs` pre-check in `plan_click`'s end extensions. Paths are under `trainworld/sim/src/track/`.
Nothing here was run.

**Amended at landing (orchestrator 12-09 ~23:55, after the close check, artifacts/trainworld/review/close-check-T-6021-2026-12-09.md):**
`resplit_routed`'s cost gate compares like with like, cost per lap (`cycle_cost / laps`), so a re-split that changes the
line between one and two laps is still priced; it never skips the gate.

**Amended after the Code-written review (notes/T-6021-review.md; orchestrator's answer 12-09 ~23:05, part of this
plan):** exact lines keep "no partway reversal", since the direction an exact line runs is part of what stays fixed
(her 12-09). So `no_partway` is not deleted: it becomes one bool on the cycle input set from the line's exact flag
(read in `CycleInput::of`, `Pass::search`, `CycleInput::route` and `route_via_cand`), `LapRules` still folds into
`LapMode`, and row E10 becomes an exact-line row instead of going. Add one test: an exact balloon and an exact circle
route exactly as before. Normal lines change as the rest of this plan says.
Her words: "yup! def. would make it simpler too" (audit question 4.1, reading A); "in nonexact mode whatever".

## Simplest model and invariant
- **Invariant:** no routing choice counts partway reversals. A reversal costs what the router already charges it
  (dwell + `TURN_MIN_S` at a stop, `TURN_MIN_S` elsewhere), and the cheapest cycle wins. Counting reversals stays only
  where something is shown or offered (icons, capacity, the loop offers below).
- **Nothing is stored or repaired.** Each cap is a second ranking key or filter laid over a cost the router already
  has; the fix is deleting the key. The one place that needs a comparison back (E20's re-split) compares the same
  cost the router uses, `Network::cycle_cost`, so there is one measure.
- **Why not just delete E20 too.** E20 guards a derived stop split, not a route: the re-split puts a run back at its own
  station, and the router then reaches it however it must. Without any gate, T-5529's kerbside line takes two
  reversals to stand at N instead of S, which is slower: that breaks "the quickest cycle wins" the other way. Gating on
  cycle cost keeps whichever split is quicker. Storing the split once is T-6023's job (autofill on the one router); E20
  folds into that writer there (notes/T-5529-design2.md section 2).

## Scope: the audit's rows 7, 8 and 9 (row 4, `fits`, is T-6019's)
1. **E10, the router's `no_partway`** (net/cycle.rs): the handed lap's no-reversal bound, its fallback search, and the
   copy of the fallback in wasm/vias.rs `route_via_cand`.
2. **E20, `resplit_routed`'s reversal compare** (runs.rs): becomes a cycle-cost compare.
3. **Row 9, `choose_runs`' `base_no_rev`** (wasm/platforms.rs, three passes): deleted; its `one_track` parameter goes.
4. **Row 9, the turn and close offers** (wasm/route_search.rs `turn_offers`, `close_offer`): looked at and **kept**,
   the one call here the orchestrator may want to overrule. They do not route; they decide whether to show a loop
   marker. Once E10 is gone, a turned line whose cheapest lap reverses at a loop stop is an out-and-back labelled a
   loop, and its cost is always below the open line's (a partway reversal is dwell + 60 s against the 180 s
   turnaround it replaces). The count is what makes the marker mean "goes round". Deleting it would offer turns that
   don't turn. Docs keep track-and-service.md's "has no more partway reversals" sentence for the offer.

**Also kept (two more copies, with owners):**
- `route_lap`'s Either key (net/cycle.rs, "fewer partway reversals, then less running": the unwritten half of L5).
  Dropping it turns a ring with a long stopless closing arc into a balloon reversing at its last stop, so Close loop
  stops being offered there (`a_long_stretch_without_stops_still_closes`, T-4223). That needs the close act to store
  Circle first: a follow-up task (below).
- The old stop router's copies: `best_slot_among`'s `base_no_rev` and `order_cost`'s 5 km per reversal
  (`REVERSAL_INSERT_M`, wasm/route_search.rs), `one_way_insert`'s turn count first (wasm/lines.rs), `leg_run` and
  `take_legs_with` (perdir.rs), `via_slot`'s `base_revs` (wasm/vias.rs). They go with the old router (T-5686, T-5687,
  T-6023). Until then the stop markers (`tiers_in` -> `best_insert`) may still refuse a stop the click now takes
  (R36 row 21, T-5683).

## Changes
- **net/cycle.rs**
  - `LapRules` goes; `CycleRuns::lap` and `CycleInput`'s `lap` become `LapMode`. Every `c.lap.mode` reads `c.lap`.
  - `CycleInput::of`: the `hand_stops`/`hand_kind` block and `no_partway` go.
  - `CycleInput::route`: one `route_cycle` call, no fallback; its doc's L5 sentence goes.
  - `Pass::search`: `off_stop` is `!locked`; `end_turn` and `may_turn` go (a stop may always turn); the into-candidates
    condition loses `may_turn`. The comment on `no_partway` goes.
- **net.rs:** the re-export drops `LapRules`.
- **wasm/vias.rs `route_via_cand`:** one `route_cycle` call, as `CycleInput::route`.
- **runs.rs `resplit_routed`:** gains the line id. The gate, both sides spelled out:
  - base doesn't run (today's `!base_runs`), or the kept runs' `cycle_cost` on `base` is None: no gate, the candidate
    goes on to the existing same-split check, as today;
  - the candidate's `cycle_cost` (its `CycleInput::of` with the settled runs, priced on `cy_runs`) is None: return None;
  - both priced: return None where the candidate's is greater than the kept runs'.

  Doc rewritten. Callers pass `l`: world/impact.rs (two), world/load.rs, runs_tests.rs.
- **wasm/platforms.rs `choose_runs`:** `base_no_rev` and its three `continue`s go; the `one_track` parameter goes.
  Callers after T-6019: wasm/lines.rs `best_runs` (two calls; its `one_track` local goes), wasm/platforms.rs (three).
- **wasm/route_search.rs:** the `Turn` doc's "via `no_partway`, L5/E10" goes.
- **Tests** (each shows one claim)
  - `net/cycle_tests.rs` `t5788_teardrop_no_partway_goes_around`: same scene (12 km stem, crossover at Mid), routed
    through `CycleInput::route` with a stored lap that goes round the loop; it now reverses at Mid (cheaper). Renamed
    `t6021_a_rerouted_balloon_reverses_at_mid_when_quicker`.
  - `wasm/tracksel_tests.rs` `t3662_one_kerbside_piece_switched`: the `now <= was` reversal assert becomes "the line's
    `cycle_cost` after the switch is no more than its kept runs' on the post-switch net" (same `was` method as today).
  - `runs_tests.rs` `t5674_resplit_invariant_across_leg_flips` :675-676: values stay; messages cite the cost gate.
  - `wasm/perdir_tests.rs` `t4715_...` part 2: the facing-back one-track stop is now added (line runs, one partway
    reversal near the branch) instead of refused; `click_path` and `add_stop` asserts change together (R36).
  - `wasm/turn_tests.rs` `a_loop_past_the_end_stop_turns_at_the_end_stop`: expected to fail first at :139 (M's tier 7),
    since M gets a crossover at :133-135 and the turned lap now reverses at M. Rewritten to the new claim: M offers no
    turn (tier is not 7) and `turn_end(id, m)` is refused, with the two lap costs (round the loop, reversing at M)
    printed and copied into notes/T-6021.md. Other turn_tests asserts follow the stop rule below.
  - Mechanical: `LapRules { mode: X, no_partway: false }` -> `X`, `LapRules::default()` -> `LapMode::default()` in
    cycle_tests.rs, save/tests.rs, wasm/balloon_tests.rs; `.runs().lap.mode` -> `.runs().lap` at save/tests.rs:2123,
    :2175 and balloon_tests.rs:491.
- **Changelog:** one item through `tools/changelog.py add` (area: the closest to line routing), plain: lines that aren't
  set to exact stops may now reverse partway when that makes the round trip quicker; a stop on a branch facing back is
  added with a reversal instead of refused; Turn around loop is offered only where going around is the quickest way.
- **Docs**
  - docs/track-rules.md: E10 goes. E20 becomes "A re-split of a line's stops per run takes effect only where its cycle
    then costs no more than with the stops it has." (code and check unchanged).
  - docs/track-and-service.md (Stand-ins paragraph): "where that adds no partway reversal" becomes "where that makes
    its round trip no slower"; "and it reverses partway no more often than before" becomes "and its round trip is no
    slower than with the runs it has".
  - docs/test-scenes.md `teardrop_tail` row: "long-stem `no_partway`" becomes "long-stem reversal at Mid".
  - DECISIONS.md, Track, top: "2026-12-09 (Anita, T-6021): On a line that isn't exact no rule counts partway reversals:
    a reversal costs its dwell and 60 s, and the cheapest cycle wins. Loop markers still need the loop to reverse no
    more often than the line does now."
  - notes/T-6021.md: results.

## Readers, from a search (master c28f115ad)
| Thing | Owner | Readers |
|---|---|---|
| `LapRules` / `no_partway` | net/cycle.rs | cycle.rs:46, :75-79, :102, :135, :186-189, :253, :294-300, :648, :652, :777, :897; net.rs:1704; vias.rs:250-253; route_search.rs:278 (doc); cycle_tests.rs:171, :203, :259, :363-394, :424, :476; save/tests.rs:2073, :2110, :2123, :2175 (`.lap.mode`); balloon_tests.rs:202, :217, :282, :329, :345, :358, :491 (`.lap.mode`); `Default::default()` (no edit): stubturn_tests.rs:42, :54, :348; wrongway_tests.rs:75; impact_tests.rs:158 |
| Search result (no bound) | net/cycle.rs `route_cycle` via `CycleInput::runs` | cycle.rs:184, :190; turns.rs:229-230, :332, :361; vias.rs:249, :254; detour.rs:95, :111; impact.rs:54, :293; crossovers.rs:2306, :2339, :2375; platforms.rs:456 (`route_on_track_in`, so `route_existing` -> route_search.rs:265 `close_offer`, :324 `turn_offers`); stop_edit_tests.rs:196; every `CycleInput::on_track` (load.rs:71, :148, :180, :707; saves.rs:74; passing.rs:460; mend.rs:157; crossovers.rs:1853; turns.rs:293) |
| `resplit_routed` | runs.rs:754 | impact.rs:302, :350; load.rs:146; runs_tests.rs:631 |
| `choose_runs` | wasm/platforms.rs:539 | lines.rs:1080, :1087; platforms.rs:962, :1106, :1161 (:1099 goes in T-6019) |
| `runs_partway_reversals` (no production reader left after T-6019 and this) | net/validate.rs:696 | runs.rs:772-773 and platforms.rs:556, :567, :594, :616 (go here); tracksel_tests.rs:61, :87 (rewritten off it); exact_tests.rs:2363, :2418 |
| `partway_reversals` (stays) | net/validate.rs:689 | validate.rs:700, :716; cycle.rs:966 (`lap_price`, Either key); route_search.rs:248 (offers) |

`runs_partway_reversals` is then read by exact_tests only: named for the code health review, not moved here.

## Deletes
- net/cycle.rs: `LapRules`; `no_partway` in `CycleInput::of` with its `hand_stops`/`hand_kind` block; the fallback in
  `CycleInput::route`; `end_turn`, `may_turn` and the `no_partway` terms in `Pass::search`.
- wasm/vias.rs: the fallback in `route_via_cand`.
- runs.rs: the `runs_partway_reversals` compare in `resplit_routed`.
- wasm/platforms.rs: `base_no_rev` and `one_track` in `choose_runs`.
- wasm/lines.rs: `best_runs`' `one_track`.
- docs/track-rules.md: row E10.

## What each cap was holding up
- E10: turned lines kept going round their loop after later edits (`a_barbell_turned_at_both_ends_...`,
  stop_pass_tests.rs:102; t5788), and it kept the Turn around loop marker at an end stop with a turnback
  (turn_tests.rs `a_loop_past_the_end_stop_turns_at_the_end_stop`, first failing at :139). Slow path: a second full
  search whenever the bounded one found nothing (goes).
- E20: T-5529's left-hand toggle (two silly reversals); held now by cost (t3662, t5674).
- `base_no_rev`: T-4715's refusal (perdir_tests.rs:324-328), which flips.

## What the player will see
On a line that isn't set to exact stops, the game may now route it to reverse partway (at a stop, a track end or just
past a switch) whenever that makes the round trip quicker, including after an unrelated edit re-routes it. A line
turned round a loop at its end may start reversing at a stop on that loop instead, if that is quicker. A one-track
stop on a branch facing back the way the line came is now added, the line reversing to reach it, where before the
click was refused. A line kept on a stand-in platform of a station complex moves to its own station when the track
changes only where that is no slower. Lines no edit touches keep their route.
Fewer Turn around loop markers: at an end stop where trains can already turn back (a crossover or track end there), the
marker now shows only where going around the loop is quicker than reversing at that stop. The turned line's cheapest
lap would otherwise just reverse at the stop, which is no loop, so the marker is left out. Reversing partway at a stop
is priced at the dwell plus 60 s (90 s by default) against the 180 s turnaround at a line's end, so a loop more than
about 90 s longer than turning back loses. Before, the marker showed for loops up to about 180 s longer. Close loop
markers are unchanged (that check still asks for a circle). No new player text. One changelog item. This changes how
lines route: the orchestrator files an ack; her 12-09 answer covers the routing, but the marker change is a
consequence she hasn't seen.

## Edit time
No new scan. Loop lines whose stored lap had no reversal now search once, with turns allowed at every stop, inside the
same `CYCLE_SETTLE_MAX` cap; the second search goes. A re-split prices two cycles (`cycle_cost`, linear in the path)
only after a candidate routes, which on load is the few lines whose split changed. A stop click prices up to five
candidates as now; those `base_no_rev` skipped after routing now also take `line_cycle_cost` (linear). No whole-save
work per edit or preview.

## Derived state
None. Nothing new is stored; one comparison changes measure.

## Production files
net/cycle.rs, net.rs, runs.rs, wasm/platforms.rs, wasm/lines.rs, wasm/vias.rs, wasm/route_search.rs (doc),
world/impact.rs, world/load.rs; tests: net/cycle_tests.rs, save/tests.rs, wasm/balloon_tests.rs, runs_tests.rs,
wasm/tracksel_tests.rs, wasm/perdir_tests.rs, wasm/turn_tests.rs; docs/track-rules.md, docs/track-and-service.md,
docs/test-scenes.md, DECISIONS.md, changelog/next.json (through `tools/changelog.py add`), notes/T-6021.md.

## Done command, stop rules, fixtures
- Before any edit: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture`;
  record NYC and Tallinn ("N running, mended, stopped").
- First check after the cycle.rs and vias.rs deletes: `agent_cargo.py test turn_tests stop_pass_tests`.
  - Expected: `a_loop_past_the_end_stop_turns_at_the_end_stop` fails at :139. Rewrite it as in Tests, but only if the
    printed lap reversing at M costs less than the lap around the loop; otherwise stop and report.
  - Any other failure in these two files stops the run with its first failing assert and both lap costs, for the
    orchestrator's decision. Don't rewrite it.
- Then `agent_cargo.py test --full`.
  - A test asserting no partway reversal where its routed line now reverses and costs less encoded a cap: rewrite it to
    the cheaper route, reason in notes/T-6021.md. Same for an assert that a stop click is refused because it needs a
    reversal.
  - Any other failure, or a line that now reverses and costs more: stop and report.
- End: `t5531_...` again; running and stopped counts must equal the first run's.
- `node trainworld/checks/gates.mjs --change fix`.
- Fixtures: t5788's own scene (`teardrop_tail_len(12_000.0)` + its `draw_xo` at Mid, cycle_tests.rs:363); t3662's
  `kerbside_complex` as it is; t4715's straight double as it is. If a shape doesn't reproduce in 2 runs, stop and report.
- Budget: "Trip figures, sim" with `--full` (routes move). No wasm build, no app typecheck (no app change). At landing
  the orchestrator's NYC figure diff: total rail trips, lines that move most, and lines that start reversing partway.

## Overlap
- T-6017 (building): cycle.rs (`route_cycle`, `route_lap`, `route_one`, `search_one`, `Pass::new`), runs.rs
  (`settle_auto` and its call in `resplit_routed`). Different lines of the same functions.
- T-6019 (lands before this): platforms.rs `route_on_track_in` (`fits`) and the `choose_runs` pre-check at :1099;
  exact_tests.rs `t5971_...`. This plan's `choose_runs` edits sit beside them; read platforms.rs after it lands.
- T-6020 (docs): rewrites docs/track-rules.md and DECISIONS.md. T-6021 owns rows E10 and E20; whichever lands second
  rebases.

## Follow-ups to file
- "Close loop keeps a circle": the close act stores the Circle kind, then `route_lap`'s Either key drops its reversal
  count (cost, the balloon's turnaround left out). Sonnet, about 40 min.
- Odd old number (for the orchestrator, maybe for her): a partway reversal at a stop costs dwell + 60 s, while turning
  back at a line's end costs the line's turnaround (180 s). A train changes ends either way. This gap is what now
  drops loop markers and can make a loop line reverse at a stop. If a partway reversal should cost the turnaround, it's
  a one-line cost change in its own task (it moves routes, so it needs the NYC diff).
- Odd old number: `REVERSAL_INSERT_M`, 5 km charged per reversal in the old stop router's `order_cost`; it goes with
  T-5686/T-5687, but until then markers and sort order still treat a reversal as 5 km.

## Estimate
- Similar: t5684 (delete, +49/-171) 113 min with design rounds; t5978c (fix, +114/-52) 40 min; t5529 (+24/-10)
  134 min including a design round (launches.jsonl:552, :604-605; landings.jsonl:375, :415, :418).
- T-6021: about -70/+40 production, 5 test rewrites, ~13 mechanical test edits, docs, a changelog item, 2 full-suite
  runs: **about 80 min**, Gemini Neon.

VERDICT: simplest
edit time ok
derived state: none
visible: normal lines may start reversing partway where quicker; a facing-back one-track stop is added instead of refused; Turn around loop shows only where going around beats reversing at the end stop; Close loop unchanged
gaps: turn/close offers' count kept on purpose (orchestrator may overrule); Either key and old-router copies left with owners; `fits` is T-6019's

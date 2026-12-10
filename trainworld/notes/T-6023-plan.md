# T-6023 plan: stops split between runs by the one router everywhere

**Calls made mid-build (orchestrator, 12-10; worker report r-9521af7c):**
- A line with no path hint gets both runs and the cost from one new `Network::plain_cycle` (the one router's cycle: `route_cycle`, then `propose_cycle` when no existing-track cycle closes (track-rules Part A, D1), vias from `hop_vias`/`line_vias`, Circle mode first for a Circle line, `Either` after). `autofill_in`'s skeleton is `order` minus `net.legs` (no second skeleton).
- Close check (artifacts/trainworld/review/close-check-T-6023-2026-12-10.md) refused the chord (dot-product) test for a bypassed one-way leg stop. Design (artifacts/trainworld/review/t6023-bypassed-stop-design-2026-12-10.md): every one-way station is served by the run whose path in the one router's cycle passes it; a leg station neither run passes is routed once in each run and the run with fewer turn-backs wins, then the cheaper (T-4678's `one_way_insert` and T-3651's `leg_run` rule, moved onto the one router); track-rules row E23. The chord test, `use_run0`, `s2` and the line-end special case go.
- The design's stop rule hit (18 tests: one-track stations on double track gave NoWayBack): the open line's one skeleton also leaves out inner way-limited stops, and `match_kept` treats them as passable, so each goes to the run whose cycle passes it (review fix 1; the design's named contingency). No second skeleton.
- R44 (an Auto stop whose station can't serve run 0's way stands at the complex's opposite-way station via `pick_alt`) is one branch in `autofill_in`'s stand-in chain, keyed on run 0 not serving the station's way, however that is known (leg stop, run 0 passing, or a one-track anchor on a parallel piece only run 1 passes); no per-case copies (second close check, r-a29c669d). E23's trial loop tries exactly the stations the open-line skeleton left out (one definition shared with the skeleton: leg stops and inner way-limited stops, not two-way player one-way stops), since a station the skeleton drops that neither run passes must be placed (t5866: a one-track anchor on a parallel piece).
- `route_on_track` gates `simple_split` on `exact_closed`.
- Net lines: every planned delete is done; the one-router split for a hint-less line is new code, so net is about +35, not the <= -20 first written; the Deletes block's net-lines line says <= 60.

Read-only round (Opus, 2026-12-09), against master c28f115ad (sim/ last changed by T-5684, 640b4bda0). Source:
notes/T-5684-plan.md section 11 and notes/T-5684-design-2.md round 2. Paths are under `trainworld/sim/src/track/`. Nothing
here was run. **Lands after T-6017** (notes/T-6017-plan.md), which edits runs.rs, net/cycle.rs, wasm/lines.rs and
wasm/platforms.rs next to the hunks below: the worker re-greps every name after rebasing on it.

## Simplest model and invariant
- **Invariant:** `autofill_in` is the one writer of which run serves each station, and the route it reads is always
  the one router's: the cycle the line already runs (a `Run0` hint), or, where there is none, the cheapest cycle
  through the line's **skeleton** (its stops minus the inner stations a split decides: way-limited ones and the
  player's one-way stops). No split reads a stop-to-stop path.
- **Why the fault is there now:** with no hint, `autofill_in` routes the whole order stop to stop on the old router
  (runs.rs:433). That route reaches a station on the other run's one-way leg by turning back, so the station lands in
  run 0. t3672's line 5 loads that way (notes/T-5684.md, rerun 4: `resplit(.., None)` returns Some and still turns back).
- **Load needs no new code.** `settle_lines` (world/load.rs:134) already routes and re-splits every open simple line on
  load and reload through `resplit_routed`, with the saved path as base. Where that path no longer runs (t3672) the hint
  is None, so the skeleton fixes it. design-2's `on_track_resplit` would be a second load writer.
- **Edits:** `edited_stops` stops handing `autofill` a stop-to-stop path. Open orders go in as given; a closed order
  asks the one router for its lap, for T-1273's out-and-back test and T-3122's `every_pass`.
- **Nothing simpler works.** Routing the whole order both ways on the one router finds no cycle (`CycleInput` needs
  every stop in both runs; run 1 can't stop on run 0's one-way leg). Routing the line's current runs and reading the
  split back is circular (t3672's line 5 keeps N in run 0 by turning back). Pricing every split is 2^k cycles. Keeping
  `net.route` keeps the fault, and T-5687 deletes it.

## Changes (one landing)
1. **net/cycle.rs: new `Network::plain_run0(stops, line: Option<u32>) -> Option<Vec<PathEntry>>`**, beside
   `route_cycle`: run 0's path of `route_cycle` over a `CycleRuns` built from bare stops.
   - Open order: `runs = [stops, stops reversed]`. Closed order: lap 0 only (`one_way: true`, `LapRules { mode: Either,
     no_partway: false }`).
   - No vias, no `exact` stops (no platform preference), no `fresh`; `tram` from `stops_tram`; `TurnCosts::line(l)`
     where `line` exists, else `DEFAULT_TURNAROUND_S` / `DEFAULT_DWELL_S` (params.rs:139-140). Today's fallback also
     ignored vias and line (`StopRules { ones, ..NONE }`, runs.rs:428), so nothing is lost.
2. **runs.rs `autofill_in`, the `needs_split` block:** the `_ =>` arm (:432-435) routes `plain_run0(&skeleton, None)`
   in place of `net.route(order, rules)`, still matched against `order` (`use_run0 = false`).
   - `skeleton` = `order` without its inner stations that are `net.way_limited` or in `old_ones` (repeats in a row
     deduplicated): the set `needs_split` tests, so one rule.
   - `match_run` already treats a leg station off run 0's path as passed (perdir.rs:272-277). Where the skeleton's path
     doesn't match, `path_info` is None and the old-runs branch runs, as when `net.route` fails today.
   - `PathHint` doc (:345-346): `Stops` is "a path through `order` (Sort stops and shift-click until T-5686)".
3. **wasm/lines.rs `edited_stops`:** returns `Option<Vec<u32>>`, the order only. `edited_stops_memo` goes.
   - Open order: `Some(distinct_stops(stops))`.
   - Closed order: `plain_run0(&stops, rules.line)`, else None. On that lap, the same palindrome test and first-half
     `match_stops` as now give T-1273's kept stops (the second `route_memo`, :1307, only made the hint path and goes).
     Otherwise `every_pass(net, &stops, &lap)`, or the stops as given on an exact line, as now.
   - Doc: "...their order (T-1273 and T-3122 read the line's lap on the one router); `autofill` splits it".
4. **Callers drop the hint** and call `autofill(.., None)` on `edited_stops(..).unwrap_or_else(|| distinct_stops(stops))`:
   - lines.rs `set_stops_data` (:28-30), `set_line_with_trains` (:55-56), `order_stops` (:91-92, falling back to
     `stops.to_vec()` as now), `one_way_stop`'s `keep_in` (:513-514), `refill` (:1413-1414);
   - platforms.rs `simple_split` (:416-423): sync stops, `edited_stops` (None returns None, as now), `autofill(.., None)`.
     It returns `LineData` only; both readers drop the path.
5. **The T-5685 memo wrappers go** (platforms.rs), since nothing under them routes hops after step 4.
   - `simple_split`, `route_on_track_in`, `route_existing_in` and `choose_runs` lose `memo`.
   - `route_on_track_in` and `route_existing_in` become `route_on_track` and `route_existing`; the one-line wrappers
     (:464-466, :474-477) go.
   - lines.rs `best_runs` (:1079-1087), platforms.rs (:961-962, :1096-1106, :1160-1161) and crossovers.rs:2302
     (`build_pending_line`) drop their `HopMemo::new()`.
   - Doc comments naming the deleted symbols are rewritten so `gates.mjs --deletes` passes: platforms.rs:414
     (`simple_split`'s, `edited_stops_memo`), :468 and :474 (the folded wrappers' docs go with them), :537
     (`choose_runs`', `route_existing_in` becomes `route_existing`).
6. **wasm/standin.rs `stand_in_tier_with`:** tier 2/3 asks `route_memo(net, &distinct_stops(&order), memo,
   net.line_rules(line))` directly, where `order` is the line's stops with `n` for `s`. It no longer calls `swap_in`,
   whose `autofill(.., None)` would run a skeleton cycle search per Swap node in every marker refresh (Neon check,
   gap 1). The tier only asks whether the swapped stops route, so it needs no split. `swap_in`'s stop-mapping line
   becomes a small helper both use (`swapped_stops`), so the swap rule stays in one place; `swap_stop` keeps `swap_in`
   and its split. The swapped-out stop's one-way status left in the line's rules names a station no longer in the
   stops, so it changes nothing. The `edited_stops_memo` import goes. Not moved to the one router
   here (section 11 item 4 said it should): it runs per stand-in node in every marker refresh (`tiers_in`,
   lines.rs:860), so a cycle search there is a loop over stops. T-5683 rewrites `tiers_in` from the stored cycle and
   deletes the hop memo, so it takes this call too.
7. **Tests.** oneleg_tests.rs `t3672_lines_saved_before_the_rule_load`: restore 640b4bda0's per-run check in place of
   the comment at :824-825 (old-level saves skipped; otherwise no run's piece path has `path_reversals`). No new test:
   the restored assert is the claim, and the edit side is held by the must-hold list.
8. **Docs.**
   - **docs/track-rules.md:** a new row at the next free R number (R49 if T-6017's R48 is in):
     `| R49 | Which run serves a station only one run can stop at is read from the line's cheapest cycle through its other stops, or from the cycle it runs now. | rule | `runs.rs` `autofill_in`; `net/cycle.rs` `plain_run0` | `wasm/oneleg_tests.rs` `t3672_lines_saved_before_the_rule_load` |`
     E11's code column adds `world/load.rs` `settle_lines`.
   - **docs/track-and-service.md:** in "Per-direction stops" (:1554-1557), after "A re-split takes effect only
     where...", add "Which run takes such a station is read from the line's quickest round trip through its other
     stops (`autofill`), never from a route stop to stop." At :1829-1832, "whose path only runs out and back" becomes
     "whose lap only runs out and back".
   - **notes/T-6023.md:** the worker's notes, the scan counts before and after, anything restated.

## Readers, from a search (owner first)
| Thing | Owner | Readers |
|---|---|---|
| `autofill_in`'s no-hint route (now the skeleton's) | runs.rs:433 | callers with no hint: net/cycle.rs:116 (`filled`); net/edit.rs:364, :368; crossovers.rs:1851; lines.rs:284 (`stop_passed`), :906, :1057, :1068 (`best_runs` fill), :1110; platforms.rs:942, :963; route_search.rs:298 (`turn_data`); standin.rs:77 (`swap_in`); `resplit` runs.rs:745 where the path doesn't run (→ runs.rs:761, :778; impact.rs:228, :302, :350; load.rs:146); every caller in step 4 |
| `edited_stops` (order only) | wasm/lines.rs:1288 | lines.rs:28, :55, :91, :513, :1413; platforms.rs:420 |
| `edited_stops_memo` (goes) | wasm/lines.rs:1292 | platforms.rs:420; standin.rs:5, :54 |
| `PathHint::Stops` (loses six producers) | runs.rs:350 | loses lines.rs:30, :56, :92, :514, :1414, platforms.rs:421; keeps lines.rs:124 (`sort_stops`), :554 (`one_way_stop`), both T-5686's; save/tests.rs:2115; balloon_tests.rs:221, :362 |
| `HopMemo` parameter (goes) | platforms.rs:416, :431, :470, :546 | platforms.rs:449, :465, :471, :476, :564, :961-962, :1096-1106, :1160-1161; lines.rs:1079-1087; crossovers.rs:2302 |
| `route_on_track` / `route_existing` (take over the `_in` bodies) | platforms.rs:464, :475 | platforms.rs:564, :662, :744, :1128, :1133; route_search.rs:265, :324 |
| `simple_split` (returns `LineData`) | platforms.rs:416 | platforms.rs:449; crossovers.rs:2302 (`build_pending_line`) |
| `stand_in_tier_with` (stops calling `swap_in`) | standin.rs:44 | lines.rs:860 (`tiers_in`); standin.rs:41 (test wrapper, stand_in_tests.rs:117-238) |
| `swap_in` (loses its tier reader) / new `swapped_stops` | standin.rs:62 | `swap_in`: standin.rs:30 (`swap_stop`), :51 (goes); `swapped_stops`: `swap_in`, `stand_in_tier_with` |
| `settle_lines` (code unchanged; its no-hint re-split is now one router's) | world/load.rs:134 | load.rs:90, inside `reload_with`: load and every `reload` (saves.rs:142, :153, :164, :167; driving-side switch load.rs:678) |

## Deletes
symbols: edited_stops_memo, route_on_track_in, route_existing_in
net lines: <= 60

- **What goes:** `autofill_in`'s `net.route` call; `edited_stops_memo` and `edited_stops`' second hop route; the
  stop-to-stop hint at six producers; the `HopMemo` parameter on four functions and its four `HopMemo::new()` sites;
  two one-line wrappers; `simple_split`'s returned path; t3672's placeholder comment.
- **What each held up:** `net.route` gave a split where no cycle was to hand (now `plain_run0`); the `Stops` hint told
  `autofill` where one-way stations sit (now it routes the skeleton itself); the memo cached hop routes that are gone.
- **Gate kind:** `--change refactor`.

## What the player will see
A line on track where some stations are served one way only is split between its two directions from the quickest round
trip through its other stops, the same rule a line uses when its track changes. Mostly nothing changes. The case that
does: a game saved before part of the track turned one way, or a switch of driving side, loads with each station on a
one-way leg served by the train passing it, not by a train turning back to reach it. T-5684 broke this; it isn't
released yet, and it worked before. A loop that only runs out and back still becomes a line ending where it turns. No
new player text. Changelog: one raw item, area lines, `--fix`, `--note "fixes unreleased T-5684"`.

## Edit time
- `autofill_in` asks one `route_cycle` over the skeleton where it asked one `net.route`, only on a line with an inner
  way-limited station or a stand-in (`needs_split`) and no hint. A click or hover on such a line: up to 5 candidates,
  each filled in `best_runs` and again in `simple_split`, so 2 small cycle searches each where it was one hop route
  plus memoized hops. Every stop edit loses one hop route (`edited_stops`). Load: one search per open line whose saved
  path no longer runs and needs a split (old saves only).
- Marker refresh (`tiers_in`) runs no cycle search: `stand_in_tier_with` no longer fills runs (step 6).
- No new scan, no new loop over stops, pairs or lines; the memo that goes cached only hop routes that also go.
  Checked by `edit_scans_real_nyc` before and after (RouteHops should fall; RouteCycle may rise on a line that splits).

## Derived state
None added. The split is stored on the runs and written by `autofill_in`, as before, now from one route source.

## Production files
Code: net/cycle.rs, runs.rs, wasm/lines.rs, wasm/platforms.rs, wasm/standin.rs, wasm/crossovers.rs (one call). Tests:
wasm/oneleg_tests.rs. Docs: docs/track-rules.md, docs/track-and-service.md, notes/T-6023.md. Untouched: world/load.rs,
wasm/saves.rs, world/impact.rs, `resplit_routed`, `sort_stops`, `one_way_insert`, `tiers_in`.

## Done command, tests, fixtures, stop rules
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test edit_scans_real_nyc -- --nocapture`, before the first
  edit and at the end.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` while working; `--full` once at the end (splits move).
- `node trainworld/checks/track-rules.mjs --enforce`
- `node trainworld/checks/gates.mjs --change refactor --deletes trainworld/notes/T-6023-plan.md`
- `venv/Scripts/python.exe trainworld/tools/changelog.py add ...` with the item above.
- No WASM build, no app change, no game run. Budget row "Trip figures, sim" with `--full`. The orchestrator's NYC figure
  diff at landing: NYC's saved paths run, so no line is expected to move.
- **Must hold as they are:** stop_edit_tests.rs `a_loop_that_only_goes_out_and_back_ends_where_it_turns`,
  `t5684_stop_edits_keep_the_order_given`, `t5685_click_path_is_the_commit`; stop_pass_tests.rs:189 and :200 (T-3122);
  oneleg_tests.rs `t3565_click_order_never_matters`, `t3565_three_and_one_three_and_none`,
  `t3651_passing_tracks_click_order_never_matters`, `t4748_leg_end_served_once_by_the_arriving_run`; runs_tests.rs and
  stand_in_tests.rs as wholes.
- **Fixtures:** oneleg_tests.rs:658 `split_bypass` (t3672); stop_edit_tests.rs:154's `long_balloon` and
  `balloon_fixture` (the loop check). Nothing new from docs/test-scenes.md.
- **Stop rules:**
  - **`a_loop_that_only_goes_out_and_back...` fails** because `plain_run0` finds no lap, or a lap that isn't a
    palindrome, for the out-and-back order: keep `edited_stops`' closed branch on `route_memo` (a fresh `HopMemo`
    inside it). Land the rest, and report the lap (or None) and its `lap_kind`. The closed branch becomes its own task
    before T-5687.
  - **t3672's restored assert still fails:** report what `settle_lines`' `resplit_routed` returned for line 5 (the
    candidate, or which check refused it). Don't add a second load writer.
  - **`edit_scans_real_nyc` fails its BUDGET:** stop and report the scan and both runs' counts. Don't raise BUDGET.
  - **Any other test fails:** stop and report the test, the line's runs before and after, and whether the station lies
    on the skeleton's run-0 path.

## Estimate and builder
Similar landings: T-5684 113 min (launches.jsonl:605 to its landing, +324/-307, two design rounds); T-5875 80 min
(+112/-122); T-5971 38 min (+164/-125). This one: about +60/-110 code lines, one test restored, docs: **about 80
minutes**, one landing, Gemini Neon, Opus review at Code written. Launch after T-6017 lands; not alongside T-5686
(`one_way_stop`, `relaxed_insert_stops` beside `build_pending_line`), T-5916 (`route_on_track`'s tail) or T-5683 (`stand_in_tier_with`, `tiers_in`).

## For the orchestrator
- **Goal wording:** Sort stops (lines.rs:124) and a shift-click on a two-way platform made one-way (lines.rs:554) still
  split from old-router paths until T-5686; T-6023's Goal should say "every edit but those two".
- **T-5683:** add "`stand_in_tier_with`'s route check" to its Context (step 6).
- **Section 11 item 3** (`stopped_at` reading `d.back`): dropped; the shortlist already prices run 1's passes
  (design-2's note), and nothing in this goal needs it.
- **Seen, not changed:** `rederive_ops`' last branch (impact.rs:350) hints `resplit_routed` with a route of the current
  split, which is circular; it runs only after the Kept branch (stale path, so skeleton) found nothing. saves.rs
  `reroute_against_ways` and load.rs:698-723 are copies of one "route again after the ways changed" loop (code health).
  docs/track-rules.md has two R47 rows (:89 and :105).

VERDICT: simplest

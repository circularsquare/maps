# T-5686 plan: Sort stops and shift-click placed by the pricer

Written 12-09 against master c28f115ad (T-5684 landed at 640b4bda0, T-5875 at b0faee859). Paths are under
`trainworld/sim/src/track/` unless they start with `app/` or `docs/`. Nothing here was run.

## Calls made mid-build (orchestrator, 12-10; part of the plan)
1. **Shift-click on a fresh two-way station** (`one_way_stop` with no run yet): both one-way variants of each interior
   slot candidate are priced directly by the cycle pricer (`choose_runs_cost`), for the shift-click only; plain clicks
   and hovers are unchanged. On a cost tie a one-way interior slot beats an end slot (an end wins only when quicker by
   more than 0.001 s). Why: placing it two-way first and then making it one-way put the second stop of a split leg at
   an end (t4678, t3711).
2. **Sort stops fold order:** stops go in in their present order (tram seed first, stations on one-way track last). A
   stop that can't yet close a cycle on existing track waits and is retried each pass, until every stop is placed or a
   pass places none. Why: t5684_stop_edits_keep_the_order_given has ends whose crossovers only close a cycle together
   with one interior stop. (An "ends first" order was tried and dropped on the code-written review: the retry covers it.)
3. **legs.rs** is deleted at landing (`git rm`), once nothing references it.

## What is left of landing 4 on master
- **Done already.** T-5875: the stand-in hover (`stand_in_path`) went, and hovers are dry runs of the click. T-5684:
  a shift-click on a station on one-way track goes through `best_runs` (`add_stop_with(.., no_pick)`); `best_runs`
  prices the pass slot beside the shortlist; Sort stops shows on any open line that reverses partway. The stand-in
  swap is out of scope (Carbon fix 1a).
- **Still on the old router:** `sort_stops` (`legs::sorted`, `best_slot`, `order_cost` with T-1899's metre charge);
  a shift-click on a fresh two-way station (`one_way_insert` -> `best_insert_with`); the no-room path in
  `add_stop_with` (`relaxed_insert_stops`); drag hints (`order_gaps`); `order_fault`; `no_route` (`net.route`).
- **Split: two landings, not one.** All of it is about 150 minutes. This task keeps the placing layer (Sort stops,
  shift-click, the no-room delete), about 90 minutes. The reading layer is T-6024 (last section).
- Revised after the Neon check (notes/T-5686-check.md item 5): the tram seed and the one-stop seed in `sort_stops`,
  `slot_cands`' separate base, why `base_no_rev` stays, and the scan test's seventh row.

## Simplest model and invariant
- **Invariant:** every place the game chooses where a station goes in a normal line's order is a cycle priced by
  `choose_runs` on existing track first, the same pricing the commit then does. Nothing else picks an order.
- **Sort stops is clicks replayed.** Each station goes in one at a time, as a click puts it: the shortlist plus
  the pass slot, priced on existing track only (pass 1 of `choose_runs`; no route_runs, no proposed crossovers, Carbon
  fix 3). Stations on one-way track (`way_limited`) go in after the others, so a two-station start always routes.
  The result is kept only when its cycle costs less than the line's now (or the line had a station twice, as today).
- **A shift-click on a fresh station is a click, then the shift-click on that stop**, in one edit: `best_runs` places
  it served both ways, and the code that already makes an existing stop one-way (keep it in run 0 or run 1, priced)
  picks the run. `one_way_insert`'s second placement search goes.
- **Every pinned stop keeps its run, side and platform through Sort** (the autofill base is the line's own runs). This
  agrees with T-6022 ("treat these as exact"); a shift-clicked stop is written Pinned with the side its route takes.
  `turned_ones` (a click flipping the player's one-way stops) is T-6022's to remove, not touched here.
- **Why nothing simpler:** keeping `legs::sorted` keeps a second placement rule (track order, T-1899's charge) that
  can disagree with the commit's. Pricing whole orders is factorial. Sort as N stored clicks would be N undo steps.

## Changes
- **wasm/platforms.rs:** `choose_runs`' existing-track loop becomes its own function, `cheapest_on_track` (same
  arguments minus `turnbacks_enabled`; returns the index, cost and routed line). `choose_runs` calls it first, then
  passes 2 and 3 as now. No behaviour change for its callers. Its `base_no_rev` check keeps reading the stored line:
  Sort passes `one_track` false, so the check never compares the unsorted line with a partial one, and a fresh
  shift-click station (`can_one_stop`) is never `way_limited`, so it is false there too. Moving the check onto `d0`
  would change `pick_best_runs`' callers, whose `d0` is not the stored line.
- **wasm/lines.rs**
  - `best_runs`: its candidate step (shortlist, `stopped_at`, `fill`) moves into `slot_cands(net, id, d, base,
    station, no_pick, cx)`: `d` is the line whose stops and path give the slots and the pass (`stopped_at`), `base`
    the runs `autofill_in` keeps stops from. A click passes the stored line and its runs; Sort passes its partial line
    and the line's original runs. `best_runs` also returns the routed line from `choose_runs` when the winner ran on
    existing track.
  - `sort_stops`: a fold over the stations, each once. **Seed:** the partial line starts with one station, its runs
    `autofill_in(orig runs, [seed])` and no path, as `best_runs` does for an empty line (`CycleInput::of` refuses a
    run under two stops, so pricing starts at the second station). The seed is the line's first tram stop when it has
    one (T-3889: `CycleInput::of` takes `tram` from the partial line's stops and path, so with the seed every partial
    line is a tram line exactly when the whole line is), else its first station not on one-way track. **Then** the
    other stations not on one-way track (`way_limited`), then the way-limited ones, each group in its present order.
    Each step: `slot_cands`, then `cheapest_on_track` with `one_track` false, one `HopMemo` and one `ComplexesOnce`
    for the whole fold; the routed winner becomes the partial line. A step with no candidate ends the fold and the
    order stays. Keep the result when `line_cycle_cost` is lower than the
    stored line's by more than 0.001 s, or the stops had a repeat. Loops and exact lines keep their stops (exact:
    her "in exact mode always stay fixed"). `hand` is cleared and the commit is `commit_stop_edit` as now. Doc
    rewritten.
  - `one_way_stop`, branch `(None, None)` for `can_one_stop`: `best_runs(id, station, false)`; none -> the same
    refusals as `add_stop_with` (shared in one helper). When the station came out as an end, the line is one-way or
    closed, or the winner needed crossovers (no routed line, so no side), commit those runs as a click does. Otherwise
    the routed line goes to `one_way_runs`, and the result is committed as an Add.
  - `one_way_runs(id, d, station, i0, i1)`: the body of branch `(Some, Some)` after its end and `line_stop_ways`
    checks (`keep_in` twice, `pick_best_runs`), moved out unchanged; that branch calls it.
  - `add_stop_with`: the `relaxed_insert_stops` block goes (Carbon fix 1b: pass 3 of `choose_runs` already ran the
    same search). The tram and one-way refusals stay.
- **wasm/legs.rs:** deleted; `mod legs;` in wasm.rs goes. **wasm/crossovers.rs:** `relaxed_insert_stops` goes.
- **app/src/i18n/messages/en.json** `lineInspector.sortStopsTip`: "Put the stops in the order with the shortest route"
  -> "Put the stops in the order with the quickest round trip" (for her text review). context.json's note unchanged.
- **Docs:** track-rules.md: R46's Code column adds `sort_stops`, `one_way_stop`; a new row (next free R after T-6017's
  R48): "Sort stops puts each station in again as a click would, on existing track, stations on one-way track last,
  and keeps the order only if quicker." (code `wasm/lines.rs` `sort_stops`; check the new Sort test).
  track-and-service.md: the one-way stations paragraph (Sort's `flatten`, `legs.rs`) and the shift-click paragraph
  (`one_way_insert`, T-4678's side search). ui-building.md: Sort stops (`best_slot`, `order_cost`) and shift-click.
  code-map.md: the `legs.rs` line. notes/T-5686.md: scan lines and restated tests.

## Readers, from a search
| Thing | Owner | Readers |
|---|---|---|
| `sort_stops` (rewritten) | wasm/lines.rs:98 | app/src/workers/clockEdits.ts:471 (button LineInspector.tsx:812, :1009); bin/edit_fuzz.rs:398; stop_edit_tests.rs:137, :576; stop_order_tests.rs:54; oneleg_tests.rs:422, :445, :622 |
| `legs.rs` (deleted) | wasm/legs.rs:128 `sorted` | lines.rs:113 only; wasm.rs:559; docs code-map.md:106, track-and-service.md:1573, :1583 |
| `best_runs` (split, returns routed line) | wasm/lines.rs:1050 | lines.rs:1104 (`add_stop_with` <- :441, :538); new: `one_way_stop` |
| `choose_runs` (pass 1 split out) | wasm/platforms.rs:539 | lines.rs:1080, :1087; platforms.rs:962, :1099, :1106, :1161 (`pick_best_runs` <- lines.rs:520, platforms.rs:967, :970, :984) |
| `one_way_stop` (fresh branch) | wasm/lines.rs:452 | app clockEdits.ts:453 (lineTool.ts:324); edit_fuzz.rs:365; derived_route_tests.rs:543, :546; save/tests.rs:2223, :2283; exact_tests.rs:332; oneleg_tests.rs:480-481, :870-925; perdir_tests.rs:127-384; stop_pass_tests.rs:330, :353 |
| `one_way_insert` (deleted) | wasm/lines.rs:1336 | lines.rs:540 only |
| `relaxed_insert_stops` (deleted) | wasm/crossovers.rs:2270 | lines.rs:1108 only |
| `best_slot`, `best_insert_with`, `order_cost`, `back_run_memo` (lose readers, stay) | route_search.rs:487, :471, :457, :170 | lose lines.rs:118, :121, :1344-1347 and legs.rs; keep route_search.rs:466, :479, :728, :761, vias.rs:317 (T-5683, T-5877, T-5687) |
| `stopped_at`, `slot_orders`, `shortlist` (Sort reads them) | lines.rs:1450; route_search.rs:803, :821 | lines.rs:277, :1060-1061; platforms.rs:934-939, :1012; route_search.rs:752 |
| `sortStopsTip` | en.json:1426 | LineInspector.tsx:1009 |

## Deletes
symbols: relaxed_insert_stops, one_way_insert
net lines: <= -150
- wasm/legs.rs whole (`split`, `flatten`, `place`, `sorted`) and its `mod` line.
- `one_way_insert`, the `inner` block of `one_way_stop`'s fresh branch, the no-room block of `add_stop_with`.
- What held each up: track order for one-way stations (now the click's pricer and its pass slot); T-1899's metre
  charge in Sort and shift-click (now cycle seconds); the relaxed slot search (pass 3 of `choose_runs`).

## What the player will see
Sort stops now puts the stops in the order with the quickest round trip in time, the way clicks place a station. Where
trains reversing at a stop is quicker than going the long way round, Sort keeps the reversal; before, it always took
the straight order. Sort never makes a line slower: when it finds nothing quicker, the stops stay as they are. The
button still shows on every open line that reverses partway (orchestrator's call, 12-09), so there a press can change
nothing. Stops
the player pinned (a one-way stop, a platform pick) keep their platform and direction. A shift-click on a new station
puts it where a plain click would, then serves it one way, from the run whose round trip is quicker. The Sort stops
tooltip changes (above). Changelog (area lines): "Sort stops picks the order with the quickest round trip, and leaves
the stops alone when nothing is quicker."

## Edit time
- Sort: at most 5 priced cycles per station, on a partial line, with one hop memo; a button press, never a hover or a
  drag. On NYC's longest line that is a few hundred routes. Measured, not guessed: see the scan line below.
- Shift-click on a new station: a click's 5 (6 with `turned_ones`) priced cycles plus 2. A commit only; its hover is a
  tag, not a dry run (`stops.hover`, tools.ts:506).
- The no-room delete removes a slot search from a refusal path. No whole-world scan in a loop, no cache skipped.

## Derived state
None added. One placement rule less: `legs.rs` worked one-way stations' place out from the track again on each Sort.

## Production files
wasm/lines.rs, wasm/platforms.rs, wasm/legs.rs (deleted), wasm.rs, wasm/crossovers.rs, wasm/scan_tests.rs,
wasm/stop_edit_tests.rs, wasm/stop_order_tests.rs, wasm/perdir_tests.rs, wasm/oneleg_tests.rs (restated per stop rule
only), app/src/i18n/messages/en.json, docs/track-rules.md, docs/track-and-service.md, docs/ui-building.md,
docs/code-map.md, notes/T-5686.md.

## Done command, tests, fixtures, stop rules
- **First, before any production edit:** add a "sort" phase to `edit_scans_real_nyc` (scan_tests.rs): `sort_stops`
  on line 1, as the last phase after "service build", so no other phase sees a sorted line and no undo is needed;
  `check("sort", t)` needs a seventh `BUDGET` row (the array length goes to 7). Set that row by the file's own rule,
  max(2n, n + 10) of the passing run's count n, from the run before the edit (master's Sort). Run
  `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test edit_scans_real_nyc -- --nocapture` and copy its
  seven lines to notes/T-5686.md; run it again at the end.
  - **RouteCycle in "sort" grows on purpose** (up to 5 priced cycles per station on line 1's 49, where master counted
    hops). Reset only that figure by the same rule from the end run, and give old and new count in the report, as the
    file's header asks: it is one cycle per priced candidate, the work Sort now is.
  - **Every other scan in "sort"** (Complexes, AnyOneWay, RouteHops, SpreadAll, TotalCost) stays within the
    "stop click" row's figure: one click's scans. A higher count means a scan runs once per station (for example a
    fresh `ComplexesOnce` in `simple_split` -> `autofill`, platforms.rs:421): stop and report the scan and the count.
  - Over `MOST_SECS` (10 s) fails the test: stop and report the seconds; don't raise it. At least twice master's
    seconds but under 10 s: say so in the report (her rule for one run); not a stop.
- `agent_cargo.py test` while working; `agent_cargo.py test --full` at the end (Sort and shift-click move routes).
- `npm run check --prefix trainworld/app`; `node trainworld/checks/track-rules.mjs --enforce`;
  `node trainworld/checks/gates.mjs --change delete --deletes trainworld/notes/T-5686-plan.md`; `tools/changelog.py add`.
- **Tests:**
  - New, stop_edit_tests.rs, on `detour_fixture` (:88): cost `[sa, x1, x2, sb]` and `[x2, x1, sa, sb]` with
    `order_stops` on two copies (`line_cycle_cost`); on a third set to the dearer one, `sort_stops` returns 0 and its
    cycle costs no more than the cheaper within 0.001 s. Then `sort_stops` again leaves the stops unchanged.
  - `t5684_detour_keeps_order_and_sort_straightens` (:110) and `a_hand_order_is_kept_until_sorted`
    (stop_order_tests.rs:54): the "straight order" asserts become the cost assert above; `hand` cleared stays.
  - New, perdir_tests.rs, on `t4678_shift_click_on_each_split_leg_is_a_one_way_stop`'s fixture: a shift-click on a
    fresh two-way station gives the same runs as `add_stop` then `one_way_stop` on a copy.
  - Must hold as they are: `t4678_...`, `t3711_one_way_stop_at_a_two_way_platform`, `t3711_one_way_stop_on_double_track`,
    `t4748_leg_end_served_once_by_the_arriving_run`, exact_tests.rs:332's test, `t5685_click_path_is_the_commit`,
    `t5416_can_equals_click_and_dry_is_clean`, stand_in_tests.rs.
- **Stop rules:**
  - A Sort test in oneleg_tests.rs (:422, :445, :622) or a shift-click test above that asserts a different order or
    run: report both, with each one's `line_cycle_cost`. Restate only where the asserted one is dearer (the rule
    working); otherwise stop. Don't bring back `legs.rs` or a track-order rule.
  - A shape that doesn't reproduce in 2 runs: stop and report the shape needed.
- **Budget:** "Trip figures, sim" with `--full`; no wasm build, no game run. NYC figure diff at landing: expect none
  (no edit runs at load).

## Estimate and builder
- Similar: T-5684 113 min (+49/-171 net, six full-suite reruns; launches.jsonl:605, landings.jsonl:418); T-5875 80
  min (+112/-122; launches.jsonl:589, landings.jsonl:407). This: about +110/-260, two restated tests, two new.
  **About 90 minutes**, Gemini Neon, the usual Opus review.
- **Order:** after T-6017 (it edits lines.rs `set_stops` and `set_line_exact`, stop_edit_tests.rs, track-rules.md:
  adjacent hunks only; re-grep after it lands, take the row number after its R48). Not alongside T-6020 (it rewrites
  the head of track-rules.md) or T-6022 (`best_runs`, `turned_ones`). T-5683 loses `legs.rs` from its Context.

## The second landing: T-6024
**T-6024, "Drag hints and order refusals come from the edit itself"** (filed; {L:track-rework}, after T-5686,
before T-5687), about 70 min, Neon:
`order_gap(line, from, gap)` is a dry run of `order_stops` (R36), queried for the gap under the pointer
(LineInspector.tsx:744, clockQueries.ts:28, protocolEdits.ts:582, clockClient.ts:90), and `order_gaps` goes;
`orderStops` (clockEdits.ts:467) commits first and asks `order_fault` only to word a refusal; `order_fault` and
`no_route` read one directed reach walk (one-way ways honoured) instead of `route_hops` and `net.route`. Goal: the
drag colours match what the drop builds, and no order check uses the old router. Its own plan round: the walk is new.

VERDICT: simplest

# T-7199 plan: a broken line on joined track names its failing place

**Call made mid-build, 12-20 01:26 (orchestrator, to t7199):** Review: artifacts/trainworld/review/t7199-review.md. Mid-build call on its PLAN CHANGE: keep today's 'Try' hover line for no-route lines: in app/src/ui/TroubleList.tsx:78 make showTry true for REASON.gap or REASON.noRoute, so nothing a player sees disappears. Fix any other findings, rebase onto master (agent-tree.mjs rebase t7199), run your full tests (agent_cargo.py test --full) and the typecheck, and report. Still leave app/src/i18n untouched. Ask before changing an expected result.

Written against master caf532e3c (T-7162, T-7190, T-7210 landed). Paths are under `trainworld/sim/src/track/` unless they
start with `app/` or `docs/`. Read-only planning; nothing was run. Goals: none made less true, no refusal added.
This follows the task's own fallback ("mark the first hop with no route"); the hop is the one the router itself stops at.

## Why there is no mark today
`route_faults` (wasm/gap.rs) names a place only from: a gap between two stops' track pieces (`pair_gap`), a hop that
reaches only against one-way track (`hop_way` Against), or a broken step in the line's stored path (`turn_place`).
Since T-7162 (`commit_unrouted`) and T-7190 (`gone_ops`, decode) a broken line with no route stores no path, so
`turn_place` returns nothing; joined track gives no gap; a turnback, the wrong track of a double, or a missing
reversal is not one-way. So the line panel falls back to the issue text and the map has no ring.

## Simplest model and invariant
- **Invariant:** every broken rail or tram line whose cycle search finishes under its cap has exactly one fault row;
  when none of the three existing kinds applies, the row names the last stop the line's own router reaches and the
  hop after it.
- The router (`net/cycle.rs` `Pass::search`) is already the one owner of "this line has no route". Its A* search
  carries each state's layer (`State::k`, the stop or waypoint it heads for). A failed unbounded search has settled
  every reachable state, so the deepest stop it served is exactly where the line stops being routable. We read that
  number out instead of rebuilding the answer elsewhere.
- **Why nothing simpler works:**
  - Storing the failing place on the line: the "no route" verdict is reached in at least four places (stop click,
    removal, reroute's mend retry after each track edit, load), each would have to write it, and every mend retry
    would have to rewrite it. That is derived state repaired after edits.
  - A per-hop check with `hop_way` (the diagnosis note's idea): it tests each hop alone from any track at the stop,
    so it can't see a train arriving on the wrong track or failing to turn at an end, the commonest cases; and it
    would be a second copy of the router's turn rules.
  - Reviving `turn_place`: it needs a stored path, which T-7190 deliberately clears.
- **Reasons:** where the last stop reached is where an open line turns back (run 1's first stop, or the start when
  every stop was served and only the closing turn fails), the row is reason 3 ("can't turn back") at that stop.
  Otherwise it is a new reason 6, "no route", from that stop to the next one in its run (a loop that fails only to
  close: stop 0 to stop 1), with the two stops' points as its ends. A loop line is searched for lap 0 only; a loop whose lap 0 routes keeps its `NoLapBack`
  alert and no row, as today.
- **No row** when the search hits `CYCLE_SETTLE_MAX` (a capped search proves nothing about where the route fails;
  big saves, T-6934 owns that) or when `Pass::new` refuses the cycle (stops on unjoined pieces, already a gap row).

## Track rules
Rows added: 0. Rows removed: 0. The top of docs/track-rules.md already says "the line shows why it isn't running";
naming the place is the only sane reading of it (her 12-16). No row there covers route marks, so nothing to rewrite.

## Changes
- **net/cycle.rs**
  - `Pass`: new field `reached`, the most layers any settled state has served (its `k`, plus one when it stands at
    that layer's stop). Reset with `settled` at the start of `search`; updated where `at_stop` is worked out.
  - `Pass::last_stop`: maps a served-layer count to (run, stop index) in `CycleRuns::runs`: the last `Layer::Stop`
    among the served layers, counting its index within its run (append_layers skips each run's stop 0). Nothing
    served maps to run 0's stop 0. On an open line (`!c.one_way`), run 0's last stop maps to run 1's stop 0. On a
    loop lap (`c.one_way`, no run 1) the lap's last stop is stop 0 again, so it maps to (0, 0): a loop that serves
    every stop and fails only to close is named on its first hop, stop 0 to stop 1 (reason 6, no turn).
  - **Bounds rule:** `route_reach` returns both indexes, `Fails { run, stop, next, turn }`, where `next` is the stop
    after `stop` in the same run, or for `turn` equal to `stop`. Every index it returns is inside `runs[run]` by
    construction (open run 0 never returns its last stop; open run 1's last stop only with `turn`; a loop never
    returns its last stop), so gap.rs only reads `runs[run][stop]` and `runs[run][next]` and never works out a
    neighbour itself.
  - New `enum Reach { Closes, Capped, Fails { run, stop, next, turn } }` and `Network::route_reach(&self, c: &CycleRuns)`:
    inside `HopBounds::with`, build the `Pass` the way `search_one` does (no candidates, prefs on, no mirror, no
    fixed crossovers), run `search` from `cycle_starts` with no upper bound. A loop searches its lap 0 in each mode
    `c.lap` allows (circle, balloon) and keeps the deeper failure; either closing gives `Closes`. `turn` is set only
    on an open line: when the stop is run 1's stop 0, or when every layer was served (the closing turn at the start,
    run 1's last stop). Known lie: `route_lap` drops a balloon-mode lap that `lap_kind` calls a circle; `route_reach`
    doesn't, so such a loop reads `Closes` and keeps today's text (no row, no panic).
  - Convenience `CycleInput::reach(net, l)`: `Self::line(net, l)` then `route_reach(&inp.runs())`; None when the
    line has no cycle input. (`no_partway` is already false for a line with no path, so no relaxing is needed.)
- **wasm/gap.rs**
  - `REASON_NO_ROUTE = 6.0`; module doc and the `route_faults` doc list reason 6 (ends are the two stops, metres 0).
  - `route_faults`: after `turn_place` finds nothing for a broken line queried as it stands (`station == u32::MAX`),
    call `CycleInput::reach`. `Fails` with `turn` gives a reason 3 row at `runs[run][stop]`'s node (from = to = its
    `serves`); `Fails` without gives a reason 6 row from `runs[run][stop]` to `runs[run][next]` (their `serves`,
    ends their nodes). `runs` is the line's own `line_runs`, the same lists `CycleInput::of` reads. Pull the row write
    (repeated five times now) into one small local helper while there.
- **app/src/game/routeFaults.ts** `REASON`: add `noRoute: 6`. `faultText` needs no change: reason 6 falls through to
  "No route near {station}", and `nearest` picks `from` (its point is the stop itself).
- **app/src/map/routeMarks.ts** `hoverAt`: reason 6 hovers "No route between these stops" (reused
  `lineInspector.brokenNoRoute`), before the gap heading fallthrough.
- **app/src/i18n/context.json**: widen the contexts of `routeFault.near` (also the last stop trains reach on a hop
  with no route) and `lineInspector.brokenNoRoute` (also the hover on those rings).
- **docs/ui-building.md** "One-way and turn-back marks": one sentence for the fallback (reason 3 at an end, else
  reason 6 rings on the hop's two stops with the dotted line, its hover; nothing when the search is capped).
- **docs/ui-inspectors.md** line-panel alert paragraph: "No route near {station}" also covers reason 6.
- Changelog: one raw item, area schematic, `--fix` ("A broken line on joined track shows where its route fails").

## Readers, from a search (owner first)
| Thing | Owner | Readers |
|---|---|---|
| `route_faults` rows (gain reason 6) | wasm/gap.rs:869 | app/src/workers/clockQueries.ts:45; app/src/game/routeFaults.ts:43 (REASON), :51-65 (faultText), :129-141 (parse); app/src/map/routeMarks.ts:57-63; app/src/ui/TroubleList.tsx:76-84 (showTry stays gap-only); app/src/ui/inspector/LineInspector.tsx:872-884; checks/t5419-tallinn-invariants.mjs:86-87 (1 = gap, else noRoute: same meaning); sim/src/bin/edit_fuzz.rs:386 (call only); wasm/pick_removal_tests.rs:127-128 (gap row comes first, unaffected); wasm/gap_tests.rs:43 `faults` |
| `Pass::search` (gains `reached`) | net/cycle.rs:869 | net/cycle.rs:1319 (`search_one`); net/propose.rs:289 (`propose_on`); both ignore the new field |
| `Pass::new` | net/cycle.rs:709 | net/cycle.rs:1315; new `route_reach` |
| `CycleInput::line` | net/cycle.rs:155 | new `CycleInput::reach` |
| `turn_place` (kept, runs first) | wasm/gap.rs:486 | wasm/gap.rs:950 |

## Deletes
- Nothing goes. `turn_place` stays: when a stored path exists it names the exact joint, where the fallback can only
  name a stop. The five copies of the row write in `route_faults` fold into one helper (a refactor, not a delete).

## What the player will see
A broken line whose track looks joined, which today shows only "No route between these stops" or "Trains can't turn
back at the end of this line" with no target button and no mark, now names a place. Where trains reach the end of
the line and can't turn back, the alert reads "Trains can't turn back near {station}" and one red ring sits on that
station (hover "Trains can't turn back here"). Elsewhere it reads "No route near {station}" and two red rings sit on
that stop and the next one, joined by the dotted line the gap mark uses (hover "No route between these stops"). The
target button and the Issues list item frame the place. No new strings: all four are reused. On a very big save a
line whose search runs out of room keeps today's text.

## Not asked for
- Should the Issues list tooltip add "Try: rebuild the track, or change the line's stops" for a no-route row too?
  Today it shows only for a gap. Left as is.
- Idea: a reason 6 alert could name both stops ("No route from {a} to {b}", one new string) instead of "No route
  near {a}". Want it?
- Idea: on a capped search (big saves), name the deepest stop reached so far anyway. It is usually right but not
  proven; I'd keep it out unless you'd rather see a likely place than none.

## Edit time
Edits are unchanged. `search` gains one compare per settled state (every route, negligible). The query runs one extra
router search per broken line it names, only for the selected or edited line, or every broken line while the Issues
list is open, once per world version. That is the same search, under the same `CYCLE_SETTLE_MAX`, that an edit
adding track already runs for each broken line in the touched part (world/impact.rs `affected_lines`). No whole-world
scan inside a loop over stops, pairs or lines; no cache skipped; no whole-save work per edit or preview.

## Derived state
None. The row is worked out on each query from the stored line and track, like the other reasons; nothing is cached.

## Production files
- trainworld/sim/src/track/net/cycle.rs#Pass#search#last_stop#Reach#route_reach#reach
- trainworld/sim/src/track/net/cycle_tests.rs#t7199_last_stop_stays_in_bounds_on_loops_and_open_lines
- trainworld/sim/src/track/wasm/gap.rs#route_faults#REASON_NO_ROUTE
- trainworld/sim/src/track/wasm/gap_tests.rs#t7199_deleted_end_crossover_names_turn_back#t7199_other_track_of_a_double_names_the_hop
- trainworld/app/src/game/routeFaults.ts#REASON
- trainworld/app/src/map/routeMarks.ts#hoverAt
- trainworld/app/src/i18n/context.json
- trainworld/docs/ui-building.md
- trainworld/docs/ui-inspectors.md
- trainworld/changelog/next.json (through `tools/changelog.py add`)
- Read only: wasm/platforms.rs (`commit_unrouted`), world/reroute.rs (`gone_ops`), wasm/lines.rs (`hop_way`).
- Overlap: T-6934 (Seoul search caps) edits the cycle search; launch after it lands or rebase on it.

## Tests, fixtures, done command
- **t7199_deleted_end_crossover_names_turn_back** (wasm/gap_tests.rs). Copy the setup of
  `sikora_branch_between_platform_and_crossover_marks_turn_place` (`scenes::straight(2, 4000, W 800, E 3200)`, auto
  crossovers off, `draw_xo` at both ends, line W-E running), then delete E's crossover as a player would
  (`delete_edge`), as `t5830_deleting_turnback_crossover_breaks_or_reroutes_instead_of_refusing` does. Must show: the
  line is broken with an empty stored path; `route_faults` gives one row, reason 3, from = to = E, its point at E.
- **t7199_other_track_of_a_double_names_the_hop**. Same scene with no crossovers; an exact line built as
  `t7162_stop_clicks_commit_unrouted_and_refuse_wrong_way` builds one (`set_line_exact`, `platform_stop`,
  `add_exact_stop_after`), W's stop on one track's platform and E's on the other track's. Must show: the line is
  broken; one row, reason 6, from W to E, ends at W's and E's nodes.
- **t7199_last_stop_stays_in_bounds_on_loops_and_open_lines** (net/cycle_tests.rs), the loop cover (from the plan
  check, notes/T-7199-check.md): build `Pass`es with `Pass::new` for a loop lap [A, B, C, A] (`one_way`) and an open
  line [A, B, C] / [C, B, A], and call `last_stop` for every served count from 0 to `layers.len()`. Must show:
  every (run, stop, next) indexes inside its run; the loop's full count gives (0, 0, 1) with no turn; the open
  line's run 0 end gives run 1's stop 0 with turn, and its full count gives run 1's last stop with turn. Plus one
  route-level row: `closed_loop_no_lap_back_gets_no_turn_row` (a loop through `route_faults`) still passes.
- Existing gap_tests keep their expected results (`dead_track_entry_gets_no_turn_row`: the router closes, so no row;
  `closed_loop_no_lap_back_gets_no_turn_row`: lap 0 closes, so no row).
- **Stop rules:** before the gap.rs change, run both new tests on the tree: each must reach the fallback with no row
  (the case reproduces as on master). If a fixture's line runs, or already gets a reason 1 or 2 row, stop and report
  the shape. Any existing test whose expected result would change: stop and ask (CLAUDE.md).
- Done command:
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
  - `npm run check --prefix trainworld/app`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then one game run on the tree's own Vite: break
    a line by deleting its end crossover, select it, screenshot the alert and the ring.
  - `node trainworld/checks/gates.mjs --change fix`
- Budget: "App logic" plus the Rust suite (routes don't move: no `--full`, no figure diff, no benchmarks).

## Estimate
About 200 lines (cycle.rs ~50, gap.rs ~40 net of the helper fold, app ~6, tests ~100, docs ~8). Similar: T-6517
(route-fault reason 3, +251/-127) took about 130 min launch to landing; T-7210 (+13/-7) 60 min. **70-90 min,
Gemini Neon.**

VERDICT: simplest

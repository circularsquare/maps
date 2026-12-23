# T-7447 plan: a line accepts a waypoint only where its trains reach it

**The orchestrator's calls, 12-22 (after the check, notes/T-7447-check.md; these win).**
- Refuse the click, as picked. Start after T-7436.
- R29 goes: R27's list already leaves waypoints out, so nothing changes for a player. Anita is told, not asked.
- **Saved waypoints:** the builder counts them first, over the 40 held saves (how many waypoints sit where no train goes, in which saves). None or nearly none: no second landing. Otherwise the second landing goes to Anita (goal Track 6) and ships in the same release.
- **Mid-build calls (12-23):** (1) A crossover that is drawn but not built yet: judge the finished route as if cut there, so a waypoint past it is refused just as it will be once built; one try, with a test for a second drawn crossover further along the tail. If that needs another special case, leave the scene as a known edge and file it. (2) With automatic crossovers on, a far click on a dead end is taken when the game lays the crossover near the end and trains really go there: that is the goal, so the plan's refusal there is dropped. (3) No second landing: of 63 waypoints in 41 held saves, none sits out of reach for this reason.
- Changelog area `track`. Drop the sentence about running held saves on master; a landing check isn't asked for here.

Written against master 39af04b59. I read code only: no tests or builds were run, so "expected" means from reading. I can't write files, so this reply is the only copy. Paths are under `trainworld/sim/src/track/` unless they start with `trainworld/`.

## Say first
- **Pick: refuse the click.** Trains keep turning where they turn today. This differs from the task's title ("Trains go as far as a waypoint") but meets its Goal.
- **Two landings.** T-7447 changes the matching and the refusal. A new task handles waypoints already saved in such a spot.
- **The second landing needs Anita's yes.** It moves a saved waypoint once, on load. Goal Track 6: "Anything you pick (a platform, a track, a station's size and side, a waypoint) stays as you picked it through later edits." Both should ship in the same release (see "Saved waypoints").
- **Track rules: 0 rows added, 1 removed (R29), 0 reworded.**
- **Start after T-7436 lands.** The search and the timetable must change (`net/cycle.rs`, `service/build.rs`).
- **No new refusal text.** The click gets today's "No route passes this track."

## The two ways compared
| | Refuse the click (picked) | Send trains to the waypoint |
|---|---|---|
| Player sees | Red tag at the click; the line stays as it was | Trains reverse kilometres out on open track because of one click |
| Track rules | None change; R29 goes as a repeat of R27 | R27 changes and R29 goes, because it says the opposite |
| Code | One "does the train reach it" answer replaces matching by piece | The turning distance varies per waypoint in the search, line check, price, timetable, drawing and crossover room |
| Deletes | The derived "part of the piece" and one copied check | Nothing |
| Saved waypoints | Moved once to where trains turn (needs her yes) | Trains suddenly run farther; round trips and train counts change |

If she preferred going farther, R27 would change:
- **Old:** "A train turns back only at a stop, a track end, a turn point an end stop lends, or a train length plus 40 m past a branch."
- **New:** "A train turns back only at a stop, a track end, a turn point an end stop lends, or past a branch by a train length plus 40 m or its waypoint, whichever is farther."

## Simplest model and invariant
**A run passes a waypoint only if the stretch its train travels on that track covers the waypoint's metre.**

- The waypoint already stores its metre (`Via::s`). Today `via_target` turns it into "which part of the piece" and the metre is lost. The plan compares the stored metre and deletes that step.
- The travelled stretch already has an owner: `line_windows` in `shunt.rs`, which drawing uses. Its per-entry step becomes `travelled`, read by both drawing and waypoints.

**Why nothing simpler works**
- **Check only at the click:** a later edit reroutes the line and the search again counts the waypoint as passed.
- **Never count a reversing train as passing:** this breaks waypoints within the turning distance, which trains do pass.
- **Fix only `via_hits`:** it sees one path entry, and a reversal reads the same as a full run.

**A trap for the builder.** On a dead-end piece longer than the turning distance, a run to the end and a reversal store the same path. `reversal` always reads it as the reversal. So the search can "reach" the waypoint by running to the end while the trains still turn early. The finished route has to be checked as stored.

## Changes
- **`shunt.rs`**
  - New `travelled`: the stretch of one path entry its train runs, from `reversal` and the entry's window.
  - `line_windows` becomes a map over it.
- **`vias.rs`**
  - `via_hits` takes the waypoint's stored place, the path and the entry's index, and asks `travelled`. A metre exactly on a station's cut belongs to the lower part, as today.
  - `path_hits_vias_in_hop`, `via_in_run`, `vias_now` and `vias_to_passing_run` pass the line's turning distance.
- **`runs.rs`**
  - `serve_walk` takes the turning distance.
  - New `run_visits` replaces the same call written out in five places (`cycle.rs` three times, `validate.rs`, `build.rs`).
- **`net/cycle.rs`**
  - `Layer::Via` holds the stored place.
  - `past_vias`: for a reversal step, walk the legs in and out and count only what `travelled` covers. The legs come from one helper that the path rebuild at the end of `search` also uses. This runs only when the next target is a waypoint.
  - `search`: before keeping a closed route on existing track with waypoints, check with `run_visits` that every stop is served. `serve_walk` leaves a stop unserved when its waypoint was missed.
- **`perdir.rs` `partner_back`:** calls `path_hits_vias_in_hop` instead of its own copy.
- **`wasm/vias.rs` `via_slot`, `wasm/crossovers.rs` `build_pending_line`:** pass the stored place. The second already checks the route again on laid track, so a proposed crossover can't let a bad waypoint through.
- **`trainworld/docs/track-rules.md`:** remove R29, add `R29>R27` to Folded, update R25's Code cell. R27 lists every place a train may turn, and a waypoint isn't one.
- **`trainworld/docs/track-and-service.md`, "Waypoints":** say a waypoint counts only where the train travels.

## Readers, from a search
| Thing | Readers | Owner after |
|---|---|---|
| `via_target` | perdir.rs:583; runs.rs:163; vias.rs:247; wasm/crossovers.rs:1483; wasm/vias.rs:234, :268; wasm/vias_tests.rs:266 | deleted |
| `via_hits` | net/cycle.rs:556; perdir.rs:585; runs.rs:195; vias.rs:115, :249 | `vias.rs` |
| `path_hits_via(s)_in_hop` | wasm/vias.rs:288; wasm/crossovers.rs:1483; wasm/vias_tests.rs:270, :271 | `vias.rs`, plural form only |
| `via_in_run` | vias.rs:341, :355, :366, :372, :415, :421 | `vias.rs` |
| `past_vias` | net/cycle.rs:1042, :1174 | `net/cycle.rs` |
| `hop_targets` | net/cycle.rs:384; runs.rs:191 | `runs.rs` |
| `serve_walk` | net/cycle.rs:528, :1665, :1741; net/validate.rs:863, :948; runs.rs:888; service/build.rs:95; wasm/platforms.rs:621; wasm/cycle_price_tests.rs:19 | `runs.rs` |
| `line_windows` | wasm/lines.rs:621; wasm/polylines.rs:1037; wasm/snapshot.rs:415; wasm/turns_tests.rs:1321, :1361 | `shunt.rs`, on `travelled` |
| `vias_now` | world/reroute.rs:425; wasm/vias_tests.rs:462 | `vias.rs` |
| `vias_to_passing_run` | world/load.rs:102 | `vias.rs` |

## Deletes
- `via_target` and the derived part number.
- `path_hits_via_in_hop`, the one-waypoint wrapper.
- The copied hop check in `partner_back`.
- Five written-out `serve_walk` calls, and the second copy of the leg rebuild in `search`.
- Rule row R29.
- No old matching is kept beside the new one.

## What the player will see
Shift-clicking a waypoint on track past the place where a line's trains turn back is refused with "No route passes this track.", and the hover shows it can't go there. A waypoint within the turning distance still works, and so does one on track the line can run all the way along. One changelog fix item, area lines.

If a later edit shortens the turning distance (for example a new stop with a shorter platform), a waypoint near its limit can fall out of reach. The line then stops and shows why, as with any waypoint it can't reach today.

## Saved waypoints (new task, after T-7447)
- **Without it:** such a line loads and runs as before, with its marker on empty track. The next edit that reroutes it finds no route and the line stops.
- **With it:** on load, `vias_to_passing_run` moves such a waypoint along the same track to where the trains turn. The route and round trip don't change, and the marker sits on the line.
- **Size:** `vias.rs#vias_to_passing_run` plus a case in its tests. 30-40 min, with `node trainworld/checks/held-saves.mjs` run on master first, then on the tree. It also reports how many held saves have such a waypoint.

## Not asked for
- May a saved waypoint that trains never reached move, once on load, to where they turn? I'd say yes: otherwise the line stops at its next edit.
- Should the refusal say why, for example "Trains turn back before this point."? Today's text is true but doesn't explain it.

## On the edge
- **A dead end already cut by a joint beyond the turning distance.** Trains with a waypoint there really do run to the end today, so it stays accepted, while the same track without the joint refuses. Refusing both takes one more condition, but would stop lines that work now. I'd leave it and name it in the report.
- **Odd layouts:** a wrong cheap route can hide a right one where both rejoin the same track. The result is a refusal, never a false waypoint.

## Edit time and derived state
- **Edit time ok.** The extra work happens only on lines with waypoints: one window lookup per match, the legs of a reversal, and one walk of a finished route. No whole-world scan, cache skipped or whole-save work.
- **Derived state: none,** and one derived value goes.

## Tests
R25 and R27 already have five tests each, so new cases go in a helper called from `t7443_a_train_turns_past_a_switch_before_a_dead_end` (`wasm/turns_tests.rs`). Copy its fixture: `jointed_double`, `stand`, `draw_xo`, with the 2,330 m tail. If master doesn't show the fault in 2 runs, stop and report the shape you need.

- **Fails first:** a waypoint far along the tail is refused by click and hover, and the line's path, waypoints and round trip are unchanged. Master accepts it.
- **Within reach:** a waypoint just past the switch is accepted, and the timetable's train passes that spot.
- **Joint before the turning place:** both answers are the same with the tail cut there.
- **Through track:** the far waypoint is refused where the tail runs on to another station the line doesn't stop at.
- **Later edit:** with the near waypoint placed, rerouting the line keeps it and the trains still pass it.
- **Must pass unchanged:** all of `wasm/vias_tests.rs` (only the two direct calls change form), `her_r5_a_taken_waypoint_is_placed`, `t7435_*`, `t6348_*`. Any other changed expected result: stop and ask.

## Done commands
Budget row "Trip figures, sim", plus one edit-work count.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t7443 --nocapture` (failing first)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`
- `node trainworld/checks/edit-work.mjs <tree>` (compares with master in the same run)
- `node trainworld/checks/gates.mjs --change fix`

I didn't check these against `worker_allowlist.py`. If the gates ask for held saves because of `vias_to_passing_run`, run master first and give both results.

## Production files
- `trainworld/sim/src/track/vias.rs#via_target#via_hits#path_hits_via_in_hop#path_hits_vias_in_hop#via_in_run#vias_now#vias_to_passing_run`
- `trainworld/sim/src/track/shunt.rs#travelled#line_windows` (`travelled` is new)
- `trainworld/sim/src/track/runs.rs#hop_targets#serve_walk#run_visits#settle_auto` (`run_visits` is new)
- `trainworld/sim/src/track/net/cycle.rs#Layer#append_layers#past_vias#search#assert_visits#cycle_past#priced_stops`
- `trainworld/sim/src/track/net/validate.rs#end_turns#far_end_turns`
- `trainworld/sim/src/track/service/build.rs#build_run`
- `trainworld/sim/src/track/perdir.rs#partner_back`
- `trainworld/sim/src/track/wasm/vias.rs#via_slot`
- `trainworld/sim/src/track/wasm/crossovers.rs#build_pending_line`
- `trainworld/sim/src/track/wasm/platforms.rs#end_past_turn`
- `trainworld/sim/src/track/wasm/turns_tests.rs#t7443_a_train_turns_past_a_switch_before_a_dead_end`
- `trainworld/sim/src/track/wasm/vias_tests.rs#stop_twice_line_binds_waypoint_to_exact_hop_occurrence`
- `trainworld/sim/src/track/wasm/cycle_price_tests.rs#t6348_unpinned_one_way_waits_for_the_return_side`
- `trainworld/docs/track-rules.md`
- `trainworld/docs/track-and-service.md`

## Order with other tasks
- **T-7436:** land it first.
- **T-7438** (one turning length per line): either order, not at the same time. It would replace the distance passed around here.
- **T-7229 and T-7460:** not at the same time. T-7460 also names `net/cycle.rs`; I didn't compare T-7229's files.

## Estimate and builder
- **Similar work:** T-7443 took 113 min (86 lines added), T-6488 116 min (208 lines), T-7441 53 min (22 lines).
- **T-7447:** about 110 lines, **about 90 min**, up to 115 if old scenes fail as they did in T-7443. If it runs over, stop once the full suite is green and leave `edit-work` to the orchestrator.
- **Saved waypoints:** 30-40 min.
- **Builder:** Opus for both.

VERDICT: simplest

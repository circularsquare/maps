# T-6807 plan: dropping an end stop as quick as on live 0.4.7.4

Read-only plan against master a81b4d295 and live tag bench/v0.4.7.4 (882d5358c). Nothing was run. The cause is narrowed
by reading to one stage (the new end's turnback), not yet to one function in it, so the build starts with one measuring
step that picks between three named fixes. Goals: serves Performance 2; makes no goal less true (no refusal, rollback or
undone edit is added).

## What each version does on the bench's edit

edit_bench `order` section: `window.tw.edit({op: "dropStop", line, index: 0})` on NYC line 1 (49 stops), then undo, then
the same at a middle index. "network" is press to the network drawn.

- **Live 0.4.7.4** `lines.rs#drop_stop` -> `drop_stops` -> `dropped` (stops and path cut, or `legs::ordered` re-found) and
  `settle_ones`, then one `run(Op::Line)`. No reorder, no crossover planning, no track op. End and middle cost the same.
- **Master** `lines.rs#drop_stop` -> `take_stop` -> `without_station` (`removal_runs_in`: `drop_station`, `refill`) ->
  `platforms.rs#commit_runs` -> `commit_line_in` -> `order_table.rs#quickest_runs` -> `commit_order` (Removal):
  `settle_edit`, `plan_removal_ops` (`route_on_track`, a whole-cycle route), then
  `crossovers.rs#run_line_turnbacks_core`: sketch the line, `turns.rs#lay_line` (`terminal_scissors`, `lay_input`
  rounds of `existing_cycle` + `propose_cycle` + `lay_candidate`, `write_cycle_runs`), `sketch_cleanup_turnbacks`,
  then one commit, `Op::Batch` when anything was laid or cleaned.
- **Middle drop on master**: both ends stay, so `lay_input`'s first round finds the existing cycle, proposes nothing,
  and the commit is a plain `Op::Line`. 239 ms against live's 244: the stop-edit machinery itself is at parity.
- **End drop on master**: stop 2 becomes the terminus. With auto crossovers on, a crossover there saves more than 20 s
  (D1) over running on to the old terminal's throat and back, so `lay_input` lays one (a sketch that splits the host
  piece, then another round to confirm the cycle closes), `sketch_cleanup_turnbacks` drops the old end's unused
  blueprint turnbacks (`drop_turnback_ops`, rejoining pieces), and the commit carries track ops, so the follow-up
  is a track change. Live does none of this: 0.4 trains turned back anywhere.

**The step**: the new end's turnback, planned and laid by `run_line_turnbacks_core` / `lay_line` on every edit that
moves a line end (T-4798 on 11-30, then T-5415/T-5420 on 12-03/04). The edit ledger agrees: the end drop was 155-360 ms
through 11-30, 705 ms on 12-06, 790-1700 ms since. A middle drop moves no end, so it never pays it.

**Ruled out by reading**
- `quickest_runs` (R77, 12-13): T-6399's NYC scan counted 7 router cycles for "drop end stop" both on 12-08, before R77
  existed, and after T-6399; the end drop was already 1.0-1.4 s on the 12-12 benches, before R77. Cold hop table: 1-1.5
  ms native (notes/T-6399.md).
- The page: end and middle drops share one app path (`editTraits.ts` STOP; `lineToolAhead.ts#cutBack` only feeds
  "shows", and `LINE_PATH_AHEAD` is false).
- "End line here" is not clean evidence either way: one sample per pass (253 and 353 ms on 12-17, 424-1192 on
  12-15/16); its new end can already have a crossover.

**Not yet known**: which part of that stage holds the ~570 ms: (A) the whole-cycle routes and proposals (counted: the
cycle is routed by `plan_removal_ops`, again by each `lay_input` round's `existing_cycle`, and by `write_cycle_runs`;
proposed once per round), (B) the world sketches of a piece split and rejoin, or (C) the commit and follow-up of a
track-carrying edit. Natively NYC routes cost about 2.5-3.4 ms each (T-6342, T-6399), so 7 routes alone are not 570
ms in WASM; proposals and sketches were never timed.

## Simplest model and invariant

**Invariant: an edit's turnback work is sized by the ends it moves. The line's cycle on existing track is routed once
per edit and handed on; the new end's crossover is proposed and laid once; a round that lays nothing new ends the search.**
Nothing simpler keeps the rule: dropping the turnback at the new end breaks Track goal 3 ("turn back only where that
track lets them") and D1. Skipping the reorder is her R77 (her 12-12 answer, plan T-6283-plan3 item 5) and is ruled
out above anyway. `lay_line` already has the store-once tool: `Known` (turns.rs), a cached existing cycle keyed by a
`Laid` mark. Today `commit_order` routes the cycle in `plan_removal_ops` and throws it away before `lay_line` starts.

Track rules: 0 rows added, 0 removed (R35 and the turnback rows stay as written; this is speed only).

## Build

**Step 0, measure first (about 15 min, no production change).** A scratch `#[ignore]` probe in the tree (pattern:
`t6454_click_split_probe` in `git show a81b4d295^:trainworld/sim/src/track/wasm/scan_tests.rs`; `load_real` on
`T-007-real-nyc.save`, `crate::track::scans::{scope, take, take_steps}`, `Network::take_search_counts`), deleted before
landing. Line 1: `drop_stop(1, 0)`, undo, `drop_stop(1, 24)`, undo, three times; print per call: total ms, route
cycles, proposals, and test-only `scope`s around `quickest_runs`, `plan_removal_ops`, `terminal_scissors`, each
`lay_input` round's `existing_cycle` / `propose_cycle` / `lay_candidate`, `write_cycle_runs`,
`sketch_cleanup_turnbacks`, and the final commit. Then pick:
- **A** dominates (routes and proposals): fix A below.
- **B** dominates (sketches): fix B below.
- **C**, or the end drop's native extra is under a quarter of the browser gap (818 - 239 ms at roughly 2-3x WASM):
  stop and report the numbers; the cost is the track-change commit or the page, likely shared with T-6806.

**Fix A (expected).**
- `platforms.rs#commit_order`, `#plan_removal_ops`: keep the routed cycle `route_on_track` found and pass it on, rather
  than only the `Op::Line` it makes.
- `crossovers.rs#run_line_turnbacks_core`: take that cycle and seed `lay_line`'s `Known` with it (keyed to the `Laid`
  mark after the base sketch), so `terminal_scissors`, the first `existing_cycle` and `write_cycle_runs` reuse it.
- `turns.rs#lay_line`, `#lay_input`: accept the seeded `Known`; after a round lays a candidate and the next
  `existing_cycle` closes with no cheaper proposal, stop without another `propose_cycle` (the `best_closed` mark
  already holds what that round would confirm).
- Every other `lay_line` caller passes no seed and behaves as today.

**Fix B.** `turns.rs#lay_candidate` and `#drop_turnback_ops` sketch once per piece they split or rejoin rather than once
per op group; what is re-derived per sketch is named from the probe before changing it. If that is not a contained
change inside those two functions, stop and report.

## Readers, from a search (master)

| Thing changed | Owner | Readers |
|---|---|---|
| `lay_line` (seeded `Known`) | turns.rs:630 | crossovers.rs:1607 `run_line_turnbacks_core`, :2138; mend.rs:246, :329; stations.rs:1571 (station resize); turns.rs:613 `try_turns` |
| `lay_input` | turns.rs:450 | turns.rs:639 `lay_line`; crossovers.rs:2058; detour.rs:105 |
| `existing_cycle` / `Known` | turns.rs:86 / :73 | turns.rs:459, :478 (`lay_input`), :537 (`write_cycle_runs`), :580 (`terminal_scissors`) |
| `plan_removal_ops` | platforms.rs:975 | platforms.rs:1025 `commit_order`; links.rs:1356 (station delete batch); onetrack.rs:256, :276 |
| `run_line_turnbacks_kind` | crossovers.rs:1541 | platforms.rs:1035 (removal), :1080 (add); vias.rs:118; crossovers.rs:1538 |

Callers outside `commit_order` keep today's signatures (a wrapper or a `None` seed), so links.rs, onetrack.rs,
mend.rs, stations.rs, detour.rs and vias.rs do not change.

## Deletes

- The scratch probe and its test-only `scope` calls, before landing.
- Fix A: the second whole-cycle route per removal (`plan_removal_ops`' result discarded before `lay_line` routes it
  again) and the confirming `propose_cycle` round after a laid candidate closes the cycle.

## What the player will see

Dropping an end stop from the group panel (or clicking off a line's end stop in Edit stops, the same path) shows up
about as fast as dropping a middle stop. The same crossover is laid at the new end as today; routes, stops and figures
do not change.

## Not asked for

- Should "End line here" get the same seeded cycle? It shares `commit_order`, so Fix A covers it with no extra work;
  no question unless the probe shows it behaves differently.

## Edit time and derived state

Edit time: removes whole-cycle routes and a proposal round from one edit; adds no scan in a loop over stops, pairs or
lines, skips no cache, adds no whole-save work. Derived state: the seeded cycle lives for one `run_line_turnbacks_core`
call and is keyed to a `Laid` mark, as `Known` is today; no new stored state.

## Production files

- `trainworld/sim/src/track/wasm/platforms.rs#commit_order#plan_removal_ops`
- `trainworld/sim/src/track/wasm/crossovers.rs#run_line_turnbacks_core#run_line_turnbacks_kind`
- `trainworld/sim/src/track/wasm/turns.rs#lay_line#lay_input#existing_cycle`
- Fix B instead: `trainworld/sim/src/track/wasm/turns.rs#lay_candidate#drop_turnback_ops`
- No docs change (speed only). Changelog: one item, "Removing a line's end stop shows up faster", area lines, if the
  bench passes.

## Done command, tests, stop rules

- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (turnback laying moves routes if it is wrong).
  Must keep passing: `quad_edit_tests.rs` `drop_stop_end_line_and_stop_passed_keep_the_path`, `stop_edit_tests.rs`
  `t5916_end_stop_removed_auto_off_commits_unrouted` and `t6094_removing_a_stop_takes_it_out_of_both_runs`,
  `turns_tests.rs` (turnback laying). No new test: the probe is the claim, and the existing tests pin the result.
- Probe after the fix, same run as before it: `drop_stop(1, 0)` lays the same ops and leaves the same runs and path as
  master's, with fewer route cycles; stop if any differ.
- Builder: one `edit_bench --only order` NYC run on the tree, beside master and live 0.4.7.4 in the same session (core
  hold). Stop rule: the end drop's network within 20% of live's figure in that session; if not, report the probe split.
- Fixture: `T-007-real-nyc.save`, line 1 (the bench's line: most stops, lowest id).

## Estimate and builder

About 60 min: 15 for the probe, 30 for Fix A in three functions, 15 for the full suite (T-6342 and T-6399, similar
sim speed fixes, ran 7-27 min a worker plus suites). Builder: Gemini Neon (track work); Opus if the probe lands on C.

## Shared with the sibling tasks

- T-6806 (station built, 3x): building a station on a line's track runs the same `lay_line` and
  `sketch_cleanup_turnbacks` per affected line (stations.rs resize path), so it may share this cause; Fix A's seeded
  cycle does not reach that caller. If T-6806's planner finds the same split, one probe serves both.
- T-6804 (undo, 1.5x): undoing an end drop restores the laid and cleaned track ops; unconfirmed link.

VERDICT: not yet simplest. The stage is named but not the function; Step 0 decides between Fix A and Fix B before any
code. If the orchestrator prefers, run Step 0 alone as a measuring builder (about 20 min) and re-plan from its numbers.

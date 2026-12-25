# T-7736 plan, step 1: mark the joint that stops a line

**Calls made mid-build, 12-25 (orchestrator):** (1) The joint search has a cap, `OPPOSED_JOINT_MAX` = 100,000 states: without it the slowest ask on the big save takes 1.11 s, with it 0.13 s. Past the cap no joint is named and the line keeps the message it has today (1 of 18 breaks counted). (2) The search lives in its own file, `net/opposed.rs`, since cycle.rs had passed its size limit. (3) A line stopped only by a waypoint keeps the answer it has today.

Read-only plan, 2026-12-24, by reading master; nothing was run. Cause and shapes: trainworld/notes/T-7736.md. No goal gets less true: no new
refusal, no track or direction changes. Sim paths in the text are under trainworld/sim/src/track/.

## Model and invariant
An **opposed joint** is where a train arrives on a joined track end and has no step on across the node (`Pass::next`, no turn, no shunt), because
the track it is joined to (`ends_paired`) only runs the other way. A piece laid as a crossover (`laid_crossover`) never counts, on either side.
Healthy forks stay out: a train from a single into a double, or facing a crossover, has a legal way on.
**Invariant: when an opposed joint is all that keeps a trip from its next stop, the fault's place is that joint.** Else today's answer stands.
A new search beside `broken_hop` in `net/cycle.rs`, over the same stops, steps and turns as the line's own search:
1. **Legal part.** From the trip's start, stop by stop, which tracks trains can really arrive on. The first stop with none is where it is stuck.
2. **Joint part.** From the tracks reached at the stop before, look again, now also stepping over opposed joints. A train past one may run on
   against the arrows, over joined tracks, to a platform's track at the next stop, where that ends. It may reverse only at its first stop.
3. **None found:** begin one stop earlier and try again, back to the trip's start; past the next stop only legal steps count. This finds a joint
   that put the train on the wrong track. **Not where the train is stuck turning back at a terminus:** there only the way out of it is looked at.

**Never hides a missing crossover at a terminus:** that is step 3's last rule. Putting `turn_place` first wouldn't do it: it reads the stored
path, and a line broken by a deleted end crossover has none (`t7199_deleted_end_crossover_names_turn_back`).
**Which joint, when several are opposed:** the way with the fewest opposed joints, then the fewest metres run against the arrows, then the
lower node number. The mark goes on the first joint of that way. Once it is fixed, the next one is named.
**Another cause:** a missing track, no place to turn back, or stops on tracks that nothing links, give no such way. The game then says what it
says today: "Trains can't turn back near X" or "No route near X". A whole track running the wrong way has no opposed joint: today's mark, mid-track.
**Why nothing simpler works:** `hop_way` looks at one hop from any platform, so it can't see "in, but not back". The red badge is off at stations
and where one-way meets two-way. Widening either is a **trap**: `hop_refusal` reads `hop_way`, so clicks that go in now would be refused.

## Changes
- `net/cycle.rs`: new `opposed_joint` on `Pass`, with a `CycleInput` entry beside `reach` that takes the runs from its caller. It gives the
  stuck hop, the node and the two track ends, at stations too. It uses `Pass::next` and `Pass::stops`, no second set of step rules. All its
  parts together look at no more than `CYCLE_SETTLE_MAX` states, the search's own limit; there it gives no joint, so today's answer.
- `wasm/gap.rs` `route_faults`: the one loop over hops stays, no separate pass for gaps (`one_way_before_gap_reports_one_way`). Where a hop is
  `Against`, or after the loop when no hop has a fault, ask `opposed_joint` before today's answer. A joint gives reason 2 (one-way), the stuck
  hop's own stops even when the joint is on an earlier hop, and both points where the rails meet. Update the header comment.
- **A refused stop:** the stored line lacks that stop, so the runs are the trial ones `line_runs_for` returns, in the view of `edit_from`. Give a
  joint only when the stuck hop touches the refused stop: the app puts any other row on the line, which may be running fine.
- App: no code change. Reason 2 already has the ring, both texts, the alert's go-to button and the Issues row.
## Readers (grep, master)
| Thing | Readers | Owner |
|---|---|---|
| `route_faults` | app/src/workers/clockQueries.ts:46, sim/src/bin/edit_fuzz.rs:396, gap_tests.rs:44, pick_removal_tests.rs:127 | wasm/gap.rs |
| reason 2 | routeFaults.ts:59 (alert, Issues), routeMarks.ts:57 (ring hover); TroubleList.tsx:75 only leaves off "Try:" | wasm/gap.rs |
| `hop_way` (unchanged) | gap.rs:910, lines.rs:1245, 1252, trackrec_tests.rs:51-56 | wasm/lines.rs |
| `ends_paired` (shared) | compile.rs:1674, lines.rs:1331 | compile.rs |
| `CycleInput::reach` (unchanged) | gap.rs:926 | net/cycle.rs |
## Deletes
None: nothing is replaced.

## What the player will see
A broken line whose trip is cut where directions disagree gets a red ring on that joint, at stations and where one-way meets two-way too. The
alert and the Issues list say "One-way track runs the wrong way near {station}", where some said "No route near {station}". The go-to
button goes to the joint. The ring's hover is "One-way track runs the wrong way"; at a station the station takes the hover. An "Unreachable stop"
that goes in and breaks the line gets the ring and alert. If the click is refused, the ring shows on the joint and moves into view as today.
Strings: `routeFault.wrongWayNear`, `stopMarkers.wrongWay`, `stopMarkers.unreachable`, all reused; none new.
**Left open after this step:** tracks side by side with no joint between them, my best guess for the Shanghai report, still say "No route near X".
## Not asked for
- Should resting on an "Unreachable stop" show the ring before the click? It needs a fault query per rest on such a stop. I'd wait.

## Rules, docs, edit time, state
- Track rules: 0 rows added, 0 removed. Docs: rewrite "One-way and turn-back marks" in ui-building.md. One raw changelog item, area track, `--fix`.
- Edit time: nothing on an edit, preview or click. It runs only in the `routeFaults` query, for a selected or edited broken line, a refused
  stop, or every broken line while the Issues list is open. The legal part can look at the whole joined network once per stop.
  **Stop rule:** on the big save, over its broken lines (all lines if none is), count the states looked at against `route_reach`'s own in the same run
  (`take_search_counts`). If higher, stop and report both; the way out is to start near the hop `Reach` names. Derived state: none.

## Tests (gap_tests.rs, citing R58; auto crossovers off unless said)
From `scenes::straight`, draw the next piece with the arrows set (`set_route_ways`), as `t6081_opposite_ways_join_shows_unusable_badge` does. If a shape
doesn't reproduce in 2 runs, stop and report the shape you need.
1. Two up two down meets up, down, up, down; stops only on inner tracks: the ring is on the joint.
2. Three each way meet six two-way tracks before the last station: the ring is on the joint, found on the way back.
3. An opposed joint at a station: the ring is on it.
4. Two opposed joints on one way and one on another: the single one is named.
5. A stop refused for one-way track: still refused, the ring on the joint. A stop that goes in on master still goes in.
6. Stops on two separate doubles with an opposed joint past the last stop: still reason 6.
7. Healthy junctions, the cause elsewhere: a two-way single opens into a double, with a crossover partway. Exact stops, the far one on the
   other track and no crossover: still reason 6. With the crossover but none at the far end: still reason 3 there.
The two `t7199_*` tests and `sikora_branch_between_platform_and_crossover_marks_turn_place` stay as they are.
Expected result this plan changes: `one_way_picks_fewest_against`, ring from the branch's middle (4000, 0) to the joint where it begins
(2000, 0), as that is where one-way meets two-way. If `t6139_one_way_single_refusal_marks_track` moves too, report old and new before changing it.
## Production files
- trainworld/sim/src/track/net/cycle.rs#opposed_joint#reach (`opposed_joint` new)
- trainworld/sim/src/track/wasm/gap.rs#route_faults
- trainworld/sim/src/track/wasm/gap_tests.rs#*
- trainworld/docs/ui-building.md

**Waits for T-7447**, which changes `cycle.rs` first (`search`, `passes_vias`). This plan edits neither; it adds beside them and reads `next`, `stops`.
## Done
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test gap_tests trackrec_tests stop_edit_tests track::net::cycle::tests`, then gates.
- The count, in a throwaway ignored test (loads with `load_real`, removed before the report), both figures in the report:
  `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t7736_big_save_counts --save artifacts/trainworld/scratch/t7736/player-big.save --ignored --nocapture`.
  `--save` takes only the tree or its scratch folder: the orchestrator copies the save there from `artifacts/trainworld/perfbench/saves/`.
- One game run: a broken line of shape 2, a screenshot of ring and alert. Estimate 90 minutes, Gemini Neon (nearest: T-7199, 124 lines added).

## Should drawn track copy the directions it joins?
Leave it. A stroke of two or more tracks already copies its start's directions, or its end's (R68, R90; `carried_ways`). A wider copy rule would
prevent none of the 11 shapes for certain. Crossovers between pieces side by side are the better second step.

VERDICT: simplest

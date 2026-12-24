# T-7736 plan, step 1: mark the joint that stops a line

Read-only plan, 2026-12-24, by reading master; nothing was run. Cause and shapes: trainworld/notes/T-7736.md. No goal gets less true: no new
refusal, no track or direction changes. Sim paths in the text are under trainworld/sim/src/track/.

## Model and invariant
An **opposed joint** is a joined pair of track ends that trains can't pass the way the trip goes, because the directions disagree.

**Invariant: when an opposed joint is all that keeps a trip from its next stop, the fault's place is that joint.** Else today's answer stands.

A new search beside `broken_hop` in `net/cycle.rs`, over the same stops, steps and turns as the line's own search:
1. **Legal part.** From the trip's start, stop by stop, which tracks trains can really arrive on. The first stop with none is where it is stuck.
2. **Joint part.** From the tracks reached at the stop before, look again, now also stepping over opposed joints. A train past one may run on
   against the arrows, over joined tracks, to a platform's track at the next stop. It may reverse only where it stands at its first stop.
3. **None found:** begin one stop earlier and try again, back to the trip's start. This finds a joint that put the train on the wrong track.

**Which joint, when several are opposed:** the way with the fewest opposed joints, then the least track run against the arrows, then the
lower node number. The mark goes on the first joint of that way. Once it is fixed, the next one is named.
**Another cause:** a missing track, no place to turn back, or stops on tracks nothing links give no such way. The game then says what it
says today: "Trains can't turn back near X" or "No route near X". A whole track running the wrong way has no opposed joint: today's mark, mid-track.

Why nothing simpler works: `hop_way` looks at one hop from any platform, so it can't see "in, but not back". The red badge is off at
stations and where one-way meets two-way. Widening `hop_way` or the badge's gate in `track_steps` is a **trap**: `hop_refusal` reads `hop_way`
to refuse stop clicks, so clicks that go in now would be refused.

## Changes
- `net/cycle.rs`: new `opposed_joint` on `Pass` with a `CycleInput` entry beside `reach`, giving the hop, the node and the two track ends.
  Pairs come from `ends_paired` (`compile.rs`), at every node, stations too. It uses `Pass::next` and `Pass::stops`, no second set of step rules.
- `wasm/gap.rs` `route_faults`: missing track still comes first, in hop order. Where a hop is `Against`, or no hop has a fault, ask
  `opposed_joint` first: a joint gives reason 2 (one-way), with its hop's stops, both points where the two rails meet. The same for a refused stop,
  whose runs `line_runs_for` already makes. Update the header comment.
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
None: nothing is replaced. The mid-track mark stays for a whole track running the wrong way.

## What the player will see
A broken line whose trip is cut where directions disagree gets a red ring on that joint, at stations and where one-way meets two-way too. The
alert and the Issues list say "One-way track runs the wrong way near {station}", where some said "No route near {station}". The go-to
button goes to the joint. The ring's hover is "One-way track runs the wrong way". A stop hovered as "Unreachable stop" goes in on a click
and breaks the line, which then has the ring and alert. If the click is refused, the ring shows on the joint and moves into view as today.
At a station the ring shows but the station takes the hover. Where the badge is already at the joint, the ring covers it.
Strings: `routeFault.wrongWayNear`, `stopMarkers.wrongWay`, `stopMarkers.unreachable`, all reused; none new.

## Not asked for
- Should resting on an "Unreachable stop" show the ring before the click? It needs a fault query per rest on such a stop. I'd wait.

## Rules, docs, edit time, state
- Track rules: 0 rows added, 0 removed. R58 is about the badge and stays.
- Docs: rewrite "One-way and turn-back marks" in ui-building.md. One raw changelog item, area track, `--fix`.
- Edit time: nothing on an edit, preview or click. It runs only in the `routeFaults` query, for a selected or edited broken line, a refused
  stop, or every broken line while the Issues list is open. The legal part can look at the whole joined network once per stop.
  **Stop rule:** on the big save's broken lines, count entries looked at against `route_reach`'s own count in the same run. If higher, stop and report
  both; the way out is to start the legal part near the hop `Reach` names. Derived state: none.

## Tests (gap_tests.rs, citing R58; auto crossovers off unless said)
Start from `scenes::straight` and draw the next piece with the arrows set (`set_route_ways`), as `t6081_opposite_ways_join_shows_unusable_badge` does.
If a shape doesn't reproduce in 2 runs, stop and report the shape you need.
1. Two up two down meets up, down, up, down; stops only on inner tracks: the ring is on the joint.
2. Three each way meet six two-way tracks before the last station: the ring is on the joint, found on the way back.
3. An opposed joint at a station: the same.
4. Two opposed joints on one way and one on another: the single one is named.
5. A stop refused for one-way track: still refused, the ring on the joint. A stop that goes in on master still goes in.
6. Stops on two separate doubles with an opposed joint past the last stop: still reason 6. The two `t7199_*` tests stay as they are.

Expected result this plan changes: `one_way_picks_fewest_against`, ring from the branch's middle (4000, 0) to the joint where it begins
(2000, 0), as that is where one-way meets two-way. If `t6139_one_way_single_refusal_marks_track` moves too, report old and new before changing it.

## Production files
- trainworld/sim/src/track/net/cycle.rs#opposed_joint#reach (`opposed_joint` new)
- trainworld/sim/src/track/wasm/gap.rs#route_faults
- trainworld/sim/src/track/wasm/gap_tests.rs#*
- trainworld/docs/ui-building.md

Done: `agent_cargo.py test` on the `gap_tests`, `trackrec_tests`, `stop_edit_tests` and `cycle_tests` modules, then gates. One game run: a broken line
of shape 2, a screenshot of ring and alert. Estimate 80-90 minutes, Gemini Neon (T-7199, the nearest, was 124 lines added; T-7401, 345).

## Should drawn track copy the directions it joins?
- **Today it mostly does (R68, R90).** A stroke of two or more tracks copies its start's directions, or its end's when the start gives
  none (`carried_ways`). It copies all of its tracks or none. A track added beside others takes the direction of the track it joins at an end.
  Arrows the player set win.
- **So opposed joints come from four other things:** the two ends disagree, a stretch is turned later, the player set arrows, or one of the
  new tracks has no single partner to copy.
- **Of the 11 shapes, a wider copy rule would prevent none for certain.** It could help only the last case, such as a default six on a four.
  Two ends that disagree can't both be matched.
- **Cost:** copying track by track is small in code, but mixes copied and default directions at forks, which the all-or-none rule avoids.
- **My judgment: leave it.** Mark the joint first. Crossovers between pieces side by side are the better second step.

VERDICT: simplest

# T-8460: a waypoint on a stopped line comes within seconds

After T-8418 (uses its reason 7 and `Reach::Fails.late`). By reading, except the counts, which are from line 29 of Polska day 15922 in tree t8418's build.

**Fault.** `price_vias` searches a line without a route once per place with no limit, then proposes crossovers per place. Line 29: 104 full searches and up to 104 proposals (32 done when stopped). The waypoint then goes in the nearest hop, which needed no search.

**Rule.** On a stopped line a free waypoint click goes in the hop its alert names, on that run; if the alert names no two stops, in the nearest hop as today (`added_behind`). No pricing of places, no crossover proposal.
- Line 29: the first waypoint goes in Śródmieście to Szydłówek (run 0). The alert then names Dębica Wschodnia to Pustynia (run 1), and the next goes there.
- Lost: a click meant for another hop still lands in the named one, and a waypoint no longer lays crossovers on a stopped line. The player can add it from the right row instead.
- Unchanged: lines that run, rows, drags. Still slow, since they keep trying every place: a drag on a stopped line (`out` without `by`), and by reading a click on a running line where no trip can reach the track.

**1. The named hop, from one place.** Split the per-line part of `route_faults` (`wasm/gap.rs`) into `line_fault(line, station) -> Option<LineFault>`: today's row plus `hop: Option<(run, stop)>`. `route_faults` only turns it into rows, so rows don't change. Every branch already has the run and stop: the pair loop (`r`, `i`), `opposed_place` (`joint.run`, `joint.stop`; it must return them), and `Reach::Fails` (`run`, `stop`). Reason 3 has no hop.
   In `via_slot`, when `line_broken` and neither `by` nor `out` is given:
   - a hop: the place in it, behind the held waypoints `added_behind` says;
   - reason 3: the nearest hop;
   - no fault found (the line would run as it stands): price as today, where limits work.
**2. Searches.** `line_fault` makes one at most (`reach`), none for a gap. Then one with the waypoint in, only for reason 7: that is what gives the line its route when the waypoint cures it. For other reasons a waypoint can't help, since it only narrows where trains may go: straight to `Unrouted`.
**3. Hover.** `via_path` runs the click dry, so it gives the same place. A new spot forgets the hover's steps, so keep the named hop in `StopMemo` (`fault`: line and hop), cleared with it on every edit. `put_via_in` reads and fills it, as it does `via`, and passes the hop to `via_slot`. First spot: two searches; each later spot: one, and only for reason 7. A click after its finished hover: none.
**4. Stops: not the same fault, no task.** Clicking Nagawczyna (3 km from Dębica Wschodnia) on line 29 makes about 16 searches with crossovers off or on (inferred from instruction counts, one station tried). It ends by offering crossovers, or by laying them, and then the line runs. D4 stays.
**5. "Saving stops" tag: left out.** A click makes two searches at most, a stop click on that line about 16 without a tag. That leaves out the half of the task's goal about showing work.
**6. R53**, for Anita's yes: "A free click picks the quickest round trip, on a stopped line the hop its alert names; one from a waypoint row goes next in that hop, in passing order." Kept: R25, R33, R123.

**Tests (extend).** Counts from `take_search_counts` (states settled, proposals), always against `reach` on the same line, no seconds.
- `t8418_late_hop_names_its_stations` (gap tests): `line_fault`'s run and stop, for a late hop on run 0 and on run 1.
- `t8418_hour_detour_between_stops`: a waypoint on the long way lands in the named hop, on run 1 too, and the line runs.
- `t6022_unreachable_waypoint_breaks_line`: a second waypoint, on the line now stopped: no proposals, states at most `reach` plus one search.
- `t7618_a_waypoint_click_builds_what_its_hover_showed`: also on a stopped line; the click after the hover settles no states.
**Budget row: Edit speed.** `agent_cargo.py test`, `agent_cargo.py wasm`, then `edit-work.mjs <tree> --saves typical`: no edit there does more work than on master. For the report, line 29 once in a throwaway test (`agent_cargo.py test <name> --save <a copy in the tree>`): 104 searches on master, 2 at most here; proposals 0.
**Builder.** Astra can build it: the places and branches are settled. Opus review beside Neon's, since it changes a track rule.
**Names.** New: `LineFault`, `line_fault`; no clash on master or in t8418. T-7193 and T-8371 don't name these functions.
## Settled (orchestrator, 12-30)
- A waypoint dragged on a stopped line stays in its own hop: same rule, no pricing of places. A test row for it beside the click's.
- A running line whose clicked track no trip can reach is a task of its own.
- R53 waits for Anita's yes (a-2026-12-30-30). Built after T-8418.

## Production files
- `trainworld/sim/src/track/wasm/gap.rs` #route_faults #line_fault #opposed_place
- `trainworld/sim/src/track/wasm/vias.rs` #put_via_in #via_slot
- `trainworld/sim/src/track/world.rs` #StopMemo
- `trainworld/docs/track-rules.md`

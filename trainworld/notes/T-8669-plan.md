# T-8669: cable drawn on from a station (plan, 2027-01-01)

**Recommendation: build it, after T-8668 is on master.** Small (one function and its caller), and the fault is wider than the task says: it also breaks plain drags between cable stations placed before the cable.

## Now (T-8668's tree, San Francisco, three lone cable stations 500 m apart west to east; probes `cable*.js` in scratch/chainstation)
- `snap` (`trackSnap.ts` 162-172) swaps a clicked station for a loose end node of its piece when `openEnd` finds one within 20 m. The swap is there because a cable can't branch: a click on the last station must carry the cable on from its end (T-8219). The point drawn to isn't looked at.
- A lone station has both ends loose, each 20 m from its middle, which is exactly the limit. `openEnd` takes the nearer, so rounding decides (19.99996 against 20.000003 m).
- One plain drag: 1-2 and 2-1 work; 2-3 and 3-2 are refused ("The curve needs a radius of at least 3 m.").
- Shift+click 1-2-3: leg 2 refused ("A cable can't branch."). 3-2-1: leg 1 refused.
- Two drags, 1-2 then 2-3: both accepted, but the second is **a separate cable** from the station's middle on level +2, as its free end measures 20.000003 m. The task's "two separate drags work" is wrong here.
- The same edits with the stations' own nodes: 1-2-3 and 3-2-1 all accepted, each leg from the right side.
- Always sending the own node is no good: with one end loose and the next point back past the platform it is refused ("A cable can't branch."), where the loose end works (364 m, curling round).

## The rule
**With one loose end, a cable station is carried on from it. With both loose, the page sends the station, and the sim takes the side the next point is on, as for other track.** It belongs in the page's choice of end: `branch_end` and `ended_at` already do the rest and don't change.
1. `openEnd` returns "both" when both ends qualify, in place of the nearer one. `snap` then returns `hit` (the station) as it is.
2. `CABLE_NEAR_M` becomes 20.5, with a comment: a lone station's ends lie 20 m out, give or take rounding.

## Cases
- **Lone station**: both directions, start or end of a drag. After leg 1 one end is left, so a later drag joins there. With both used: a separate cable, as now.
- **Middle of a cable**: no loose end within reach, so a separate cable on a free level, as now (T-8219).
- **Last station of a cable**: the one loose end, as now, whichever way the next point lies.
- **Backspace**: the run goes back to the station's own node, which is still there, and the side is chosen again by the next point.
- **Left as it is**: with Shift, a leg from a lone station back toward the side it came in on is refused, as today. Clicking the station again, more than 6 px off its middle, doesn't end the run (read, not run).

## Tests
- `cableStart.test.ts`: `openEnd(17, 30, true, true, [])` changes from "b" to "both" (approved here). New: `openEnd(20, 40.000003, true, true, [])` "both"; `openEnd(20, 40.000003, false, true, [])` "b".
- Rust, inside `t8668_a_run_goes_on_past_a_stations_far_end` (no new test name, so no rule row): a cable through a lone station's own node, both directions, and a station 17 m along a 30 m cable (not tried yet). If that short one fails, stop and report.
- One game run with real clicks (`act.press`), stations placed first: the four single drags; 1-2 then 2-3 as two drags, **joined at one level**; Shift+click 1-2-3 and 3-2-1; Backspace after leg 1, then another way; a drag from a last station back past its platform. One picture.
- Typecheck, gates. Docs: "Drawing cable" in `ui-building.md`. Changelog, one item, draft: "cables join stations you placed first, from either side". No in-game strings.
- About 25 minutes of an agent's time, some 5 of them game checks. No benchmarks.

## Production files
- `trainworld/app/src/map/cableStart.ts#openEnd`
- `trainworld/app/src/map/cableStart.test.ts#*`
- `trainworld/app/src/map/trackSnap.ts#snap`
- `trainworld/sim/src/track/wasm/edit_table_tests.rs#t8668_a_run_goes_on_past_a_stations_far_end`
- `trainworld/docs/ui-building.md`
- `trainworld/changelog/next.json`

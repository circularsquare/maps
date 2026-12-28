# T-8019: why three saves open with a track check banner

**Call made mid-build, 12-28 12:24 (orchestrator, to t8019):** The gap at Boston is closed, but look at your boston-tree.png: gray track strokes lie on top of the orange line on both leads, and a third gray stub runs between them where the single track used to end. Neither belongs there. Compare with an ordinary place where a single track joins a double at the same zoom (18) with a line on it: this merge should look the same, with the line over its rails and no leftover stub. Find why it differs (the draw order or which rows count as covered by a line; whether the old end of the single is still drawn), fix it in the shared rule and not for this case, then one new Boston picture and the checks your change needs. If ordinary merges look like this too on master, change nothing and send a picture of one. Report in 12 lines with Fate.

**Proposal: build the Boston one (a 4 m gap in a line, seen at zoom 17). Close Caracas and Sao Paulo after one look each.**
Read on master with the sim already built (12-28 02:45) and a scratch script that opens the save and runs the page's own `i5Breaks`. The game was not opened.

| Save | Banner | Cause | Does a player see it |
|---|---|---|---|
| Boston day 1287, line 126 (Raritan Valley Line) | "routed rows apart", 2 places, 3.96 m, node 8427 | Found, below | Yes: a step in the line. The 12-25 tour saw it at zoom 17.2 |
| Boston, line 126, after line 94 loses a waypoint | "drawn gap", 2 places, 7.62 px | Most likely the same joint: same line, two places again. Not checked | Same step |
| Caracas day 45, Line 1a (seen 12-17) | "parted rails", 4 places, 2.00 m | Most likely the drawn loop, below. The save now opens with no stop on two-way single track, so nothing is left to set it off | No |
| Sao Paulo day 925 (seen 12-27 04:39) | "parted rails" and "drawn gap" | **Not found.** The sim's rows have no fault. Its one stop on two-way single track (R5 - Airport) has no drawn loop. The line drawing changed after the sighting (a1506ab2f, a7db6bb1e) | Not known |

## Boston: a stored move that nothing draws
- Two one-way single tracks (pieces 7955 and 7953) meet a third single track (7954) at node 8427. The third ends in the middle, the other two about 4 m either side of it in the sim's units. The moves between them are stored and trains take them.
- Where two joined track ends don't meet, the sim draws a short lead between them (`leads_at`, sim/src/track/ends.rs:668). It does so for single track onto wider track and between wider pieces of different counts. **Single onto single is left out**, so the line jumps.
- The load repair (`unmet_joins`, ends.rs:246) also looks only at pieces of two or more tracks.
- How the player got there isn't known. A guess: a double was narrowed to one track between two singles that stayed where they were (R3 keeps placed rails).

**General rule:** every stored move between two ends that don't meet is drawn once, whatever the number of tracks. R9 and I5 already say this, so no rule row changes.

## Drawn loop: a false alarm (Poland, line 19, seen 12-25)
Rydultowy keeps a passing loop that is only drawn, because its real one couldn't be laid (T-7350). The app draws that piece from its middle with the two tracks parted by 2 m each (networkLines.ts:947). The check then expects the line's row 2 m out, and the row is in the middle: 2.00 m. The save has exactly one such stop, at the place the 12-25 report named. The map is right there.

## The change
1. `ends.rs` `leads_at`: single onto single takes the rule that wider pieces have: the lead runs along the piece whose end more tracks reach, the higher piece end on a tie. Single onto wider stays as it is. Rewrite the doc comment as the one rule plus that exception.
2. **The line and its trains take the same ramp as the lead.** Today the track's lead runs straight over 40 m, or half a shorter piece (`lead_into`, wasm/polylines.rs:91). The line and its trains get theirs from `end_ramp` (drawn.rs:33), which asks `old_ramp`: on single track that is a smooth curve over 80 m, so 40 m from the joint they would still be about 2 m beside the track. One function in drawn.rs gives a lead's length, `TAPER_M.min(0.5 * len)`, and both use it; `end_ramp` is always linear and loses its track count. This also evens out wider pieces under 80 m, where the two already differ a little. `old_ramp` stays for stored profiles and old saves.
3. Nothing for the drawn loop. One station in one save is known, and a player never sees the banner.

No track moves and nothing is saved differently.

## What else reads it
```
sim/src/track/wasm/polylines.rs:130    the rails drawn
sim/src/track/wasm/polylines.rs:1024   the lines drawn
sim/src/track/wasm/polylines.rs:1255   where trains stand at stops
sim/src/track/wasm/service.rs:750,862  where trains run
sim/src/track/wasm/snapshot.rs:193     the leads sent to the app
```
All call `leads_at`, so with change 2 the track, the line and the trains agree along the lead. `end_ramp` has one caller, `Rail::off_at` (drawn.rs:210), and only `lead_ends` gives it an end to move to.

Stations and platforms don't move. Trains and stop points within 40 m of such a joint do, onto the drawn lead.

Other joints that gain a lead: any two single tracks with a stored move whose ends lie over 0.5 m apart, for example a narrowed double that kept its place and meets a single, or a single-track crossover onto a single. Singles that share a node with no move between them get none, because `reached` names only ends a train can move between.

## Deletes
Nothing.

## What the player will see
At such a joint the line and its track run together over about 40 m where they jumped sideways. No new text. Changelog: one item, `--area track --fix`, "Fixed a gap in lines where two single tracks merge into one".

Edit time: the same pass over a node's ends, a few more comparisons at single joints. Derived state: none.

## Production files
- `trainworld/sim/src/track/ends.rs#leads_at`
- `trainworld/sim/src/track/drawn.rs#end_ramp#off_at`
- `trainworld/sim/src/track/wasm/polylines.rs#lead_into`
- `trainworld/sim/src/track/wasm/polylines_tests.rs#single_track_with_loops_joins_and_stands_on_its_rails`

## Done when
- `single_track_with_loops_joins_and_stands_on_its_rails` in `wasm/polylines_tests.rs` is extended, not a new test: rows R9 and R37 are full at five tests, and `checks/track-rules.mjs` refuses one more unnamed test. The new part fails on master:
  - two one-way singles 4 m either side of a single, joined, a line through both: the I5 check is empty and two leads are drawn;
  - the line 20 m and 40 m from that joint lies on the drawn lead, and so does a train there;
  - one single meeting one other 2 m aside: one lead. The same two with no move between them: none.
- `agent_cargo.py test --full`: `conns_tests.rs:394,624,652` and `mend_tests.rs:1320` expect no leads at their joints and should still pass. If one doesn't, or a wider piece's figure moves, report it before changing it.
- The orchestrator, once, on 8800: Boston at node 8427 (Raritan Valley Line, the western single-track end) has no banner for line 126, also after line 94 loses a waypoint. Sao Paulo day 925 and Caracas day 45: open each and read the banner. None: close. One left: its Copy text goes in a new task.

## Estimate
40 minutes, **cloud builder** (Rust only, proven by the test). Else Sonnet. After t7302c lands: it changes drawn.rs, wasm/polylines.rs and polylines_tests.rs, three of the four files here.

## Not known
How many saves have this joint. A count over the held saves was stopped by its time limit after 6 of about 40: none of the 6 had a break.

VERDICT: simplest
edit time ok
derived state: none
visible: a sideways step in a line at a single-track merge is gone

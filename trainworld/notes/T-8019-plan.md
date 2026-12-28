# T-8019: why three saves open with a track check banner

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
1. `ends.rs` `leads_at`: single onto single takes the rule that wider pieces have: the lead runs along the piece whose end more tracks reach, the higher piece end on a tie. Single onto wider stays as it is. Rewrite the doc comment as the one rule plus that exception. `Lead`, `lead_into` and `lead_ends` already take any piece.
2. Nothing for the drawn loop. One station in one save is known, and a player never sees the banner.

No track moves and nothing is saved differently.

## What else reads it
```
sim/src/track/wasm/polylines.rs:130    the rails drawn
sim/src/track/wasm/polylines.rs:1024   the lines drawn
sim/src/track/wasm/polylines.rs:1255   where trains stand at stops
sim/src/track/wasm/service.rs:750,862  where trains run
sim/src/track/wasm/snapshot.rs:193     the leads sent to the app
```
All call `leads_at`, so trains follow the line over the lead.

Risk: a pair of singles that share a node and don't meet on purpose. `reached` only names ends a train can move between, so a passing pair with no move gets no lead.

## Deletes
Nothing.

## What the player will see
At such a joint the line and its track run together over about 40 m where they jumped sideways. No new text. Changelog: one item, "Fixed a gap in lines where two single tracks merge into one".

Edit time: the same pass over a node's ends, a few more comparisons at single joints. Derived state: none.

## Production files
- `trainworld/sim/src/track/ends.rs#leads_at`

## Done when
- One test in `wasm/polylines_tests.rs`, beside the other lead cases: two one-way singles 4 m either side of a single, joined, a line through both. The file's I5 check is empty and two leads are drawn. It fails on master.
- `agent_cargo.py test --full`: `conns_tests.rs:394,624,652` and `mend_tests.rs:1320` expect no leads at their joints and should still pass. If one doesn't, report it before changing it.
- The orchestrator, once, on 8800: Boston at node 8427 (Raritan Valley Line, the western single-track end) has no banner for line 126, also after line 94 loses a waypoint. Sao Paulo day 925 and Caracas day 45: open each and read the banner. None: close. One left: its Copy text goes in a new task.

## Estimate
25 minutes, **cloud builder** (Rust only, proven by the test). Else Sonnet. After t7302c lands: it changes drawn.rs, wasm/polylines.rs and polylines_tests.rs (not ends.rs), and the test goes in that last file.

## Not known
How many saves have this joint. A count over the held saves was stopped by its time limit after 6 of about 40: none of the 6 had a break.

VERDICT: simplest
edit time ok
derived state: none
visible: a sideways step in a line at a single-track merge is gone

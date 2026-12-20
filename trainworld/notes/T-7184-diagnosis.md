# T-7184 diagnosis: deleting a long track on a big save (d7184, 2026-12-19)

Save: `asianita-day568.save` (242 lines, 7,884 pieces, 13,679 km), own DEV Vite, `play.mjs` game on 3 cores, a loaded
machine. Page clock: hooks on the clock worker's messages, clicks, long tasks, frame gaps; the worker's DEV `timing`.

## Result: no hang on this save. Every delete showed up in 1-6 s.

| Delete | dry run (question) | click to edit sent | worker apply | edit to new state | state to map | click to map |
|---|---|---|---|---|---|---|
| one 180 km piece (5574, Delete tool), trips final | 0.03 s | under 0.01 s | 0.01 s (+0.1 patch) | 0.9 s | about 0.4 s | 1.4 s |
| one 120 km piece (7977, Delete tool), trips still calculating after a load | 0.04 s | under 0.01 s | n/a | n/a | n/a | 1.1 s |
| 80 pieces, 902 km (picked, Delete key) | 0.6 s | n/a | 0.24 s | 4.2 s | under 1.7 s | about 6 s |
| 80 pieces, 485 km | 0.36 s | under 0.01 s | 0.5 s | 1.75 s | under 0.6 s | 2.9 s |
| 80 pieces, 854 km | 0.32 s | under 0.01 s | 0.22 s | 2.35 s | under 1.6 s | 4.2 s |
| 68 pieces, 761 km | 0.40 s | under 0.01 s | 0.21 s | 1.27 s | under 1.2 s | 2.7 s |

- The track leaves the screen at the click (`leaveAtConfirm`); the columns are the world catching up ("state to map"
  is an upper bound: the probe polled). Calculating trips after the 761 km delete took 144 s, the map responsive
  throughout (no frame gap over 300 ms, queries answered in ms).
- Once (902 km run) the click on "Delete track" landed 11.5 s after the question showed, with no long task logged (the
  frame-gap hook was not on yet): likely the harness on a starved machine, a page stall not ruled out.

## Where the time goes

The largest step after the click is the clock worker building the state after the edit, and inside that the network
buffers: `buffers` 0.7-1.5 s per state, mostly `lines.slots` (0.36-1.08 s): `ribbonSlots` in `app/src/map/networkLines.ts`,
the line ribbons redrawn for every line that crosses the removed stretch. Next come the dry run and the apply in the sim
(`removal_report` / `pick_removal_report` and `delete_parts` / `delete_pick` in `sim/src/track/wasm/links.rs`, 0.2-0.6 s
each), then the page taking the state (long tasks of 0.1-0.3 s). The quadratic loops the plan named
(`whole_remove_targets`, `unlink_ops`, `post_split_removal_ops`) don't show at 80 pieces: the whole apply is 0.2-0.5 s.
The two whole-save edits (dry run plus edit) together take under 1.1 s.

## Invariant

A delete's wait grows with what it removes and the lines it touches, never with the size of the save; nothing after the
click waits on calculating trips.

## Simplest fix, estimate

- Nothing in the delete path holds a delete for minutes on this save, so there is no fix to make here yet. The cause of
  the report (1797675733-1040af0b: 8 GB, Chrome 120, beta 12-15) is still unknown. Next step: that player's save or
  diagnostics (jasoncwx, `asianita-day633.save`), and the same probe on it: about 30 min of one agent.
- Optional speedup, separate from the hang: rebuild only the ribbons of lines whose rows changed (`ribbonSlots` already
  takes `cache.slots`). That would take about 0.4-1 s off a 3-6 s long delete, about 15-25%. About 45-60 min.

## Side findings (not causes; legacy stations kept at the v0.5 question)

- Deleting a piece a line ran over logged `line.path-edge-missing line 111: pieces 5574` (also line 202 / 7977); a long
  chain raised a red "I5 drawn gap" banner and "T-4214 check: the patched rows differ from the state's: nodes 9377".

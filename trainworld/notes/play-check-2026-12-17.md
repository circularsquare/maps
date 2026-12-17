# Play check, 2026-12-17 (bplay, master, `?patch=check`, 3 cores)

No code edits. Departures read through `window.trainsworld.bridge.getTimetable` (weekday, saturday, sunday; count and hash of every
departure and end time), money from `moneyState.cash` and `world.money` (blueprintCost, builtValue), stops from `world.save.lines`.
Scripts: artifacts/trainworld/scratch/bplay/ (base.js, undo.js, redo.js).

## NYC (T-007-real-nyc.save, legacy prompt answered "Keep legacy")
No line groups exist in this save, so the stop drops went through the line panel's Edit stops (same `dropStop` op the group panel sends).
Edited line 42 (Hempstead Branch); other lines 43 and 0.
1. Station on edge 52 (line 1's track): blueprint cost 0 -> $300M, cash unchanged (paid at construct). Departures of lines 42, 43, 0 unchanged.
2. End stop dropped (13 -> 12 stops), middle stop dropped (-> 11): blueprint $300M -> $380.2M, line 42 goes "planned" (0 departures) until built.
3. Undo x3 then redo x3: stops, blueprint cost, builtValue, station count and the departure hashes of lines 42, 43, 0 (all three day kinds)
   came back identical at every step (undo 1 = after first drop, undo 2 = after station, undo 3 = untouched start; redo mirrors).
   Each undo/redo took 20-29 s (with `?patch=check`; the worker log shows buffers ~9 s, post ~11 s, state 2 s).
4. Track piece drawn (edge 1718, +1.8 km) and deleted ("Removed 1.8 km"): edges 1718 -> 1719 -> 1718.
Side finding: on leaving Edit stops (Escape) the $80.2M of line 42's replanned pieces was built and paid (cash 6000 -> 5919.77) with no
Construct press; line 42 went from planned to running (112 departures). Probably by design (end stop change builds its turnback), not checked.
Page errors: `T-4149 check: the kept run samples of lines 42, 42 differ from the model's` (at the end-stop drop); `ERR_CACHE_READ_FAILURE` (basemap noise).

## North America (artifacts/trainworld/scratch/cityload/na640.save, her 12-14 report save; 221 lines, 2810 stations)
Edited line 7 (G, group 2 with H, line 8); other lines 8 and 0. Drops through the real group panel.
1. Five station presses on line 7's edges: 4 stations placed ($75M each, blueprint $0 -> $405M), the edits queued 48-69 s behind the worker.
2. First group-panel drop was an END stop (458): it auto-built (cash 39471.83 -> 39451.78, edges 7967 -> 7970) and CLEARED undo history
   (canUndo false). Then 1 more station (+$75M), and two middle drops (414, then 452), 3 edits in history.
3. Undo x3 / redo x3: stops, blueprint, station count, departures of lines 7, 8, 0 (three day kinds, including weekend differences) identical
   to the forward snapshots at every step, except one: after redo 3 line 7's `lineStats.rows` hash (899066332) differs from the one taken after the
   forward third drop (597550185, equal to the one after the second drop although stops 14 -> 13). Departures match, so the forward snapshot
   was probably stale; not settled. Each undo/redo 45-90 s.
4. Track piece (edge 7970, +$165.0M) drawn and deleted: edges 7970 -> 7971 -> 7970, blueprint back to $480M.
Page errors on this save: `T-6673 check: crowding N` x184 at load (line ids 0-212); `T-6077 check: line slots kept for an edit differ from a
whole pass: lines 8, 10, 11, 21, 134` (at load, later `lines 11, 21, 134`); `T-1029 check: the network built from the cache differs from a full
build in lines.seg, ...` (load and after each edit); `T-4149 check: ... lines 7`; `T-3896: the phase tables laid out by line are 195613 phases
against the 196237 counted: read whole`. About 229 in all by the end.

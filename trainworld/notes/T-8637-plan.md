# T-8637 plan: a new line on high-speed track gets high-speed trains

Planned January 1 by the big-saves planner as part A of notes/T-8294-plan.md, which has the cause and the tests; checked in notes/T-8637-check.md (bug confirmed by reading). This file is the version to build.

- **A player sees:** Lines tab, New line, two stops clicked on high-speed track: an ordinary train line. The third stop makes it high-speed. The type is always one click late.
- **Rule** (T-1899, docs/ui-building.md): more than half the route's km on high-speed track gives high-speed trains, read from the route the click just made.
- **Change:** one function in `wasm/runrows.rs`, `line_fast_share(id)`: 0 unless the line exists, runs on rail (no bus, no ferry) and isn't broken; else the stretch the train runs, summed over `net.line_path` and `net.back_path`: for each run `r`, its path with `net.line_windows(id, r, path)`, `b - a`, and `entry_len` only where there is no window; the high-speed part over the total. (A piece a train only turns on counts for the stretch it covers, as the old `hsrShare` did; `entry_len` alone counted the whole piece, which could turn a short ordinary line high-speed.) No test for a line that runs once or mirrors: `back_path` already answers none for the first, and a mirrored way back keeps the same share. `hsrShare` in `app/src/workers/clockEdits.ts` goes; `withAutoFast` and `addLine` call the new function.
- **Known beside it, not part of this unless it is one line:** undoing stop 2 leaves `newLine.type` (lineTool.ts) as it was, so the next click takes the type for the player's own pick. Say in the report what it would take.
- **Tests first:** a line with stops set by `set_stops`, answered and not settled: 1 on high-speed track, 0 on ordinary, a bundle with one ordinary track, mirrored and one-way lines, and a turn past the last stop onto a long piece of the other kind; the same after settling. With one ordinary track of two the share is (2400 - 58) / 4800: the two automatic crossovers, 58 m each, are ordinary track. If the first fails to fail on master, stop and report.
- **Game look:** two stops on high-speed track, the line's type after the second click; then set it to ordinary trains by hand and add a stop: it stays ordinary.
- **Old saves:** nothing changes on opening; only a stop click asks.
- **Changelog:** "fixed new lines on high-speed track starting out as ordinary train lines". Strings: none.

## Production files
- trainworld/sim/src/track/wasm/runrows.rs: small
- trainworld/app/src/workers/clockEdits.ts: small

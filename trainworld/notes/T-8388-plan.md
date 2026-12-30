# T-8388: a line with fewer than two stops isn't running

Written by reading master at 6ee14cec5. No build, test or game run.

**Hers (12-28 and 12-29):** "yeah i guess if we remove all the stops it should be as if we just created a new line"

Worth doing: yes, one condition plus a small cleanup.
**Can a player reach it on master: yes, in both stops modes.** Open a running line, Edit stops, click its stops away until one is left. Until the train work of that edit is done, the line still reads as running. The red line is a developer message in the browser console; the player only sees the line's old numbers for that moment.
**The rule afterwards:** a rail line with fewer than two stops has no service for any reader, at once. A line with no stops left keeps nothing of its old route.

## Claims checked
- `invariants.ts` `line` is right: it reports a line marked running with under two stops. Don't touch the check.
- `net/validate.rs` `check_route_with` calls a line with 0 or 1 stops and no path valid, so it isn't "broken". That stays: it is a planned line, not a broken one.
- `wasm/service.rs` `TrackWorld::svc_any` hides the old service of a broken line while work is owed (T-7210), but not of this one. That is the whole error. After the work is done `service/build.rs` `rail_line` already gives no service, so only the wait is wrong.
- `svc_any`'s other readers (`line_run_rates`, `load_changes`, `line_trains_now`, `line_tph_now`, `svc_geom`) want the same answer: no costs, no trains drawn. `svc_live` is already right while owed.
- Nothing refuses the removal (R35), and nothing here may.
- What an emptied line keeps today that a new one lacks: its waypoints (`circuit.rs` `place`: "they wait until the run gets stops") and `one_way`, so its next loop would run one way. Its mode is T-8203's job (her same words), not this one's. Name, color, trains and stops mode stay.

## Steps
1. `svc_any`: also none where the line is no bus or ferry line and `line_stops(l)` has fewer than two. Say so in its comment and in `movedPaths`' ("except a broken line").
2. `ring.rs` `LineData::drop_stops`: when it takes the last stop off (neither run has one left, and one had), `circuit` is the default one and `one_way` is false. Every way of taking the last stop off goes through it (row, marker, platform, deleted station). Undo brings all of it back, as the edit stores the whole line.
3. Extend `t7210_broken_line_reads_no_service_while_owed` (R35 already names it): take stops off to one, then none, normal and exact. Straight after each click `lines_info` says ok 0, running 0, broken 0, and the row is the same after `settle_owed`. Then a line with a waypoint and `one_way` set, emptied: neither is left; one undo brings both back.

Deleted: nothing. Production about +6 lines. Saves don't change. No cost to edits.
**Must stay the same:** broken lines, and running lines while work is owed (the same test's controls); bus and ferry lines, which may have no stops; waypoints with one stop left (`wasm/vias_tests.rs`).
**Docs:** R35's row gains "a line with no stops left keeps no waypoints".
**Does a player notice:** barely. Changelog (track), draft: "A line with all its stops removed no longer keeps its old waypoints". No strings.
**Time:** 35 minutes, Astra. **Waits for:** nothing.
**Shared files:** `ring.rs` with T-7911 landing 6 (another function), otherwise no code with T-7193, T-8370, T-8250 or T-8362; `docs/track-rules.md` with the first three (other rows). Separate from T-8389: another cause.
**Done:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t7210`, then `... test --full`; `npm run check --prefix trainworld/app`. One game run: the clicks above in Exact, no `line.empty-run` in the console.

## After the check (this wins over the steps)
From `T-8388-check.md` (pass with fixes):
- `drop_stops` (`ring.rs`): an emptied line is reset in both branches, also where a loop is emptied in one go (the early return). `only` and `xo_drops` go too, since a new line has neither.
- `svc_any` asks `!self.net.is_bus(l)` with fewer than two stops, so ferries whose port is deleted and cable cars are covered as well.
- R35 in `docs/track-rules.md`: add "a line with no stops left keeps no waypoints", joined with a semicolon (30 words at most).
- Build the WASM before the game run. If cores don't come within ten minutes, leave it and the run under Left.

## Production files
- `trainworld/sim/src/track/wasm/service.rs#svc_any`
- `trainworld/sim/src/track/ring.rs#drop_stops`
- `trainworld/sim/src/track/wasm/exact_tests.rs#t7210_broken_line_reads_no_service_while_owed`
- `trainworld/app/src/workers/clockPatchLines.ts#movedPaths` (comment)
- `trainworld/docs/track-rules.md`
- `trainworld/changelog/next.json`

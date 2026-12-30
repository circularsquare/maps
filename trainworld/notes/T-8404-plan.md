# T-8404: what a stop hover pays for sorting passing tracks

Read only, from `.tw-trees/stack100` (T-7193) and its count `artifacts/trainworld/edit-work/stack100-big-2026-12-30T06-01-39.json`. Nothing built or run. Paths are under `trainworld/sim/src/track/`. M = million WASM instructions.

## Short answer

**Not worth a task of its own.** The 155 M is about 19 ms of a 260 ms hover (8,000 M a second on a free core, notes/T-7777-plan.md). Nobody feels it.
About 40 M of it is the same small answer worked out again and again, and a few lines remove it with the same results. Do that in T-8399's tree, which edits the same file. Then close this with its goal changed: the hover stays about 110 M (+6%, 14 ms) above T-7193's start.

## Where the 155 M goes (busy-stop-hover, player-big)

| Part | M | What it is |
|---|---|---|
| One route search | 86 | one line is asked to change track, the search says no, nothing moves |
| Train type | 44 | `rank` in `outer_plat_ops` calls `line_type`, which reads every stop of the line, up to three times per line, station and direction |
| Gathering | 26 | which lines are there and where they run; 6.5 of it goes once through every stored way back in the network |

The split is by function name, so good to a few M. `busy-waypoint-hover`, `busy-waypoint` and `next-stop-rows` pay the same 149 to 156 M. On the typical save no step gains more than 2.6 M.

**The search is always for the same line, and not for the hovered one.** Its trip set-up costs exactly 476,776 instructions in all four steps, though two change a stop and two a waypoint. It is refused in each: `only_tracks_differ` runs and no second edit follows. Review 1 of T-7193 named this cost ("the failed search is repeated on every edit and preview").

## Which stations a hover sorts, and which can't have changed

It sorts every built passing station on both ways of the hovered line, because the line's stops or route changed.
- **Stop hover:** none can be ruled out by place. One stop fewer changes the line's stops per km, which counts at all of them. In practice the order changes only where that crosses the 10% band.
- **Waypoint hover:** the stops are the same, so the order changes only if the way got longer or shorter. The line's own track can still change at any of them.

So the stations to skip are known only after ranking them, and ranking is the cheap part once the type is fixed. What could be skipped is the refused search.

## Change (same results)

`passing.rs#outer_plat_ops`:
1. `rates` keeps, per line, its stops per km and whether it is a Fast train. Both are worked out once, where the rate is today. `rank` reads them and no longer calls `line_type`.
2. Work out `class` (ends here, stops here) once per user when `users` is built, instead of in each of the four passes.

It lives for one call: nothing kept between edits. About 8 lines changed, none added on balance.

## Looked at and not proposed

- **Ask an untouched line only where the edit changed the order.** Saves the 86 M (11 ms). It needs the hovered line's old stops, way and rate, and a second ranking with them: 25 to 30 lines. Results differ too: a line that was refused, or left inside when another line was deleted, would no longer be tried by later edits.
- **Remember refused lines.** A memory to keep in step with every edit; ruled out for T-7193 already.
- **Skip the sort in hovers.** Breaks R36: the preview would show another platform than the click gives.
- **Search only the line's own pieces.** The refusal depends on what the full search prefers, so answers could change.

**When to look again:** the cost is one search for each refused line on the hovered line's way, about 10 ms each. Player-big has one on its busiest line. Ten on one line would be 0.1 s. While in the tree, count once, in a throwaway test, the lines `move_stops` tries and refuses on the big save with all passing stations given, and the most on one line's way. Report the two numbers and take the count out. Above 5 on one line, open a task for the first item above.

## Tests

No new test: results are the same. These must pass unchanged: `t7193_slower_line_takes_the_passing_track` (it has the Fast train case), `t7193_which_stops_move_at_passing_stations`, `t7193_passing_stations_on_separate_one_way_legs`, `t4858_shared_stop_at_passing_station_separates_local_to_outer`, `t7403_locals_use_passing_tracks_built_later`.

## What a player sees

Nothing. No changelog item, no docs change.

## Budget row: Trip figures, sim, with a speedup's count

T-8399's `agent_cargo.py test --full` covers both. Then `node trainworld/checks/edit-work.mjs <tree> --saves typical`, then `--saves big`. Expected on big: `busy-stop-hover` about 40 M less than master with T-7193 in it, the three other busy steps the same, nothing more anywhere. Under 30 M: say so, the split above is wrong.

## Production files
- trainworld/sim/src/track/passing.rs

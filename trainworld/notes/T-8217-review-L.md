**T-8217: no fault found in the cap that needs a code fix.** I only read the code and ran nothing. One landing check is still open, and the PlatformTwice refusal is older than this task. The model is simple enough: one local stop position, nothing stored. Removing the unbuilt-track exception made it simpler and correct.

All code paths below are under `.tw-trees/t8217/trainworld/sim/src/track/`.

## 1. Can the cap pick a clearly worse place?
**I found no concrete case, but the code doesn't promise "about a minute".**
- **When the count starts:** only on a trip with a positive estimate that keeps the return run and has no past step (`wasm/vias.rs:404-410`). Both earlier faults are closed:
  - Places with a zero estimate sort first and never start the count.
  - A shunt past an unbuilt station never starts it.
- **What limits the loss:** the search limit of the round it is in (`:378`, `:387`).
  - Under 60 s in the first round.
  - Up to about 540 s in the second.
  - After that, up to twice the least time with Auto-build crossovers on, and no limit with it off.
- **Why it should stay small:** I worked through long lines with a one-way branch, a bypass, and few turning places. The extra running came out nearly equal for every place near the branch, which fits the plan's 47 to 62 s.
- **Ties:** an equally quick place more than 15 later can now lose, so "run 0 wins ties" holds only among the places searched. The trip time is the same.

**Still open before landing:** the comparison on three other lines of the big save (each within 1%). `scratch/t8217/compare.patch` sets it up for lines 35, 89 and 226, but I found no result. It prints `cutoff true` or `cutoff false`; a line that never prints `cutoff true` proves nothing about the cap and needs a farther waypoint.

## 2. Can it refuse a click that worked?
**Not in the search itself.** The cap starts only after a usable trip is found, so it can't turn "found" into "none". The wrong-way refusal (`:275-278`) and the new-crossover search (`:478-497`) are unaffected.

One theoretical gap is in building the chosen place:
- **A line with a route** tries up to 8 places (`wasm/stop_places.rs:568-579`), so a failed first place is normally covered.
- **A line without a route** tries only one (`more` is false, `vias.rs:82`). If the cap picks a different place there and that one can't be built, there is no second try. I found no layout that does this.

## 3. Hover, click and retries
**They agree.**
- The hover runs `add_line_via` itself as a dry run (`wasm/click_path.rs:41-43`).
- The order depends only on the estimates and the list, and a paused hover replays the same steps.
- Retries go through the same loop with the failed places left out, and the count starts afresh.
- A waypoint dropped beside a stop or waypoint tries a single hop, so the cap matters only if that hop already holds more than 15 waypoints.

## 4. Exact mode
- **Loops with no estimates:** every place is searched, as on master (`net/cycle.rs:175-186`). The new loop test runs real clicks on both laps with the cap on and off.
- **Open Exact lines, and loops that already reverse partway:** these have estimates, so they are capped like any other line.

## 5. A player with a planned line
- **Planned track alone is not a past step**, so the cap works on a planned line as on a built one. A far click gets faster, and the waypoint may sit a few rows away from where master puts it.
- **If every trip shunts past an unbuilt station**, all places are searched. That click is as slow as today, with the same answer.
- **If only the early trips do**, the search continues to a clean one. This is the case the last review asked to fix.

## 6. PlatformTwice in Exact mode
**It is on master and not caused by the cap. Players can probably reach it, but only on a line that has already stopped for lack of a route.** This comes from reading the code, so one run should confirm it.

**Why the test line hits it:**
1. Its stops zigzag on single track, so trains reach the same platform from the same side on both runs.
2. `set_stops` finds a route but rejects it, because each platform would be used twice (`wasm/platforms.rs:1197-1201`, `:613-615`).
3. The fallback checks the stops before they have platforms, sees no repeat, and saves the line without a route. It still reports success (`:959-967`).
4. The waypoint click finds a route and fills in the platforms. It then compares them with a stored line that has none, and refuses (`wasm/vias.rs:107-108`, `wasm/crossovers.rs:287-296`, `runs.rs:477-516`).

**A running Exact line** should not hit this in the ordinary case. Its platforms are already fixed and counted, and a waypoint changes neither them nor the stops.

**Likely player's path:**
1. On an Exact line, click a single-track station from zoomed out. Between two stops this adds a stop each way (`wasm/stop_places.rs:309-312`).
2. The station is on a branch where trains arrive from the same side both ways, and the track continues past it. A station at the very end of its track is exempt.
3. If no other place has a route, including as a new end, the stop goes in and the line stops running.
4. The player then clicks a waypoint.

**What they see:** nothing is added, and the message is "This line already stops at this platform." That is confusing, because they clicked track, not a platform.

**Suggested separate task:** when the stop edit is rejected for a repeated platform, say so then, instead of saving a stopped line that later refuses waypoints with that message.

## Small notes, not blocking
- `docs/track-rules.md`, row R53: the diff drops `waypoint_row_insertion` from the test list. That test still exists (`wasm/vias_tests.rs:477`) and covers the row's second half, a waypoint added from a waypoint row. Put the name back if the row has room.
- By the same reading, the line in `t8217_unbuilt_spur_keeps_searching_after_a_shunt` has no stored route. It is a sound test of the search, but it doesn't cover a full click on a planned line.

VERDICT: PASS

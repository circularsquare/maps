# T-8292, the rest: moving a stop at a passing station looks no further than it can use

Opening an old save, and edits after that, try stops on other platforms (`move_stops`, `passing.rs`). Each try searched the whole network for the line's cheapest trip, then refused it unless `same_way` held: the same stations, each run within 100 m.
On game-day-324 refused tries took the memory from 469 to 1,109 MB for good. Counts: `notes/T-8292.md`, part 2. polska's line 29 stays as it is.

**The rule.** One search, as before, that looks no further than twice the stored trip's cost (`move_limit`, through `CycleInput::route_under`).
- `same_way` bounds lengths and not times, so 2 is a margin, not a proof. The most seen over the stored cost is 0.3%, in 135 accepted trips. The rest is room for more turns and slower approaches.
- The cost goes through `RouteCost::search_limit`: a stored trip that waits on blueprint gives no limit. A trip found over blueprint under a limit doesn't count (`may_hide`), since a slower one over built track goes before it. So a running line isn't moved onto track it must wait for.
- No stored trip to compare with (a line with no way): no limit, as before. Stopped lines don't get here (`pace`).

**Where the limit is reached** the answer is "none" and the stop stays. `route_under` has two searches without the limit, and this path reaches neither:
- The strict search of a handed lap is for exact lines. Their stops are all pinned, so `move_stops` gives up before searching.
- The proof for Auto end lists (`route_cycle_listed`) runs only where the limit cut the search with the lists short and it found nothing. With `hold` on, the lists are cleared. With `hold` off, they are the stored ones, which always hold the stop's own platform (`RunStop::put`, `light`), so the stored trip answers that search.
If an odd line did reach one, it would cost memory and not change the answer.

**Proof.** Any save with other bytes stops the work.
- Every held save converted with master's WASM and the tree's: the same bytes.
- game-day-324's peak: 1,109 MB before, under 608 after (476 in the probe).
- `passing_platform_over_a_slower_approach` gets a third case: an accepted move is found, a far trip isn't looked for.
- `edit-work.mjs` on typical. The full Rust tests are the landing's.

Docs and changelog: none.

## Production files
- trainworld/sim/src/track/passing.rs

**T-7193 review: five fixes. The two-round sort, the undo inverse and the 10% band read right. I only read the code; nothing was built or run.** Paths are under `.tw-trees/t7193/trainworld/sim/src/track/`.

## Fixes, worst first

**1. Opening an older save moves a Terminal's platforms.**
- **Where:** `wasm/saves.rs:385-394`, `save/migrate_runs.rs:34,47`, `passing.rs:248,278`.
- **Cause:** the new sort runs before `light_old_ends`. In a save below level 131, a normal line's automatic end at a Terminal still has `lit == 0`, so the `s.lit == 0` guard doesn't protect it. The sort moves the end to the passing track. `light_old_ends` then builds the end's platform pair from the moved place.
- **Player's network:** a line ends at a Terminal with passing tracks, and either is alone there or shares it with a through line. After opening, its trains turn on a different pair. Saves at levels 110-130 did not get this step before.
- **Fix:** run the sort after `light_old_ends`. It then also runs after `build_old_returns`, so check whether the implicit-return branch in `only_tracks_differ` (`passing.rs:96-104`) is still needed.

**2. One station that can't be sorted stops the line being sorted anywhere.**
- **Where:** `passing.rs:287-292`.
- **Cause:** all of a line's moves in a round go into one route, and `aimed.iter().all(...)` drops the whole result if one stop misses its platform. Waypoints name their own track (`vias.rs:96-98`), so one on the inner track makes the passing platform unreachable there.
- **Player's network:** a local stops at 10 passing stations and has one waypoint on the inner track beside one of them. It stays in the express's way at all 10, on load and after every edit. An express blocked at one station also keeps the slower lines in at its others.
- **Cost:** the failed search is repeated on every edit and preview that touches those stations.
- **Fix:** drop the stops that missed and keep the rest. The second round already reads where the fastest line really stands.

**3. Lines at a station only on their way back are not seen.**
- **Where:** `passing.rs:211` uses `rail_lines_at` (`:427`), which reads `lines_on_edge`. That is built from the way out only (`net/derive.rs:692`). `passing_stations_touched` does collect stations from the way back (`:158`), and then nothing is sorted there.
- **Player's network:** two separate one-way tracks, each with its own passing stations.
  - If the express and local were both drawn eastward, the westbound stations are never sorted.
  - If they were drawn in opposite directions, the eastbound station sees only the express, treats it as alone and moves it onto the passing track. That is the reverse of R117.
- **Fix:** count both ways, with one scan for all touched stations. `rail_lines_at_both_ways` per station would scan every line each time.

**4. Where every line ends, all but the fastest are put on one platform.**
- **Where:** `passing.rs:229-251`.
- **Cause:** lines ending at the station are still ranked among themselves by stops per km, although nothing overtakes there.
- **Player's network:** four lines with different stop spacing end at a station with passing tracks and no Terminal. The router spreads them two and two. Any edit to one of them now makes it one and three, and three lines turning back on one platform lose trains per hour. Old saves get the same on load.
- **Fix:** skip a way where every user ends there.

**5. Blueprint and cosmetic edits can move running trains.**
- **Where:** `world/reroute.rs:278-281`, `passing.rs:153`. `t.edges` includes built pieces that a blueprint edit touches. A rename or recolour is a plain `Op::Line` (`wasm/lines.rs:241-245`), so that line counts as edited.
- **Player's network:** delete the local, which leaves the express alone on the inner track. Then recolour the express, or draw a blueprint branch off the piece its station stands on. The express's trains switch to the passing track. This breaks R33, and R32 where the moved line wasn't the one edited.
- **Fix:** sort only for built track or stations that changed, and for running lines whose stops or route changed.

## Must run before landing

- **Work per edit:** not counted, and the plan said to count it first. An edit to one of 500 lines on a trunk walks, at every passing station on it:
  - the built check and `line_run_m` for each line there, once per line;
  - each line's whole route in `through_places`, whose `seen` list is searched per arrival, so it grows with the square of the lines running through.

  Previews do the same. Run `edit-work.mjs` on both saves.
- **Riders on load:** they will shift. The plan found the fastest and a slower line sharing a platform at 1,059 of 2,038 ways. The load card has no row for a moved platform; it lists only stopped lines, lost trains and longer routes. `undo_worse` checks only broken lines and pins, so lost trains don't undo a move. Get the trip-figure diff and the count of lines moved on the held saves.

## Checked, no fault found

- **Hand-picked platforms:** pins and platform lists don't move, except the case in fix 1.
- **Longer ways:** a move keeps the same pieces in the same directions.
- **Undo and redo:** the moves are folded into the stored inverse, and the test compares line data exactly.
- **Two lines with the same stops:** neither moves.
- **The 10% band:** no flipping without a real change in stops per km. With three lines, one added stop on A can move B, which follows from the rule.
- **Construct and unbuilt lines:** newly running lines are sorted, and unbuilt ones neither rank nor move.
- **Lines with no trains, or paused:** they still rank as running, so a paused express keeps the inner track. That is harmless.
- **Buses and ferries** are left out. Off-street trams follow the same rule.
- **`Op::Outer`:** `Op` is held only in memory, so no save contains it. T-8334's tree still has the enum entry and its uses, so they must go in the rebase. The compiler will catch any left.
- **Save level:** 59 + 73 files = 132, which is right today. If another level file lands first, `LOCALS_OUT_LEVEL` must go up too, and the assert won't catch that.

## Tests

The new test covers both drawing orders, undo and redo, a pin, equal lines, load and Construct. Missing:
- a level 130 save with a Terminal end at a passing station (fix 1);
- a local with several passing stations and a waypoint on one inner track (fix 2);
- a pair of one-way tracks, with lines drawn the same way and opposite ways (fix 3);
- four lines ending at one station (fix 4);
- delete the local, then recolour the express or draw a blueprint branch (fix 5);
- a line that is fastest at one station and slower at the next, which is the reason for the two rounds;
- three speeds, and lines just inside and just outside 10%;
- a stop with a platform list;
- a preview compared with its edit (R36).

VERDICT: FIX 5

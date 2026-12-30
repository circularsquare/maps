Read from code only, nothing run. My rules here allow only Read and Grep, so I did not use `git show`. I read this diff, the s3 diff and master's copies of the files around them. Line numbers are the branch's, counted from the diff.

The three old faults are mended for the ordinary cases. Four smaller ones remain, 1 to 3 at drawn stations.

**Faults**
1. **The line check closes a balloon loop on the wrong join.** `net/validate.rs:746, 785`.
   - Only `Circle` is checked lap by lap. A balloon with two laps is checked as out + back in one. The router (`route_lap`), `runs_gap` and `for_each_past_step` close each lap of any loop on itself.
   - At a built first stop both give the same answer. At a drawn one, the check tests a join no train runs and skips the real one.
   - **Player:** a planned balloon loop can get a route and then show "no route". Narrow.
   - **Fix:** ask `closed`, not `circle`. The `circle` variable then goes too.
2. **A drawn first stop between built and unbuilt track.** `stubturn.rs:654`.
   - `ways_out` asks whether the entry the train leaves on is built. `at_station`, used at the close, asks about the entry it arrives on.
   - Arriving on built and leaving on unbuilt both-ways track, a circle that comes round as `Over` has only an `Own` start. The router drops it, while `lap_holds` accepts it.
   - **Player:** no route for a new circle from a station drawn on the end node of built track. Rare: most stations stand inside one piece.
   - **Fix:** one start where `station_built(n)`, else all of `ways_on`. The close already refuses the wrong ones.
3. **A planned line can get a route that fails once built.** `at_station` never asks the view, so a drawn stop resets nothing even under `View::Planned`.
   - Example: trains turn at E, run against the way, onto both-ways track, straight past crossover X1, through drawn stop S, then over X2. This holds as `Owes` through S. Once S is built, `Owes` is refused there.
   - The "last choice" mark misses it. X1's own walk offers the first steps unmarked, and the step through S is an ordinary move. The old check didn't look at stations, so this case is new.
   - **Player:** with S's platform picked on that track, the line runs in blueprint, then stops after Construct is paid. With no platform picked, the reroute should take X1.
   - **Fix:** count a step through a drawn station as `Owes` as last choice, in `train_steps` and `cycle_past` alike. `the_router_and_the_line_check_agree` should also construct P and check again.
4. **The no-way proofs count a platform reached as `Owes`.** `cut_off.rs:108`, `opposed.rs:69`. The reach tool and `hop_way` now refuse it.
   - `broken_hop` only errs towards "may be", which costs a longer search. `set_out` goes on from a platform trains can't use.
   - **Player:** the hint about tracks meeting head-on can name a later hop, or not appear.
   - **Fix:** the reach tool's condition in both places.

**1. One rule?** Yes for router and check, apart from 1 and 2: start and close are the same pair. `Own`, `Over`, `Crossed` and `Owes` each close as themselves. Reach tool: its two starts are enough. Track run as `Owes` short of a station, or to a bare end, still shows a distance; no built platform does. I'd accept that.

**2. Save step:** the order is right, and `join_cut_singles` still runs first. It runs once, and pasted old clips get it too.
- A line that passes the check is never touched. A refused one always gets a try, on existing track only. A refused way out is handled here, a refused way back already by the load's own fill.
- Cost: one check per rail line, plus one search per broken line. Fine, but it posts no progress per line.
- **To decide:** it reroutes every stopped rail line, whatever stopped it. One the player left stopped can start again by a long way round, and the update card won't say so, as it lists only lines that ran. An edit nearby does the same today, so I'd keep it, knowingly.
- 132 is right only if no other level lands first. Check at landing.

**3. Edit cost:** four starts happen only at a stop drawn on built both-ways track. A built stop has one, so filtering starts won't bring the 3.7 to 7.5% down. That comes from four states per both-ways entry.
- **Cheap and exact:** `Over` can do all `Crossed` can, and `Own` all `Owes` can. In `search`'s `push`, drop a `Crossed` or `Owes` label where the same state as `Over` or `Own` is there at no more cost. Skip this for searches that started as `Crossed` or `Owes`. At most two states then usually stay. `reach.rs` already relies on this.

**4. What could go:** about 10 lines of code: the `entry_built` half of `ways_out` (fault 2), `circle` (fault 1), and the early exit written twice in `ways_hold` and `lap_holds`. `lap_holds` could take an iterator, so an open line's check stops copying both runs. The rest of the growth is tests. The agreement test builds 96 scenes; half the both-ways sets would do.

**5. Changed setups**
- `gap_tests.rs:389`: right. At 2800 the branch is now passed, so the crossover has to be over 450 m out to test the break.
- `mend_tests.rs:1552`: a fair control, but it hides a changed result. A save at levels 117 to 131 with that cut line now opens with it rerouted, where it stayed stopped before. List it in the report, and assert it.

**6. Stops and waypoints:** alike where they should be. A waypoint never resets the run, nor does a drawn stop; a built stop does. That last difference is fault 3.

VERDICT: FIX 4

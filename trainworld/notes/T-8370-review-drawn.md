I read the diff and tree `.tw-trees/t8370c`, which now holds this commit, and ran nothing. There are two faults. Paths are under `trainworld/sim/src/track/`.

**Fault 1: a new both-ways loop can pick the wrong kind of lap.**
- `trips` (`net/cycle.rs:500`) now puts the other lap's stops in `runs[1]`. `route_lap` (1622-1623) prices each lap with `real_cost_s` (474-477), which adds dwells over both runs.
- The circle gets (n0-1)+(n1-1) dwells and the balloon (n0-2)+(n1-2). The circle is now charged two dwells more than the balloon, where the rule (1607, and `LapMode::Either` at 510) says one.
- **When:** a both-ways loop whose kind isn't set yet, such as a line just closed into a loop. No drawn station is needed.
- **Player sees:** if the balloon is slower by up to one dwell, the line turns back at its first stop instead of running round. `settle_runs` stores that kind, and lap 1 follows it.
- **Fix:** in `real_cost_s`, count only `runs[0]` when `one_way`. The other caller (`wasm/route_search.rs:42`) passes the whole line, where a one-way loop's `runs[1]` is empty anyway.

**Fault 2: the search and the line check use different stops when a stop has a stand-in.**
- An Auto stop may be made at `node` or at `serves` (`runs.rs:100-118`), but `CycleRuns.runs` and `stop_nodes_of` hold only `node`. `settle_auto` (`runs.rs:1086`, `1102`) then moves `node` to where the train stopped.
- **When:** a stop stored at stand-in X for station S, S drawn on built track, and the new route stopping at S. This is rare.
- The search doesn't start the run anew at S, so a train may stop there owing a crossover (`cycle.rs:1169` doesn't ask) and run on. The check then has S in its list and refuses the path. `broken_hop` and `set_out` do refuse that arrival, so the proofs disagree with the search too.
- It also works the other way: a good route through S that needs the fresh start is never found. At the first stop, the close at `cycle.rs:1277` fails.
- **Player sees:** a click refused, or a line that can't run, though a way exists. The test assertion at 1291 misses it because it uses the search's own list.
- **Fix:** the search has to know which station the train stopped at. Adding `serves` to both lists isn't enough, because settling drops X from the check's list.

**Your five points**
1. **Same stops:** apart from fault 2, they agree for stops added or removed, laps, and a way back that skips the station. Both sides use both runs, and old paths are judged with the list passed in, then searched again. The cut-off hover has no list, but `arrive` adds the fresh start at every line stop. One gap, not counted: a shunt running past a drawn stop that only the other run makes gets no fresh start inside its legs (`steps.rs:112`), so the hover could wrongly say "cut off". I found no layout that does it.
2. **Running lines and old saves:** none newly refused. A running line has all its stops built (`stops_built`), and there `at_station` already decided. An empty list is only more lenient, and only for lines still waiting on a drawn stop.
3. **`NeedCrossovers`:** no endless offer found. An offer is made only after the line passes its check on the sketched crossovers (`sketch_pending`), and accepting uses it up. Fault 2 can only lose an offer.
4. **Cost:** fine. The list is read after `turns_back` and `at_station`, and the results are cached per entry for each search. Only new crossovers past a stop (`way_over`) read it uncached, at most about 120 numbers.
5. **Leftovers:** none. The removed functions have no callers left, and `ways_on` is still used by `hop_way`.

The rule itself is the simple model, so I see no reason to redo it.

VERDICT: FIX 2

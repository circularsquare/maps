VERDICT: FAIL - redo simpler: store "only this way stops here" on the stop itself (the existing `one` mark), not in the list's previous contents.

I read the code only and ran nothing. Paths are under `.tw-trees/t8065/trainworld/sim/src/track/`.

## Answers

**1. Cause and place: the cause is right, the place is not.**
- `keep_backs` calls `sync_stops`, and `listed` cleared the stop because of `simple_asymmetric`'s third case (`runs.rs:1302`). That matches the note.
- The third case asks the wrong question. The only thing separating Line 50 from a symmetric line is the missing `one` mark: with it, `player_one` makes the test false and the stop is always listed.
- `ones_of` (`runs.rs:1036-1042`) already treats any stop made by one run only of an open line as one-way, marked or not. So two rules in the same file disagree.
- The general rule: a stop one way alone makes is a stored fact about that stop, and the list follows from the runs.
- With the mend, `listed` reads its own previous output (`runs.rs:1360`), so two lines with the same runs and path can have different lists.

Cousins:

| Case | Holds? |
|---|---|
| Stop only the way out makes | Yes, it is always listed |
| Waypoint | Yes, held by run and hop, not by the list |
| Tram | Same code as rail, so the same faults |
| Bus, ferry | Not touched |
| Line that stays Exact | Unchanged |
| Exact switched on, then off | No, see FIX 1 |
| Two-way loop, joint loop | Same rule and same dependence on the old list |

**2. Can a removed stop stay?** No. Kept stops are picked from run 1, so a stop that was removed, or whose station was deleted, leaves the list with its run. PASS.

**3. Agreement with the runs, times, search and copy.**
- Way-back rows, times and the route search read the runs, and a copied line takes its list with it. PASS there.
- Stop edits do not agree, because they rebuild the runs from the list. See FIX 2 and FIX 3.

**4. Leaving the 16 lines: not right.** Trains call at the stop, and the way back's own timetable shows it. But the line's stop list lacks it, its pick up / drop off setting is refused (`wasm/lines.rs:938`), and later edits can delete it (FIX 2). They also don't reliably "stay so" (FIX 4).

**5. The test.** It shows the fault (load, then rename) and drops no earlier check. It misses Exact on and off, and adding a stop, which both still go wrong.

**6. Simplest form?** No. See the redo below.

## FIX list

1. **`runs.rs:1350` with `wasm/lines.rs:130-163`: switching Exact on and off still loses the stop.**
   - Exact on filters out the unmarked stop (`!self.exact || s.one`). Exact off then finds it missing from the old list and leaves it out.
   - The player sees Toompuiestee vanish from Line 50's list for good while trains still call there. This is the reported fault by another route.
   - Fix: the redo.

2. **`runs.rs:864-934`, reached from `wasm/stop_places.rs:60,114` and `wasm/onetrack.rs:236-245`: the 16 lines can lose the stop itself.**
   - `autofill_in` builds both runs from the list alone, so an unlisted way-back stop is dropped from run 1.
   - The player adds an ordinary stop elsewhere, or changes a platform at one of the line's stations, and trains silently stop calling at the way-back stop. No lost-stop notice appears, since the notice compares lists (`world/impact.rs:605`).
   - This predates the mend, but it is why leaving the 16 is wrong.
   - Fix: the redo, applied to them on load.

3. **`runs.rs:911-915`: on Line 50, where the stop is listed, the same edit makes it a stop both ways.**
   - `keep_split` needs `way_limited`, which should be false here since the note says the track is not one-way. So `autofill_in` puts the stop in both runs.
   - The player adds a stop elsewhere and the way out now detours to Toompuiestee.
   - The mend also disarms the guard at `runs.rs:1205`, which skipped lines with an unlisted way-back stop. The cost comparison usually rejects the bad split. There is no comparison at `world/load.rs:1157` (changing the driving side), so it can be accepted there.
   - Fix: the mark. `player_one` (`runs.rs:872`) then keeps the stop on the way back only.

4. **`runs.rs:1292` with `wasm/platforms.rs:582-586`: "nothing is added to a list that lacks them" is false.**
   - With an empty path `simple_asymmetric` returns false (unless the shared order differs), so `unrouted` lists every way-back stop. Before the mend the next routing cleared them; now they are kept.
   - The player sees one of the 16 gain the row after an edit that had to lay crossovers, or after its track was cut and mended, and not after other edits.
   - Fix: the redo makes the list independent of history.

## The simpler model

- On load, set `one` on each stop that only one run of a non-Exact two-way line makes, where `can_one_stop` allows it. `ones_from_old_pins` (`runs.rs:1048`) is the precedent.
- Set the same mark in `set_line_exact` when Exact goes off.
- Then delete `simple_asymmetric`'s third case and the new `retain` branch in `listed`. Lines whose shared stops come in another order, or whose laps share none, keep their own lists as now.
- Line 50 keeps its row, the 16 get theirs back, and all four faults go together.

**On the edge:** Line 50 and the 16 would then count in demand as one line with a passed stop, not as two one-way lines. Trip figures on those lines may shift, so the landing's figure diff should be read for them. Any third-case stop that fails `can_one_stop` needs a decision before the case is deleted; count those in the saves first.

**Test rows to add:** Exact on then off, an ordinary stop added elsewhere (the way back keeps its stop and the way out does not gain it), and a save whose list already lacks the stop.

VERDICT: FAIL - redo simpler: mark the stop `one` when only one way makes it, and derive the list from the runs alone

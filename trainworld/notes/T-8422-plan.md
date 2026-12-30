# T-8422: should a waypoint's place be priced by the stops' own search? No: close it

By reading master 35faa0f7c, 12-30, after `T-8422-check.md`. Nothing was built or run. Paths are under `trainworld/sim/src/track/`. This replaces the first plan, which let one search do both jobs the stops' way.

## Recommendation
**Close the task. Keep `price_vias` (waypoints, `wasm/vias.rs`) beside `price_slots` (stops, `wasm/slot_price.rs`), and keep R53.** There are two ways to make one search of them:
- **A, waypoints work as stops do.** This is simpler, but every waypoint click then also searches for new crossovers in each place where it finds a trip on existing track. T-8115 chose existing track first to avoid exactly that (its check: "without paying for `propose_cycle` on every normal waypoint click"). It also changes where some waypoints land, which nobody asked for.
- **B, waypoints keep today's order behind a flag.** Clicks stay as quick, but the shared function is then two searches in one body (the table), and each stop edit runs through it.
**The goal doesn't need it.** `TASKS.md` (T-6334) expects 118 rules once T-7911, T-8174, T-8176 and T-8177 are in, against 120. Under B, dropping R53 would not count either: Track 8 wants fewer rules "because the game handles more cases the same way", and B still handles the two differently.

## What B would need behind the flag
| Step | Stops today | Waypoints today, kept |
|---|---|---|
| Order | each place: existing track, then crossovers, by time | all places on existing track first, crossovers only if none has a near trip |
| Limits | "near" is per place | one "near" for all, after tries at 60 s and 600 s over the least estimate; once more without it if the trip waits on something unbuilt |
| Number of places | all under the limit | 15 more after a good trip (T-8217) |
| Way back | not checked | checked, by the run the waypoint is on, one way for existing track and another for crossovers |
| Refusals | second stop at a platform, end past the turn | none |
| Platforms, when crossovers are looked for | as the line has them | automatic ones free |
| Ties | past the last stop, closest stops, earlier place | earlier place, picked at the end |
| A loop's second lap | no preference | preferred at any cost |
| Least estimate | from the line | 0 for exact loops that must not turn partway |

Shared: sorting by estimate, stopping at the limit, one hover step per place, keeping the best. That is about 40 lines. I'd guess 75 lines fewer in all, not the 110 I first said, for nine differences in the function every stop edit uses.

## The check's points, against the code
1. **Crossover searches: right.** `slot_price.rs:232-237` asks for one beside each existing trip; `vias.rs:469-475` returns before asking. T-7805's hover (line 227, piece 5248) priced 218 places and asked for none. My fallback, crossovers only in the last pass, was wrong: an earlier pass would settle on an existing trip that a crossover beats, so the pick could change.
2. **The 60 s pass that sets off a wide search: right about my plan; not a fault today.** Line 321 searches existing track again when a crossover trip takes the lead and the first search was cut short. Stops do this today on purpose: the commit lays crossovers from the platforms the line uses on existing track, so it needs that route. It is one more search for each place that takes the lead. **On a line with a waypoint** it ends at twice the least time: 125,000 to 250,000 states in T-8115's two worst rows, about 1 s each on the big save (my estimate, from its 36 s for 7.6 million). **On a line without one** it has no limit, but ends at the first trip, or where `broken_hop` proves there is none. That proof can miss one, and the search then runs to its cap; I found no count of this for stops. No task from this: no slow case is known.
3. **`via_trip_ok`: right.** It needs the place's run, and crossover trips need their own check (`vias.rs:485-490`), since `runs_gap` refuses crossovers not laid yet. `price_slots` would need it at lines 239 and 253.
4. **Ties: right, order can decide.** Places 0, 1 and 3 cost 10.0016, 10.0008 and 10.0000 s. Tried in the order 0, 1, 3, place 3 wins; tried 3, 1, 0, place 1 wins. `price_vias` picks at the end and always gives 1. Stops have this today. It takes three trips within 0.002 s that aren't equal, and the loser is under 0.001 s slower, so a player can't tell. Leave it.
5. **`count.mjs`: right.** Line 10 names tree t8217, and it writes its answers beside itself, outside a builder's folder.
Also right: with crossovers off, stops ask for them in places tried before an existing trip is found, and step keys copy whole lines. `near_limit` per place costs little: it is one estimate, and none on a line without a waypoint.

## If the track lead still wants it, build B in this order
1. **`via_slot` calls `price_slots` with the flag, then stop and count, before any test or doc.** `edit-work.mjs <tree> --saves typical`, then `big`: hover and click of `busy-waypoint`, `long-waypoint` and `loop-waypoint`, and the stop clicks. Then the hover on line 227, piece 5248, with a copy of `count.mjs` in the task's own scratch folder, its tree path changed. **Stop if any waypoint step is over 3% above master, any stop step over 1%, or any answer differs.** (My limits: B should do the same searches, so more means it doesn't.)
2. Only then delete `price_vias`, move `t8217_unbuilt_spur_keeps_searching_after_a_shunt` to `vias_tests.rs` and run `test --full`. No expected result may change. R53 and D4 stay as they are, so there is nothing to ask Anita.
Loading a save is safe either way: nothing in `save/`, `world/`, `saves.rs` or `mend.rs` leads to either search (grep; the check agrees). T-8366 meets this only in `line_vias`; T-8183 part 2 has neither file.

## Production files
None if closed. For B:
- trainworld/sim/src/track/wasm/slot_price.rs
- trainworld/sim/src/track/wasm/vias.rs

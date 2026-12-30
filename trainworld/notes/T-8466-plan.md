# T-8466: a player's Korea save crashes when it opens

**What happens.** `trainsworld-a-realistic-united-korea-gloomilktea-day-1737.save` (in artifacts/trainworld/held-saves) stops
the sim on load with an index out of range in `build_run`. It did so twice on 7e514953a; the WASM of 12-30 08:54 opens it.

**Likely cause, not proven.** T-8314 (218241a4a) reads the stop time as `c.exact[r][i].stop_s` (service/build.rs:107).
`exact[r]` can be shorter than the stops or empty: `append_layers` in net/cycle.rs already reads it with `.get(i)`.

**First step.** Find which list is short on this save, for which line and direction, and why, and say so in the report.
If the list ought to be full there, mend what leaves it short. If empty is allowed, go on with the rule.

**Rule.** A stop's own time is read in one place, which answers "none" when that direction has no stop list. No reader
indexes `exact[r]` by a stop's number on its own. Look for the other readers T-8314 added and give them the same call.

**Test.** One case added to an existing T-8314 test, with the kind of line found in the first step, which fails without the fix.
Then the Korea save opens on this tree's WASM with no stopped lines, and as many as before.

**Not in it.** No new standing check, no change to stop times themselves. No strings. Changelog: none (never live).

## Production files

- `trainworld/sim/src/track/service/build.rs#build_run`
- `trainworld/sim/src/track/net/cycle.rs#CycleRuns`

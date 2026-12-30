**Fault**

1. **Turning a two-way loop line's other end gives lap 1 the stop time set on lap 0.** `sim/src/track/runs.rs:747-752`, called from `wasm/route_search.rs:122`.
   - `more` is `old.concat()`, so lap 0 comes first. On a stem, both laps reach a station on the same side. The new code takes the first time it finds there, or the first pinned stop.
   - Example (traced, not run): A-B-M-K is turned at M, then B is set to 4 min on lap 0 and 90 s on lap 1. Turn the other end and lap 1's B becomes 4 min. An unset lap 1 stop also gets 4 min.
   - Fix: search the old run 1 before run 0. No test sets a stop time and then calls `turn_end`, so this mend is untested. Add that case with a different time on each lap.

**1. Mends**
- **Units: PASS.** The parser reads the same table the display uses. The test round-trips every language and checks all three errors.
- **One hour limit: PASS.** The edit, `Op::StopTime` (`world/ops.rs:872`) and the loader (`late.rs:303`, clamped before narrowing) share one constant. The edit and loader are tested, the operation's own check is not.
- **`keep_role`: PASS.** It clears only the departure copy. The A-B-C, C off, C back test would have caught the fault.
- **Second lap: FAIL**, the fault above.

**2. Side effects: PASS apart from the fault.** A time on a line's first stop is stored on the other run's arrival, so clearing the copy keeps it. Reversal takes the swapped runs' arrivals. Copy and paste clear times. Old saves lack flag 64 and read as before.

**3. The 718 s hold is right, and the stop time counts once.** Mid has one platform each way, held 240 + 60 = 300 s per train, so it takes 12 trains per hour. A line alone waits only above 100%: 1800 × (1 − 1/load). 718.07 s means 166%, or about 20 trains per hour at the peak. An even 288 per day is exactly 12 per hour with no hold, so the departures bunch at the peak. The 210 s is the longer stop and the 718 s is the queue. Going to 144 is a fair setup change.

**4. What the player sees.** Nothing at the stop time field. The fleet count can rise and the line panel shows "Waiting at busy track". The map dot and Issues list show "Platform at Mid", over 100%, with the wait, but only in the period in force, so an edit at night shows nothing there until the peak. Minor: the advice (`capacityKinds.platformFix`) says more platform tracks or fewer trains, never a shorter stop.

VERDICT: FIX 1

**Faults**

1. **The box refuses the format it displays.** `app/src/ui/inspector/stopTime.ts:6`; `app/src/i18n/intl.ts:106,128-136`.
   - `duration()` writes "4min" and "4min 30s". The parser only knows `h`, `m` and `s`, so "5min" gives NaN.
   - A player clicks "4min", changes it to "5min" and presses Enter. The box goes back to "4min" with no message. Only "5m", "5:00" or "300" work.
   - Japanese, Chinese, Korean, German, Turkish and Russian units also fail.
   - Fix: read `DURATION_UNITS[lang]` as well as the short forms, and show something when the text can't be read. The test only tries "4m", "1:30" and "29s", so it misses this.

2. **No upper limit, and a huge value hangs the clock worker.** `stopTime.ts:17` and `sim/src/track/wasm/schedule.rs:519-529` accept up to 4,294,967,295 s. `save/blocks/late.rs:302-307` accepts the same from a file.
   - `daily.rs:415-449` (`run_day`) simulates day after day until no new train is needed, scanning every waiting train per departure, with `most = u32::MAX`.
   - By my arithmetic, 99999999 s at 288 departures a day is about 1,160 days and 330,000 trains, around 10^11 steps per call. The largest value never finishes in practice.
   - The player sees edits stop responding. A file with such a value hangs once the fleet is counted.
   - The design left this limit open ("Not chosen"). Fix: one constant, checked in `set_stop_time`, `Op::StopTime` and the loader, with a message in the box.

3. **A new return stop inherits a time nobody set.** `sim/src/track/runs.rs:800-809` (`keep_role`), with `circuit.rs:126-133`.
   - Each run's first stop is a copy of the other run's arrival, now including `stop_s`. When a line is extended, `autofill` reuses that copy as the old end's new return stop.
   - Example, on a line without Exact stops: A-B-C with B outbound at 4 min. Take C off, then put it back. Trains now also stand 4 min at B on the way back.
   - The same happens at a carry-on end with a time when the line is extended past it, at either end.
   - This breaks the plan's "a new return stop starts unset". `ring.rs:149` gets it right for lines with Exact stops.
   - Fix: on open lines, clear `stop_s` in `keep_role` when `j == 0`, since that copy is a departure.

**Minor, not counted**
- `runs.rs:745-748` (`return_lap`): when an open line is closed into a two-way loop, the second lap keeps a time only where the platform was picked by hand. Other stops lose theirs. Choose one rule.

**Areas, by reading only**
1. One meaning: PASS. Round trip, fleet, platform use, spacing, passing clearance, closing stands and riders' times all read the per-visit seconds. Remaining `dwell_s` uses are the default, route pricing, buses and ferries, or a second pass of the same platform.
2. Stops and edits: FAIL (3). Repeat visits, one way, turning ends, reversal, copy, paste, and Simple with undo read correctly.
3. Saves: FAIL on range only (2). Without a stop time the bytes are unchanged, `LEX1` is read before `LRS1`, and the level file is there. I did not trace an older build's refusal.
4. Very long stops: FAIL (2). I did not trace what the player is told when a platform is never free, or single-track meets.
5. Speed: PASS. An unchanged network only adds a small hash per run to the timing keys, and the settle check covers edited lines only.
6. State and words: PASS. One optional value on the arriving stop is the simplest model that works. Both strings read well.

VERDICT: FIX 3

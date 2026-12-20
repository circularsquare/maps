**What changed:** T-7213 adds a fourth rule to `move_range`: a moved train stays on its own local day. A move later stops 0.5 s before the next midnight, a move earlier stops at that day's midnight, and the refusal reason is `Why::Midnight`. Because the bound is set before `raw_lo`/`raw_hi`, `clamp_moves` (and so old saves and pattern edits), timed partners and Reset all get it for free. The reason is also added to the Rust refusal string, the app's reason list and the hover text.

Simplest model: yes. It is one more bound in the one function every path already goes through. Nothing is derived and then repaired.

## Focus areas

**1. Local-day bounds use `ls.shift` correctly: PASS (code).**
- `trainworld/sim/src/track/move_train.rs:164` works out `day_start = floor((me.dep + shift)/DAY)*DAY - shift`. This is the same floor `Lattice::row_at` uses (`service/lattice.rs:141-143`), and the lattice's shift is `ls.shift` (`lattice.rs:583`, `:666`). So the day the bound uses is the same day the move is stored under (`Move::row`).
- `base = draw - moved` (`:105`), and `draw = dep + era carry + moved` (`service.rs:1085-1086`). So `base` equals the pattern departure except while a train carries on across an edit (T-206). In that rare, short-lived case, if `base` sat past midnight, `hi` would go negative and the "stays where it is" branch (`:178`) keeps the train at its current move. Nothing breaks.
- **Test gap (should fix, not blocking):** both new tests run with `shift = 0`. `corridor()` never sets time zones, so `net.line_shift` returns 0 (`net/service.rs:526-527`). If the shift were missing or had the wrong sign in `:164`, both tests would still pass. The assertions are already written with `shift`, so they would work unchanged on a shifted fixture. Setting `w.net.time_zones = TimeZones::from_table(...)` the way `boarding/tests.rs:834` does, before the line is built in one of the two tests, would cover it.

**2. Stored moves past midnight (`clamp_moves`) on old saves: PASS.**
- The bound is applied before `raw_lo`/`raw_hi` are taken (`move_train.rs:163-173`), and `clamped` clamps to `raw_hi.max(0)` (`:407`).
- `clamp_moves` runs at the start of `gap_and_time` (`world/load.rs:455`). That runs on load through `retime` (`:417`) and on every edit. The stored seconds are left as saved; only the seconds that actually run are clamped.
- f32 storage error near 43,200 s is about 0.004 s, well inside the 0.5 s margin.
- **Weak assertion (nit):** `a_stored_move_past_midnight_runs_before_it` (`move_train/tests.rs:237`) only checks `moved.draw < day3`. A clamp that wrongly sent the train back to 0 would also pass. Adding `moved.draw > day3 - 1.0` would pin it to just before midnight; nothing else limits the move in that fixture.

**3. Every reader of `Why` handles Midnight: PASS.**
- Rust: `wasm/schedule.rs:205` has the new arm, and the match is exhaustive. The other `Why::` hits in `world/impact.rs` are a different enum with the same name.
- App: `WHY_LIST` (`app/src/game/trainMove.ts:17`) is now the one list that both `WHYS` and `MoveLimit["why"]` come from, so the second hand-kept copy is gone. `limitText` (`app/src/ui/inspector/TrainMove.tsx:32`) has the case, and the switch is exhaustive. `clockEdits.ts:557` and `protocolEdits.ts:302` only pass the string through.
- `en.json` and `context.json` have the new key.

**4. The test setup change to `[0.25, 0.25, 0.0]` still tests the rule: PASS.**
- With no night trains, nothing else limits these trains near midnight. The next same-run train is the next morning, these trains leave service between trips (so `Leaves` doesn't apply), and `Far` is 12 h. Without rule 4, `hi_why` would not be `Midnight`, so `assert_eq!(r.hi_why, Why::Midnight)` (`tests.rs:199`) and the `lo` check (`:204-205`) do fail without the fix.
- The earlier `[0.25; 3]` result was correct behaviour: a nearer neighbour (`Close`, 38 s before midnight) wins over Midnight. So changing the fixture rather than the rule was the right call.
- The extra entry in the expected `shape` (`:211-214`) is correct. Day 1's copy of the moved weekday train now leaves at 23:59:59.5 and runs into day 2's window. That is the same as any unmoved late train, not a train entering or leaving service.

## Noted, not findings
- The game's own moves (the 90 s gap, Space trains evenly) can still push a train over midnight. The plan's "Not asked for" section covers this; it belongs with T-7212.
- A train moved to 23:59:59.5 still runs into the next day's first minutes. Unmoved late trains already do the same, and the plan's rule is about which day the train leaves on.

VERDICT: PASS

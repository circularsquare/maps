**T-7214 review (tree t7214)**

The shape is sound. `LineSvc::stand_left` is the one fit test, `ref_trips` reuses the drawing code, the `has_vars` gate is cheap, and nothing that floor used to fetch loses a reader. One real bug remains: floor now counts stand that a move *gives* a train, but `hand_over` never does. That is a regression from master.

### 1. PLAN CHANGE: floor keeps a variant that the drawn pairing can't use (confirmed by reading the code)

`hand_over` pairs trains on the unmoved departure (`at(t) = draw - moved`, service.rs:1136). The arriving train's readiness on the drawn path is `dep + trip_len_var(var)` (service.rs:1103-1110, since `for_floor` is false there). It takes a departure only if `d >= ready - HANDOVER_TOL_S` (1 s, service.rs:1150).

Floor's new test (timing.rs:743-744) is `stand_left`, measured on the *moved* times: `t.next - t.draw - dur_v`, with `next` taken from `ref_trips`' var-0 pairing. Two moves give a train extra stand that the pairing never sees:

- **The train itself moved earlier by M.** Floor keeps its variant when `dep + dur_v + stand <= next + M + 1`. The drawn train is ready at `dep + max(mean, dur_v + stand)`. In the band `next + 1 < dep + dur_v + stand <= next + M + 1`, floor keeps the variant. But the drawn `hand_over` can't give it `next`, so it takes the following departure and stands a whole headway, or leaves service and another train is called in.
- **Its next departure moved later by M.** This is the same band, for the train that ran it (`prev`).

Master's model counted what moves take and never what they give (`train_lost`, timing.rs:809-813). That matched `hand_over` exactly: for a train moved earlier, `at_end - excess` equals `N - dep - dur_v`, the unmoved stand, so master dropped the variant here. The design called "never counts gains" a fault (gap 2). Under T-4545's pairing it was load-bearing. In this band the change breaks the design's own invariant ("before the departure it really takes next"), because `ref_trips`' var-0 pairing is no longer the drawn pairing.

- **Who hits it:** a player moving a local earlier (rule 1 bounds only `prev` that way) into a slot where retime gives it a longer catch. Or any refit that lengthens `prev`'s waits while the train after it is moved later, including partner and gap-pass moves.
- **Fix:** in floor, also require that the variant's unmoved readiness makes the var-0 next: `t.dep + dur_v + stand <= at(next) + 1`. That is the same as testing `min(next, at(next)) - max(t.draw, t.dep) - dur_v >= need`.
  - Rule 1 needs no change. `hi = stand_left + me.moved - stand` and `lo = me.moved - (stand_left(prev) - stand)` already solve in unmoved terms, so they already count losses only.
  - Implementation: change `moved_draws` (timing.rs:735) from a set to a map from draw to `moved`, so `at(next)` can be looked up.
  - Add one assertion to test 1b: after the earlier walk, `t2.next` is unchanged.

### 2. `for_floor` and readers of `run_deps_with`: PASS

- With `for_floor = false` (`run_deps_as`, `run_deps_over`, `line_window_as`), `ready_len == len`, so trips are built exactly as before. The `plain` path is unchanged.
- With `for_floor = true`, the only differences are var-0 `ready` and no live shifts.
- `trip_len_var(v) >= trip_len_var(0)` always (service.rs:532-537), so var-0 readiness is never later than the drawn one.
- Outside finding 1's band, a kept variant pairs the same way as drawn, within the 1 s tolerance. A dropped one pairs exactly the same.
- No other reader of `run_deps_with` is affected.

### 3. `has_vars` gate and edit time: PASS

- The gate is correct. It is computed after the average floor block, and with no variants there is nothing to drop.
- Edit time:
  - `ref_trips` runs once per redo line that has moves and variants: two runs over about 27 h plus one `hand_over`.
  - `built.days` and `built.lost` are still filled lazily by `lead_in`, `following` and `tail_follow`. So the design's "in place of" saving doesn't happen: `ref_trips` is a small added cost per retimed line, still scaled to that line. No whole-save work.
- Nit: `wl` (timing.rs:736) is just `lats[l]` again, since that is already `weekday()`.

### 4. Readers of what floor no longer fetches: PASS

- `Built::days`, `Built::lost`, `moved_places` and `lost_at` are all still read by `end_waits`, `lead_in`, `following`, `tail_follow` and the timing tests.
- They are lazy caches, and `train_lost` reads only `prof` and `close_stand`, which install and floor never change. Nothing depended on floor filling them first.

### 5. Is the gap-1 test re-premise honest? PASS, with two nits

The test says what it is: part 2 asserts `var == 0` after one +60 s step and names it as gap 1. Two nits:

- Part 2 (tests.rs about line 591) never asserts `r0.hi >= 60.0`. Without that, it doesn't prove the drop happened *inside* rule 1's range, which is what makes it gap 1 and not rule 1 being too loose. The "+428 s new express" cause is in the comment only.
- Parts 1a and 1b never test the cases where a move gives stand, so finding 1 passes the suite.

### 6. Outside code scope: the changelog item

`t7214-1` says "the express keeps passing it". On the fixture that motivated the task (30/10 and 20/10), the first +60 s step still drops the variant (gap 1), so for that case the line is untrue. Worth checking when the Neon batch pass gets to it.

### Simplicity

The model (one fit function, floor reading drawn-style trips) is the simplest that works. `for_floor` is not repair of derived state. Variants change the pairing, so floor has to judge against the var-0 pairing a variant must keep. The fix for finding 1 is one more condition in that same test, not a redesign.

VERDICT: FAIL — PLAN CHANGE: floor's `stand_left` test counts stand a move gives (train moved earlier, or next departure moved later), but `hand_over` pairs on unmoved readiness, so floor keeps variants that make the drawn train skip a headway; also require `t.dep + dur_v + stand <= at(next) + 1`.

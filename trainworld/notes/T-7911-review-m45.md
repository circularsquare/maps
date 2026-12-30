**Simplicity check:** The mends fit the stored-list model cleanly (`hold`, `Laid::trip_limit`, `trip_s`, `kept_uncrossed`, `plan_lost_stop`, `rail_lines_at_both_ways`) with no derived-state repair steps added.

All line numbers below are at `3ec397a8a`.

### Review points

#### `T-7911-review-L5-neon.md` (3 points)

1. **Ends where trains turn past the station get lit platforms / moved — Mended for every case.**
   [platforms.rs:808](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L808):
   ```rust
   line[1].first().filter(|&&p| net.turns_back(arrive, p))?;
   ```
   `free_platforms` now returns `None` whenever trains do not turn back at `station` (including turn-past loops/crossovers and unrouted returns), covering both `pick_free_platforms` and `second_platforms` (buying a Terminal).

2. **Pinning an Auto 1-platform list leaves `lit` set (R67 / R103) — Mended for every case.**
   [runs.rs:271-276](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L271-L276), called from `settle_auto` ([runs.rs:1088](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L1088), [runs.rs:1104](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L1104)) and `set_line_exact` ([lines.rs:147](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L147)):
   ```rust
   pub(crate) fn hold(&mut self) {
       self.pin = Pin::Pinned;
       if self.place.is_some() {
           self.drop_list_of_one();
       }
   }
   ```
   Matches `RunStop::light` ([runs.rs:252-253](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L252-L253)) and `read_lrs1` ([late.rs:303-305](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/blocks/late.rs#L303-L305)): a routed 1-platform Auto stop clears `lit` to `0` when pinned, while an unrouted stop (`place.is_none()`) keeps its waiting list until routed.

3. **Running `pick_free_platforms` twice in one edit allows > 60 s slower round trip — Mended for every case.**
   [turns.rs:42](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L42) (`pub trip_limit: Option<f64>`) and [platforms.rs:756-759](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L756-L759):
   ```rust
   if laid.trip_limit.is_none() {
       laid.trip_limit = self.round_trip_s(l, laid).map(|s| s + FREE_PLATFORMS_S);
   }
   let limit = laid.trip_limit;
   ```
   The 60 s cap is computed once from the trip before the edit's first pick and preserved across `lay_edit`, `lay_used`, and `lay_line` on the same `Laid`.

---

#### `T-7911-review-L5-astra.md` (5 points) and `T-7911-review-L4.md` point 6

4. **Astra #1 & L4 point 6 — Work per hover (`crossed` and `waits_for` over every rail line; duplicated ownership logic) — Mended for `crossed`, `line_scissors`, `waits_for`, and duplication; `lines_over` still scans `line_back`.**
   [turns.rs:404-436](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L404-L436), [turns.rs:1723-1735](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L1723-L1735):
   ```rust
   let mut lines = self.lines_near(&free);
   lines.retain(|&l| Some(l) != except);
   for &l in &lines {
       self.crossed(l).for_each(|xo| free.retain(|&x| x != xo));
   }
   for &l in &lines {
       if free.is_empty() { break; }
       let asked = free.clone();
       self.kept_uncrossed(l, Some(&asked), |xo| free.retain(|&x| x != xo));
   }
   ```
   - `crossover_users` ([turns.rs:396](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L396)) and `turnbacks_unwanted` ([turns.rs:1734](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L1734)) now share `kept_uncrossed`.
   - `crossed`, `line_scissors`, and `waits_for` are now called only on `lines_near(&free)` (lines with track within `USED_NEAR_M = 2000.0` m of `free`, using `net.grid.in_box`; falling back to all rail lines only on tiny maps where `in_box` returns `None`).
   - *Residual caveat (documented in [T-7911-L4.md:19](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7911-L4.md#L19)):* `lines_near` calls `net.lines_over(&pieces)` ([turns.rs:431](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L431)), which calls `net.back_over(&pieces)` ([paths.rs:538-555](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs#L538-L555)) and scans `line_back` across all rail lines because `Network` does not index return paths by piece. That is the same pre-existing `lines_over` scan every edit already performs, not a regression from L4/L5.

5. **Astra #2 — 60-second allowance was only a search bound, not an acceptance check — Mended for every case.**
   [platforms.rs:875](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L875) and [turns.rs:1152-1155](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L1152-L1155):
   ```rust
   there && self.trip_s(l, &d, &paths, laid).is_some_and(|s| s <= limit) && self.sketch_line(l, d, laid)
   ```
   `move_end` now measures the returned route with the exact same `trip_s` (`net.cycle_cost`) used to compute `limit` and rejects any route over `limit`.

6. **Astra #3 — Picking a new end can discard the previous end's working Auto list — Mended for every case.**
   [platforms.rs:863-870](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L863-L870):
   ```rust
   let mut asked = d.clone();
   for r in 0..2 {
       let run = &asked.circuit.runs()[r];
       if run.len() > 1 && run.last().is_some_and(|s| s.lit != 0) {
           let last = run.len() - 1;
           asked.circuit.change_stop(r, last, |s| s.pin = crate::track::runs::Pin::Pinned);
       }
   }
   ```
   Pinning both listed ends on `asked` makes `CycleRuns::unlisted` ([propose.rs:553](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/propose.rs#L553)) return `None`, so the search cannot drop the other end's list (and does not run the unlisted fallback), while `d` keeps the original `Auto` pins.

7. **Astra #4 — Deleting the end station bypasses the new-end default — Mended for every case of station deletion.**
   [links.rs:1487](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L1487), [links.rs:1498-1510](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L1498-L1510), and [platforms.rs:1198-1208](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1198-L1208):
   ```rust
   pub(super) fn plan_lost_stop(&mut self, l: u32, d: LineData, from: crate::track::net::EditFrom, view: crate::track::net::View, sketched: &mut Vec<Op>) -> Vec<Op> {
       let mut ops = self.plan_removal_ops(l, d, view);
       let Ok(inv) = self.w.sketch(Op::Batch(ops.clone()), false) else { return ops };
       let mut laid = Laid { sketched: vec![inv], from, ..Laid::default() };
       self.pick_free_platforms(l, false, &mut laid);
       ...
   ```
   Captures `net.edit_from(l)` before the removal is sketched, picks free platforms that already have a way in and out (`lays = false`, since station deletion lays no crossovers), leaves each line sketched so subsequent affected lines see its platforms, and unsketches in reverse order. *(Minor note: [onetrack.rs:297](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/onetrack.rs#L297) still calls `plan_removal_ops` if converting a station to one-track drops an unservable Auto end stop.)*

8. **Astra #5 — A line using a platform only on its return is invisible to the ranking — Mended for every case.**
   [passing.rs:357-361](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/passing.rs#L357-L361) and [platgoal.rs:249](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/platgoal.rs#L249):
   ```rust
   let lines: Vec<u32> = super::passing::rail_lines_at_both_ways(self, n).into_iter().filter(|&l| l != but).collect();
   ```
   `rail_lines_at_both_ways` queries `net.lines_over(&pieces)`, so lines stopping, turning, or passing through `n` on their return run alone are now included in `place_users`.

---

### New faults check

- **A line's end / turning back / a Terminal:** No new faults found. `move_end` pinning listed ends on `asked` leaves `s.picked()` false (since `s.lit != 0`), so it preserves the other end's list without over-constraining it to a single platform or side. `free_platforms` passes `lays` cleanly (`false` for map deletion and auto-crossovers-off, `self.turnbacks_enabled()` for `lay_edit`/`lay_line`/`second_platforms`), so unreachable platforms are not lit when no crossovers will be laid.
- **Undo:** No new faults found. `plan_lost_stop` unsketches `sketched` in reverse order and replaces only the line's single `Op::Line` inside the deletion batch committed by `run_and_clean`, so deleting a station + picking the new end's platforms remains one atomic undo step.
- **Old saves:** No new faults found. Save encoding/migration is untouched, and `hold()` aligns in-memory Exact-stop pinning with `read_lrs1` on reload.

VERDICT: PASS

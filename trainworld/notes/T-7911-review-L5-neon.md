### Part 1: `868a49351..origin/claude/t-7911-l4` against [T-7911-review-L4.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7911-review-L4.md)

1. **Loops that turn past the station — Settled.**
   Added shared helper `run_after(is_loop, r)` in [runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L1027-L1029) and used it in [service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L710), `TurnEnd::at` ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L136)), `need_met` ([turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L1405-L1409), called with `is_loop` at [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L1016-L1025)), and `end_runs` ([turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L1413-L1417)). `TurnEnd::at` also keeps ends with `lit != 0` ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L141)). Covered by `a_one_way_loop_adds_a_platform` and `an_end_turned_past_keeps_its_other_platforms` ([plats_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/plats_tests.rs#L343-L353), [plats_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/plats_tests.rs#L440-L465)). *(Note: `end_runs` still selects `r` from `runs[0].last()` rather than taking `r`, so on a two-way balloon where both laps end at the same station, `r = 1` reads `runs[0]`'s path.)*
2. **Crossovers offered at the other end — Settled.**
   `ensure_terminal_scissors` takes a station predicate `at: impl Fn(u32) -> bool` ([turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L1479-L1480)), and `offer_way_to_platform` passes `|n| n == station` ([crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L387)). Covered in `clicks_with_automatic_crossovers_off` ([plats_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/plats_tests.rs#L375-L381)).
3. **No circles at a dead end with one track in and one out — Settled.**
   `station_platforms` now appends the turning end's arrival side when `TurnEnd::at` has `places.len() > 1` and `platform_sides_for` omitted it ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1576-L1579)). Covered by `a_double_s_dead_end_shows_both_platforms` ([plats_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/plats_tests.rs#L417-L437)).
4. **Blueprint crossover stays behind with automatic crossovers off — Settled.**
   `run_line_turnbacks_core` collects `old_xos` for all rail lines (`is_rail`, not `enabled`) and commits `with_cleanup(&base_op, &old_xos)` in one undo step ([crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L303), [crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L315-L319), [crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L408-L419)); `apply_offer_inner` also runs `sketch_cleanup_turnbacks` regardless of `turnbacks_enabled()` ([crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L980-L987)). Covered in `clicks_with_automatic_crossovers_off` with undo check ([plats_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/plats_tests.rs#L383-L395)).
5. **Click refused for another platform's fault — Settled.**
   `EndWays` + `end_ways` record which lit platforms worked before the edit ([turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L158-L164), [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L1420-L1439)), and `lit_without_way` checks only `(new | was.work) & now.keys & !now.work != 0` ([turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L1443-L1452)). Covered in `clicks_with_automatic_crossovers_off` ([plats_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/plats_tests.rs#L397-L414)).
6. **Work per hover — Settled.**
   `turnbacks_unwanted` filters `free` by `crossed(l)` first and only calls `line_scissors` (and therefore `turn_ways`) for lines with a Terminal end within `turn_ways_reach` of `free` ([turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L1672-L1692), [turn_end.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/turn_end.rs#L201-L209)). Covered by `a_click_asks_only_lines_near_its_crossovers` ([plats_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/plats_tests.rs#L468-L490)).

---

### Part 2: `origin/claude/t-7911-l4..origin/claude/t-7911-l5` (Landing 5)

**Simplicity check:** The model (`EditFrom::turned`, `place_users` via `rail_lines_at`, `pick_free_platforms`, `second_platforms`, and keeping a 1-platform `lit` on Auto ends) matches [T-7911-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7911-plan.md#L86-L91) and adds no derived state.

**Edit work and the up to 6 route searches:**
- On edits that create no new turning end (`from.gave_end(s)` is false), `pick_free_platforms` does **0** route searches. `place_users` ([platgoal.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/platgoal.rs#L247-L260)) queries only `rail_lines_at(self, n)` (lines on that station's pieces), not the whole network.
- On an edit with a new turning end that has no route yet (`!had_path`), `lay_edit` skips `pick_free_platforms`, and `lay_line` runs it once (up to **3** route searches per new end).
- On a new turning end that *already* has a route (`had_path`), `lay_edit` runs up to **3** searches; if all 3 fail and the end stays at `lit == 0` (non-Terminal) — or if `lay_line` drops `lit` — and `lay_line` lays any crossover (`laid`), `lay_line:1075` runs up to **3 more** searches (6 total, or up to 9 if `lay_used` retries with `again = true`). That second call also causes Fault 3 below.

#### Real faults

1. **Ends where trains turn past the station get lit platforms / moved (violates [T-7911-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7911-plan.md#L39), [T-7911-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7911-plan.md#L87)).**
   [platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L795-L803):
   ```rust
   fn free_platforms(&self, l: u32, r: usize) -> Option<Vec<(u16, bool)>> {
       let net = &self.w.net;
       if net.line_loop(l) == crate::track::net::LoopKind::Circle {
           return None;
       }
       let station = net.line_runs(l)[r].last()?.node;
       let line = self.end_runs(l, station);
       let arrive = *line[0].last().filter(|&&p| net.path_nodes(p).1 == station)?;
       let (need, side) = (net.turn_need(arrive)?, net.arrive_side(arrive)?);
   ```
   `free_platforms` never checks `line[1].first().is_some_and(|&b| net.turns_back(arrive, b))` (unlike `TurnEnd::at` at [platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L136)).
   - **Player steps:** Build a double track `W`–`T` with a turnaround crossover or loop *past* `T` (trains arrive at `T`, continue past `T` to reverse, and return). Upgrade `T` to a Terminal and create line `W -> T` (or create `W -> T` and then buy Terminal at `T`). `pick_free_platforms` / `second_platforms` sets `lit = 0b11` on `T`. Because `TurnEnd::at` ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L141)) treats any end with `lit != 0` as a turning end, `T` switches from normal buttons to turn-back circles with both platforms lit, and with automatic crossovers on `lay_line` ([turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L1076-L1078)) lays arrival-side scissors before `T` even though trains turn past `T`. Without a Terminal on a 4-track station where another line uses the platform, `pick_free_platforms` can also move the turn-past stop to another platform.

2. **Pinning an Auto 1-platform list leaves `lit` set, breaking Exact stops (R67) and changing behaviour after save/reload (R103).**
   [runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L265-L268), [runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L297), [runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L1094-L1098), [lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L146-L152):
   ```rust
   // runs.rs:265
   fn drop_list_of_one(&mut self) {
       if self.lit.count_ones() == 1 && self.is_pinned() {
           self.lit = 0;
       }
   }
   // runs.rs:297
   pub(crate) fn picked(&self) -> bool { self.is_pinned() && self.lit == 0 }
   // runs.rs:1095 (settle_auto)
   s.put(node, side, place);
   if exact {
       s.pin = Pin::Pinned;
   }
   // lines.rs:146 (set_line_exact)
   d.circuit.each_stop(|s| {
       s.pin = if on && (s.side < 2 || s.lit != 0) {
           crate::track::runs::Pin::Pinned
       } else {
           crate::track::runs::Pin::Auto
       };
   });
   ```
   Neither `settle_auto` nor `set_line_exact` calls `drop_list_of_one()` after setting `s.pin = Pin::Pinned`, so a 1-platform Auto list (`lit = 1 << p`) stays non-zero on a `Pinned` stop, making `stop.picked()` return `false`. Meanwhile `read_lrs1` ([late.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/blocks/late.rs#L303-L305)) creates the stop with `pin = Pin::Pinned` and then calls `stop.light(lit)`, which *does* run `drop_list_of_one()` and clears `lit` to `0`.
   - **Player steps:** At a non-Terminal 4-track station `B`, create Red `A -> B`, then Blue `A -> B` (`pick_free_platforms` puts Blue on a free platform `p` with `pin: Auto, lit: 1 << p`). Turn **Exact stops** ON for Blue. Because `stop.picked()` is `false`, `platforms.rs:261` (`!d.exact || !stop.picked()`) treats `B` as unpicked: clicking another platform at `B` **moves** the stop instead of adding a second stop (against R67). Save and reload before clicking: `read_lrs1` clears `lit` to `0`, `stop.picked()` becomes `true`, and the same click now **adds** a second stop (against R103).

3. **Running `pick_free_platforms` twice in one edit allows a round trip more than 60 s slower than the quickest.**
   [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L1138-L1141), [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L1074-L1075), [platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L755):
   ```rust
   // turns.rs:1139 (lay_edit)
   if !self.w.net.line_path(l).is_empty() {
       self.pick_free_platforms(l, laid);
   }
   // turns.rs:1074 (lay_line)
   let routed = !self.w.net.line_path(l).is_empty();
   let picked = routed && (laid || !had_path) && self.pick_free_platforms(l, out);
   // platforms.rs:755 (pick_free_platforms)
   let limit = self.round_trip_s(l, laid).map(|s| s + FREE_PLATFORMS_S);
   ```
   Each call to `pick_free_platforms` computes `limit` from the *current* `round_trip_s` plus 60 s, rather than the pre-pick quickest round trip.
   - **Player steps:** Create a new line `A -> B` that already has a route (`T0` s) on existing track, where `B` has free platforms at `T0 + 50 s`, `A` is a non-Terminal whose free platform adds `+55 s` (total `T0 + 105 s`), and `lay_line` lays any crossover during the edit (`laid == true`). In `lay_edit`, `pick_free_platforms` moves `B` (`T0 + 50 s`), rejects `A` (`T0 + 105 > T0 + 60`), and leaves `A` with `lit == 0`. After `lay_line` lays a crossover, `lay_line:1075` calls `pick_free_platforms` again: `round_trip_s` is now `T0 + 50 s`, so `limit` becomes `T0 + 110 s`, and `A` is moved too — giving a round trip **105 s** slower than the quickest (exceeding the 60 s rule in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L18)).

VERDICT: FIX 3

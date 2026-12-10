VERDICT: simplest
Fix (L) carries the reached `TrackId` (`u`) that [ends.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ends.rs#L343-L353) (`leads_at`) already has onto `Lead` ([drawn.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/drawn.rs#L29-L37)) and deletes the two float re-derivations in `lead_ends` ([polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L268-L270)). Folding the three I5 checks into one Rust `i5_breaks` for `check_i5` ([polylines_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines_tests.rs#L203-L273)) and `load_breaks` ([mend_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L380-L384)) removes the join-only gap.

edit time ok
Fix (L) replaces `rail.stored_off_at(...)` and two float comparisons in `lead_ends` ([polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L268-L269)) with a `TrackId` compare inside an existing loop; `i5_breaks` and the Bastioni test run only under `cargo test`. No whole-world scan or per-edit/preview work is added.

derived state: none
`Lead` is computed transiently by `leads_at` ([ends.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ends.rs#L318-L358)) and never stored on `Network` or saved.

visible: as asked
Fixes the sideways step at the switch / I5 break on her Bastioni save; no new controls, player text, or routing changes. The I5 pill is dev-only.

limits: ok
No fixed speed/memory numbers and no penalties or limits removed; `load_breaks` becomes stricter by checking all three I5 kinds, with a stop rule if `t5531` hits an unrelated stand/branch break.

gaps: two small code-level fixes for step 2; readers table, done command, fixture, and edit pricing are otherwise complete.
- **Fix (L) needs `TrackId` on `RailAt`:** `RailAt` ([polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L41-L63)) stores `e` and `key` but not `t: TrackId`, so `lead_ends` ([polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L263)) cannot compare against `Lead`'s new reached `TrackId` unless `RailAt` stores `t: TrackId` (all callers pass `t` into `RailAt::new`).
- **Fix (E) formula is already identical & wrong module direction:** for a 2+ track piece (`recs.len() >= 2` at [drawn.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/drawn.rs#L87)), `linked_end_offs(oe)` is `[None; 2]`, so `RailAt::off_at` ([polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L82-L94)) computes the exact same `track_ease_off + spread_push_at` sum as [drawn.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/drawn.rs#L95), and `drawn.rs` cannot call `pub(super)` `wasm/polylines.rs::RailAt`. If step 1 hits the joined-track case (`moved == 0`), it is likely `linked_end_offs` returning `None` (`!is_link()` or `wide.len() != 1`, [drawn.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/drawn.rs#L77-L91)) or a sign flip ([drawn.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/drawn.rs#L96)) — treat it as a stop-and-report rather than rewriting identical formulas.
- **Verified clean:** `git grep` confirms every reader of `Lead`, `lead_ends`, `leads_at`, `linked_end_offs`, and `join_gaps` matches the plan's table (only `ends.rs:352` and `polylines_tests.rs:403` construct `Lead`); Bastioni save and `probe.js` exist on disk; no edit pricing path is touched.

CHECK: PASS WITH FIXES

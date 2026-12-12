VERDICT: simplest
One scale rule (`Piece::scale_mid`) in [geom.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/geom.rs) matches the reader in `fit_capped` ([geom.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/geom.rs#L322-L334)) and replaces the three mismatched writers: `split_plan_in` ([paths.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs#L553-L584)), `beside::cut` ([beside.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/beside.rs#L359)), and `fit_capped`'s clamp loop ([geom.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/geom.rs#L358-L362)), while refactoring `slice` ([bridge.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bridge.rs#L602-L604)) onto the same helper. Storing plane radii on PIs would avoid the scale rule but require a save format change and every UI/speed/editor reader.

2. edit time ok
No new scans or allocations: `split_plan_in` swaps two `k_at(pi.y)` calls for two O(1) `scale_mid` calls ([paths.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs#L577-L578)), `fit_capped` adds one `merc_k` and trig per clamped corner with no new `Vec` ([geom.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/geom.rs#L358-L362)), and `slice`/`cut` cost the same.

3. derived state: none
Radii remain stored once on PIs; `Fit::radius` stays derived per fit and now round-trips for clamped corners in Mercator.

4. visible: as asked
No UI, player text, or changelog changes; wide high-speed curves no longer nudge sideways on split, and beside-track follows curves accurately.

4b. limits: ok
No stop rule uses a fixed speed or memory number (the 2.36 mm and 0.91 mm figures are from the worker's own master runs in [T-6145.md](file:///C:/Users/anita/projects/maps/.tw-trees/t6145/trainworld/notes/T-6145.md#L72-L79)). Deleting `split_plan_in`'s `0.99999` margin ([paths.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs#L583-L584)) is explicitly backed by the 1 mm floor as in `bridge.rs` `slice` ([bridge.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bridge.rs#L604)).

5. gaps: two minor notes, no blockers
- Readers table: `git grep` confirms all readers of `Piece::ground_radius`, `hold_ramps`, `beside::cut` (`scaled` is already in scope at [beside.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/beside.rs#L73-L76)), `Fit::radius`, and `RAIL_KEPT_M`. Minor inaccuracy: the table lists [draw.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/draw.rs#L90-L120) and [flyover.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/flyover.rs#L710-L716) as node-only callers of `split_plan`, when both actually use `first` and `second` (neither breaks; both benefit).
- Docs: R7 in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L71) is already 28 words, so adding the new scale clause should tighten the existing wording to stay within the 30-word limit ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L58)).
- Done command, fixtures, and tests: complete; scaling only the plane offsets in `ramped_curve` ([t4112_tests.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t6145/trainworld/sim/src/track/wasm/t4112_tests.rs#L42-L51)) keeps NYC byte-identical and puts Tallinn's 6900 m cut on the edge. No edit-pricing step added.

CHECK: PASS

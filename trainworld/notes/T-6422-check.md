VERDICT: simplest
- Model (b) keeps the entire new end-ramp rule in one place ([lateral.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/lateral.rs#L46-L102)), stores each record once at lay time ([ends.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ends.rs#L254-L257)), and avoids touching routing or turning a single's 80 m ease into a whole-piece drift.
- Keeping `old_ramp` beside `ramp_lens` is necessary so laid track, load-time conversion ([load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L198-L297)), pre-windowed saves ([decode.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/decode.rs#L1191)), E16 linked singles, and multi-track leads ([drawn.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/drawn.rs#L16-L25)) do not move.

2. edit time ok
- [ends.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ends.rs#L227-L263) adds one pass over each owed piece's keys (at most `MAX_TRACKS`) inside the existing `end_eases` loop; no whole-world scans, no new work per preview or save.

3. derived state: none
- Shape and ramp lengths are stored once on `TrackEase` when laid ([ends.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ends.rs#L256), [crossings.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossings.rs#L498)); nothing new to keep in sync after edits.

4. visible: a single jumping > 6 m (e.g. off an 8-track's outer slot) also stretches past 80 m under the unified rule, and a long multi-track piece (> 80 m) with both ends offset now blends smoothly over the whole piece instead of returning to centre in the middle.
- Singles moving <= 6 m (including off a quad's outer track) keep the exact 80 m smoothstep ([params.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/params.rs#L83), [offset_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/offset_tests.rs#L692-L703)); laid track, old saves, and player text are unchanged.

4b. limits: ok
- No fixed speed or memory stop-rule numbers (the new slope check compares against a single's 6 m / 80 m ease computed in the same test). No penalty, rule, or test limit is removed or loosened; affected 2+ track Linear/40 m expectations are rewritten to the new rule.

5. gaps: one real bug in the `drawn.rs` `end_ramp` delete, plus minor readers-table omissions.
- **Fix required — keep `n` in [drawn.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/drawn.rs#L16-L25) `end_ramp` and call `old_ramp(n, d, len)`:** the plan drops `n` assuming only 1-track `linked_end_offs` sets `Rail::ends`, but `Rail::moved_to` ([drawn.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/drawn.rs#L53-L57)) is called by `lead_ends` ([polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L213-L225)) on **multi-track** pieces (`Lead::piece`, `n >= 2`, e.g. [polylines_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines_tests.rs#L402-L428), [polylines_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines_tests.rs#L434-L440)). Hardcoding `old_ramp(1, ...)` would switch trains on multi-track leads to an 80 m Smooth ramp while `lead_into` ([polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L132-L147)) still draws the lead linearly over `TAPER_M` (40 m). Remove `end_ramp`'s `n` argument from Deletes.
- **Minor readers notes:** [wiki/tracks.md](file:///C:/Users/anita/projects/maps/trainworld/wiki/tracks.md#L11) also interpolates `TAPER_M` (still valid as `TAPER_M` stays for old ramps/leads); [offset_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/offset_tests.rs#L1182) (`snapshot_rails`) is a sampling helper that already includes stored ease bounds at `:1187-1194`, so `:1182` does not break.
- Done command, fixture, and edit pricing/charging (no post-edit step added; `end_eases` runs inside existing `end_ops`) are all sound.

CHECK: PASS WITH FIXES

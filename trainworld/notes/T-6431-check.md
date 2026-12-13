VERDICT: simplest
- `Rail` as moved by `lead_ends` is already the single geometry source ([drawn.rs:109-159](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/drawn.rs#L109-L159), [polylines.rs:183-195](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L183-L195)). Fixing `stroke_groups` ([polylines.rs:341-358](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L341-L358)) to key by moved end offsets and gate pairing on the `TRACK_PITCH_M + 0.05` limit ([polylines.rs:94](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L94), matching `pairLane` at [networkEdges.ts:190](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEdges.ts#L190)) resolves both causes in one file with no app or WASM ABI change and no repair pass.

2. edit time ok
- `line_polylines_in` ([polylines.rs:371-600](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L371-L600)) only runs when redrawn lines emit polylines, not per edit/trial/preview. Checking `mid_chainages` ([polylines.rs:74-78](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L74-L78)) for candidate pair groups reuses the same per-piece samples `sample_mid` already takes ([polylines.rs:83](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L83)).

3. derived state: none
- Grouping is computed on the fly in `stroke_groups` from `LineRow::rail` and not cached across edits.

4. visible: as asked
- Close in, lines whose tracks fan out past 4.05 m or whose rows diverge at a lead draw per track on that piece so they meet the next piece's line; elsewhere unchanged. No UI, rule, or figure changes.

4b. limits: ok
- No fixed speed or memory stop rules; no penalty removed. Rewriting `check_strokes`'s duplicate-stroke assert ([polylines_tests.rs:223-229](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines_tests.rs#L223-L229)) from stretch key to shape is named and required for split doubles, while plain-double pairing remains covered by `t6004_*` and `t6364_*` ([polylines_tests.rs:959-1156](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines_tests.rs#L959-L1156)).

5. gaps: minor non-blocking omissions only
- **Readers:** `git grep` matches the plan's table except `drawnBy` is also read in [networkLines.ts:1101,1145,1155](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L1101-L1155) and `LINE_PAIR` in [mend_tests.rs:921](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L921) and [polylines_tests.rs:959-1170](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines_tests.rs#L959-L1170); none break because the export format is unchanged and `networkLines.ts` already draws `drawnBy < 0` rows individually.
- **Test helper / wording:** `check_strokes` ([polylines_tests.rs:203](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines_tests.rs#L203)) currently takes `pts: &[[f64; 2]]` (stripping `lane` and `across`), so it needs the raw `LINE_PT_STRIDE` slice from `lv` to check the pair-half 1 mm invariant; in Rust `sample_mid` emits lane `1.0` (not `255`, which is the app's `Uint8Array` encoding).
- **Done command, fixtures, pricing, T-6017:** `scenes::straight` ([scenes.rs:413](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/scenes.rs#L413)) and `artifacts/trainworld/scratch/t6238/fetched/trainsworld-new-york-boblovespi-day-511.save` both exist; done commands match `trainworld/CLAUDE.md` (no route/capacity change); no edit-pricing path touched; no overlap with T-6017.

CHECK: PASS

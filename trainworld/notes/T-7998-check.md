VERDICT: simplest

1. **Simpler model:** Adding one row per existing table (`TrackKind::RubberTyred`, `TrainType::RubberTyred`, fleet 9, `TRACK_TYPES`, `STATION_KINDS`) with no parallel system or fallback is the simplest model. A row with no shader change would leave rubber-tyred track indistinguishable from regular track, against Anita's 12-24 call ([T-7581.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7581.md#L118)); reusing `F_HSR | F_BUSWAY` and the existing `v_wire` slot adds only a few lines in `STROKE_VS` and 0 in `STROKE_FS`.
   - rule: Rubber-tyred metro runs on its own track (joining only rubber-tyred track, at any level, with 60 m/level ramps, regular track prices, its own stations, and its own car pool); exceptions: none.

2. **edit time ok**
   - No new loops, scans, cache bypasses or whole-save work; every sim and app path is already table-driven by `TrackKind`, `family`, `join_group`, and `TrainType`.

3. **derived state: none**
   - `trackSpecs.ts` is generated from `params.rs` by `app_tables.rs` ([app_tables.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/app_tables.rs#L24-L88)), not runtime derived state.

4. **visible: as asked**
   - Track type, station kind, 10% ramps, higher running cost than metro, dark-middle look, tyre icon, and American spelling (`rubber-tired`) all match Anita's 12-23/12-24 calls ([T-7581.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7581.md#L30-L118)). Published play hides the track type and station kind (`next: true`), `pick: false` keeps it out of the line type picker, and `MoneyTab.tsx` only lists fleets with `owned > 0` ([MoneyTab.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/MoneyTab.tsx#L284)).

5. **limits: ok**
   - No fixed speed/memory numbers, no removed penalties or refusals, and no new or rewritten track rule rows (`R109` already covers it, [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L69)).

6. **gaps:**
   - **Missed 5th silent-fallback `select` string (and language count):** [en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L1814) `moneyTab.fleetName` is a `select` whose `other` branch is `{Boats}` — any language missing `rubberCars` will silently show "Boats". Add `moneyTab.fleetName` to the Traps list; also there are **16** message files in `app/src/i18n/messages/*.json`, not 17.
   - **Track test count on R109:** [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L69) already lists 5 tests for R109. Instead of adding a new test ("one test that rubber-tyred track refuses..."), extend [params.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/params.rs#L1266-L1279) `t4483_only_train_tram_and_high_speed_track_join_other_kinds` to cover `RubberTyred`, and extend [fleet_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/fleet_tests.rs#L451-L456) `t7691_a_lines_type_follows_its_stops_and_pick` for family 4.
   - **Stale symbol name & missing `ui.ts` type field (T-7930 is already on master):** [fleets.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/fleets.ts#L17-L19) uses `TYPE_FLEETS`, not `RAIL_FLEETS`. Also [ui.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/ui.ts#L268) `load()`'s return type needs `rubberPlatform: number` alongside `monorailPlatform`.
   - **Shader cap-discard risk on wide centre stripe:** [rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L935) runs `if (wire > 0.0 && past > 0.5 * v_wire.w + v_wire_hw) discard;`. With `v_wire.w = 0.0` and a solid 0.3-width stripe (`v_wire_hw = 0.15 * cw`), that discards the middle 30% of the round cap past `0.15 * cw` at loose track ends. Verify a loose end in the close-up screenshot (and check whether `!(bpShape && t <= 0.0)` at [rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L732) hiding the dark middle on zoomed-out blueprints/ghosts is desired).
   - **Guesses comment & budget row:** The guesses (`top_kmh`, `accel`, `dwell_s`, `riders_scale`, `max_cars`) live in one place (`params.rs`), but the plan should tell the builder to mark them as guesses in a comment there. Name the testing budget row (`App logic` + `Rust tests`) in "Test and run".

**Hard-look verification notes (checked, no other gaps):**
- **(1) Look bits:** `F_RUBBER = F_HSR | F_BUSWAY` has `F_TRAM` clear, so [drawnJoins.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/drawnJoins.ts#L84), [pick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/pick.ts#L216), and [lineAhead.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineAhead.ts#L150) do not treat it as tram; [visibility.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/visibility.ts#L91) and [rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L428) map it to `MODE_BIT.train`.
- **(2) Kind readers in `sim/` and `app/`:** Checked `TrackKind::`, `.family`, `join_group`, `TrainType::`, `quote_rows`, `TRACK_SPECS`, `TRACK_TYPES`, `STATION_KINDS`, `kindOf`, `specOf`. All station, crossover, corridor, rebuild, and validation logic uses `family` or `join_group` ([net/validate.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs#L481-L495), [net/edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L100-L176), [wasm/flyover.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/flyover.rs#L320) restricts auto-flyovers to family 0 like monorail, [upgrades.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/upgrades.rs#L66) already noted by the plan, [stateRowsParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.ts#L583) passes `node_kind >= 2`).
- **(4) Save, clips, undo:** Kind 6 (or 7 if T-7883 lands first) fits the 3-bit field in [encode.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/encode.rs#L326) and [decode.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/decode.rs#L513); older builds increment `*unknown` and fall back to `Regular`. Clips (`wasm/copy.rs`) use the save encoder/decoder; `FLEET_FIELDS` reads absent `fleetRubber` as 0 ([clockSaveOpen.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaveOpen.ts#L387)).
- **(9) Shared files:** Zero overlap with `t7790`, `t7977`, or `T-7995`; overlaps with `T-7996`/`T-7997` on `params.rs`, `app_tables.rs`, `money.rs`, `fleet_tests.rs`, `trackSpecs.ts`, `en.json`, `context.json` (plus `trackKinds.ts` with `T-7996`).

## Goals

- No goal id in T-7998's head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L427)).
- goals: none further away (R109 / Track 4 already covers non-rail/tram kinds joining only their own kind; Track 8 adds no rule row; Track 9 follows monorail's existing station-kind matching).

CHECK: PASS WITH FIXES

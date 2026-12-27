# T-7980 (`trainworld/notes/T-7980-plan.md`)

1.
VERDICT: simplest
Replaces the two-way tram/rail split (`buildPlatform`, `buildTramPlatform`, `TRAM_PLATFORM`, `autoProbe`, `tramSpot`) with table-driven `STATION_KINDS` rows pointing to `TRACK_SPECS` and one remembered-length table; old browser fields (`build.platform`, `build.tramPlatform`) stay read/written with no second model.
rule: A station kind stands on its own track family and uses that track's platform lengths (Monorail: 2 to 6 cars, 4 at first, under the next rules only); exceptions: Auto prefers overlapping track in order train, tram, monorail — keep (deterministic pick on overlap); Monorail is hidden without the next rules — keep (0.6 gate until T-7795).

2. edit time ok
App-only UI and snapping change; `stationAuto.ts` still runs one `snap` per pointer move, with no per-edit or whole-world scan added.

3. derived state: none
`stationTrack` and `stationOnTram` are reactive Preact `computed` signals derived from `stationKind`, with no manual cache or refresh points.

4. visible: as asked
Published play is unchanged (`stationKindShown("monorail")` is false when `nextRules()` is false; `modes.ts:121-126` resets a remembered hidden choice to `"rail"`, and `stationAuto.ts` only probes shown families). Under `?channel=next`, adds "Monorail station" after Tram stop as requested.

5. limits: ok
No fixed speed/memory stop rule, no loosened refusal or penalty, and no track-rule row added or rewritten.

6. gaps: four missed hardcoded `"rail" || "tram"` checks, two unlisted `tools.ts` readers, one `issues.ts` helper, and a missing doc heading for the new test:
   - [tools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L229): `stationChoice.value !== "rail" && stationChoice.value !== "tram"` immediately cancels open-ground monorail placement.
   - [tools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L583): `(k === "rail" || k === "tram")` skips `checkGhost` on mouse move for monorail.
   - [tools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L643): `(k !== "rail" && k !== "tram")` skips touch preview for monorail.
   - [ToolBar.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/ToolBar.tsx#L286): `applies = kind === "auto" || stationKind.value === "rail" || stationKind.value === "tram"` greys out the length stepper and templates when monorail is picked (plan cites only `:283, :307`).
   - [tools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L223) and [tools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L848) read `buildPlatform` and `buildTramPlatform` (missing from Production files' `#` list).
   - [issues.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/issues.ts#L35): `currentSpec` falls back to `onTram() ? TRACK_SPECS.tram : TRACK_SPECS.regular` instead of `stationTrack.peek()` when `tool.peek() === "station"`, so monorail refusals (`:40`, `:61`, `:177-179`) would read regular track's spec.
   - New test `game/stationKinds.test.ts` (plan line 44) is omitted from Production files and names no docs heading to cite (e.g. [ui-building.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-building.md#L809) `"Placing stations"`).
   - Verified notes: [clockSnapshot.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSnapshot.ts#L441) and [types.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/types.ts#L85) already carry `kind` on `StationInput` (so no worker edit is needed). Removing `TRAM_PLATFORM` and switching `ToolBar.tsx:307`, `StationInspector.tsx:497`, and `LineInspector.tsx:403` to `spec.platform` leaves `stepPlatform`, `PLATFORM_MIN_M`, and `PLATFORM_MAX_M` in [boarding.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/boarding.ts#L252-L256) unused. All planned worker commands are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L212-L311), and the App logic budget row matches.

Goals (T-7980): no goal id in task head. `goals: none further away` (published play is unchanged; under next rules, monorail uses the simulation's existing `StationFamily` refusal and adds no new refusal).

---

# T-7982 (`trainworld/notes/T-7982-plan.md`)

1.
VERDICT: simplest
Four numbers in `NEXT_TRACK_SPECS` ([params.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/params.rs#L567-L580)); every simulation reader already reads `kind.spec().ramp_floor`, [app_tables.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/app_tables.rs#L34-L42) does not emit `ramp_floor` to `trackSpecs.ts`, and [issues.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/issues.ts#L198) reads the floor from the simulation's `Geom:RampTooShort:<m>` string.
rule: Under the next rules, tram and busway ramps can be as short as 75 m per level and monorail ramps as short as 86 m per level (at 0.8 km/h per metre); exceptions: none (published play keeps 80 m and 100 m until 0.6).

2. edit time ok
Table values only; no extra per-edit work.

3. derived state: none
Static constants read directly via `TrackKind::spec()`.

4. visible: as asked
Published play is unchanged (`TRACK_SPECS` at [params.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/params.rs#L562-L564) is untouched and `NEXT` defaults to `false` at [params.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/params.rs#L586)). Under `?channel=next`, only Anita's 12-24 ramp floors change.

5. limits: ok
Loosens three ramp floors under next rules only (tram/street tram/busway 80 -> 75 m, monorail 100 -> 86 m) and names what they hold up (ramp speed at 0.8 km/h/m: 64 -> 60 km/h and 80 -> 69 km/h). No fixed speed/memory stop rule and no track-rule row added or rewritten.

6. gaps: four existing tests will fail under `agent_cargo.py test --full --next` (`TW_NEXT_RULES=1`), and three of them are in files not listed in the plan:
   - [params.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/params.rs#L1069-L1079) `t4484_on_sight_and_ramps_are_row_values`: needs `live_rules_for_test()` around the today-rules assertions (not just `next_rules_for_test()` for the new ones).
   - [geom.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/geom.rs#L1057-L1061) `ramps_take_the_room_they_have_and_set_their_speed`: asserts `TRAM_RAMP_FLOOR - 1.0` (79 m) yields `RampTooShort(0, 80)`; under `--next` (floor 75 m) it succeeds.
   - [ramp_speed_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/ramp_speed_tests.rs#L61-L63) `t4484_monorail_ramps_aim_for_135_m_down_to_100`: asserts 95 m monorail yields `Geom:RampTooShort:100`; under `--next` (floor 86 m) it succeeds.
   - [ramp_speed_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/ramp_speed_tests.rs#L108-L112) `a_short_ramp_is_steeper_and_slower_down_to_the_floor`: asserts `TRAM_RAMP_FLOOR - 5.0` (75 m) tram yields `Geom:RampTooShort:80`; under `--next` (floor 75 m) it succeeds.
   - The plan should list `geom.rs` and `wasm/ramp_speed_tests.rs` in Production files and approve wrapping their today-rules assertions in `live_rules_for_test()` (matching [tram_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tram_tests.rs#L2805) and [fleet_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/fleet_tests.rs#L416)).
   - Minor note: plan line 22 cites `geom.rs Ramps::of` for laid-piece validation, which is pre-T-7959 (after T-7959, laid pieces store `EdgeData.ramps` and `net/validate.rs` checks stored ramp lengths directly). `agent_cargo.py test --full` and `--next` are supported ([agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L1420-L1423)) and allowed ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L281)).

Goals (T-7982): no goal id in task head. `goals: none further away` (shorter ramp floors only accept more layouts under next rules; published play is unchanged).

---

# Extra questions

- **Does published play stay as it is?** Yes for both T-7980 and T-7982 (`nextRules()` / `NEXT` gates every change).
- **T-7982 — already-built or stored ramps:** Unchanged. After T-7959, laid pieces store their ramp spans (`EdgeData.ramps`) and `derive_with` uses them directly without re-fitting; even on today's master, `Ramps::of` ([geom.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/geom.rs#L510-L516)) keeps the piece's `edge_ramp` as `per_level` and only lowers `floor`, so existing ramps keep their positions, lengths, and speeds until edited.
- **T-7982 — saves made under the next rules:** Open normally under `?channel=next` ([clockSaveOpen.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaveOpen.ts#L40) writes `rules: "next"`, [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L287) calls `use_next_rules()`), and are already refused by published play at the header check ([saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L646): `h.rules === "next" && !nextRules()`).

CHECK: PASS WITH FIXES

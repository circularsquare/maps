1. **simpler exists: cap `fit` by `net.line_type(l).spec().max_cars as u32` in `build_line` ([sim/src/track/service/build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L507-L509)) instead of clamping `d.cars` inside `set_line_type`.**
   - Step 4 proposes clamping `d.cars` in `set_line_type` so a 16-car train switched to Metro becomes 12. That is a repair step on one edit and is also broken for `d.cars == 0` ("the most that fits", the default for every line at its platform cap and what [app/src/game/world.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/world.ts#L375) sends whenever the stepper reaches `cap`): `0.min(12)` stays `0`, so `build_line` (`if want == 0 { fit }`) still runs 16 cars on 320 m platforms, and lengthening a platform later also bypasses 12.
   - Capping `fit` in `build_line` (`net.cars_fit(...).min(net.line_type(l).spec().max_cars as u32)`) — and `line_cars_cap` ([sim/src/track/wasm.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm.rs#L684-L691)) — stores `d.cars` once as requested (matching [sim/src/track/wasm/lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L275-L276) and `LineTopSpeed`), handles `0`, switch, stepper, and platform resize in one place, and needs no mutation on `set_line_type` (one undo still restores both type and 16 cars).
   - rule: On a line at train stations, click Metro, Train, Intercity or High speed in the line panel to run that kind of train (up to its max cars and speed); exceptions: (a) High speed is hidden when disabled in the Modes window unless the line is already High speed — keep (Anita 12-26 + T-4334 1.1); (b) published play (`!nextRules()`) shows only Normal and High speed text buttons — keep (temporary 0.6 switch, deleted in T-7795).

2. **edit time ok**
   - `set_line_type` is one `Op::Line` edit re-timing one line, identical to today's `set_line_fast` ([sim/src/track/wasm/money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L315-L319)). No whole-world scan, skipped gate, or extra pass.

3. **derived state: none**
   - `picksFor(st)` is computed on render from `TRAIN_TYPES`, `nextRules()`, and `modeShown("hsr")`; nothing new is cached or saved.

4. **visible: as asked**
   - Under `nextRules()`, four icon buttons in the line panel, their hovers, and Metro's 12-car cap match Anita's 12-24/12-26 calls ([notes/T-7581.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7581.md#L58), [L89-L91](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7581.md#L89-L91), [L139](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7581.md#L139)). Note: step 3 must be explicitly guarded by `nextRules()` so published play's hovers don't change.

5. **limits: ok**
   - No fixed speed/memory stop rules, no penalties/rules/test limits removed or loosened, no track rule rows added or rewritten.

6. **gaps:**
   - **Step 4 `d.cars == 0` bug** (see item 1): clamping `d.cars` in `set_line_type` leaves `cars == 0` lines running >12 cars on >240 m platforms, and stepping a Metro up to 12 sends `cars: 0` ([app/src/game/world.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/world.ts#L375)). Also [app/src/workers/clockEdits.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockEdits.ts#L586-L589) only caps `op.cars` for `tram` (`255` otherwise).
   - **Step 3 `carsBought` check**: [LineInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L534) currently checks `fast !== st.fast`. Checking `type !== st.type` would wrongly show `carsBought` when hovering Metro/Intercity on a Train line; it must compare fleet pools (`fleetKind`), and `TRAIN_TYPES` in [app/src/game/trackSpecs.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/trackSpecs.ts#L24-L33) does not currently export `fleet`.
   - **Step 3 published-play guard**: step 3 does not guard the new 3-line hover behind `nextRules()`, which would alter published play's `lineInspector.normalTip` / `lineInspector.fastTip`.
   - **Wrong file paths**: Production files lists `trainworld/app/src/ui/icons.tsx` (does not exist; icons are in [trainworld/app/src/map/icons.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/icons.tsx)), and Test and run names `fleet_tests.rs` without its `tests/` folder ([sim/src/track/wasm/tests/fleet_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/fleet_tests.rs)).
   - **Step 9 wrong reader citations**: [LineGroup.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineGroup.tsx#L1-L37) and [RelatedStops.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/RelatedStops.tsx#L1-L208) do not read `fast` on master. Meanwhile [app/src/game/boarding.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/boarding.ts#L241) reads `line.fast` (omitted from landing 4 B's list) and [LineInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L921) reads `st.fast`.
   - **Unstated T-7981 dependency for `trainPicks.test.ts`**: `T-7984` only lists `{after:T-7928}` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L438)). On master, `modeShown("hsr")` always returns `true` ([app/src/game/modes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/modes.ts#L97-L101)) until T-7981 lands, so testing "high speed turned off" needs T-7981 or an injected `hsrShown` flag.
   - **Missing docs heading for new test**: `trainPicks.test.ts` doesn't name the docs heading its comment will cite (should cite `docs/ui-inspectors.md` "Schedule and trains").
   - **Missing `--next` suite run**: for a feature behind `nextRules()`, the plan doesn't include running the existing Rust test suite once with `--next` (`agent_cargo.py test --next`) before reporting.
   - **Allowlist & budget**: all commands (`agent_cargo.py test`, `npm run check`, `npm run test:ts`, `play.mjs`) are allowed by [tools/worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L212) and match the App logic (+ Rust tests) budget row.

## Goals

- No goal id in `T-7984`'s head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L438)).
- **goals: none further away** (no new track or station refusals, no save/performance/map regressions).

## Specific questions

### 1. Does published play stay as it is?
- Mostly yes (text buttons Normal / High speed stay under `!nextRules()`, and hiding `TrainType` on monorail affects nothing buildable), with **two caveats**:
  1. Step 3 doesn't guard the new 3-line hover behind `nextRules()`; without that guard, published Normal / High speed hovers change.
  2. Step 5 (`LineTopSpeed.tsx:18` `kindTop = TRAIN_TYPES[st.type].topKmh`) lowers a tram line's speed-limit stepper cap in published play from 160 to 75 km/h — matching what the sim already clamps `set_line_limit` to.

### 2. What changing the kind does to a running line, and whether each is Anita's call
- **Trains**: Metro, Train, and Intercity share pool 0; High speed uses pool 1 ([sim/src/track/params.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/params.rs#L740), [wasm/money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L568-L575)). Metro caps length at 12 cars (excess cars become pool-0 spares). In Trains mode train count stays fixed; in Headway mode `settle_train_counts` recalculates train count for the new round trip ([sim/src/track/world/settle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/settle.rs#L238-L295)).
  - **Anita's call**: Yes — shared pool (`notes/T-7581.md:91`: `"3. yeah"`; `notes/T-7581-plan.md:24-26`: A3, `"A switch converts nothing and costs nothing itself; a line kept to a headway that switches to a slower type needs more trains and pays for those, as switching to high speed does today."`), Metro 12 cars (`notes/T-7581.md:58`: `"i think metro should be allowed to be 12 cars"`).
- **Money**: Switching within pool 0 costs $0 itself; if Headway mode needs more cars than pool 0 spares (or switching to High speed needs pool 1 cars), `commit_edit` charges the shortfall and refuses if cash is short ([sim/src/track/world/history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L164-L177)). Running cost updates to the new type's `(run_train_km, run_car_km)` ([wasm/money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L579-L587)); fares stay normal for Metro/Train/Intercity and HSR for High speed.
  - **Anita's call**: Yes — A3 (`"3. yeah"`, `notes/T-7581.md:91`) and A4 (`"4. yeah idk. seems fine to me."`, `notes/T-7581.md:93` for the guessed rows).
- **Timetable**: `Op::Line` keeps the line's route (no re-search), re-times runs with the new `top_kmh`, `accel`, and `dwell_s`, and re-settles headways/counts; an exact daily timetable is kept and synced ([world/ops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L806-L841), [world/settle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/settle.rs#L289-L295)).
  - **Anita's call**: Covered by A3 and her 12-23 call (`notes/T-7581.md:34`: `"we should also be able to switch lines pretty easily between normal/metro/commuter since they should run on same track"`), reusing `set_line_fast`'s existing timetable behavior.
- **Undo**: `set_line_type` uses `EditMode::recorded()` ([wasm/edits.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L151-L154)), so one Ctrl+Z restores the previous `LineData` via `Op::RestoreLine` ([world/ops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L823)). Cars bought are never refunded on undo (they stay as spares), and undo charges/refuses only if restoring needs more cars than owned ([world/history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L198-L218), [wasm/edits.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L394-L401)).
  - **Anita's call**: Existing game undo rule (not a separate call in `T-7581.md` / `T-7581-plan.md`).

### 3. Steps resting on code landing 4 hasn't written yet
- **Step 1 (`trainPicks.ts`)**: landing 4 A (`TRAIN_TYPES` gaining `metro` and `intercity` in `trackSpecs.ts`), landing 4 B (`LineStats.type`), plus **T-7981** for `modeShown("hsr")` to actually be toggleable.
- **Step 2 (`LineInspector.tsx` `TrainType`)**: landing 4 A (`set_line_type` in sim) and landing 4 B (`st.type`, `lineType` edit op, pending field name).
- **Step 3 (Hover)**: landing 4 A (`metro`/`intercity` rows in `TRAIN_TYPES`) and landing 4 B (`st.type`, `trainKind(m, type)`, `fleetKind` on `type`).
- **Step 4 (Longest train)**: landing 4 A (`TrainType::Metro` with `max_cars = 12`, `set_line_type`, `LineData.pick`) and landing 4 B (`st.type`).
- **Step 5 (`LineTopSpeed.tsx`)**: landing 4 A (`metro`/`intercity` `topKmh`) and landing 4 B (`st.type`).
- **Step 6 (`stretchTip` / reason 0)**: landing 4 A (`TrainType::Metro` `top_kmh = 100` feeding `line_run_top`).
- **Step 8 (Names elsewhere)**: landing 4 A (`wasm/service.rs` `line_mode` returning 0 for Metro/Intercity) and landing 4 B (`vehicle.ts` `modeOf`).
- **Step 9 (Remaining `fast` readers)**: landing 4 B having migrated `.fast` first.
- **Test (`fleet_tests.rs`)**: landing 4 A (`Metro`, `Intercity`, `set_line_type`).
- *(Only step 7, `map/lineTool.ts`, is explicitly unchanged.)*

VERDICT: FAIL - redo simpler: cap `fit` by `net.line_type(l).spec().max_cars as u32` in `service/build.rs` (and `line_cars_cap`) instead of clamping `d.cars` in `set_line_type`, then re-read against landing 4's landed code with the path, hover-guard, fleet-pool, T-7981, and `--next` test fixes above.
CHECK: FAIL

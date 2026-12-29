VERDICT: simplest

1. **Simplicity**
   - rule: Each transit mode keeps its own default headways for new lines; a cable car cabin's gauge fills straight to 10 seated riders with slight per-trip rider variation, cable car stations show 0.5 and 1 km (mi) rings, zero surcharges are hidden, and cable cars use raspberry at the left of mode-split bars; exceptions: Train, Metro and Intercity share the train headway default because they are picks on one rail line (keep); cabins use a straight 0-to-10 gauge while other modes keep the seats/rated/crush two-band gauge because all cabin riders sit (keep).
   - No old model is kept beside the new one; old saves keep their five headway keys and the four new modes start unset.

2. **Edit time**
   - edit time ok
   - App-only; no Rust or edit-path loops. Part 3's jitter pass runs once per hour slice when trips arrive in [rendererTrains.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererTrains.ts#L322-L328) / [sync](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererTrains.ts#L356-L398), linear in the hour's loads. (Drop the plan's "report its milliseconds on the big save" — outside the App logic budget and `CLAUDE.md` counts work rather than timing seconds.)

3. **Derived state**
   - derived state: none
   - `headwayKind` is a pure lookup over `TransitMode`, `stationRings` reads `stationTrack.peek()`, and Part 3 adjusts `BoardHour.loads` once on arrival before `trainStands` and `loadTex` (invalidated by `dropOldLoads` as today).

4. **Unasked visible extras**
   - visible: Part 3 applies fake rider jitter to trains, trams, buses and ferries too, whereas Anita asked while looking at cable cars ("every car" before T-8117's "cabin" wording); scope Part 3 to cabins only, or wait for her yes before applying it to other modes.

5. **Limits**
   - limits: ok
   - No fixed speed/memory stop rule, no penalty or refusal loosened, no track rules touched.

6. **Gaps**
   - gaps:
     - **Part 3 placement (`readBoardHour`)**: [clockMoney.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMoney.ts#L516) also calls `readBoardHour` in the clock worker (where trips and `world` do not exist; it reads `queues`/`events` only). Jitter must run right after `readBoardHour` in [rendererTrains.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererTrains.ts#L325) (or [sync](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererTrains.ts#L367)), not inside `readBoardHour`.
     - **Part 3 full-rim boundary**: `a = min(1.5 * sqrt(L), L, C - L)` lets a non-full vehicle (`L < C - 0.5`) jitter to `>= C - 0.5` (e.g., `L = 9` on a 10-seat cabin reaches `9.5..10` for `z >= 0.5`), triggering the red "Full" rim ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L1813)), red hover ([networkTips.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkTips.ts#L106)), and `"Full"` state ([TrainInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainInspector.tsx#L127)) when it is not full. Cap `a` by `Math.max(0, C - 0.5 - L)` when `L < C - 0.5` (and keep `a = 0` when `L >= C - 0.5`).
     - **Part 2 vs TrainInspector**: [TrainInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainInspector.tsx#L126-L148) still uses `seats = 1.83, rated = 6.67, crush = 10` for cabins, showing tick marks and `"Standing"` at 3/10 (and `"Crowded"` at 7/10), disagreeing with Part 2's all-seated 0-to-10 cabin gauge.
     - **Missing file & readers in Part 1**: [context.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/context.json#L4161-L4166) is missing from Production files (needed for the 4 new `schedule.defaultTitle*` keys). Plan also omits naming [clockEdits.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockEdits.ts#L206-L220) (`withKindHeadways`), [clockEdits.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockEdits.ts#L466-L467) (`copyLine`), and [clockDemand.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockDemand.ts#L750-L753) (`newLineRows`) — all safe via `railKind` / `keyof NewHeadways`.
     - **Two inaccurate claims about master**: (a) Plan line 17 says an older build opens a save with the new headway keys — true for local saves (`cleanNewHeadways`), false for shared saves ([sharedSave.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/sharedSave.ts#L72) rejects unknown keys in `newHeadway`). (b) Plan line 53 says `TRANSIT_TYPES` order "also says the lists' order" — false; [modes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/modes.ts#L49-L81) owns list order independently.
     - **Tests, budget & scene instruction**: Plan does not name the two new test file paths, the `npm run test:ts --prefix trainworld/app src/<path>.test.ts` command ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L14-L15)), or the docs headings their top comments will cite; does not drop the out-of-budget big-save ms timing ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L119)); and omits the fixture / `"if it doesn't reproduce in 2 runs, stop and report the shape you need"` line for the game run.

## Goals
- Task T-8212 has no `{goal:...}` tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L252-L254).
- goals: none further away

CHECK: PASS WITH FIXES

## Extra checks
1. **Default headway readers & old saves**:
   - Every reader verified: [saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L85-L97), [sharedSave.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/sharedSave.ts#L72) (reads `NEW_HEADWAY_KINDS`), [trainTypes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/trainTypes.ts#L31-L32), [newHeadway.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/newHeadway.ts#L16-L56), [newLine.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/newLine.ts#L48-L52), [clockEdits.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockEdits.ts#L198-L220) (`railKind`, `withKindHeadways`), [clockEdits.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockEdits.ts#L380-L467) (`addBusLine`, `addFerryLine`, `addLine`, `copyLine`), [clockDemand.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockDemand.ts#L750-L753) (`newLineRows`), [clockSaveOpen.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaveOpen.ts#L413), [schedule.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/schedule.tsx#L375-L391), [en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L4188-L4192), and [context.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/context.json#L4161-L4166).
   - An old save (local or shared) opens identically on this build: its five keys are preserved and the four new modes start unset.
2. **Part 3 on every vehicle vs cabins only**:
   - Readers of `BoardHour.loads`: [TRAIN_VS](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L1801-L1808), [networkTips.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkTips.ts#L100-L106), [TrainInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainInspector.tsx#L92-L128), [TrainStops.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainStops.tsx#L53-L70), [stationLife.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationLife.ts#L259-L265), and [trainStands](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/boarding.ts#L337-L342). No sum, alert, save, money calculation ([clockMoney.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMoney.ts#L516) only reads `queues`/`events`), or standing check reads `loads`; [trainFollow.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainFollow.test.ts#L54) builds a mock `BoardHour`.
   - Disagreements if applied to every vehicle: (a) `TrainInspector.tsx:113-122` averages `tripLoad` over the hour for `"Typical <vehicle>"`, which drifts on low-frequency lines (2-4 trips/h); (b) a non-full vehicle near `rated` or `crush - 0.5` can flip `"Standing"` -> `"Crowded"` or `"Full"` (with red rim) while crowding dots and Traffic view say not full; (c) `stationLife.ts:264` computes `off = Math.max(0, before + on - after)` mixing jittered loads with unjittered `boardedAt`, spawning fake alighting faces/sounds at zero-alighting stops.
   - **Safer for cabins only**: yes — matches Anita's cable car request, avoids `"Typical train"` drift and threshold flips on other modes, and with the `C - 0.5` clamp keeps non-full cabins from showing full.
3. **`TRANSIT_TYPES` order**:
   - Only read inside [transitModes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/transitModes.ts#L22-L157). `noShares` is private, never saved, never sent, and only indexed via `TRANSIT_TYPES.indexOf`/`map`. Nothing outside mode-split bars (`transitParts`) moves.

PASS WITH FIXES — simplest model that works.

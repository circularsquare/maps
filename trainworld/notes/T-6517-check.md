VERDICT: simplest
Unifying `hop_reaches(.., true/false)` into one 0-1 BFS `hop_way` ([lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L1266-L1413)), computing reasons 1–3 on demand in `route_faults` ([gap.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/gap.rs#L476-L510)) using `check_line` + `line_gap` ([validate.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs#L598-L618), [invariants.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/invariants.rs#L139-L145)), and deleting `brokenReason` ([oneWay.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/oneWay.ts#L14-L32)) and `BROKEN_TIP` ([TroubleList.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/TroubleList.tsx#L34-L40)) gives one sim judge and no stored fault state.

2. edit time ok
Nothing runs inside an edit, trial, or preview: `route_faults` runs only on demand for the selected broken/refused line or broken lines while Issues is open ([routeFaults.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/routeFaults.ts#L100-L116)), and `first_blocked` ([lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L1266-L1275)) does one search per hop where it did two.

3. derived state: none
Faults are computed from live track state per call; `routeFaults.ts` keeps the same per-`world.version` query cache as T-6515 ([routeFaults.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/routeFaults.ts#L98-L137)), and deleting `brokenReason` removes a stale-path reader.

4. visible: as asked
Matches landing 3 of [loose-ends-design-2026-12-14.md](file:///C:/Users/anita/projects/maps/trainworld/notes/loose-ends-design-2026-12-14.md#L36-L50) and [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L909-L912) (one-way + turn-back rings/alerts, T-6139, dropping "Add a crossover near the end station", splitting E2 "offer both" to a follow-up task).

4b. limits: ok
The timing stop rule compares `routeFaults` against `markerTiers` in the same run (no fixed speed or memory number); no penalty, rule, or test limit is removed; 0 track rule rows added or rewritten.

5. gaps:
- **`stopMarkers.ts` skips `refusedAt` on one-way clicks:** at [stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L1333-L1337), clicking a station with tier `"oneWay"` (tier 11, including T-6139) shows `refuseMark` and returns early without calling `if (this.line?.stops.length) refusedAt(this.line.num, Number(id));` (unlike `refused === "cut"` at [stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L1343-L1348)). Without that call, `routeFaults` is never queried and no ring is drawn on click. Fix: add that `refusedAt` call in `stopMarkers.ts` and list `stopMarkers.ts` in Production files.
- **`t5419-tallinn-invariants.mjs` assert:** [t5419-tallinn-invariants.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t5419-tallinn-invariants.mjs#L395) checks `why === 'noRoute'` (not `why !== 'trackGone'`), so updating the `reason` probe at line 86 must either return `'noRoute'` when no gap fault is found or update line 395 to match.
- Minor: `NoWayBack` is also constructed at [crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L1209) (unaffected). Every other reader in the plan's table (`hop_reaches`, `first_blocked`, `track_steps`, `pair_gap`, `route_faults`, `line_gap`, `faultText`, `brokenReason`, `BrokenReason`, `BROKEN_TIP`, `BROKEN_TEXT`, `stopMarkers.wrongWay`), the `l10n.mjs drop` path ([localization.md](file:///C:/Users/anita/projects/maps/trainworld/docs/localization.md#L34-L36)), the Leeds save fixture, and the done command check out; no mode/setting starts off and no edit-pricing step is added.

6. goals: none further away
T-6517 carries no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L909). Diagnostics only: no track behaviour, refusal, rollback, rule count, or edit-path cost changes.

CHECK: PASS WITH FIXES

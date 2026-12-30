VERDICT: simplest

1. **Simpler model**
   - No parallel old path or post-edit repair. `ComplexUpgrade` reuses `upgradeCellState` ([upgradeRules.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/upgradeRules.ts#L103-L132)) instead of its own partial BRT check ([StationUpgrades.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/StationUpgrades.tsx#L234)), and `routeRefusal` unifies all five bus/ferry save refusal sites.
   - `rule: Every refused edit tells the player why, and a complex's upgrade button only prices and edits stations that can take that upgrade; exceptions: none`

2. `edit time ok`
   - App-only UI/notice changes; no sim work, no whole-world scans, no cache skipped. Filtering `ComplexUpgrade` is over one complex's members and avoids an empty `upgradeCosts` query when none qualify.

3. `derived state: none`
   - No new cache, table, or synced copy. `ComplexUpgrade` calls `upgradeCellState` ([upgradeRules.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/upgradeRules.ts#L103-L132)), the same function `StationUpgrades` and `CrowdingUpgrades` already use.

4. `visible: as asked`
   - Fixing the broken complex Parking lot / Waiting room buttons and surfacing existing bus/ferry refusal reasons fixes bugs without adding unasked controls. The two new English strings (`Ports can't have this upgrade.`, `Bus stations can't have this upgrade.`) wait for Anita's wording check as noted in the plan and [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L588).

5. `limits: ok`
   - No fixed speed/memory numbers, no penalty/rule/test limit removed or loosened, and no track rules changed.

6. `gaps: minor fixes needed`
   - **Callers & master claims verified**: `addPorts` ([clockDemand.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockDemand.ts#L737-L751)) has only two callers ([clockEdits.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockEdits.ts#L402), [L411](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockEdits.ts#L411)), both in the plan; all cited lines in `wasm/upgrades.rs`, `net/stations.rs`, `busDraw.ts`, `ferryDraw.ts`, `en.json`, and `context.json` match master; all commands (`npx tsc --noEmit`, `node trainworld/checks/i18n.mjs`, `npm run test:ts --prefix trainworld/app src/game/<name>.test.ts`) are allowed in [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L210) and fit the App logic budget.
   - **Fix 1 — Docs heading for new test**: `issueTexts.test.ts` is a new non-track test and needs the docs heading its top comment will cite (e.g. [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L3848) or [ui-windows.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-windows.md#L738)). Note also that importing `issues.ts` pulls in `world.ts` and `../i18n`, so `issueTexts.test.ts` should `import "./testBrowser"` (as [rowDot.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/rowDot.test.ts#L4) does).
   - **Fix 2 — Game check fixture / stop rule**: Step "One game look once there is room" doesn't name a scene library fixture or include `"if it doesn't reproduce in 2 runs, stop and report the shape you need"`.
   - **Fix 3 — Preact hook order in `ComplexUpgrade`**: Returning `null` when `st.length === 0` must happen after `useClockQuery(nums.length ? ... : null, ...)` (or skip rendering `<ComplexUpgrade>`), so hooks aren't called conditionally.

## Goals
- T-8305 has no goal id in its head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L587)).
- `goals: none further away` (checked all of [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md); no new refusal, rollback, or undone edit).

## Extra questions
- **Does the new test hold for every code `sim/` can return today?**
  - **Yes for every `Issue` code reachable in play via `issue_kinds()`** ([wasm.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm.rs#L620-L652)) once the four (`NotAtPort`, `NotAtBrtStation`, `PortBerth`, `NoSuchKeep`) are added: all 72 `Issue` variants in [net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L972-L1128) (with `NoTrackStop` sent as `BrtStop`/`PortStop`), all 5 `GeomIssue` variants ([geom.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/geom.rs#L286-L297)), all 3 `Cable` (`Branch`, `Shared`, `Pair`) and 3 `AddTrack` (`Tight`, `NoFit`, `Crossover`) `why` strings, all 5 `join_group >= 1` `TrackKind`s (`Busway`, `Monorail`, `RubberTyred`, `Cable`, `Maglev`) for `JoinsOwnOnly:`/`KeepsKind:`, plus `Money:*:*`, have texts in [issues.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/issues.ts#L39-L218).
  - **Caveats**: (1) [rebuild.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/rebuild.rs#L859) could emit `KeepsKind:{Regular,HighSpeed,StreetTram,Tram}` if `set_edges_kind` were ever called with a non-group-0 target kind, which has no entry in `issues.ts`, though the app's `edgesKind` ([protocolEdits.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/protocolEdits.ts#L126)) only sends group-0 kinds (`1 | 2 | 3`) today. (2) Non-`Issue` codes (`TrainMove:*` from [schedule.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/schedule.rs#L192), `Clip*` from [clockEdits.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockEdits.ts#L439-L441)) are handled in `trainMove.ts` and `clips.ts`, not `issues.ts`. (3) Reading only top-level `Issue` variant names from `net.rs` won't catch a future missing sub-kind (`Geom:*`, `Cable:*`, `AddTrack:*`, `JoinsOwnOnly:*`, `KeepsKind:*`) unless the test checks sub-kinds too.
- **Does the parking lot part agree with [T-8284-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8284-plan.md)?**
  - **Yes.** [T-8284-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8284-plan.md#L38-L39) explicitly delegates the complex Parking lot price-vs-edit split (with a port or bus station) to T-8305. Step 1 filters `ComplexUpgrade`'s list with `upgradeCellState` before both `upgradeCosts` and `stationUpgrade` (while keeping legacy removable BRT `parkRide` as `"on"`, matching [upgrades.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/upgrades.rs#L58)), so price and edit match.

CHECK: PASS WITH FIXES

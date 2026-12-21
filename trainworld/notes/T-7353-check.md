VERDICT: simplest
- Folding ports in [stateRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRows.ts#L694-L717) and [stateRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRows.ts#L790-L824) through one shared `complexSource` helper in [stateRowsParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.ts#L343-L351) removes the lone-station special case and the duplicate pick in `patchNames`, and lets every reader use `complexTitle`. No old model is kept beside a new one.

2. edit time ok
- No whole-world scan inside a loop, no skipped cache/gate, and no whole-save work per edit. Incremental reads only pass touched/flagged ids to `complex_members`, and [kept.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L764-L776) already flags every member of a changed group (ports included).

3. derived state: none
- `hub`, `complexNames`, `heads`, `sizes`, and `apart` already exist in [stateRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRows.ts#L100-L112) and are maintained by `foldAll`/`foldSome` and verified by `namesDiffer` ([stateRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRows.ts#L853-L860)); this only includes ports in the existing fold.

4. visible: as asked
- Matches [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L577-L579) ("A station complex shows the same name everywhere, whichever part it is opened from", following her 12-21 "do whatevers consistent"). Switching [stationCircles.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stationCircles.ts#L75-L108), [achievements.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/achievements.ts#L473-L489), and [CityDetails.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/CityDetails.tsx#L158-L161) to `complexTitle` directly fulfills that goal; the bus station `new_own` note is deferred.

5. limits: ok
- No fixed speed/memory stop rule, no penalty/rule/refusal/test limit removed or loosened, and 0 track rule rows changed.

6. gaps: two minor plan fixes
- **Master result for standing check:** [T-7353-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7353-plan.md#L66) schedules `node trainworld/checks/incremental-state-rows.mjs` with "(it should pass on master)" rather than an observed result on master (line 3: "Nothing was run"), and [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L183-L190) says no standing checks in a worker's tree outside save changes unless explicitly justified. Record its master result before launch (or drop it if sticking strictly to the App logic budget row).
- **Changelog area:** [T-7353-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7353-plan.md#L55) proposes `--area other --fix`; `other` exists in [changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L56-L58), but [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L66) and [changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L56-L57) specify the closest area (e.g. `schematic`) or `bug` for a fix that fits no area.
- **Verified ok:** All readers of `isStation`, `shows`, `complexTitle`, `headOf`, `complexSize`, `oldApart`, `complexName`, and `.hub` match the plan; ports cannot be unbound via UI ([SettingsTab.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/SettingsTab.tsx#L363), [StationInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/StationInspector.tsx#L328)); `building_first` skips ports ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L104-L107)); all planned commands are permitted by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L205-L209) and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L491-L503); the copied fixture [t7348_port_names.mjs](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7348/t7348_port_names.mjs#L1-L207) exists and the 2-run stop rule is present.

## Goals
- Task [T-7353](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L577-L579) carries no goal tag.
- goals: none further away (checked all goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L45)).

CHECK: PASS WITH FIXES

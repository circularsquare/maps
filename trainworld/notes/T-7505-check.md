1.
VERDICT: simplest
- One stored list of inactive city ids in the save header (`SaveHeader`) with one owner ([inactiveCities.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/inactiveCities.ts) via `stationZone` in [zonePlace.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/zonePlace.ts#L121)) and changes only on Save and reload. No old system is kept beside a new one.
- On the edge: WASM asking the app about each stop when building lines ([T-7505-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7505-plan.md#L87)) is justified over duplicating city footprints in Rust or repairing a separate line list on every edit/undo, provided answers are cached and an empty list skips the call.
- rule: A line runs only if it is built and none of its stops is in an inactive city; an inactive city's people and stations take no part in trips, and what is built there costs nothing to keep.; exceptions:
  - Building in an inactive city costs the normal price — keep (without it, players could build for free while inactive and then activate).
  - Loans go on — keep (loans are network-wide, not per city).
  - Trains stay owned and reserved for their lines — keep (without it, activating could require rebuying trains or refuse on low cash; also asked in the plan's "For you").
  - Earned achievements stay — keep (matches existing achievement rule).
  - Track over a border belongs to the city its middle is in — keep (existing upkeep-split rule; avoids splitting edge geometry).

2. edit time ok
- An empty inactive list skips the stop-inactive check, guarded by `edit-work.mjs` on Landing 1 ([T-7505-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7505-plan.md#L87), [#L152](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7505-plan.md#L152), [#L164](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7505-plan.md#L164)).
- With a non-empty list, stop lookups are cached (`stationZone` in [zonePlace.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/zonePlace.ts#L121-L128) and WASM-side cache) and run only for lines being rebuilt, not a whole-world scan inside a loop.

3. derived state: WASM stop-inactive lookup cache (`sim/src/track/inactive.rs`), `LineSvc::built`, and `cs.upkeepRegions` at load
- The WASM stop-inactive cache must be keyed by coordinates (or cleared on station move/replace and load) so dragged/replaced stations cannot keep a stale answer; recomputing across the JS/WASM boundary on every stop would add edit overhead.
- `LineSvc::built` is recomputed in the line builders alongside `running` ([build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L481), [#L576](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L576), [#L677](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L677), [#L726](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L726)), and `cs.upkeepRegions` ([clockWorked.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockWorked.ts#L73), [#L155](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockWorked.ts#L155)) is already derived state now also populated at load when the list is non-empty.

4. visible: The "Deactivate all" / "Activate all" button, the "Memory: about X GB now, about Y GB after" estimate line in the bar, and keeping inactive lines' trains reserved (affecting fleet counts) were not in Anita's 12-22 words ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L548-L551)) and wait for her yes ([T-7505-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7505-plan.md#L16-L18), [#L199-L201](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7505-plan.md#L199-L201)).

5. limits: ok
- All stop rules compare against master or all-active in the same run (`edit-work.mjs`, NYC empty-list trip diff, big saves one-city vs all-active in the same run; [T-7505-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7505-plan.md#L153), [#L161-L166](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7505-plan.md#L161-L166)). No fixed speed/memory limit, no removed penalty/refusal, and no track-rule row changes.

6. gaps: 5 small plan fixes needed before launch
- **Missing reader of `s.running` vs `s.built` in sim:** [ops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L804) passes `s.running` into `set_line_with_service`/`put_line_with_service` -> `d.built_view(self, id, running)` ([edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L511)); editing an inactive built line needs `s.built`, and `world/ops.rs` is missing from Landing 1's file list ([T-7505-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7505-plan.md#L138)).
- **Missing file in Landing 1 list:** Trap 1 cites [demandClientCache.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientCache.ts#L428) ([T-7505-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7505-plan.md#L81)), but `demandClientCache.ts` is omitted from Landing 1's worker file list ([#L140](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7505-plan.md#L140)).
- **Upkeep panel breakdown:** The table cites `upkeepPerHour()` at [clockMoney.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMoney.ts#L221), but `upkeepNow()` at [clockMoney.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMoney.ts#L224-L227) feeds `MoneyState["upkeep"]` and needs the same adjustment so the Money panel matches what is charged.
- **Missing master result for `held-saves.mjs`:** Landing 1 runs `held-saves.mjs` ([T-7505-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7505-plan.md#L151)), but the plan does not record master's result for it (line 3 notes nothing was run).
- **App unit test doc pointer:** Rust tests in `sim/src/track/service/` are exempt under `UNKEYED` ([track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L154)) and use `double_line()` from [test-scenes.md](file:///C:/Users/anita/projects/maps/trainworld/docs/test-scenes.md#L30), but if the new upkeep app test ([T-7505-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7505-plan.md#L147)) is put in a brand-new `app/src/**/*.test.ts` file, `unpointedNewTests` ([track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L190-L205)) requires a top-of-file `docs/*.md "<heading>"` comment (name an existing `.test.ts` file or the doc heading it will cite).
- Verified ok: all other cited files and line numbers match master, all `LineStats["status"]` readers are covered, save-header `headerUnread` refusal matches [saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L374), [#L638](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L638), and the planned checks fit the testing budget and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py).

## Goals
- T-7505 has no goal tag in its head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L548)).
- goals: none further away

CHECK: PASS WITH FIXES

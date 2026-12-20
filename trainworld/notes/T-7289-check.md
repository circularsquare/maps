VERDICT: simplest
The app keeps one constant Mercator `Frame` (`makeFrame(NEW_GAME_FRAME)`), removing `setWorldFrame`, `worldFrameEpoch`, `LEGACY_FRAME`, `lcc()`, `syncFrame`, `frameSpec`, `apiIn`, and the `frame` fields on worker messages rather than maintaining mutable frame state. Splitting L1 (app) from L2 (moving ~150 Rust tests from Equirect to Mercator) is justified by the separate Rust test-expectation risk.

2. edit time ok
Removes `worldFrameEpoch` checks, `frame` serialization on snapshots/messages, and the first-load epoch bump; adds no scans or per-edit work.

3. derived state: none
The game frame becomes a constant, removing mutable frame state (`world`, `worldFrameEpoch`, `cs.frame` rewrites, `framed` in [realRoute.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/realRoute.worker.ts#L624-L634), `focusFrame` in [demandQueries.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandQueries.ts#L217), and `frameSeen` in [commuterView.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/commuterView.ts#L192)).

4. visible: as asked
Old saves still convert on load via `TrackApi.convert_save_frame` with `old-frame-<slot>` backup; no new strings or changelog items.

4b. limits: ok
No fixed speed or memory numbers in stop rules (L1 compares line count and station positions against master in the same run), no penalty/rule/test limits removed (`t125-frame-check.mjs` only tested deleted TS `lcc` and `LEGACY_FRAME`; Rust `lcc_matches_proj` stays), and 0 track rule rows added or rewritten.

5. gaps: missed readers in `checks/` (including the Done command's `held-saves.mjs`), missed `app/src/` callers of removed `frame` fields, and a subtle `dropCells` eviction bug if `:epoch` is dropped.
- **Breaks the Done command & standing checks:**
  - [held-saves.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/held-saves.mjs#L219-L251) (`:219, :238, :251`) and [held-saves.test.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/held-saves.test.mjs#L179-L181) import `trackFrameKind` and `frameKindNumber` (both deleted/renamed in L1); update them to `isMercTrack` and `MERC_FRAME_KIND`.
  - [t4153-net.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t4153-net.mjs#L64-L97) (`:64, :97`) imports and calls `syncFrame` from `clockState.ts` (deleted in L1).
  - [diagram-saves.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/diagram-saves.mjs#L44-L46) builds `frameSpec` with `'lcc'` and calls `app.makeFrame(frameSpec)`; deleting `lcc()` from [frame.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/frame.ts#L55) makes `makeFrame` silently fall through to `equirect` for LCC saves (`SAVES.ne`, `T-125-northeast.save`) until L2 converts on `api.load`. Convert non-Merc saves before `api.load` in `diagram-saves.mjs` (or guard it).
- **Missed `app/src/` files/callers (missing from Changes and Production files; will fail `npm run check`):**
  - `Service.frame` / `NetworkSnapshot.frame` / `DemandNetwork.frame`: [demandCache.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandCache.ts#L175) (`svc.frame`), [demandPack.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandPack.ts#L93-L146) (`:93, :146`), [demandLodState.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandLodState.ts#L262) (`next.frame`), [demandClientPacks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPacks.ts#L414-L417) (`nearOf`, plan only listed `stationsAhead`), [demandClientCores.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientCores.ts#L189) (`Service.frame` field).
  - `realRoute.worker.ts` `route` message also carries `frame` ([realRoute.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/realRoute.worker.ts#L39), `:740`, not just `trace`), and its two senders are missed: [realSnap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/realSnap.ts#L377) and [streetSnap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/streetSnap.ts#L409).
  - `stationsAhead` plumbing in [main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L1006-L1011); `ToCommuters` `cells` sender in [commuterView.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/commuterView.ts#L243); `frameOf()` helper in [demandQueries.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandQueries.ts#L83) (used at `:478, :1326`).
- **Subtle cache-eviction bug:** in [demandQueries.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandQueries.ts#L484-L515), removing `worldFrameEpoch` from `otherCells` keys (`:484, :495`) breaks `dropCells` at `:513` (`k.slice(0, k.lastIndexOf(":")) === id`) unless `dropCells` is simplified to `this.otherCells.delete(id)`.
- **Minor stale references:** [coords.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/coords.ts#L2) comment mentions `setWorldFrame`; [t3903-view-fields.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t3903-view-fields.mjs#L24-L51) keeps dead `frame` entries.

6. goals: none further away
Task `T-7289` has no goal tag in its head line ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L1014-L1017)). No goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) becomes less true; no refusal, rollback, or undone edit is added.

CHECK: PASS WITH FIXES

VERDICT: simplest

1. **Simplicity & rule:** Smallest useful set (freehand lines in 4 colors, 1 thickness, eraser, clear, session undo/redo, hideable in Settings, stored once as `drawings?: number[][]` in `SaveHeader`, no text/shapes/schematic, no parallel old model).
   rule: With the pencil tool, drag to draw freehand lines in four colors, drag the eraser to remove lines, or clear and undo them, and hide both drawings and pencil in Settings; drawings are free, ignored by trains, saved with your game, and stripped from Community shares; exceptions: 50,000-point cap (keep — bounds save size and memory).

2. **edit time ok**
   No track edit, sim, or demand path reads or writes `drawings`; the worker does not broadcast `drawings` in `sendMoney()` ([clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L1048-L1053)).

3. **derived state:** MapLibre GeoJSON source rebuilt from `drawings` on change and `style.load` (matching `showReach` in [realNetwork.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/realNetwork.ts#L214-L233)), plus a small live-stroke source while dragging so the full list isn't re-uploaded per pointer move. Required by MapLibre; storing coordinates once in `game/drawings.ts` is the simplest owner.

4. **visible: as asked** (design awaits Anita's yes on the 3 open questions in [T-3654-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-3654-plan.md#L26-L29), matching [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L223) "a design to you first").

5. **limits: ok**
   No fixed speed/memory stop rule, no loosened rule/penalty, no track-rule rows touched.

6. **gaps:**
   - **Pointer clash with Rotate map:** `followRotation` in [mapView.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/mapView.ts#L118-L122) disables `map.dragRotate` for `"blueprint"`, `"bus"`, `"ferry"`, `"building"`, `"fares"`, not `"draw"`. With Rotate map on, right-drag panning while drawing will also rotate the map. Add `&& t !== "draw"` to [mapView.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/mapView.ts#L121). (Other track tools do not clash: `nodeDrag.hit` checks `select`/`track` at [nodeDrag.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/nodeDrag.ts#L103), `tools.ts` right-click checks `track` at [tools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L259), `trackHover` hides for non-build tools at [trackHover.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackHover.ts#L466), and `BlueprintBar` hides via `barPick` at [blueprintPick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/blueprintPick.ts#L495). Undo in [main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L976-L994) does not clash.)
   - **Typecheck break on `Tool`:** `ClickMode` in [ToolBar.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/ToolBar.tsx#L37-L42) requires every `Tool` (except `"select"`) in `CLICK_MODE_COLOURS` ([palette.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/palette.ts#L351-L365)). Add `draw` there.
   - **Escape & hide edge cases:** Wire `drawTool.cancel()` into Esc in [main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L872) (so Esc mid-stroke cancels the stroke before [tools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L679-L689) leaves the tool), and exit `"draw"` if `display.drawings` is unticked while the pencil is active.
   - **Wrong older-build claim ([T-3654-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-3654-plan.md#L57)):** `headerUnread` in [saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L383-L386) ([architecture.md](file:///C:/Users/anita/projects/maps/trainworld/docs/architecture.md#L947-L953)) refuses any save with a `level` and an unknown header field (`SAVE_NEWER`), rather than opening and dropping it. That is actually safer: omit `drawings` when empty so saves without drawings stay compatible, and add `drawings: true` to `HEADER_FIELDS` ([saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L372-L375)).
   - **Missing worker wiring:** On-open messages are sent in [clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L878-L882) (like `diagramCities`), not only `clockSaveOpen.ts`; also clear `drawings` on `fresh` real-network starts ([clockSaveOpen.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaveOpen.ts#L353)) and `newGame` ([clockSaveOpen.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaveOpen.ts#L486)).
   - **No existing `sharedSave.ts` unit test ([T-3654-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-3654-plan.md#L77)):** No `sharedSave.test.ts` exists on master (only the browser check [t3734-load-gap.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t3734-load-gap.mjs#L131) imports it). Plan a new `app/src/game/sharedSave.test.ts` citing its docs heading (`docs/architecture.md` "Format and compatibility"), run via `npm run test:ts --prefix trainworld/app src/game/sharedSave.test.ts` (allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L210), alongside `npm run check` and `gates.mjs`). Name the changelog area (`schematic`, per [changelog-style.md](file:///C:/Users/anita/projects/maps/trainworld/docs/changelog-style.md#L12)).

## Goals

- No goal tag on `T-3654` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L221)).
- goals: none further away

**Summary for your questions:** Yes, this is the smallest useful set; track undo and track pointer tools do not clash once `mapView.ts:121` (`dragRotate`) and `main.ts:872` (Esc cancel) are included; old saves (no `drawings` field) and shared saves (`forShare` + `copyFromShare` both stripping `drawings`) are safe, though older builds will refuse (not silently drop) a save that contains drawings.

CHECK: PASS WITH FIXES

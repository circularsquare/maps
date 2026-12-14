VERDICT: simplest
Sharing `stopRowAdd` ([ui.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/ui.ts#L407)) and the `+` control / `useRowAdd` hooks from [ExactStops.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/ExactStops.tsx#L31-L91) while keeping `FerryPorts` ([BusInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/BusInspector.tsx#L149-L228)) separate avoids both a duplicate control and a merged row model.

2. edit time ok
No sim, worker, or save changes; `FerryDraw.add` ([ferryDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ferryDraw.ts#L898-L909)) splices one port and splits one leg via `wayPlace` ([ferryDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ferryDraw.ts#L416-L428)) before the existing `berthKey`-keyed `reroute()` ([ferryDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ferryDraw.ts#L325-L345)), and `publish()` skips writes during waypoint drags ([ferryDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ferryDraw.ts#L731)).

3. derived state: `ferryDraft.ports` ([ferryDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ferryDraw.ts#L87)) mirrors `FerryDraw.ports` for the inspector
Single-writer UI projection (`publish()` called from `changed()` and `p.naming.then`, cleared in `clear()` at [ferryDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ferryDraw.ts#L280)); `stopRowAdd` is existing transient UI state with no save footprint.

4. visible: as asked
Matches her 12-13 request ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L654-L656)): ferry Edit route moves Ports to the top and adds "Add a stop after" on intermediate rows, leaving buses untouched and deferring waypoints, row removal, bottom `+`, and non-editing `+`.

4b. limits: ok
UI/app-logic change only; no fixed speed/memory stop rule, and no penalty, rule, or test limit is removed.

5. gaps:
- Screenshot path ([T-6445-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6445-plan.md#L112)): `artifacts/trainworld/T-6445/` is outside Astra's writable `sandbox_roots` ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L125), [L217-L227](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L217-L227)); write to `artifacts/trainworld/scratch/<tree>/` instead.
- Late-naming race ([ferryDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ferryDraw.ts#L809)): `publish()` called from `p.naming.then(...)` must guard `if (!this.active)` (or `this.ports.includes(p)`), otherwise a name resolving after `clear()` ([ferryDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ferryDraw.ts#L280)) will overwrite `ferryDraft.value = null`.
- Header polish ([BusInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/BusInspector.tsx#L517-L520)): hide `<span class="right muted small">{t("cityDetails.boardingsToday")}</span>` while `drawing` is true (matching [LineInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L890)), since boardings are omitted during draft editing.
- Minor: `wayPlace(w, leg?)` ([ferryDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ferryDraw.ts#L416-L418)) should bypass `this.appending()` when `leg !== undefined`, and `place()` ([ferryDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ferryDraw.ts#L1253-L1256)) currently draws the dashed ghost line from `end.berth` rather than between the armed row's surrounding ports.
- Verified by `git grep`: all readers of `exactRowAdd`, `ferryDraft`, `FerryDraw.add`, `FerryDraw.wayPlace`, and `FerryPorts` / `.ferry-ports` match the plan's table (no missed callers; [t2899-loops.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t2899-loops.mjs#L275) only reads `.ferry-ports li .stop-hit` when not drawing); done commands and pricing (`FerryDraw.price` / `finish` at [ferryDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ferryDraw.ts#L1070-L1083), [L1132-L1145](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/ferryDraw.ts#L1132-L1145)) are sound.

CHECK: PASS WITH FIXES

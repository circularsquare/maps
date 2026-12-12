VERDICT: simplest
The probe adds no game code: it logs the already-posted `m.state.ms` in a copy of [t6269_steps.mjs](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/bench6269b/t6269_steps.mjs) and reads the already-populated `cs.timing` in a Node copy of [t4153-net.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t4153-net.mjs).

2. edit time ok
No production files in `app/` or `sim/` are modified.

3. derived state: none
Scratch-only measurement scripts; no game state is added.

4. visible: as asked
The probe changes nothing the player sees; the follow-up fix plan will wait on the probe's table.

4b. limits: ok
The probe's stop rule is one held run of Part A and two Node runs per case of Part B; the later fix's stop rule compares master re-saved against `v0472` in the same run (within 20%, matching [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L131-L133)). No penalty, rule, or test limit is removed.

5. gaps: Part A's `&trips=off` flag does not disable demand on `?new=1`, and the head old-save run count is inconsistent
- **`&trips=off` is ignored with `?new=1` (silently breaks the H1/contention arm):** [t6269_steps.mjs](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/bench6269b/t6269_steps.mjs#L39) opens `?debug=1&new=1&demandWorkers=3&v=...`. In both master ([StartMenu.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/StartMenu.tsx#L50-L54), [StartMenu.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/StartMenu.tsx#L73)) and v0.4.7.2 (`1270443ae:trainworld/app/src/ui/StartMenu.tsx:50-54,69`), `choiceFromUrl()` returns early on `if (on("new"))` without setting `noTrips: true` (`q.get("trips") === "off"` is only checked on the `if (load)` branch). So [main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L227-L228) (`1270443ae:main.ts:224-225`) will still call `startDemandPool(true)` in both builds. Dropping the demand ready-wait on that arm ([T-6269-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6269-plan.md#L77-L79)) would then fire `import` while the new-game demand pool is still booting. Fix before launch: open the trips-off arm through the `?load=` path (where `trips=off` sets `noTrips: true` in both builds) or otherwise prevent demand from starting, and assert in the script that `window.twDemand` is absent so it cannot fail silently.
- **Head old-save row count mismatch:** [T-6269-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6269-plan.md#L80) and [T-6269-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6269-plan.md#L144) ("16 loads plus 2 exports") run head on the old save once per save (to produce the export), whereas [T-6269-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6269-plan.md#L91-L92) asks for a 2-run mean for `head old save` with both trips on and trips off. Clarify which one the script should run.
- **Verified OK:** `s.ms` is set before `netForPost`/`postState` in both master ([clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L921-L923), [protocolState.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/protocolState.ts#L645)) and v0.4.7.2 (`1270443ae:clockMain.ts:803`); `cs.timing` is populated unconditionally ([clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L585-L943)) so Part B's Node laps work; `{ kind: 'export', share: true }` writes standard gzipped `encodeSave` bytes ([clockSaveOpen.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaveOpen.ts#L38-L45), [saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L502-L511)) readable by `t4153-net.mjs`; both `artifacts/trainworld/perfbench/dist/v0472` and `beta96ab` exist.

CHECK: PASS WITH FIXES

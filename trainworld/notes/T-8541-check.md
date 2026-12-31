VERDICT: simplest

rule: In a centred window, Escape cancels a box you are typing in first (or reverts an edited fare area name), then lets go of a picked train or Add point, then closes the window; exceptions: none.
- **Four `Modal` props all have real users:** `label` (2: [SchedulePanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/SchedulePanel.tsx#L515-L554), [CrowdingPanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/CrowdingPanel.tsx#L908)), `headCls` (3: `"sp-title"` in all three), `onEscape` (2: Schedule's `pickedTrain` at [SchedulePanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/SchedulePanel.tsx#L463), Fares' `fareAdding` at [AdvancedFares.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/AdvancedFares.tsx#L197)), `onKey` (3: `undoKeys` in all three).
- **`useTyped` removes more than it adds:** [TypedValue](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/widgets.tsx#L164-L194), [LevelStepper](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/widgets.tsx#L338-L393), and [HoursBox](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/schedule.tsx#L567-L605) duplicate ~55 lines of `draft`/`done`/`fresh`/focus/Enter/Escape boilerplate; sharing it via a ~22-line hook drops ~45 lines and avoids cramming ~5 single-use markup/string props into `TypedValue`.
- **Escape order & focus:** `useTyped` stops propagation and calls `preventDefault()` on Escape (fixing [schedule.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/schedule.tsx#L601)); `af-name` ([AdvancedFares.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/AdvancedFares.tsx#L112-L114)) reverts a changed name and stops the key (note: must call both `stopPropagation()` and `preventDefault()` so `<dialog>`'s native `cancel` does not fire); checkboxes let Escape reach `Modal`; `undoKeys` ([fareUndo.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/fareUndo.ts#L121-L127)) runs via `onKey` and leaves text fields alone (`keyIsTheirs`). All three windows mount `<Modal open ...>` only while open, so [useModalDialog](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Modal.tsx#L35-L46) restores focus on close identically to master.
- **Other `Modal` callers & look:** Every `.sp-close` rule is scoped under `.sp-title` ([style.css](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/style.css#L291-L292), [style-screens.css](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/style-screens.css#L515-L521)), so the 12 existing `Modal` callers do not change. All three windows keep the exact `<dialog>`/`saves-head sp-title`/`sp-close`/`cp-switch` classes and flex-child order; no standing check reads those selectors.

2. edit time ok
- App UI only; no simulation, edit-path, or whole-world work touched.

3. derived state: none
- No new caches, mirrors, or synced state; `useTyped` holds only transient in-box draft text while typing.

4. visible: as asked
controls: none new
- Matches T-8541's goal in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L442-L444) ("Escape in a box cancels only the box"); no strings added or changed, no visual changes.

5. limits: ok
- No speed/memory numbers, penalties, refusals, or track rules touched.

6. gaps: none
- Every reader count and line number in Section 4 matches master: `useModalDialog`/`useOutsideClose` (all 7 files), `undoKeys` (3 callers, owner [fareUndo.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/fareUndo.ts#L121)), 12 untouched `Modal` callers, `TypedValue` (3 callers), `HoursBox` ([schedule.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/schedule.tsx#L458)), `LevelStepper` ([widgets.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/widgets.tsx#L314)).
- Verification commands (`npm run check --prefix trainworld/app`, one `play.mjs` run + 1 screenshot on the typical save) are worker-allowed and within the App logic / UI budget ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L118-L119)); changelog area `scheduling` is valid ([changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L60)); doc headings exist ([ui-windows.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-windows.md#L586), [ui-panels.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-panels.md#L1008)).

## Goals
- T-8541 has no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L442).
- goals: none further away

CHECK: PASS

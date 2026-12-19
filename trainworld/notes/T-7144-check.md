1.
VERDICT: simplest
Every moved setting keeps its single stored owner (`display.usUnits` stays a boolean in [ui.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/ui.ts#L107) and [ui.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/ui.ts#L210); the new Metric / US units `Segmented` reads and writes it directly like Light / Dark in [SettingsTab.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/SettingsTab.tsx#L225)). Only JSX grouping, two toggle tooltips in [widgets.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/widgets.tsx#L386-L421), one search alias key in [SettingsSearch.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/SettingsSearch.tsx#L34), i18n keys, and docs change.

2. edit time ok
Settings panel UI, tooltips, i18n, and docs only; no world, sim, or edit path is touched.

3. derived state: none
`usUnits`, `legacyTime`, `faces`, `stationDotSize`, `stationCircleSize`, and `stationNameLang` are unchanged in [ui.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/ui.ts); controls read and write them directly.

4. visible: as asked
Matches her 12-19 list in [T-7144.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7144.md); the unavoidable layout side effects (empty `.level-head` gap when nothing is hidden, unaligned slider bars under Demand bubbles, Language staying at the top, and "Stations up close" holding Sound/Volume until T-7146) are already called out in the plan's "Not asked for" section.

4b. limits: ok
No speed or memory stop rules, no removed penalties/rules/test limits, and no track rules added or rewritten.

5. gaps: two minor doc/context references missed
- Code readers verified against `git grep` (`settingsTab.units`, `stationDots`/`dotSize`, `stationCircles`/`circleSize`, `settingsTab.show`, `widgets.levelAndUp`/`levelAndDown`, `LevelToggles`, `ModeToggles`, `usUnits`, `legacyTime`, `stationDotSize`, `stationCircleSize`, `stationNameLang`): all match the plan's readers table; no checks or callers break ([t3768-panel-gaps.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t3768-panel-gaps.mjs#L251) only looks up the unchanged `"Game"` heading). Done command matches [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L182) (UI, text, CSS); no new off-by-default setting and no edit pricing path.
- Fix 1: [ui-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-map.md#L992) says `Both are on by default and set in Settings (Stations up close).` (Faces moves to Show here; T-7146 will touch Sound next).
- Fix 2: [context.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/context.json#L2300) for `settingsTab.showAll` still says `next to the Show label over the level and mode rows` after the Show label is deleted.

6. goals: none further away
T-7144 has no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L381-L384), and regrouping Settings rows/labels does not affect any goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md).

CHECK: PASS WITH FIXES

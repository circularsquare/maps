VERDICT: simplest
One signal (`linePalette: string[] | null`) plus a computed (`paletteColours`) in [ui.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/ui.ts#L264), persisted in the existing `trainworld-ui` localStorage effect ([ui.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/ui.ts#L762-L770)), with `presets` dropped from [ColourPicker.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/ColourPicker.tsx#L59-L66) and its only two callers ([LineTitle.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineTitle.tsx#L136), [GroupInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/GroupInspector.tsx#L231)). No repair step or save-format change.

2. edit time ok
Main-thread UI state only; no world scan, cache bypass, or sim/save work. The existing `effect` in [ui.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/ui.ts#L762-L770) already writes `trainworld-ui` on setting changes.

3. derived state: none
`paletteColours` is a pure `computed` over `linePalette` (falling back to `LINE_PALETTE` in [palette.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/palette.ts#L10-L11)), and armed removal mode is local `useState` in `ColourPicker`.

4. visible: as asked
Matches Anita's 12-19 request ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L388-L390)): `+` and `x` squares in the swatch grid, armed state for one-click removal, `x` disabled when empty, no unrequested reset button or extra chrome.

4b. limits: ok
No fixed speed/memory stop rules, no penalty/rule/test limit removed, and no track-rule rows added or rewritten.

5. gaps: Escape capture conflict with parent editors; wrong doc file named; validate `saved.palette` on load
- Readers table matches `git grep` for `LINE_PALETTE` ([colourPick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/colourPick.ts#L4), [logoNetwork.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/logoNetwork.ts#L12), [palette.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/palette.ts#L10), [LineTitle.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineTitle.tsx#L6), [GroupInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/GroupInspector.tsx#L20)) and `ColourPicker`. Done command and UI budget row match.
- **Escape conflict:** Both [LineTitle.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineTitle.tsx#L94-L101) and [GroupInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/GroupInspector.tsx#L91-L98) attach a capture-phase `window` `keydown` listener when the editor opens that calls `e.stopPropagation()` and `setEditing(false)` on `Escape`. If `ColourPicker` only listens in bubble phase or registers its `Escape` listener when `removing` becomes true, pressing Escape will close the whole editor instead of cancelling `x` mode; register a capture-phase listener on mount (reading a `removing` ref) with `stopImmediatePropagation()` or coordinate with the parent `esc` handler.
- **Doc path:** Plan §9 points to `docs/ui-panels.md`, which has no picker/swatch mention; the picker swatches are documented in [ui-inspectors.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-inspectors.md#L315).
- **Load validation:** Validate `saved.palette` in [ui.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/ui.ts#L325-L327) (array of `#rrggbb` strings, normalized lowercase to match `hsvToHex` in [ColourPicker.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/ColourPicker.tsx#L140)), like `foldedSettings`.

6. goals: none further away
[TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L388) carries no goal tag, and this UI-only change touches no goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) (no refusal, rollback, or undone edit).

CHECK: PASS WITH FIXES

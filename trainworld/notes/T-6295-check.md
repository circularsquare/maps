VERDICT: simplest
Evidence: Unifies the three duplicate copies of direction action/hint rules ([TrackPicture.tsx:75-79](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/TrackPicture.tsx#L75-L79), [ToolBar.tsx:121-125](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/ToolBar.tsx#L121-L125), [trackHover.ts:357-360](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackHover.ts#L357-L360)) and three gesture dispatchers ([TrackPicture.tsx:87-93](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/TrackPicture.tsx#L87-L93), [ToolBar.tsx:133-142](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/ToolBar.tsx#L133-L142), [directionClicks.ts:29-38](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/directionClicks.ts#L29-L38)) into `blueprintPick.ts` + `TrackArrows.tsx`, and reuses `directTracks` / `setSlot` unchanged.

2. edit time ok
Evidence: UI and gesture wiring only; `canMakeAuto` already runs per row in [TrackPicture.tsx:78](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/TrackPicture.tsx#L78). No world scan, cache bypass, or per-edit sim work added.

3. derived state: none
Evidence: Only a local open flag inside `TrackArrows.tsx`; track direction state stays owned by `world` and `buildWays`.

4. visible: as asked
Evidence: Desktop mouse behaviour is unchanged; on touch, tapping the arrows opens a button popover with the existing direction actions, and Delete drops its `Ctrl+click` hover note ([toolKeys.ts:27-28](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/toolKeys.ts#L27-L28), matching Select).

4b. limits: ok
Evidence: Stop rule checks functional parity (tap flips track 1 and acts on the same tracks as right-click); no fixed speed/memory numbers and no removed penalties or test limits.

5. gaps: popover clipping/positioning in phone and tablet CSS, one unlisted check reader, and one extra stale doc passage
- **Popover clipping & placement (must fix in L1):** Rendering `DirectionsPop` directly inside `TrackArrows` with CSS-only positioning in `style-main.css` will break in three places:
  1. On phones, `.blueprint-bar` has `overflow-x: auto` ([style-screens.css:331-332](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/style-screens.css#L331-L332)), which forces `overflow-y: auto` and clips any `position: absolute` child.
  2. In `WayPicker`, `.tool-bar-pop` has `transform: translateX(-50%)` ([style-screens.css:348](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/style-screens.css#L348)), which traps `position: fixed` descendants inside `.tool-bar-pop`.
  3. On tablets (>600 px, plan line 60), `.blueprint-bar` and `.tool-bar` sit at the top of the map, so opening "above its picker" goes off-screen.
  Fix: portal `DirectionsPop` to `document.body` (or use top-layer `popover`), place it above or below the anchor via `getBoundingClientRect()` (as `FlagPicker` does in [Flag.tsx:96-106](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Flag.tsx#L96-L106)), and close on outside `pointerdown`.
- **Readers:** All app readers of `TrackArrows`, `TrackArrowRow`, `trackPicture.*`, `directTracks`, and `directionClick` match the plan's table. Unlisted check readers: [reads.mjs:103](file:///C:/Users/anita/projects/maps/trainworld/checks/lib/reads.mjs#L103) and [actions.mjs:371](file:///C:/Users/anita/projects/maps/trainworld/checks/lib/actions.mjs#L371) query `.track-picture g.tp-track`; keeping `g.tp-track` with `aria-label`/`aria-pressed` inside the touch `<button>` keeps `reads.mjs` working on touch as well as desktop.
- **Docs:** [ui-building.md:1189-1193](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-building.md#L1189-L1193) also still mentions the removed "Run trains one way" / "Reverse direction" / "Use automatic way" controls (plan only deletes `:973-976`).
- **Done command & fixture:** `npm run check`, `gates.mjs`, `i18n.mjs`, and `launchGames({ touch: true, size: [390, 844] })` ([play.mjs:255](file:///C:/Users/anita/projects/maps/trainworld/checks/lib/play.mjs#L255)) are all valid; no pricing/charging step added.

TEXT: keep all four ('Flip direction', 'Make one-way', 'Make two-way', 'Make automatic') — verb-first, plain words, no end periods, compact for phone buttons, and consistent with the existing `trackPicture.*` hovers ([en.json:2832-2835](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L2832-L2835)) and `text-style.md` ("reverse" stays reserved for trains reversing partway along a line).

CHECK: PASS WITH FIXES

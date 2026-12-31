VERDICT: simplest

1. Model & rule:
   - rule: On a phone, the real networks map opens zoomed to fill the window's height, build tools hide demand popups on tap, the Cities tab's achievement count and station titles wrap onto their own row, and (in B) the bottom tab takes full width while nothing is selected while Modes keeps sideways scrolling with four full columns; exceptions: `RegionGoals` passes no `openOn` and stays world-wide (keep: shows global progress), and `SchedulePanel` uses `.st-glyph` in a modal header and does not wrap (keep: modal title, not the narrow inspector).
   - No parallel system, old-save fallback, or stored state is added ([T-8582-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8582-plan.md#L9-L13)).

2. edit time ok
   - Item 1 ([regionMap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/regionMap.ts#L219-L240)) runs only when the Real Networks modal opens or resizes; item 2 skips demand-hover work on touch while a build tool is active; items 3–4 and Landing B are CSS-only.

3. derived state: none
   - Existing decision function for item 2: [main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L591) (`buildAbove`, wired into `hoverAbove.at` at [main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L602) and checked by `hoverAt` at [demandHover.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/demandHover.ts#L94)) already decides when a build tool suppresses demand hover. Adding `touchInput.peek() ||` in `buildAbove` reuses that single owner (where `isBuildTool`, `tool`, and `touchInput` are already imported at [main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L29) and [main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L84)) instead of re-checking `isBuildTool` in `demandHover.ts`.

4. visible: as asked (Landing A); Landing B's two layout changes (full-width bottom tab when nothing is selected, Modes keeping sideways scroll at four columns) already wait for Anita's yes ([T-8582-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8582-plan.md#L102-L108)).
   - controls: none new

5. limits: ok
   - No fixed speed/memory stop rules, no penalties or refusals removed, and 0 track rule rows added, rewritten, or removed.

6. gaps: three small fixes to the plan before building
   - **Item 2 owner & master claim:** [T-8582-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8582-plan.md#L50) says "`isBuildTool`, `touchInput`, both there" in `map/demandHover.ts`, but [demandHover.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/demandHover.ts#L1-L15) only imports `touchInput`, not `isBuildTool` or `tool`. Move item 2 to `buildAbove` in [main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L591) so `hoverAt`, `hoverRest`, and `trackHover` all see the same gate.
   - **Landing B empty inspector border/padding:** `#dock.dock-cols #inspector` sets `padding: 10px 8px 16px` and `border-left: 1px solid var(--rule)` ([style-screens.css](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/style-screens.css#L42), RTL at [style-screens.css](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/style-screens.css#L502)). When `#inspector:empty`, hide both `.pane-resize` and `#inspector` (`display: none`) alongside changing `grid-template-columns`, so no 1 px border strip remains.
   - **Landing B docs:** update both phone-split mentions in [ui-panels.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-panels.md#L114-L116) and [ui-panels.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-panels.md#L1171-L1172).
   - Verified on master: `regionMap` callers are only [RealNetworks.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/RealNetworks.tsx#L33) and [RegionGoals.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/RegionGoals.tsx#L25); `.st-glyph` readers are only [StationInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/StationInspector.tsx#L343) and [SchedulePanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/SchedulePanel.tsx#L540); `#inspector` is truly `:empty` when nothing is selected ([Inspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/Inspector.tsx#L24), [TrackInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrackInspector.tsx#L108-L112)); `.tp-controls .btn::before` touch target expansion is live in [style-main.css](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/style-main.css#L488-L496); checks match the UI budget row ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L118)) and worker allowlist (`npm run test:ts --prefix trainworld/app src/ui/rtlCss.test.ts`, typecheck, `play.mjs`, `changelog.py add`; [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L14-L16)).

## Goals

- No goal tag on `T-8582` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L92-L94)).
- goals: none further away

## For 0.6 (cut tomorrow evening): what to leave out

Leave out **Landing B — especially the full-width bottom panel when nothing is selected** (and hold Modes with it). It waits on Anita's yes anyway, and toggling the dock grid between 390 px and 156 px whenever selection changes flips `@container pane (max-width: 200px)` ([style-screens.css](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/style-screens.css#L53-L91)) across every tab right under the player's finger, with no real-phone testing before release. Landing A's four items are isolated and low-risk if you want them in 0.6; Landing B is better saved for after 0.6.

CHECK: PASS WITH FIXES

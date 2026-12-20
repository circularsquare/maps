VERDICT: simplest
[RelatedStops.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/RelatedStops.tsx#L105-L115) already has to measure DOM row centres because rows vary in height (`.tall`, wrapped names, interspersed passed-station rows), and [stopRowGuess.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/stopRowGuess.ts#L17-L53) mutates the DOM directly for instant clicks across all three views. Adding a `ResizeObserver` on `ul` (as in `useTightTimes` at [RelatedStops.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/RelatedStops.tsx#L36-L42)), collapsing `offsetHeight === 0` rows to the nearest displayed row, and excluding `.guess-out` in [style-inspector.css](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/style-inspector.css#L302-L303) fixes the fault in 2 source files without rewriting T-3232's click path.

2. edit time ok
No whole-world scan, no cache skipped, no per-edit save work. Measurement iterates over `:scope > li[data-r]` ([RelatedStops.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/RelatedStops.tsx#L110)) only on render or when `ul` resizes.

3. derived state: none
No new state to keep in sync after edits: `geo` ([RelatedStops.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/RelatedStops.tsx#L91)) already holds measured DOM geometry, gains a per-row visibility flag measured in the same pass, and is kept current by the `ResizeObserver` on `ul`.

4. visible: as asked
Matches the task goal in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L343-L345) ("A line's stop strip and dots end at its last stop, in every stops view"). No new controls or player text.

4b. limits: ok
Stop rules use pixel tolerances (about 75 px overrun before, within 1 px after), not fixed speed or memory numbers; no penalty, rule or test limit is removed; 0 track rule rows added or rewritten.

5. gaps: two implementation hazards to fix before/during build (readers table, done command, and fixture all match the code)
- **ResizeObserver stale closure**: the plan says to set up the observer "like `useTightTimes`'s" ([RelatedStops.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/RelatedStops.tsx#L36-L42), deps `[ref.current]`). Unlike `useTightTimes`, `RelatedStops`'s measure compares against `geo` and `pad` ([RelatedStops.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/RelatedStops.tsx#L113)); a one-time observer callback will capture stale initial `geo`/`pad` unless it calls through a ref updated each render (or uses a functional `setGeo((prev) => ...)` updater).
- **CSS specificity vs `.loop-end`**: replacing `:first-child`/`:last-child` at [style-inspector.css](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/style-inspector.css#L302-L303) with `:not(.guess-out)` and `:has(~ li:not(.guess-out))` gives specificity `(0,3,2)`, which overrides `.stops li.loop-end.top::before` and `.bottom::before` `(0,3,1)` at [style-inspector.css](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/style-inspector.css#L493-L494) and would clip loop-end caps unless `:where(...)` or `:not(.loop-end)` is used. (Also note [BusInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/BusInspector.tsx#L581) shares `.stops` + `.loop-end`.)
- Verified readers: `geo`, `rowY` ([relatedLayout.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/relatedLayout.ts#L45), [CrowdingPanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/CrowdingPanel.tsx#L457-L465)), `guess-out` ([stopRowGuess.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/stopRowGuess.ts#L18-L28)), `data-r` ([LineInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L733), [RelatedStops.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/RelatedStops.tsx#L110)), and `useTightTimes` all match the plan's table.

6. goals: none further away
T-6457 has no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L343), and this UI-only stop-list fix does not move any goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) further away.

CHECK: PASS WITH FIXES

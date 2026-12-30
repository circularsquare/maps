# T-8458: refusals show inside the window they came from
App only, on t8314's code; the other half of T-8454 (notes/T-8454-plan.md), in either order.
- New `ui/WindowNotice.tsx`: `NoticeText` (the text and its 7 s, moved out of `ToolNotes.tsx`) and `WindowNotice`, which the schedule window's `Frame`, line crowding and advanced fares draw under their heading, laid over the content so nothing jumps, `role="status"`. Each adds itself to a list while mounted: the last one draws, and the corner draws no notice while the list isn't empty. No locate button in a window (it covers the map).
- `fareUndo.ts`: undo and redo are no longer sent quiet, so a refused one says why, in the corner too. One with no reason stays silent.
- Auto-space uses `say(text, true)`. Its own message state, 7 s timer, `knock()` and the table's `alert` prop go.
- Can go wrong: a notice said just before a window opens moves into it, and back to the corner on closing within its 7 s. Fine. Strings: none new.
- Auto-space (`AutoSpace`, `onAlert`, `knock()`) is in `TrainMove.tsx`; `TrainTable.tsx` loses the unused `Alert` import.
- `SchedulePanel.tsx`, `TrainMove.tsx` and `docs/ui-windows.md` are T-8454's too: one after the other in one tree, never at once.
- Test (her save, `Downloads/trainsworld-hong-kong-day-18.save`; advanced fares by a refused Ctrl+Z, as fares themselves are hardly ever refused; two runs at most, then report): typecheck; one game run with a refused edit in each window, a refused undo, and one in the corner after closing; one screenshot.
## Production files
- `trainworld/app/src/ui/WindowNotice.tsx`
- `trainworld/app/src/ui/ToolNotes.tsx`
- `trainworld/app/src/ui/inspector/SchedulePanel.tsx`
- `trainworld/app/src/ui/inspector/TrainTable.tsx`
- `trainworld/app/src/ui/inspector/TrainMove.tsx`
- `trainworld/app/src/ui/inspector/CrowdingPanel.tsx`
- `trainworld/app/src/ui/AdvancedFares.tsx`
- `trainworld/app/src/game/fareUndo.ts`
- `trainworld/app/src/ui/style.css`
- `trainworld/docs/ui-windows.md`

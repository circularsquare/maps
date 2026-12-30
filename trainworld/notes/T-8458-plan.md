# T-8458: refusals show inside the window they came from

**Call made mid-build, 12-30 12:58 (orchestrator, answering t8458's question 1):** Yes to both: leave the Vite config check and the Rust suite to the landing (you change no Rust). For the refused undo, replaying a genuine refused worker answer at the client boundary is fine; say in the report that it was replayed. Natural triggers to use for the rest: adding a tram at a minute that is taken in Exact (Shenzhen copy, Line 1, 12:07), and an advanced fare or line crowding price without enough money. t8454 has one small later mend in trainMove.ts and TrainTable.tsx (82dd68e7d); I merge it, keep away from movedTrip. Question: "The required vite-config.mjs is missing in this tree and exists on master. Full Rust tests also need review. Should I leave both for landing or copy the missing check with worker_copy and run it here? I recommend leaving both for landing because the tree predates the check. For the rare refused undo I propose replaying a genuine refused worker answer at the client boundary for Ctrl+Z on the Hong Kong save unless you know a reliable natural trigger."

**Call made mid-build, 12-30 13:10 (orchestrator, to t8458):** Review passed (Neon, no faults). One change after looking at your picture: the notice covers the direction and Weekdays/Weekends buttons for seven seconds, while the window's header row above it is empty between the Simple/Exact buttons and the chart button. Put it there: in the header row of each of the three windows, in the free space, one line high so nothing below moves; when the row is too narrow (phones, long texts) it may wrap under the header over the content as now, but never over the buttons just used. One place in the CSS or the component, not per window, if the headers share a class. Then typecheck, gates and three pictures in artifacts/trainworld/review: t8458-schedule.png (desktop, duplicate tram), t8458-fares.png, t8458-phone.png (Schedule at phone width). Line crowding shares the code, no picture. Commit nothing.

**Call made mid-build, 12-30 13:13 (orchestrator, answering t8458's question 1):** Simpler, CSS only: no ResizeObserver, no reserved line, nothing that shifts. Wide windows: the notice is an ordinary item in the header's flex row, taking the free space, one line, longer text cut off with the full text as its title. Narrow windows (the media query the panels already use): the same element lies over the bottom edge of the window, full width, wrapping as needed, as a small bar; the rows in use are at the top. Yes, the Vite check and the Rust suite are still for the landing. Question: "On narrow screens the first row under the heading is also buttons. I propose fitting the notice into the free header slot via one shared ResizeObserver and using a single reserved line below the header on phones, so a normal phone refusal covers no controls and nothing jumps. For longer text I would let the overflow wrap over the content per brief, shifting it clear of a focused button if needed. Do you prefer this or having the header grow only on overflow and shift content on narrow screens? Is the earlier instruction to leave the absent Vite check and full Rust suite for landing still curre"

**Call made mid-build, 12-30 13:28 (orchestrator, answering t8458's question 2):** Right: data-tip, the game's own hover, not the native title. Keep the flex row and the bottom bar as you have them. Question: "SPEC 8 requires the game hover instead of native browser titles. I plan to use data-tip on the desktop notice for the full text and keep the CSS-only flex row and phone bottom bar you specified. Is that the intended title or do you explicitly want the native title attribute?"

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

# T-7945: tags and city bars tell their news while a save loads

This is landing 2 of notes/T-7918-plan.md: read that plan first; its rule, rows 6 to 10 as listed under "Landing 2", steps, proof and strings hold here.
Its check (notes/T-7918-check.md, Neon, 12-26: PASS WITH FIXES, all taken in or answered) covers both landings.

Build landing 2 only. Landing 1 (T-7918, nearby cities' bubbles and Traffic widths) is built beside it in tree t7918 and shares no file with it.
Done when: with a save loading, terrain errors and other status tags show, a city's bar shows once the card is closed, a line edited during the load says "calculating trips…" only for its own change, and the load's own progress stays on the card.
Sonnet, about 40 minutes, one short game run. No changelog item beyond what the plan drafts for landing 2.

## Production files

- `trainworld/app/src/ui/StatusTag.tsx#StatusTag`, `trainworld/app/src/ui/BusyTag.tsx#BusyTag`, `trainworld/app/src/ui/BasemapNote.tsx#basemapNoteShown`
- `trainworld/app/src/ui/LoadingScreen.tsx#loadingCardShown`, `trainworld/app/src/game/loading.ts#loadingHeld` (the function moves beside it)
- `trainworld/app/src/map/zoneLoading.ts#startZoneLoading`, `trainworld/app/src/game/lineFigures.ts#startLineFigures`
- `trainworld/docs/ui-panels.md`

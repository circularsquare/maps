# T-7464 plan: round A of the workers code health

**At landing (orchestrator, 12-22 14:45):** t3164, t3346 and t2125 fail in the tree. The review (artifacts/trainworld/review/t7464-T-7464-final-20261222141941582987-neon.md) finds from the code that this change can't cause any of them; master was not run. They are T-7468. Removing one deleted op name from tools/edit_bench.mjs is approved.

The findings themselves, with files and lines: notes/code-health-2026-12-22-workers.md, 1, 2, 4 and 10.

Build findings 1, 2, 4 and 10 of notes/code-health-2026-12-22-workers.md, and nothing else from it. The finder only read: check each claim against the code first, and drop one that is wrong with a line on why.
Finding 1: the upkeep total comes from the one place the clock charges from (`upkeep()[0]`), sent as `upkeep.total`. Trains finishing after service ends are NOT part of this task: the page's figures have no such part, and it is T-7466. The expected value in checks/t2125-edit-note.mjs may change for the port upkeep only: approved. Say how much profit drops on one real save with ports, by arithmetic or the game run.
Finding 2: no new player text; the unreadable clip gets the message the game already has for it.
Finding 4: before deleting an op, search checks/, tools/ and app/ again, and old saves' or undo history's stored ops too: one that a saved game can still hold stays.
Finding 10: only where it makes a file shorter. Skip the `edgeUpkeep` alias (four more callers) and `clockMain.ts`.
Production lines must go down overall. t7455 is landing and changes restart in clockMain.ts: stay out of it.
Raw changelog items for the profit figure and the clip message.

## Production files
- trainworld/app/src/game/profitEstimate.ts
- trainworld/app/src/game/clips.ts
- trainworld/app/src/game/periods.ts
- trainworld/app/src/game/world.ts
- trainworld/app/src/game/editNote.ts
- trainworld/app/src/game/moneyRules.ts
- trainworld/app/src/game/points.ts
- trainworld/app/src/game/pointsRules.ts
- trainworld/app/src/game/editCap.ts
- trainworld/app/src/game/pieceAhead.ts
- trainworld/app/src/workers/clockEdits.ts
- trainworld/app/src/workers/clock.worker.ts
- trainworld/app/src/workers/protocolEdits.ts
- trainworld/app/src/workers/protocolState.ts
- trainworld/app/src/workers/editTraits.ts
- trainworld/app/src/workers/clockMoney.ts
- trainworld/app/src/workers/clockWord.ts
- trainworld/app/src/workers/clockWordPieces.ts
- trainworld/app/src/map/buildSound.ts
- trainworld/app/src/ui/inspector/PurposeBreakdown.tsx
- trainworld/checks/t2125-edit-note.mjs
- trainworld/checks/t3164-unusable-oneway.mjs
- trainworld/checks/t3346-schedule-panel.mjs

## Done when
Typecheck, the app tests of the files touched and `gates.mjs --change fix` pass; one game run shows the edit note's profit on a save with ports equal to fares minus what the clock charges. The checks changed are run once each, on the save they already use; if one fails, run it on master before looking further, and stop after two runs. The orchestrator allows these three on top of the one game run. Pick the save with ports from artifacts/trainworld/scratch/t7363/ or perfbench/saves by its port count and name it.

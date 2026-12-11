# T-6127 plan: click a game-laid crossover to drop it

This is Landing 2 of notes/T-5834-plan.md (section "L2 changes (app)" and its L2 production files, the "L2" lines of
"Tests" and "Estimate"), checked with that plan (notes/T-5834-check.md). Landing 1 landed as T-5834 (fe2f9bc38): the
sim's `drop_auto_crossover` and `droppable_crossovers` exist and a line stores its dropped spots. Opus's code-written
review of landing 1 (artifacts/trainworld/claude-reviews/t5834-code-written.md) had a finding to fix before this
landing exposes the drop: it was fixed in landing 1; read that review's finding 1 to confirm.

Invariant: the only way a player drops a game-laid crossover is this click while editing a line's stops, sent through
`queueStopEdit` so it stays in order with stop clicks.

## What the player will see
While editing a line's stops, hovering a blueprint crossover the game laid for this line alone turns it red like the
Delete tool, tagged with the existing "Remove crossover" text; a click removes it, and the game never lays one through
that spot for that line again. A crossover drawn there by hand still works; undo brings it back. No new strings.
Changelog item: "While editing a line's stops, click a blueprint crossover the game laid to remove it; the game won't
lay one there for that line again."

## Production files
- app/src/workers/protocolEdits.ts#*; app/src/workers/clockEdits.ts#*; app/src/workers/clockQueries.ts#*;
  app/src/workers/editTraits.ts#*; app/src/workers/clockWord.ts#LINE_PATH_OPS; app/src/game/world.ts#TURNBACK_OPS;
  app/src/map/xoDrop.ts (new); app/src/map/tools.ts#*; app/src/map/lineTool.ts#lineClick; docs/ui-building.md

## Done
`agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, one game run (`checks/play.mjs`) showing the red hover
and a dropped crossover staying dropped after the next stop click, `node trainworld/checks/gates.mjs --change feature`.
Budget "App logic". About 50 min, Neon.

VERDICT: simplest (the T-5834 plan's, checked)

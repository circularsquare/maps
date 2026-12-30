# T-8437 plan: app functions nobody calls

The typecheck finds an unused function only inside its own file: once exported, it is never reported. A word search over the whole repo (app, checks, tools, docs, sim) finds these 18 only where they are defined.

**Rule.** An export has a reader, in the app, a test or a check.

**Steps.** Remove each, with its comment and any import or variable only it used:

| File (app/src) | Remove |
|---|---|
| diagram/names.ts | `guessWidth` |
| game/complexView.ts | `stationScope` |
| game/corridorFigures.ts | `marketTotals`, `ownModesOf` (`ownModesFrom` stays) |
| game/days.ts | `dayKindAt` |
| game/flags.ts | `FLAG_COUNTRIES` |
| game/format.ts | `currencySymbol` |
| game/gameTime.ts | `pruneGameTime` |
| game/loadText.ts | `loadFailedText` (its message stays, used elsewhere) |
| game/oneWay.ts | `setOneWay` (`setOneWays` stays) |
| game/palette.ts | `PLATFORM_BLUE` |
| game/periods.ts | `rowHours` |
| game/ui.ts | `trackCountPicked` (`countPicked` stays) |
| map/aheadShow.ts | `aheadNow`, and `last`, which only it read |
| map/networkEdges.ts | `ownRail`, `SlotRails` |
| ui/widgets.tsx | `ConstructRemove` |
| workers/clockBays.ts | `forgetBays` |

**Not these, though a search calls them unused:**
- `pieceWordBefore` (workers/clockWordPieces.ts) is live: clockWord.ts builds its name from "pieceWord" + "Before". Without it, changing a track's kind would no longer show at the click, and the typecheck would say nothing. None of the files in the table is read by built names like that.
- `blankFill` (rendererTrains.ts) needs a line in renderer.ts, held by t8204 and t8183b. `drawnLenM` (trackStrokes.ts) can go with T-8427, which edits that file. `resetTrainSounds`, `nextGameName` and `freeOk` are in files held by t8204, t5764 and T-4248.
- Exports read only by tests or checks (`hexClass`, `edgeRiders`, `bayGroup` and others) stay.

**What proves nothing changed.** The typecheck and `npm run test:ts --prefix trainworld/app` pass; before removing each name, search for it once more over the whole repo, open trees' new work included. No game run is needed: nothing that runs is edited.

**Lines gone:** about 85. No strings, no changelog item. No new check for this: it is a five-minute sweep once in a while.

**Held files:** none of these.

Budget: logic

## Production files

- `trainworld/app/src/diagram/names.ts`
- `trainworld/app/src/game/complexView.ts`
- `trainworld/app/src/game/corridorFigures.ts`
- `trainworld/app/src/game/days.ts`
- `trainworld/app/src/game/flags.ts`
- `trainworld/app/src/game/format.ts`
- `trainworld/app/src/game/gameTime.ts`
- `trainworld/app/src/game/loadText.ts`
- `trainworld/app/src/game/oneWay.ts`
- `trainworld/app/src/game/palette.ts`
- `trainworld/app/src/game/periods.ts`
- `trainworld/app/src/game/ui.ts`
- `trainworld/app/src/map/aheadShow.ts`
- `trainworld/app/src/map/networkEdges.ts`
- `trainworld/app/src/ui/widgets.tsx`
- `trainworld/app/src/workers/clockBays.ts`

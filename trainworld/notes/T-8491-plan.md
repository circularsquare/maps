# T-8491: cities can be deactivated in a new New York game

**Seen:** T-8483's builder, in a fresh `?city=nyc` game: "Deactivate cities for performance" stayed gray after three stations and a save, and worked after a reload.

**Cause (read by an Opus reviewer, not run):** `clock.worker.ts` near line 393 sends a new game through `newGame()` only when its start clock isn't New York's. The
others call `setNewGame(empty)` alone, so `restart()` never runs, `gameStamp` stays 0 and `canReloadIntoGame()` (`clockSaves.ts`) says no. The reload button in
Settings hangs on the same check.

**Rule:** every new game starts through the one function, whatever its clock.

## Steps
1. Show it first: start a New York game from the New game window as a player does (not a test address), build a line, save, look at both buttons. If they
   work there, the fault is only the test page's: stop, say so, change nothing.
2. Drop the branch on the start clock: every new game goes through `newGame(empty)`. Read what `newGame` and `restart` do that this path skipped or
   did itself (`set_right_hand`, the first `loaded` message, the slot, the guide, achievements, a real network's start above it), and that nothing runs twice.
3. The fallback at start with no stored game is the same path: say what it does now.

## Check
Typecheck, gates; one game run: a new New York game (both buttons work after the first save), a new Tokyo game as before, the first morning's clock right in
both, and a New York game with left-hand running if the window offers it. No new text. One changelog item only if step 1 shows it in a normal game on 0.5.2.1 too (`git show 56ff0943c:`).

## Production files
- `trainworld/app/src/workers/clock.worker.ts`

# T-8342: the play tool opens a save without lines

Checks only, about 10 lines. Sonnet, about 15 minutes. No game code, no save of Anita's needed.

## Cause
`fileReady` (checks/lib/reads.mjs) calls a save open once `lastLoad` says "file" and the world has a line. The line isn't there by accident. The page hears "loaded" one message before the saved game's first state, and until then `world` is still the new game the page started with, which has no lines. So "has a line" stood for "the saved game's world is in". Only taking the condition out would sometimes report ready on the old, empty world.

## Rule
A save is open when the page's world belongs to another game than the one before the import.
`moneyState.value.game` tells: the worker's load count, raised by every load (`game++`, clockMain.ts), and `applyState` (clockClient.ts) sets it in one batch with `world`. A money record between the two can't fool it: the worker sends "loaded" and then the state in one go.

## Change
1. checks/lib/play.mjs: before the import (and before the Saves tab is opened, the other way in) read `game = window.tw.moneyState.value?.game ?? null`, and hand it to `STATE.fileReady` beside `started` and `post`.
2. checks/lib/reads.mjs `fileReady`: ready when `from === 'file'`, `tw.world.value`, `tw.tools` and `tw.moneyState.value?.game !== game` (and it isn't null). The two refusal lines stay as they are.
This also makes a refused file that is opened over a game with lines fail with its reason. Today the old game's lines count as ready.
Both `start` and `reload` go through this one call (play.mjs `open`), so nothing else changes there.

## Orders of events
1. "loaded" is in, the state isn't: not ready.
2. The state is in with no lines: ready.
3. A posted save is refused (`lastLoad` is "file", the game number is the old one): throws the reason, also with lines in the old game.
4. The page returned to the start menu with a refusal (`window.tw` gone): throws, as now.

## Tests
- Extend the test "file loads report a fresh refusal in place or on return to the menu" in checks/play-invariants.test.mjs with 1 to 4 (add `moneyState` to its stand-in page). `node --test trainworld/checks/play-invariants.test.mjs`.
- One game run: a new game saved without lines, then `play.mjs start <that file> --port N`, a small read, `reload`, `stop`. Then `start` on a city save with lines.
Not in this task: smoke, t1007, t1174, t3302, l10n-shots and video-record each have their own copy of the old condition. They open saves that have lines, so they work. Name them in the report.

## Done when
`start` and `reload` finish on the save without lines, with the read showing 0 lines and that save's track.

## Production files
- `trainworld/checks/lib/reads.mjs`
- `trainworld/checks/lib/play.mjs`
- `trainworld/checks/play-invariants.test.mjs`

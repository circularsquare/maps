# T-8391: the one path check looks at an undo a moment too early

**Call made mid-build, 12-29 23:07 (orchestrator, to t8391):** The game host was only not running: start your tree's own Vite yourself, the way your brief says and on the port it gives (the one in your failed address if it gives none), wait until it answers, then run the check once with the New York save against it, and stop your Vite again afterwards. That launch never reached the test, so it may be repeated. Two cores with --min 2; up to 30 minutes of waiting is fine, there is nothing else left in this task. If an assertion fails: stop and report which one, with what it expected and got, and which side you think is right.

The check is wrong, not the game. A check change only, about 15 lines. Sonnet, about 15 minutes, on this computer (it needs the New York save).

## Cause (from the logs and the code)
- The check passed 12-28 06:55 and fails since `847ee5da1` (12-29 01:25, T-7783 part A). Then `edit()` in game/world.ts got `await undoTurn()` before every undo and redo, also when nothing is waiting. Until then an undo with nothing out was sent within the call itself.
- The check calls `wm.edit({ op: 'undo' })` and reads what is drawn on the very next line. The failing logs (looks2 and plain master, the same) show `"at":0`: no entry yet. The passing log shows `"at":1,"drawn":3`. The reason it prints for the copy ("the draw anchor moved") is left over from an earlier undo.
- `undoTurn` with nothing out waits only for promises, no timer. All of them finish before the browser can draw or take a message from the worker. So a player sees the undo drawn in the same frame as before.
- With a stop or map click still out, an undo waits for it, on purpose (T-3731, T-4214), before and after that commit.

## It also hides two checks
Three more reads look at the same moment and expect **nothing** drawn, so they pass whatever the game does: the undo after the anchor moved (twice, line 300) and the undo after Construct (line 437).

## Change (checks/t4170-one-path.mjs)
- One helper beside `T.ahead`: `T.undoAtClick()` sends the undo, awaits 50 resolved promises (`for (…) await null`: no message or frame can come between), then returns the entries' count, the parts drawn, the hidden parts, `undoMiss` and the undo's promise.
- Use it at all five places (lines 203, 300, 351, 366, 437). The parts are added up in one place instead of five.
- All five also ask that the undo was handled by then: the entries' count is above 0 (from the plan's check: `undoMiss` alone can be left over from the round before at line 300). Line 300 also asks for "the draw anchor moved", line 437 for a reason other than "". The sum of parts includes `edges.size`, which only line 437 counts today. Expected results otherwise stay as they are.
- No animation frame, no timeout: the worker's answer could come first and take the drawing away.

Not chosen: sending the undo at once in the game when nothing waits. It would add a second path through `edit()` for the check alone.

## Tests
`node trainworld/checks/t4170-one-path.mjs <url>` once (about 3 minutes): PASS, with drawn above 0 for the delete, the copy and the new line. If one still draws 0 with the entry there, that is a fault in the game: stop and report its `undoMiss`. No typecheck needed.

Beside it, for docs: docs/architecture.md says an undo is not drawn ahead after "a new line or copy". Since T-4185 it is. Take those words out.

## Done when
The check passes on master with this change.

## After the check (this wins over the steps)
From `T-8391-check.md` (pass with fixes):
- `undoMiss` can be left over from the loop's first turn (line 300): also assert that the entries' count `T.undoAtClick()` returns is above 0, at both places.
- `T.undoAtClick()`'s `drawn` sum includes `m.edges.size`, as the lines it replaces do.

## Production files
- `trainworld/checks/t4170-one-path.mjs`
- `trainworld/docs/architecture.md`

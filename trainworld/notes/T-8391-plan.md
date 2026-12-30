# T-8391: the one path check looks at an undo a moment too early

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
- The two "nothing drawn" cases also ask that the undo was handled by then: `undoMiss` is "the draw anchor moved" at line 300, and not "" at line 437. Expected results otherwise stay as they are.
- No animation frame, no timeout: the worker's answer could come first and take the drawing away.

Not chosen: sending the undo at once in the game when nothing waits. It would add a second path through `edit()` for the check alone.

## Tests
`node trainworld/checks/t4170-one-path.mjs <url>` once (about 3 minutes): PASS, with drawn above 0 for the delete, the copy and the new line. If one still draws 0 with the entry there, that is a fault in the game: stop and report its `undoMiss`. No typecheck needed.

Beside it, for docs: docs/architecture.md says an undo is not drawn ahead after "a new line or copy". Since T-4185 it is. Take those words out.

## Done when
The check passes on master with this change.

## Production files
- `trainworld/checks/t4170-one-path.mjs`
- `trainworld/docs/architecture.md`

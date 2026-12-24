# T-7604 plan: a new line's number is held only while the line is being made

By reading only: nothing was built or run. Paths are from `trainworld/`. Lines are master's (12-23); the release tree r051 has the same code.

## Cause (confirmed in the code)

- `app/src/game/lineActions.ts` 44-54 (`nextLineName`): a name handed out counts as taken for 5 seconds (`recentNames`, T-2764), whatever became of the line.
- So a number is skipped when, within 5 seconds, the player
  - makes a line, deletes or undoes it, and makes another; or
  - makes a line, types a name for it (the name box opens at once), and makes another. This is the likelier one.
- That natteru did either is a guess. His picture (Line 1, 3, 4, 5, all Planned) fits. The other thing that fits is on purpose: a line from elsewhere named "Line 2" that stops in the city (T-2526).

## Why the 5 seconds were there

T-2764: two lines made quickly got the same name, because the second was named before `world` held the first. But the gap is known exactly. `edit` answers with `world` already holding the edit unless it is sent with `early` (`game/world.ts`, the `early` comment), and `createLine` sends neither `addLine` early.

## The rule

**A default name is held from when it is handed out until its edit is answered.** After that `world` alone says which names are taken.

## What changes

1. `recentNames` becomes `namesInHand: { city, name }[]`, with no time and no cap of 8.
2. `nextLineName` still pushes the name and counts the ones in hand for that city.
3. `createLine`: put both `addLine` edits in a `try` with a `finally` that takes this call's entry out. The retry with no stops uses the same name, so it stays inside. A refused or failed edit releases it too.
4. Make `nextLineName` unexported: only `createLine` calls it.
5. `recentPicks` (the last four colors) stays: it keeps neighbors apart by eye and skips nothing a player counts.

**T-7578 (tree t7578b)** does not change this file, so there is no conflict and no order between them. It stops line *numbers* being used again; this is about the *name* "Line m", which should be used again. "Line 2" may then belong to a line with a higher number. Nothing reads the number out of the name.

## Production files

- trainworld/app/src/game/lineActions.ts

## Proof

Typecheck, and one game run on a new game, each step without waiting:
| Do | Expected | Today |
|---|---|---|
| N, delete it, N | Line 1 | Line 2 |
| N, rename it Airport, N | Line 1 | Line 2 |
| N, N, N as fast as the keys go | Line 1, 2, 3, no name twice | the same |

The third row is T-2764's case and is the one that must not break.

## What could go wrong

- An edit that never answers (a crashed track worker) would hold its number until reload. `edit` is answered or refused by the crash path; if the builder finds a way it isn't, that is the bug to fix.
- Renaming within the edit's own wait can't happen: the name box opens after the answer.

## Player text

None. One changelog item (fix): new lines no longer skip a number after a line is deleted or renamed.

Size: one landing, about 10 lines.

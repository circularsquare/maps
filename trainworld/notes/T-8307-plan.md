# T-8307 plan: points and the fare estimate never use a figure from before an edit

**Call made mid-build, 12-30 02:07 (orchestrator, answering t8307's question 1):** Yes to both: demandUpdating goes on before demandCovered clears demandEdit, for a network that changed and is calculated (or both change in one signal batch, if that is shorter), and one repeat of the same NYC probe. Watch the paused and trips-off paths: demandUpdating must not stay on where no calculation follows, that would hide points for good (T-7865). Name each path in the note. demandClient.ts joins your files; say so in the report. Question: "T-8307 named checks passed and NYC run showed no idle and correct estimate. But scoreSettled briefly emitted solved with 840136 from old fare v3 before v4 784471, synchronously when submitNetwork clears demandEdit before setting demandUpdating for same-world fare edits. I recommend moving demandUpdating=true ahead of demandCovered for changed active networks in demandClient.ts, reusing the changed comparison, then repeating the same NYC probe once to verify. Approve that extra run or keep the one-run budget and verify with typecheck and unit tests only?"

**Worth building, because it is small.** Points get one condition. The fare estimate loses its own bookkeeping. TypeScript only: no Rust, player text or save change.

## The question
"Has every edit the game accepted reached the trip calculation?" `demandEdit` in `game/demand.ts` already answers it. It is set when the clock worker accepts an edit, before the changed world is sent. It clears when the network holding that edit arrives, or when the worker says trips don't need one (`snapshotUnchanged`). Travel times already use it (`map/travelState.ts`).

## Cause (from reading; nothing was run)
- **Points:** moving an only line's end leaves it planned for a moment. The new network leaves at least 0.5 s after the edit. Until then `scoreSettled` compares the old network with its own final, sees nothing running and says "idle". `account.ts` `figures` accepts a 0 when idle, so the 15 s timer can send one.
- **Fare estimate:** `fareEstimate.ts` remembers the old curve and takes any newer final as the answer, including one begun before the fare edit. `demandEdit` alone can't cure this, as it isn't set until the worker accepts the edit. What's needed is the fares the shown figures were solved at. `daysOf` already has them and stamps them on each line (`solvedFares`).

## Steps
1. `game/points.ts` `scoreSettled`: return null while `demandEdit.value !== null`, before the "idle" test. Update its comment. Keep `linesCalculating`: it also covers changes no edit made, such as street speeds arriving.
2. `game/demand.ts` `DemandView`: add `solvedFares?: Fares` beside `fareSense`. `workers/demandClientPublish.ts` `daysOf`: set it on `v.view` where the lines are stamped. Results merged in early copy the shown view, so it stays with the old totals until the whole final. Kept results need nothing: they have no `fareSense`, so they give no estimate today either.
3. `game/fareEstimate.ts`: delete `pending`, `settled`, `noteFareEdit` and the `queueMicrotask` clean-up. The old curve and per-stop fare come from `dv.solvedFares ?? m.fares`. `shownEstimate` shows during a drag, or while those two differ from the fares now.
4. `game/fareUndo.ts` `send`: drop the `noteFareEdit` call and import.
5. `docs/ui-windows.md`, "Account and leaderboards": a score is also not sent while an edit has yet to reach the trip calculation.

## What a player sees
- Points keep the last number through the edit, and no 0 goes to the leaderboard from that gap.
- The fare estimate stays until trips at the new fares are in. It goes at once if the fare is put back, and can't carry into another game.
- No changelog item: nobody reported either.

## What can go wrong
- **Points hidden for long (T-7865):** that test compared two stop lists that could differ for good. This one waits for a message that each accepted edit gets: a network, "unchanged", or the failure path's "unchanged". Paused edits, failed trips and loads clear it too, as the count never restarts. If the clock worker dies for good it stays set, but the last points stay on screen and only sending stops.
- **Leaving the tab within about a second of an edit** skips that send. The next one carries the right score.
- **Still possible:** if the network really goes out with the only line planned, 0 is true for that network and could be sent until the next edit.
- **A calculation refused twice** keeps the old figures, so the estimate stays until the quiet recalculation. That is correct.
- **Left alone:** the edit note waits for its own edit, and achievements have their own guard (`lineGoneAt`). That guard could later become `demandEdit`, as a separate task.

## Tests
- New `game/points.test.ts` (`attachDemandFeed` and `onWorked` make `moneyCaughtUp` true): "an only line planned by an edit is not idle", "an edit trips don't need releases points at once", "an earlier edit's network does not release a later one", "a deleted only line is idle once its network is solved".
- `map/travelState.test.ts` and `game/account.test.ts` pass unchanged.
- One game run, one running line. Move its end, logging `scoreSettled` on every change: never "idle". Then change a fare while trips calculate: the estimate outlasts the older final and goes with its own.

**Budget row:** App logic: typecheck + 1 game run showing the fix; no benchmarks.
**Held files:** none of these are in `held-files-1230.txt`.

## After the check (this wins over the steps)
notes/T-8307-check.md.
1. One way leaves `demandEdit` set for good: an edit, then within half a second a file that can't be read is imported; `armSnapshot` in `workers/clockDemand.ts` (about line 864) returns while a load is under way and never tries again. It arms itself again there while `cs.midLoad` is set. That file joins the list below.
2. `fareEstimate.ts:106`: the per-stop test reads `dv.solvedFares`.
3. `game/points.test.ts` names docs/ui-windows.md "Account and leaderboards" at its top.

## Production files
trainworld/app/src/workers/clockDemand.ts#armSnapshot
trainworld/app/src/game/points.ts
trainworld/app/src/game/demand.ts
trainworld/app/src/game/fareEstimate.ts
trainworld/app/src/game/fareUndo.ts
trainworld/app/src/workers/demandClientPublish.ts

VERDICT: simplest

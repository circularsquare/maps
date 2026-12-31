# T-8502: no notices for achievements a game already meets when it opens

**Call made mid-build, 12-30 21:23 (orchestrator, to t8502):** Right on both counts, thank you for stopping. Build it with your readiness: opening ends when the world has come since the load, trips aren't being calculated, the demand figures cover the network or no line of ANY mode is running (buses and ferries too), and the profit answer is in, or isn't coming because every profit step is already held. Mend metNow.ready itself that way, so there is one readiness, and the old case of a save without a list uses it as well. Region goals keep their own suppression in clockWorked.ts: leave them, one line in the report. The rest as the plan says, sound included (RISING_PEAK 0.048, the goal half of it). Tests: a save holding all four profit steps ends its opening and later toasts a new step; a bus-only game doesn't end its opening before its figures are in. Then typecheck, gates and the one game run.

Orchestrator, 2026-12-30, read in the code on master, nothing run. Anita, 12-30: "lets make achievement sound another 50% quieter, and also i get the "trainsfan" achievement whenever i open a new save, and also we probably shouldnt get achievement notifications on opening community saves. like they should already jus thave them i guess".

## Cause

`ui/Achievements.tsx` toasts every key the money state gains after its first one. `game/achievements.ts` posts what is met and not recorded. Only a save with no achievements at all is worked out quietly. So a new game (an empty list, never none) gets trainsfan at once, as the hours are counted per browser (`hoursPlayed.ts`), and a save from before a step existed (thirteen came on 12-29) gets a notice for each it already meets.

## Rule

**What a game already meets when it opens is recorded without a notice or sound. Opening ends when its figures are first complete (`metNow`'s `ready`); from then on every step toasts as today.** One rule for new games, own saves, community saves and saves from before achievements: it takes the place of the special case for a missing list, not a branch beside it.

- Record quietly, never skip: the step is in the list, and its points count as they do today.
- Trainsfan reached while playing toasts as today. A step met at once by something the player builds before the first figures are complete stays quiet: accepted.
- Until `ready` has been true once, a later final result must not toast what the first one missed because it was partial. Look at how `ready` behaves with no running lines, a paused game, and a game that opens in a sandbox and stays one.
- Undo, a mode switch and a second save opened after the first start the rule again only where `gameStamp` changes.
- Region goals: read how `setGoalShower` is called on opening a save. If a goal already reached can toast on opening, the same rule holds for it, from the same flag. If it can't, say so in the report.

## Sound

`map/buildSound.ts` `RISING_PEAK` 0.096 becomes 0.048. The goal sound stays half of it.

## Text and docs

No new string. `docs/ui-windows.md` "Achievements": one sentence with the rule. Changelog: two raw items, one for the notices, one for the sound (look first whether an unpublished item already covers the sound, and change that one).

## Done

One unit test in `game/achievements.test.ts` if the rule can be asked there without a page; typecheck; gates; one game run: a new game in a browser with 100 hours played gives no notice, a community save gives none on opening, and a step earned afterwards gives one. No screenshot.

## Production files

- `trainworld/app/src/game/achievements.ts`
- `trainworld/app/src/ui/Achievements.tsx`
- `trainworld/app/src/map/buildSound.ts#RISING_PEAK`
- `trainworld/app/src/game/achievements.test.ts`
- `trainworld/docs/ui-windows.md`, `trainworld/changelog/next.json`

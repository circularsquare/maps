# T-8188 plan: a train is drawn once at the end of its line

Track lead, 12-28. [M] = measured (`notes/T-8188.md`), [R] = read on master 96093ae9d, [I] = inferred. I ran nothing. Checked: pass with fixes, worked in (`T-8188-check.md`). App paths are under `trainworld/app/src/`.

## Cause
- [M] The two trains are one train on two trips in a row. Any end of a line, with or without a Terminal; every double is where this trip or the next was moved to keep the 90 s least gap. 2 to 89 s at a time, 8 to 11 of 27 turnarounds on the busier line.
- [R] The sim says when a trip is over: `Trip::end`, the moment its train leaves on the next one (`service.rs` `hand_over`). The app draws a trip until the later of that and its timetabled length, which has a full 180 s turnaround in it (`map/profiles.ts` `tripDrawn`, the shader in `map/trainEval.ts` `trainDist`). A next trip moved earlier, or this one moved later, leaves before the 180 s are up: both show.
- [R] The same number makes trains later than they need to be on screen: when the guard holds a train a second, it works out when that train is free from the full length (`map/trainGuard.ts`, "still running when its train is due out again"), so its next trip can be held up to 89 s for a 1 s delay.

## Rule
**A trip lasts until its train's next trip leaves, never longer.** Its length on screen is the shorter of the timetabled length and `end` minus its departure. The rest stays: a train whose next trip is later than its length stands until then, and a late train is drawn as much later as it is late, and its next trip leaves that much later.

## Change
1. `map/profiles.ts`: one function, the trip's length on screen from its timetabled length, departure and `end` (the shorter of the two; the timetabled length where no `end` is given). `tripDrawn` stays and is given this length.
2. The shader does the same in one line: `min(M.z, a_end - a_trip.y)` where it compares with `M.z`. Where a trip list has no ends, `-1e9` stands in for them (`rendererTrains.ts`, `trainCull.ts`, two tests): then the timetabled length counts, in the shader too, or every train vanishes.
3. Who asks for it in place of `tripSeconds`: `map/trainCull.ts`; `map/trainGuard.ts` in `visit`, the candidate loop, `clampHolds`, the steady pass, the two lengths where a late train holds its next trip, `span` (over a conflict at most until the trip's end, plus its lag), and `holdOnSingles`, which takes the same full length from `singleSpan` for a run that ends on single track; `map/trainFollow.ts` (`late`).
4. `map/networkEval.ts` `tripAt` is given the departure with the lag already added, so it can't work the length out. It takes the lag as its last parameter, 0 by default (`main.ts`, two tests and `t4153-net.mjs` have none and stay as they are), and these callers pass it: `map/cameraFollow.ts`, `map/networkTips.ts`, `map/pick.ts`, `ui/inspector/TrainInspector.tsx`. Otherwise a late train could be seen but not clicked in its last seconds.
Unchanged: the sim, the timetable, riders, money, how many trains a line has; `terminalBays.ts` and `clockBays.ts`, which already free a platform by `end`; `trainSound.ts` (a standing train is silent either way: check).

**First step:** over the trips of two held saves and the scene in `notes/T-8188.md`, `end` minus departure against when the train gets in (`arriveS`). If any trip ends before its train has got in, stop and report: that train would jump.

**Stop and report** if a test's expected result changes.

## Check
- One test in `map/networkEval.test.ts` (the docs heading "Trains on a running line"): a train whose next trip leaves 34 s before its full turnaround is drawn exactly once at every second from its departure to the end of its next trip; held 1 s by the guard, its next trip leaves 1 s late, not 35. It fails on master.
- The count in `notes/T-8188.md` section 4 again, both scenes: 0 doubles. And the trains drawn never more than those in service.
- The shader and `tripAt` agree for such a trip (the test that compares them today, given one).
- One frame of the 6 platform scene at clock 115170: one red train at A.
- Changelog, area track, a fix: "fixed trains showing twice at the end of a line".
- Done: `npm run check --prefix trainworld/app`, the app's tests, `node trainworld/checks/gates.mjs --change fix`. The two held saves for the first step: the two with the most lines.

Size: about an hour, Opus (the guard's lag is easy to get quietly wrong). After T-7911's landing 1, which edits `trainGuard.ts`; not beside another builder in that file.

## Production files
trainworld/app/src/map/profiles.ts#*, trainworld/app/src/map/trainEval.ts#*, trainworld/app/src/map/trainCull.ts#*, trainworld/app/src/map/trainGuard.ts#*, trainworld/app/src/map/trainFollow.ts#*, trainworld/app/src/map/networkEval.ts#tripAt, trainworld/app/src/map/cameraFollow.ts#*, trainworld/app/src/map/networkTips.ts#*, trainworld/app/src/map/pick.ts#*, trainworld/app/src/ui/inspector/TrainInspector.tsx#*

## Verdict
VERDICT: simplest (one length for a trip, from the number the sim already gives; no new data)
derived state: none
visible: one train where two showed; late trains pass on only the delay they have
goals: none further away

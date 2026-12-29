**Call made mid-build, 12-29 12:43 (orchestrator, answering t8316's question 1):** Your pick is right: no game code changed, so the test's own proof is the run. No game check; cancel its claim and report done. Question: "T-8316 test-only change passed the forced delay proof, 20 consecutive runs on the loaded machine, typecheck and gates. Hosted NYC wait.final() could not start after 60, 170 and 170 seconds waiting for 3 free cores, 14 of 14 claimed, checks waiting over 10 minutes. Should I count the test proof as the applicable run because no game code changed (my pick), or continue retrying play.mjs for a game smoke check?"

## T-8316 — cause

The simplest model already exists. Publications run in order on one promise, `dayQueue`. The test guesses when that promise has finished.

- `trainworld/TASKS.md:126-128` records the three failures.
- `trainworld/app/src/workers/demandKept.test.ts:166` — `settled()` waits for a 50 ms timer only.
- `trainworld/app/src/workers/demandKept.test.ts:134-163` — workers are fakes. Messages are delivered directly, outgoing solves are recorded, and sums run inline. No real worker reply is outstanding.
- `trainworld/app/src/workers/demandClientPublish.ts:60-63,212-218,239-255` — `inOrder()` adds work to `dayQueue` without returning its promise. Each publication yields before starting and again after each kind of day.
- `trainworld/app/src/workers/yieldNow.ts:2-8` — each yield needs a `MessageChannel` message. The timer can fire before those messages have all run.
- `trainworld/app/src/workers/demandClientPublish.ts:394-396` — cache writes have their own timer, and a waiting edit can start another solve. Neither is needed to finish these three assertions.

## Which event arrives late

All assertion lines below are in `trainworld/app/src/workers/demandKept.test.ts`.

- **617** — the first morning's publication has not installed the city's 25 rail trips and round −1 view. `trainworld/app/src/workers/demandClientPublish.ts:309-334`.
- **655** — the restarted solve's morning has not replaced the previous version. The old message is rejected synchronously at `trainworld/app/src/workers/demandClientSolve.ts:455-459`.
- **749** — after memory recovery, the replacement solve's final view is still queued behind earlier rounds. `gameSolved` is set synchronously before publication, so the card can already go while the view is unfinished. `trainworld/app/src/workers/demandClientSolve.ts:715-734` and `trainworld/app/src/workers/demandClientPublish.ts:355-368`.

**One uncertainty at 655.** Restart eligibility also depends on elapsed time (`trainworld/app/src/workers/demandClientSolve.ts:184-192`). A sufficiently long pause before `edit()` could prevent the restart entirely. The failure report does not distinguish those two causes.

## In the game

The same delay is possible. A player can briefly see earlier figures, or the loading card can disappear before final figures appear (`trainworld/app/src/workers/demandClient.ts:442-456,485-511`). Publications run in order and morning views recheck their version after yielding. I see no evidence here of permanently wrong figures. The fixed deadline belongs to the test alone.

## Smallest fix and proof

Replace publication sleeps with `await h.pub["dayQueue"]` after injecting the messages. This reads the existing private promise from the test. Use it for earlier cases too, since fake pages share displayed figures (`trainworld/app/src/workers/demandClientPublish.ts:109-111`).

At 655, use the existing `ran(0.2)` immediately before `edit()` and assert the restart separately (`trainworld/app/src/workers/demandKept.test.ts:601-605,709-712`).

For deterministic proof, hold the fake `inSums` promise at line 144 for the first morning, replacement morning and replacement final respectively. Let the old timer finish while held, verify the intended view is still absent, release the promise, await `dayQueue`, then run each original assertion unchanged. This forces the bad order in one run.

## Production files

No game code; the test only:

- `trainworld/app/src/workers/demandKept.test.ts`

Read-only review. No files changed or tests run.

VERDICT: PASS — wait for the existing publication promise in the test.

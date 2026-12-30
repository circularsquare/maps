# T-8333 package K: ground that lands after an edit no longer builds the whole state in one block

12-29, from reading master and Anita's recording (play2-2026-12-29.json). No new run. Not in the scans' table.
## What exists
- An edit's work after its answer (the follow-up: train work, the state, trips) goes in short pieces, and previews and clicks go between them.
- When fetched ground, streets or water reprice the network, `sendStateOutside` (workers/clockFollowUp.ts:349) drops the state being built, runs the waiting follow-up from its start to its end in one block (`runFollowUp("outside")`), then builds a second full state with `sendState()`.
- In her recording 21 of 164 edits waited behind such a block: 139-478 ms each, median 275, 5.6 s in all. Nothing else is answered by the clock worker meanwhile, so a track or station preview stands still. The second state adds about 25-50 ms, and the page may take one state more (about 30 ms).
- The second state is nearly always the same again: the ground is in the model before `sendStateOutside` is called, and the follow-up's state is begun again after it, so it already has the new prices.
## Rule
Ground asks for a state and never builds it itself. A follow-up that will send a full state with trips brings the new prices; it begins its state again and goes on in pieces. Otherwise one full state is asked for after it.
## What is kept, and what drops it
| Case when ground lands | What happens |
|---|---|
| no follow-up waits | `later({ net: true, trips: true, name, service, path, early: false, at: now }, ...)` with no wait, as `placesCame` does (clock.worker.ts:134) |
| one waits with `net` and `trips` | `f.job` and `f.rows` dropped (as now: their rows may be older than the ground), then `startNow(f)`. No second state |
| one waits without them (a train count, a rename, places) | it is left as asked, its begun state dropped too, `startNow(f)`, then one full state through `whenNoneWaits` |
| one is set aside for an edit being applied (`carry`, `standAside`) | its begun state is dropped and nothing is started: the edit's own follow-up takes it in, or clock.worker.ts:503 starts it again |
| ground lands again while that one is owed | nothing more is queued. The mark holds the `game` number, not a yes or no: `guardedAfter` skips the callback when another game opened, and a plain flag would stay set for good |
| a third landing restarts the same follow-up | it runs whole, as now, so landings one after another can't hold a state back. `joined` keeps the larger count |
| a load, a rebuild, a panic | as now: callers check `midLoad`, `dropFollowUp` drops it and the rebuild posts its own state |

Settle pieces already done stay done: they are in the model, not in the job (`owed_piece`).
## Steps
1. clockFollowUp.ts: `ground?: number` on `FollowUp`; the rule above in `sendStateOutside`. The choice itself (`join`, `after`, `whole`, `new`) is a pure function, in a new workers/groundState.ts, as t8359 holds clockFollowUpOrder.ts.
2. Read the five callers in clockGround.ts (:291, :402, :473, :513, :800): by reading none uses the state right after the call. :473 calls `scheduleSnapshot` next; confirm the snapshot is as right as after an edit, whose follow-up may also still wait.
3. The function's comment and docs/architecture.md:147, which says such a state runs the follow-up first.

## Not left unchecked
- Every landing still ends in a full state built from the whole model after it; nothing about what a state contains or checks changes, and `checkEditInvariants` runs after it (today's `sendState()` skips that). Under `?patch=check`, log an error if the first full state sent after a landing was begun before it, or has another unbuilt cost than `unbuiltCost` gives as it is sent.
- If it were wrong, a player would see a blueprint's price stay at the old ground's until the next edit, or a paid edit's charge shown twice or late: the page splits that charge between the world before the state and the one with it, so the edit's answer must still come after its own state.
- During quick clicks the new price can now wait for the pause, up to `holdLimitMs`. The patch (`patchOutside`) goes at once as before.

## Tests
- workers/groundState.test.ts (new): every row of the table, and three landings on one follow-up.
- One game run, added to checks/t1270-terrain.mjs: hold a terrain block's answer, lay track over mountain there, let the block go while the follow-up waits. Read: the edit's answer has no `forced:outside`, the price is the mountain one, one state fewer, and Construct charges the quote. Again with a train count change waiting, and with two blocks landing apart.
- Commands: typecheck, `npm run test:ts --prefix trainworld/app src/workers/groundState.test.ts`, `node trainworld/checks/t5495-clock-msg-table.mjs`.

**Done when** `forced:outside` is absent from the answers in that run (one block per edit on master) except on a third landing, and the states sent per landing go from 2 to 1. Edit-work doesn't see this: it runs no worker. About 100 minutes, Opus: the order of states and answers is easy to get quietly wrong.

## Production files
- `trainworld/app/src/workers/clockFollowUp.ts`
- `trainworld/app/src/workers/groundState.ts`
- `trainworld/app/src/workers/groundState.test.ts`
- `trainworld/checks/t1270-terrain.mjs`
- `trainworld/docs/architecture.md`

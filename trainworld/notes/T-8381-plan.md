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

## After the check (this wins over the steps)
It is still worth building. In the recording all 21 blocks ran between two edits, none while an edit was being handled, so the risky moment can keep today's code whole.

**The rule, in this order** (`sendStateOutside(needTrips = false)`; only `ensureStreets`, clockGround.ts:473, passes true: in the sim terrain, water and road tiles only price, streets time buses again):
1. **An edit, load or save is being handled** (`cs.handling`, new in clockState.ts, set in `processMessage` for `changes` messages round `handle`, `manageSlot` and `whole`, cleared first in its `finally`): today's body, unchanged. A follow-up set aside (`carry`) exists only then, so this replaces the plan's `carry` row.
2. **No follow-up**: `later({ net: true, trips: true, ... })`, trips as today.
3. **The third landing on the same follow-up**: today's body, unchanged.
4. **One waits with `net`**: `ask.trips ||= needTrips`, job and rows dropped, `startNow`. The plan's "and `trips`" was wrong: blueprint track asks `net` without trips, and that is the main case.
5. **One waits without `net`**: job and rows dropped, `startNow`, and one callback through `whenNoneWaits` that clears its mark and calls `sendStateOutside(needTrips)` again. The mark holds the game number, and `needTrips` if any landing had it.

**Every order in which something could stay stale, and its test.** groundOrder.test.ts (new) runs clockFollowUp.ts in Node on a real model, started as clockPanic.test.ts does, with `setTimeout` stepped by hand and the posted messages read back. It cites docs/architecture.md "Order of answers".
| Order | What must hold | Test |
|---|---|---|
| blueprint track laid, block lands, state goes | one state, with the new price; the edit's answer once, not before a world holding it | 1 |
| streets land on that follow-up (trips false) | that one state carries trips and the new bus times | 2 |
| landing while an edit is handled, a follow-up set aside; the edit is refused | today's order: the set-aside edit's answer, the ground's state, then the refusal; nothing left waiting | 3 |
| the same, streets landing (check's point a) | trips went with that state, so none are lost at the refusal | 3 |
| Construct waits for its own block, which lands | the ground's state goes before the edit is applied, so no state holds the track built before its charge | 4 |
| landing, then Construct clicked before the state | the charge is the model's new price; its shares read the later world's prices and only built or not from the earlier one | 5 |
| landing, then a second blueprint edit before the state | joined into one state, trips kept from either; the refused form restarts the first (clock.worker.ts:503) | 6 |
| a train count waits, ground lands | its light state first, then one full state | 7 |
| the same, and a queued edit starts a follow-up before the callback runs (check's point 3) | the callback joins it: no whole run, no second full state | 7 |
| a train count waits, ground lands, another game opens | the callback is skipped, and a landing in the new game still gets its state | 8 |
| three landings in a row | the third runs whole; no landing is left without a state | 9 |
| a quote asked after the landing | kept until the state, answered at the new price (`query` is `wait`) | 10 |
| a preview asked after the landing, before the state | answered between the pieces, at the new price | game run |
| a ghost held still since before the landing | asked again by what does so on master; at most the pieces' time later | game run |
| a state that throws, or a panic | the same follow-up again, or the rebuilt model's own state, as today | none new: that code is not touched |

- **One thing does get later**: during quick clicks the Build tab's price waits for the pause, up to `holdLimitMs` (30 s at 1x, 7.5 s at 4x). Today a landing breaks into that. Ghost prices, charges and refusals read the model and don't wait.
- **groundState.ts** holds only the choice (`now`, `new`, `join`, `after`), tested in groundState.test.ts with every mix of the inputs.
- **t1270-terrain.mjs is left alone**: its result on today's master isn't known, and this row allows no new standing check. The one game run (master's terrain answer held with `page.route`, track laid over mountain, the answer let go with the ghost still) is a probe in the scratch folder, through `play.mjs do --file` with `--query 'patch=check'`.
- **clockFollowUpOrder.ts**: the check says it is T-5495's. It was written there, but T-8359, in review, changes it and clock.worker.ts. Build after T-8359 lands.
- **Done when (replaces the one above)**: the tests pass; in the game run the edit after the landing has no `forced:outside`, one state goes per landing, and no `?patch=check` error is logged. About 130 minutes, Opus.
- **Commands, each allowed by worker_allowlist.py for Gemini and Claude**: `npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app src/workers/groundState.test.ts` and the same with `groundOrder.test.ts`; `node trainworld/checks/t5495-clock-msg-table.mjs`; `play.mjs` start, do, `do --file` and stop.
- **If the model can't be driven in Node** within about 30 minutes, stop and report: without tests 1 to 10 this change isn't worth its risk.

## Production files
- `trainworld/app/src/workers/clockFollowUp.ts`
- `trainworld/app/src/workers/groundState.ts`
- `trainworld/app/src/workers/groundState.test.ts`
- `trainworld/app/src/workers/groundOrder.test.ts`
- `trainworld/app/src/workers/clockGround.ts`
- `trainworld/app/src/workers/clockState.ts`
- `trainworld/app/src/workers/clock.worker.ts`
- `trainworld/docs/architecture.md`

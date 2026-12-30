I read the code at `origin/claude/t-8381` and ran nothing. The message order is sound: I found no lost state, no older state applied after a newer one, and no wrong charge. Two things need fixing. One is a freeze that stays in ordinary play, the other is a load case the change says it covers but doesn't.

## Fixes

**1. The third landing still freezes, and quick clicks reach it** (`workers/groundState.ts:10,17`; `clockFollowUp.ts:103`, `:365`)
- **Cause:** `joined` carries the larger `landings` count from click to click. The count resets only once a full state has gone out.
- **Player's path:** on a big save, lay blueprint track every 250 ms across new ground. The recorded blocks there were 139-478 ms, so a state in pieces often won't finish between clicks.
  - Landing 1 sets the count to 1, and the next click keeps it. Landing 2 sets it to 2.
  - Landing 3 takes `wholeStateNow`: the follow-up runs in one block, then a second full state is built. This repeats every third landing.
- **One edit can do it too:** road tiles land in bursts 30 ms apart (`roadFeed.ts`, `flushTimer`), and each burst that changes the price counts as a landing (`clockGround.ts:654-659`).
- **Why it was missed:** the builder's run used a 12-station network, where states finish between landings. Their note admits the exception ("unless three blocks land on one follow-up"). The test "9. three landings in a row on blueprint track" requires the block.
- **Simpler rule:** at the limit, don't restart the job and don't run it whole. Let the state already begun finish, and owe one more through the existing `after` path. Landings then can't hold a state back, and `whole` is left only for `handling`.
- **Check when fixing:** that state's rows are older than the landing's patch, so confirm the page keeps the newer patch (`upTo` against `cs.changes`). If it doesn't, resetting the count in `joined` is the smaller fix. `holdLimitMs` already bounds a run of edits, but road bursts on one edit would still block.

**2. Most loads don't count as "a load is handled"** (`clockFollowUp.ts:364`)
- **Cause:** `cs.handling` is set only in `dispatch`. These loads never set it:
  - Opening a saved game runs inside `init`'s `ready` (`clock.worker.ts:352-353`, `:400`).
  - Slot loads that go through `inQueue` also skip `dispatch` (`slots.ts:458` looks like one; I didn't trace its caller).
- **The unguarded caller:** `ensureStreets` (`clockGround.ts:473`) is the only caller of `sendStateOutside` with no `midLoad` check. Before, `sendState()` returned at once during a load. Now `later()` starts a follow-up on the half-opened game.
- **Player's path:** open a save with bus lines when a zone's street speeds failed on the first try. `masksForLoaded` fetches them again after the network is in (`clockGround.ts:885`), and the buses are timed again. Then one of these happens:
  - The follow-up runs while the load waits for terrain, for nothing.
  - It is still waiting at `restart()`. The opened game's trips are put off (`sendTrips` waits for it) and a second full state is built.
  - The load fails and leaves no model, and the follow-up throws on `cs.api!`.
- **Severity:** rare and mild. I found no money effect, because `rework_buses` leaves nothing owed. But it contradicts the note and `architecture.md`.
- **Fix:** return early in `sendStateOutside` when `cs.midLoad` is set, since `restart` sends its own state. Add a test with streets landing during a load.

## Order of messages

| Case | Result |
|---|---|
| Quick clicks, undo, redo | **PASS.** They stand aside and join. `trips` is kept from either side, and a refused edit restarts the follow-up it set aside. |
| Pause | **PASS.** The timers don't depend on game speed. |
| Rename, train count | **PASS.** The light state goes first and already has the new unbuilt price. One full state follows. |
| Save | **PASS.** The message runs the waiting follow-up first, and the save reads the model. |
| Leave | **PASS.** The queued one sets `handling`. The direct one (`clock.worker.ts:148`) doesn't, but a waiting state doesn't touch what it saves. |
| Load | **FAIL.** See fix 2. |
| Another game opens | **PASS.** The game number stops both the callback and its mark. |
| Construct | **PASS.** It waits for its own ground and charges the model's price. A landing meanwhile sends its state before the charge. |
| Several landings | Correct order, but see fix 1. |
| A landing that never comes | **PASS.** Nothing is marked as owed until ground lands. |
| Panic | **PASS.** The follow-up is dropped, and the rebuilt game sends its own state. |

**Price shown against price charged:** with only the ground's own follow-up waiting, a Construct click sends no rows first. The Build tab can still show the old price while the new one is charged. That is the existing rule (`quotes.ts:18-19`), and a quote with ground missing is marked as an estimate. The gap is now a few tasks long, or up to the hold limit during quick clicks.

## Keeping the old path
- **While an edit, load or save is handled: right.** A set-aside follow-up exists only then, and the state must go before the charge.
- **During a rebuild: right.**
- **Third landing: wrong.** See fix 1.

## Can the waiting state starve?
- **Track clicks: no.** The first edit after `holdLimitMs` runs it: 30 s at 1x or paused, 7.5 s at 4x. That run is one block, as before.
- **Train count clicks: the full state can slip** for as long as each click is queued before the last state ends. Nothing shown goes stale, because each light state carries the new price and line times.
- **Ghosts don't hold it back.**

## Tests
**They do drive the real queue.** `groundOrder.test.ts` posts through the worker's own `onmessage` on the real track model, with only the page, downloads and timers replaced. Landing at every piece of a state is a strong test. The gaps:
- No landing during a load, which is how fix 2 got through.
- No undo, redo, save or leave with a landing waiting, and nothing reaches the hold limit.
- No streets landing behind a rename, the one case where the `trips` kept in `owedState` matters.
- Test 10's second price condition reads every 9th value, but quote rows are 7 wide after 2 leading values (`quotes.ts:102-104`). Only its first condition tests anything.

**Not blocking:** the `?patch=check` error can fire falsely. A road tile changes the price up to 30 ms before its burst is counted as a landing, so a state sent in between is reported although a correct one follows.

VERDICT: FIX 2

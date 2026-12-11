# T-6171 plan: hovering stops doesn't queue up slow path reads

Written against master eb32c3824 (T-6123 landed in 414de28c9). Read-only planning; nothing here was run.
Revised after Neon's check (notes/T-6171-check.md, PASS WITH FIXES). I checked all four fixes against the code and took all four. Each is marked "(check)" below:
- `g === from + 1` is a real guard (LineInspector.tsx:733).
- A start that bails at posting must leave the slot free.
- A timed-out read's late settle must not free a newer read's slot.
- A waiting `platformReach` must re-check its stamp, line and `platReachAsked` when it posts.
- `act.hover` defaults to 6 steps with a 150 ms settle (actions.mjs:331).

## What happens now
- `hoverStop` (app/src/map/lineToolAhead.ts) posts a `clickPath` query each time the pointer reaches a new station of the edited line (stopMarkers.ts `hover`), and again after each stop click (stopMarkers.ts `activate`, T-4097).
- `queryClock` sends it at once: `clickPath` is in no page-side group (not `POLL_READS`, not `PANEL_READS`; `STOP_READS` only lets it pass while a stop click is out). `ClockClient.sendQuery` posts it to the worker.
- The worker runs every message in one promise chain (clock.worker.ts `enqueue`), and `handleQuery` calls `click_path` synchronously in WASM. A call that has started can't be stopped, and nothing ever tells the worker a queued one is unwanted.
- So a sweep across six stations of NYC line 1 puts six reads of 0.24-0.76 s in the worker. The read for the station under the pointer comes last. Answers for stations already passed are dropped on the page (`read` is checked in the `.then`), but only after the worker has spent the time.
- **The click.** `activate` never waits for the hover read on the page. It uses a landed one if there is one (`hoverTier` for the refusal tier; `stopPath` only while `LINE_PATH_AHEAD`, which is false). Otherwise it goes ahead without it. But the click's edit is posted behind every hover read already in the worker, so its answer waits for all of them. That is the delay a player feels.

## Simplest model and invariant
- **Invariant:** at most one read asked by pointer movement is in the clock worker at a time. At most one waits on the page: the newest one asked. Everything a read records about itself (its game and edit-count stamp, the "asked" mark) is recorded when it is posted, not when it is asked.
- **Why a running read is not cancelled:** `click_path` is one synchronous WASM call, so the in-flight read always finishes (at most about 0.76 s on NYC line 1). Holding the next read on the page, instead of posting it and marking it stale in the worker (the `previewStale` route), gives the same result with no protocol change. The worker would only ever skip reads that the page never needs to send.
- **The pattern already exists twice by hand, and once as a class:**
  - stopMarkers.ts `askPlatReach` (T-5195, T-5280): `platReachBusy` and `platReachNext`, one `platformReach` read in flight while the pointer moves over platform circles.
  - ui/inspector/LineInspector.tsx `rowDown`'s `ask`: `inFlight`, one `orderGap` read per drag.
  - clockClient.ts `Newest`: the same idea for station checks and previews. Their answers come back as their own worker messages, not query promises, so `Newest` stays as it is. Folding it is not this task.
- **The fix:** a fourth hand copy in `hoverStop` would be a slip ("One copy per rule"). So one small class, `OneRead`, holds the slot, and the three pointer reads use **one shared instance**, `pointerRead`:
  - `ask(start)`: `start` is a function that posts the read and returns its promise. If nothing is in flight, it runs now. Otherwise it replaces the waiting one.
  - **(check)** `start` returns its promise, or nothing when a guard it re-checks at posting bails out. A start that returns nothing leaves the slot free, and the next waiting one (if any) runs.
  - When the in-flight promise settles (resolved or rejected), the waiting `start` runs.
  - `drop()`: forgets the waiting one.
  - **Never stuck:** the slot also frees after `POLL_LOST_MS`, the client's existing "a read unanswered this long no longer counts" (10 s). A worker that never answers, for example a query arriving with no game (`if (!cs.api) return` in processMessage), can't stop hover reads for the rest of the session. **(check)** Each posted read takes a generation number. A settle or timeout frees the slot only if its generation is still the current one, so a timed-out read that answers late can't free a newer read's slot.
- **Why one shared instance:** a pointer move asks either `clickPath` (station body) or `platformReach` (platform circle), never both. Sharing the slot makes the invariant hold across both. `stopMarkers.hover` then calls `pointerRead.drop()` once at its top, and the branch the pointer is in asks again. A waiting read the pointer has left is gone, whatever kind it was. `orderGap` happens during a panel drag, when the map pointer isn't moving, so sharing costs it nothing.

## Changes
1. **app/src/workers/oneRead.ts** (new): class `OneRead` as above, and the exported instance `pointerRead`. Its doc comment states the invariant.
2. **app/src/workers/clockClient.ts**: export `POLL_LOST_MS`. Nothing else changes there.
3. **app/src/map/lineToolAhead.ts `hoverStop`:**
   - If `readFor(line, station)`, return as now (an in-flight or landed read for this station is in hand).
   - Otherwise `pointerRead.ask(...)`. Its start function stamps `read` (game, `editsSentCount()`, line, station, cleared results) **at posting**, then calls `queryClock` and fills `read` and calls `landed` only if `read` still holds that stamp, as now.
   - This also fixes a quiet mismatch. A read held on the page while a click was sent is now stamped with the count that includes that click, which is the model the worker reads it against.
   - Update the header comment (lines 1-5) and the `read` doc to "stamped when posted".
4. **app/src/map/stopMarkers.ts:**
   - `hover`: one `pointerRead.drop()` at the top. It replaces both `this.platReachNext = null` lines (the one after `hit`, and the `else` after `askPlatReach`).
   - `askPlatReach`: keeps `syncPlatReach` and the `platReachAsked` check before asking. It asks through `pointerRead.ask`.
     - **(check)** The start function runs `syncPlatReach()` again, takes its `stamp` and the line from that moment, and returns nothing if there is no line or `platReachAsked` already has the id. So a read that waited across an edit or a line change posts with the current stamp.
     - Only then does it add the id to `platReachAsked` and post. A dropped waiting ask is then asked again on the next move. The answer handling is unchanged, minus the busy and next bookkeeping and the self-call at the end.
   - `syncPlatReach` and `clearPlats`: drop their `platReachBusy`/`platReachNext` resets. `clearPlats` calls `pointerRead.drop()`.
   - Update `askPlatReach`'s doc comment.
   - `activate`'s post-click `hoverStop` stays as it is: it now waits on the page behind the one read in flight, and the next pointer move replaces it.
5. **app/src/ui/inspector/LineInspector.tsx `rowDown`:**
   - `ask(g)` goes through `pointerRead.ask`. The `done`, `g === from`, `g === from + 1` **(check)** and `gaps[g]` checks are made in the start function, at posting. It returns nothing when one of them holds.
   - The drag's end (where `done` is set) calls `pointerRead.drop()`.
   - `inFlight`, the self-calls `ask(gap)` and the `.catch` branch go (the slot frees on rejection). Each pointer move calls `ask(gap)` as it does now, so the newest gap wins.
6. **docs/architecture.md** "Edits never queue behind polling": one sentence. Reads asked as the pointer moves (`clickPath`, `platformReach`, `orderGap`) share one slot (`pointerRead`, workers/oneRead.ts): one in the worker, the newest waiting on the page. So an edit waits behind at most one of them.

## Deletes
- stopMarkers.ts: fields `platReachBusy`, `platReachNext` and their six assignments; the trailing `askPlatReach(next)` in its answer.
- LineInspector.tsx: `inFlight`, the two `ask(gap)` self-calls in the answer and `.catch`.
- lineToolAhead.ts: the stamp taken at ask time, which moves into the start function.

## Readers, from a search
| Thing | Readers (file:line) | Owner after |
|---|---|---|
| `clickPath` query | lineToolAhead.ts:24 (only asker); clockQueries.ts:19 (worker); clockClient.ts:89 (`STOP_READS`, unchanged); protocolEdits.ts:575 (type) | `hoverStop` via `pointerRead` |
| `hoverStop` | lineToolAhead.ts:20; stopMarkers.ts:41, :1214 (hover), :1275 (after a click) | unchanged signature |
| `read` / `readFor` | lineToolAhead.ts:16-17, :21, :25, :36, :43 | lineToolAhead.ts, stamped at posting |
| `hoverTier` | lineToolAhead.ts:35; stopMarkers.ts:1113 (tag words), :1239 (click refusal) | unchanged |
| `platformReach` query | stopMarkers.ts:516; clockQueries.ts:25; protocolEdits.ts:581 | `askPlatReach` via `pointerRead` |
| `platReachBusy` / `platReachNext` | stopMarkers.ts:240-241, :473-474, :485-486, :509-510, :514, :517, :528-530, :1164, :1225 | deleted |
| `platReachAsked` | stopMarkers.ts:238, :471, :484, :508, :513 | stopMarkers, set at posting |
| `orderGap` / `inFlight` | LineInspector.tsx:729-746; clockQueries.ts:29 | `rowDown` via `pointerRead` |
| `POLL_LOST_MS` | clockClient.ts:123, :1466, :1485 | clockClient.ts (exported) |
| `Newest` | clockClient.ts:281, :356, :357 | untouched (named copy) |
| Docs | architecture.md:276-278 (`clickPath` described, still true), :485-491 (gets the sentence); ui-building.md:1231 (`order_gap` "one in flight", still true) | |

## What the player will see
On a long line such as NYC's 1, sweeping the pointer across several stations in Edit stops: the tag for the station under the pointer gets its insert tier and reversal station after at most one leftover read, not after a read for every station passed. A click right after a sweep is answered after at most one leftover read (up to about 0.8 s on that line), not several seconds. The same holds for hovering platform circles and for dragging a stop row in the line panel. Nothing new on screen and no new text. No changelog item: the slowdown came with T-6123, which is unreleased (changelog item c533 is still in next.json).

## Edit time and derived state
- **Edit time:** better. Nothing is added per edit or preview. Pointer reads go from one per station passed to at most two (one running, one waiting). No scan, no cache skipped.
- **Derived state:** none new. The busy flag and the waiting read now have one owner (`pointerRead`) instead of two hand copies. `read` stays as hoverStop's record of its last posted read.

## Production files
- `trainworld/app/src/workers/oneRead.ts#*` (new)
- `trainworld/app/src/workers/clockClient.ts#POLL_LOST_MS`
- `trainworld/app/src/map/lineToolAhead.ts#hoverStop#read`
- `trainworld/app/src/map/stopMarkers.ts#hover#askPlatReach#syncPlatReach#clearPlats`
- `trainworld/app/src/ui/inspector/LineInspector.tsx#rowDown`
- `trainworld/docs/architecture.md`

## Done command, tests, fixture
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/gates.mjs --change fix`
- **No unit test** (budget "App logic"; the class is about 20 lines and the game run shows it).
- **One game run** (`play.mjs`, the real save `T-007-real-nyc.save` on the builder's Vite). Find line 1's stations the way checks/t2766-stopwait.mjs picks its line's stops.
  - Open line 1 in Edit stops. `act.hover` six consecutive stations with no wait between, each with `{ steps: 1, settleMs: 0 }` **(check)**. At once, count the unanswered `clickPath` entries in `tw.client.sent` (`what === "clickPath"`): it must be at most 1. On master it would be up to 6.
  - Then click the last hovered station and report seconds from click to its stop row changing.
  - Hover two platform circles in a row (same hover options) and count `platformReach` the same way (at most 1).
  - **Stop rule:** more than one unanswered pointer read after a sweep means the slot isn't shared or isn't used. Stop and report.
- Not run in the tree: t2766-stopwait.mjs (a standing check on the same click path; the orchestrator may run it at landing).

## Estimate and builder
- About 25 lines new (with the generation guard), about 25 removed, across 4 app files and one doc sentence. "App logic" agents take a median 18 min (`agent_tokens.py stats`). The real save's load and one probe add about 5 min: **35-40 min**.
- **Builder:** Gemini Neon (line track-rework, her 12-08 split), with the Opus review before landing.
- **Overlap:** tree t5900 (a v0.4.7.2 hotfix branch) changes clockClient.ts and architecture.md, but not near `POLL_LOST_MS`, so the risk is a rebase only. No other open tree touches these files in committed work.

VERDICT: simplest
edit time ok (fewer worker reads; nothing added per edit)
derived state: none new; two hand copies of the busy/waiting slot folded into one owner
visible: on long lines, the hover tag's tier and a click after a sweep wait for at most one leftover read instead of one per station passed
gaps: `Newest` (clockClient.ts, station checks and previews) is the same idea for message answers and is left as a named copy; the in-flight read can't be cut short (one synchronous WASM call), so a click can still wait up to about 0.76 s on NYC line 1, and making `click_path` itself cheaper would be a separate task

# T-4442 next stage: a station check never runs ahead of a click sent after it

Plan: for T-4442's next landing; filed under T-4442. Read-only planner, 12-16, master e3c173008 (T-6701 in) with
T-6562 (61d67230f). Nothing built or run. Paths under `trainworld/app/src/` unless they say otherwise. Figures: b6701b's
Asia click run, tree t6701 against master, one run each, same session (notes/agent-reports/read/r-7d26c57f.json).

## Which wait to cut, and why this one
Per later click (2-4) on the tree that landed, ms: post 18/14/14, queued 76/70/149, apply 35/35/30, patch 11/7/5,
confirm 140/127/198. In the queue: **`previewStation` 53/39/49, on every later click** (master 65/52/51, every later
click too); the follow-up piece the click lands behind, one per click and a different one each time (`settle: services`
23, `settle: rates and departures` 19, `settle: timing` 91); boarding steps 0/12/8. The station tool's own hover check
is the only large wait on every click. Without it the three would read about 87, 88 and 149 (subtraction, not measured).

Why it is in front: the bench moves the pointer and presses at once (edit_bench `fireClicks`, lead 0), as a player
clicking quickly along a line nearly does. The move posts a station check (`checkGhost` -> `checkStation`), the press
posts the click a few ms later. Both arrive while a follow-up piece runs (those run in their own timer tasks, outside
the message queue, clockFollowUp.ts `pump`). When the piece ends, the check's message is taken first and runs whole in
its task (station checks are "preview" class: they jump ahead of a follow-up); the click waits for it. The check is a
dry run of the same `station_at` the click does, so its answer is worth nothing once the click is in: the click answers
the same question, and the ghost asks again anyway once the click's patch changes the world (`altsKey` holds
`clickWorld().version`).

## Simplest model and invariant
- **Invariant: the worker never works out a station check ahead of an edit the page sent after it. A check that
  reaches the front with an edit waiting behind it goes to the back of the queue, behind that edit, and is answered
  there, once.** Every check is still answered exactly once; only its place in the queue moves.
- How the worker knows: `cs.editsQueued` already counts edits received and not yet begun (clock.worker.ts `enqueue`).
  A message already posted but not yet received is seen by yielding one task first, as `loopTiers` already does
  (clockQueries.ts `handleQuery`: "the promise queue can drain before onmessage gets the next click already posted").
  That yield-then-look becomes one helper both use. The yield is a message to the worker itself (a `MessageChannel`),
  not a 0 ms timer: a follow-up piece ending just before schedules its next piece as a 0 ms timer
  (clockFollowUp.ts `pump`, `stepThenRun`), and a timer yield would queue behind it, so the next piece (19-91 ms) would
  run before the click. A posted message queues with the page's messages, behind the click already in the inbox
  (Chromium runs both from its posted-message queue, in order; the stop rule below is what shows it held).
- Where: in the queue step itself (`enqueue`'s step, before the message's lap begins), not in `dispatch`, so the
  yield and a moved check never count as a `previewStation` lap in a click's `behind`, and the move re-enqueues with the
  game it came in (`enqueue(msg, game)`): a game opened meanwhile answers it as failed through the existing
  `keptGame` test. `dispatch`'s model checks (`modelDown`, `!cs.api`) then run after the wait, as for any message.
- Stored once: nothing new. `cs.editsQueued` is the one owner of "an edit waits"; the queue's order is the one owner of
  what runs first.
- **Why nothing simpler works:**
  - Dropping the check (answer it stale, as track previews are): `ferryDraw.ts checkPortNow` awaits a station check's
    answer on its own click and would hang; the ghost of a refused click keeps the same key (the world did not change)
    and would never be answered until the pointer moves. Moving keeps every caller as it is.
  - The page cancelling it at the press: the check's message is already ahead of the click's in the worker's inbox,
    and the worker runs it in its own task before it reads anything behind it. Only the worker can see both.
  - Making the check cheaper: it would still sit in front of every click; worth a profile later (see the last section),
    but not the cut for this wait.
  - Moving every preview-class message (track previews, the delete tool's removal question): their answers are drawn
    or awaited without the station tool's key check; not read here, and not on the station click run. Named below.
- Track rules: none touched. 0 rows added, 0 removed.

## Changes
1. **workers/clockState.ts `editWaitsBehind`** (new, beside `cs.editsQueued`): if no edit is counted, yield one task
   by a message through one `MessageChannel` kept for it (never a timer, see above); then whether an edit is counted.
   Doc comment: the queue can drain before `onmessage` has the next message the page already posted, and a timer
   yield would let a follow-up piece's 0 ms timer go first.
2. **workers/clockQueries.ts `handleQuery`**: `loopTiers` uses `editWaitsBehind` in place of its own two lines; it
   still answers `skipped` (its caller, map/stopMarkers.ts, asks again on the new world). Its yield becomes the
   channel's too; it is "wait" class (never runs while a follow-up waits), so this changes nothing for it.
3. **workers/clock.worker.ts `enqueue`** (its queue step): for a `previewStation`, before `lappedAsync`, if
   `editWaitsBehind()` then `enqueue(msg, game)` again and return: no lap, nothing sent, no `dispatch`, so nothing
   counted as a change and `trackVersion` untouched. When kept, it goes on to `lappedAsync` as now. `dispatch` is not
   changed. One line of comment: why it goes behind (the click answers the same question).
4. **docs/architecture.md**, the "Previews go before an edit's follow-up" paragraph: one sentence: a station check
   that has an edit sent after it waiting goes behind that edit (T-4442).

## Readers, from a search (one owner each)
| What moves or is shared | file:line | Owner |
|---|---|---|
| `cs.editsQueued` | clockState.ts:419; clock.worker.ts:204, :207; clockQueries.ts:100-101 | clock.worker.ts `enqueue` |
| `previewStation` handling | clock.worker.ts:1071-1105 (handler), :492 (`failAnswer`); clockFollowUpOrder.ts:58 ("preview" class); protocolEdits.ts:478 | clock.worker.ts |
| the check's post and answer | clockClient.ts:1574-1578 (`checkStation`, `Newest`), :1386-1391 (`stationCheck`), :273 (exported `checkStation`) | clockClient.ts |
| callers whose answer may now come after an edit sent behind their check | map/stationTool.ts:128 (`roadCheck`, keyed by world version), :960 (`checkGhost` trial: writes `tried` captured for its scope, which holds the world version, stationTool.ts:879-881), map/stationFree.ts:133 (`freeGhost`), map/ferryDraw.ts:491 (`portCheck`), :519 (`checkPortNow`: no edit of its own is sent while it waits) | each tool |
| `loopTiers` skip | clockQueries.ts:98-101; map/stopMarkers.ts:393 | clockQueries.ts |
| follow-up pieces' 0 ms timers (what a timer yield would queue behind) | clockFollowUp.ts:66 (`later`), :155 (`stepThenRun`), :181 (`pump`), :216 (`startNow`) | clockFollowUp.ts |
| the message's lap (`behind:` in a click's answer) | clock.worker.ts:211 (`lappedAsync(msgLap(msg), ...)`); clockState.ts:209-212, :215 (`waitedFor`); tools/edit_bench.mjs:420 | clockState.ts |
| a kept message from another game | clock.worker.ts:197, :210 (`keptGame` -> `failAnswer`, which answers a `previewStation`, :492) | clock.worker.ts |
| the doc sentence | docs/architecture.md:126-128 | architecture.md |

A moved check is answered on the model after the edit. That already happens today for any check posted after an edit;
every caller keys its answer by spot and world version, so an answer for the old key is kept under the old scope or
dropped by `refreshGuess` (stationTool.ts:996-1003).

Plan check answers (notes/T-6713-check.md, PASS WITH FIXES): took all of them, each checked against the code.
- The edit-time risk and Fix 1 are right: a piece ending at the same moment sets its next piece as a 0 ms timer
  (clockFollowUp.ts:181, :155) before the check's message is taken. A 0 ms timer yield queues behind it, and the click
  is held in the chain behind the yielding check, so a second piece (19-91 ms) would run before the click could stand
  it aside (clock.worker.ts:429). The yield is now a posted message (Simplest model, Changes 1).
- Fix 2 is right: clock.worker.ts:211 laps the whole `processMessage`, so a yield or move inside `dispatch` would show
  as `behind: previewStation` and fail the stop rule. The move now happens in `enqueue`'s step before the lap.
- Fix 3's two edge cases are right: the move passes `game` so a game opened meanwhile answers the check as failed
  (clock.worker.ts:210), and with the move before `dispatch` its model checks run after the wait.

## Deletes
- The inline yield-and-look in `handleQuery` (`loopTiers`), replaced by the helper.

## What the player will see
On a big save, placing stations one after another on running track: each click is confirmed sooner, by the hover
check's share (39-53 ms of 127-198 ms per later click on her Asia save), and the next click goes sooner with it. While
clicks keep coming, the ghost's red or blue for the spot under the pointer comes after the click instead of before
it; it shows the layout's guess meanwhile, as it does today between answers. No new player text. Changelog: none new;
c699 ("Edits on big saves show up about twice as fast after the first click") covers it, with a `--note` naming this
landing.

## Not asked for
Nothing visible is added.

## Edit time
Adds one posted-message hop before a station check when no edit is counted (well under 1 ms, no timer clamp), and
moves a check behind a waiting edit; the check's work is unchanged and runs once. The hop lets only messages already
posted go first, never a follow-up piece's timer (Changes 1), so no piece cuts in ahead of a waiting click. No scan,
no cache skipped, no whole-save work.

## Derived state
None.

## Production files
- trainworld/app/src/workers/clockState.ts#editWaitsBehind
- trainworld/app/src/workers/clockQueries.ts#handleQuery
- trainworld/app/src/workers/clock.worker.ts#enqueue
- trainworld/docs/architecture.md

## Done command, tests, stop rule
- Worker: `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change fix`. No unit test: the
  rule is about the event loop's order, which only a page shows. No WASM build (no Rust change).
- One game run with `node trainworld/checks/play.mjs` on the tree's own Vite, real NYC save (`T-007-real-nyc.save`),
  `twPatchChecks(true)` as T-6701 did: four stations fired along running edge 130 with the pointer moved and pressed
  together (as edit_bench `fireClicks`), all placed and named; then one click on a spot that is refused (on a station
  just placed) and the pointer left still: the refusal is said and the ghost shows the worker's verdict (not held);
  no "T-4214 check" console error, no page error.
- Stop rule, bench builder (Sonnet, `bench_hold.ps1 -Cores 4`), tree then master back to back in one session:
  `edit_bench.mjs --save C:/Users/anita/projects/maps/artifacts/trainworld/perfbench/saves/asianita-day568.save
  --only clickrun --steps`. Met when `previewStation` is in no tree later click's `behind` while it is in master's,
  every click is ok on both sides with the same tries, and `noPatch` is 0 on both. If master's later clicks list no
  `previewStation`, the run did not reach the case: report it and stop (no rerun to hunt). If a tree later click still
  lists it, report that click's `page` events (when the check was sent against the press) and stop: the check began
  before the click was posted, which is the next cut. Not met either if a tree later click lists more follow-up
  pieces (`settle: ...`) in its `behind` than master's most: that would be a piece cutting in during the hop, the
  ordering the channel yield is for. Read queued, behind, apply and patch, not only confirm.
- Budget: "App logic" row (typecheck, one game run), plus this Asia pair.

## Estimate and builder
- Similar: T-6701 (33/8 lines, TS plus 4 lines of Rust): Astra worker 2.4 minutes on its last resume, bench pair
  b6701b 38.8 minutes (an 8-minute WASM rebuild and a 15-minute wait for another hold inside it).
- This: about 12 lines of TS and one doc sentence, no WASM: **about 20 minutes** for Astra (or a Sonnet builder: a
  pattern to copy, files known, an easy check), game run included, plus the bench pair by a Sonnet builder, **about
  35 minutes**.

## What would still stand between later clicks and 0.1 s after this landing (Asia, per later click)
| Part | now (tree t6701) | after this landing |
|---|---|---|
| `previewStation` in front | 39-53 | gone where the click was posted before it began |
| the follow-up piece the click lands behind | `settle: timing` 91, `settle: services` 23-26, `settle: rates and departures` 19 | same |
| boarding steps in front | 0-12 | same |
| apply (the click's own work) | 30-35 | same |
| post (page, press to edit sent) | 14-18 | same |
| patch | 5-11 | same |
1. **`settle: timing` (91 ms, one click in three):** the largest left; a click behind it stays over 0.1 s. Needs a
   native profile on the Tokaido trunk again (notes/T-4442/clickprobe.rs, stage 4's method) to say whether `retime`,
   `own_ends` or the trains noted after it has grown back since stage 6.
2. **The other pieces (19-26) plus apply and post:** a click behind `services` reads about 87 ms, so the rest only
   matters together with item 1.
3. **Odd number:** the hover check (39-65 ms) costs more than the click it previews (apply 30-35); on 11-29 it was
   10-19. After this landing it no longer delays a click, but it is how quickly the ghost answers while hovering on
   her Asia trunk. Worth a native look alongside item 1.
4. **Cousin not done:** a track tool click can wait the same way behind its ghost's preview (preview, previewEdge),
   which has its own stale path; not on the station click run. Worth reading only if a track click run shows it.

VERDICT: simplest

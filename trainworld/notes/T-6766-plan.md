# T-6766 redo plan: the page tracks edits not drawn yet by number, in one table

**Call made mid-build, 12-16 21:29 (orchestrator, to t6766):** Her save is now at C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t6766/fetched/trainsworld-north-america-day-792.save: read it there, no copy needed. Note: notes/T-6767.md found that 8800's dev-only I5 invariant sweep blocks the clock worker 5-6 s on this save after a pause; your dev Vite runs it too, which helps step 0 reproduce the wait. Carry on from step 0 per the plan.

**Call made mid-build, 12-16 21:49 (orchestrator, answering t6766's question 1):** Good find on B. Use your 2 calls for the normal check only, after a reload with play.mjs --cores 4 (more cores for the slow load). Then report with Fate: left naming the held-state check as what remains; I will resume you in a fresh run with its own play-call budget for that check. Do not combine the two into one call. Question: "Step 0 confirmed B (5 s and 30 s backstops both fired), L1 built and typecheck and clockShares green. Hosted one-core save took over 170 s to load, Venice pack and many water masks timed out, no applied messages within the 40 s baseline wait. Now at 8/10 play calls. Plan needs reload plus normal and held-state checks. Can you provide more play calls and cores for the two checks, or should I combine both into the last call after reload and report left if the save still cannot settle? I prefer more calls for the slow load and separate checks."

**Call made mid-build, 12-16 22:10 (orchestrator, to t6766):** Neon review of L1: notes/T-6766-review.md, VERDICT FIX, 1 finding (an already-answered edit whose follow-up network fails, or a panic recovery with down: true, leaves its entry in out forever, and with both timeouts gone every later map click waits). Fix it at the owner: on recovered with down, clear pending; a follow-up abandoned after its answer releases its out entry. No timeout comes back. Neon found the diff can't explain the earlier check timeout (packs and water masks on 1 core). Then: typecheck, the normal check (play.mjs --cores 6, a city pack that loads), and the 15-second held-state check on the same session's track: placed track stays shown after switching tools and a station can be placed on it. A failing test: fix your own code; ask before changing an expected result, loosening a check or changing a rule. Report Fate done or left.

Calls from the plan check (orchestrator 19, 12-16, notes/T-6766-check.md item 5), all in L1: (1) in clockMain.ts
`buildStateSteps`, capture `upTo = cs.changes` right after `stateRows.begin`, before the step's yields, and put that
captured value on the state (outside patches sent during the yields must not be claimed); (2) clockClient.ts
`checkPatched` compares with `<=`, like the other readers; (3) with the 5 s click wait gone, reuse `tk.waitTimer` for the
spinner timer or delete `waitTimer` from tools.ts and toolWait.ts. The old patch plan is notes/T-6766-patch-plan-superseded.txt.

Written against master ad80d641b (12-16 21:12) from notes/edit-speed-review-2026-12-16.md sections 2 and 3,
notes/T-6766-diagnosis.md and the code. Read-only; nothing was run. Paths are under `trainworld/app/src/` unless they
start with `trainworld/`. Supersedes notes/T-6766-plan.md (its step 0 is reused here). Anita approved the redo 12-16
(ask a-2026-12-16-49): "lets not start any new ideas unless they make this code simpler." Every landing below
removes more lines than it adds.

## Simplest model and invariant
- **Invariant:** what the page shows ahead of the worker, and what the tools pick on, for an edit is released only
  by a message that says it holds that edit, or by the edit's refusal (or a restart or load, which clear everything).
  It is never released by the order messages arrived in, by a timer, or by a match on distance.
- **One number, given by the worker.** The worker counts the changes it tells the page about (`cs.changes`): +1 after
  each edit's apply, and +1 for each `outside` patch (station names, re-priced track, T-4506, which no edit numbers).
  Every message that carries an edit's word, a patch, rows, a network or money says the count it holds (`upTo`).
  A state's count is read with its rows (`buildStateSteps`, beside `rowsRead`), so a state built before an edit can
  never claim it, whatever the queue does after. An edit's word carries its own number.
  - Edits only, without outside patches, is not enough: a state built before a re-price would then drop that patch.
- **One table.** game/pending.ts's entries already hold one entry per edit. Each entry also keeps its patch (points,
  rows, rails, gone ids). The map draws, and the tools pick on, one composition of that table over the drawn network
  and the world. The click map's own patch list, the patch log and the distance matching go.
- **Why nothing simpler works:** arrival order is right only while the worker's queue keeps "every state posted after
  a word was built after that edit". That promise lives in `later`, `standAside`, `carry` and the follow-up-first
  rules. It changed six times this week, and its failure is quiet: the track drops. Matching pieces by distance
  is a repair for pieces kept only for track segments. Keeping every edit's own pieces makes it unnecessary.
- **What stays:** `game/editGuess.ts` and the `workers/clockWord*.ts` files (see "editGuess and the word" below).
- **Track rules:** 0 rows added, 0 removed. docs/track-rules.md covers no part of what is shown ahead.

## The split: four landings, in order (one task each, Astra, app/)
| # | Task | Makes true | Lines (est.) |
|---|---|---|---|
| L1 | T-6766 | Every release is by number; no click is carried out on a map without the edits before it | +30 / -45 |
| L2 | new | The map ahead and the tools' points are one composition of the table; no distance matching | +75 / -185 |
| L3 | new | The tools' world is the same table over the world; no patch log | +45 / -90 |
| L4 | new | No backstop timers on entries or clicks; one list instead of entries plus "edits out" | +25 / -75 |
Total about +175 / -395 (net about -220), test lines not counted. Each later task depends on the one before.

## L1 = T-6766: numbered states (fixes her two symptoms)
**Invariant:** a click-map patch, a stand-in and a waiting click each wait for a message numbered at or past their
edit; a click never goes ahead on a map lacking an edit sent before it.

### Step 0: show the drop on master, and name the trigger (about 20 min, before any edit)
- Copy `C:\Users\anita\Downloads\trainsworld-north-america-day-792.save` to the worker's scratch folder. Run its own
  Vite on master's code, then `node trainworld/checks/play.mjs start <scratch>\trainsworld-north-america-day-792.save --port <p> --cores 3 --timeout 170`.
- One probe file in scratch (`play.mjs do --file`), no code edits, built like checks/t4214-waiting-clicks.mjs.
  - Wrap `tw.client.receive` to log each message: kind, `orderOf`, seq, whether it had a patch; for states, rows or
    network and anchor version. Wrap `takePatch` to log its return.
  - After each state or network is taken, log whether each segment edge id is held by the world (`edgeOf`) and by
    `tw.renderer.net.edgePts`. Take the ids from the word's `patchFresh`.
  - A `requestAnimationFrame` sampler logs `pendingNow().entries` and `aheadNow().pieces`. For each piece id it logs
    whether that id is in `clickNet(renderer.net).edgePts`, in `edgeOf(clickWorld(), id)`, and in `renderer.net.edgePts`.
  - Keep the page's console warnings and errors (the "waited its longest" warning, the T-4214 patched-rows check).
- Actions: move the camera to open ground beside her newest track, then `act.tool('track')`. Draw three segments
  with `act.press`, `{ shift: true }` on all but the last; not `act.drawTrack`, which waits for each state. Then
  `act.tool('station')`, and `act.hover` then `act.press` on the middle of segment 2. Use `wait.until` the drawn
  network's version equals the world's and no entry is left (40 s timeout).
- **Read it, and stop by which trigger it shows:**
  - A. A state or network taken after the word lacks the segment: build L1.
  - B. The station click went ahead on the 5 s backstop: build L1, which deletes that backstop.
  - C. The patch was never laid at the word (`takePatch` false, an anchor mismatch, or no patch sent): stop and report.
    L1 then only makes the click wait for the network. Laying the patch at a moved anchor is its own task.
  - D. A piece left the drawing while the click map and world still held it: build L1, then report that her symptom 1
    needs L2. T-6766 stays open until L2 lands.
  - No drop in two runs: stop and report both logs. T-6767 may have removed the wait. Never hold states in the page on
    master: holding reorders arrival and makes the fault.

### Changes
- **Worker:**
  - `workers/clockState.ts`: `cs.changes` (never reset in a worker's life). `send` stamps `upTo: cs.changes` on every
    message except `state`.
  - `workers/clock.worker.ts`: `handleEdit` adds one beside `noteApplied()`, covering refused and noop edits.
    `settingEdit` adds one right after `runSetting`.
  - `workers/clockPatch.ts`: new `sendOutside(patch)` adds one, then sends. `patchOutside` and the `stationName`
    handler (clock.worker.ts) call it in place of their two `send({ kind: "outside" ... })` lines.
  - `workers/clockMain.ts` `buildStateSteps`: the state's `upTo` is set beside `rowsRead`. A network built in later
    pieces may hold an outside change more than its number says. That is harmless: the patch is kept one network longer,
    and its points are the same.
  - `workers/protocolState.ts`: `ClockState.upTo`, and `upTo` on the page's `FromClock`.
- **Page:**
  - `workers/clockClient.ts`: delete `arrived`, `orders` and `orderOf`. Every `this.orderOf(msg)` reads `msg.upTo`,
    or `msg.state.upTo` for a state, in `applyState`, `checkPatched`, `takePatch`'s log and `receiveMessage`'s money,
    cash, outside, applied and edited cases.
  - `workers/clockShares.ts`: `gen` becomes "the number a state holds"; `<` becomes `<=`.
  - `game/pending.ts`: `pendingTaken`, `pendingWord`, `pendingAnswer` and `pendingNetIn` take numbers.
    `pendingNetIn` and the undo's `last.word` compare `<=`. Rewrite the header's "Message order says what a state
    holds" as numbers. Delete `OUT_MAX_MS`, its sweep in `editsOut`, and `outDrop`.
  - `map/clickMap.ts`: `Patch.order`, `patchFresh` and `clickNetIn` use the number, and keep a patch while
    `n > upTo`. Update the header comment.
  - `map/toolWait.ts`: delete `CLICK_WAIT_MAX_MS`, `armWait`'s long timer (keep the spinner's), the "late" branch in
    `tryClicks`, and the header's 5 s sentence.
  - `main.ts`: `onState`'s `put` passes `s.upTo`. `onPatch` and `checkHeld`'s comment move to numbers.
- **Docs:**
  - `trainworld/docs/architecture.md`: replace "Message order says what a state holds" with the number rule, and
    "drops the patches that arrived before it" with "whose number it holds". Delete "carried out on the map as it
    is after 5 s".
  - DECISIONS.md: "numbers from the worker, not arrival order", with the reason above.

### Readers (grep, ad80d641b; owner in bold)
- `orderOf`, owned by **clockClient.ts**:934: clockClient.ts:1040, :1057, :1154, :1161, :1352, :1357, :1367, :1374;
  main.ts:436, :442, :445.
- `patchLog` order, owned by **clockClient.ts**:632: :826, :840, :856, :1051, :1052, :1089, :1352, :1362.
- `pendingTaken`, owned by **pending.ts**:424: main.ts:436; clockClient.ts:1054, :1154, :1161.
- `pendingWord`, owned by **pending.ts**:364: clockClient.ts:1360. `pendingAnswer`, owned by **pending.ts**:406:
  clockClient.ts:1367. `pendingNetIn`, owned by **pending.ts**:517: main.ts:445.
- `patchClickNet`, owned by **clickMap.ts**:52: main.ts:424. `clickNetIn`, owned by **clickMap.ts**:66: main.ts:442.
  `patchFresh`, owned by **clickMap.ts**:63: trackDraw.ts:94. `onPatch` order: clockClient.ts:378, :819; main.ts:421.
- `ChargeShareTracker`, owned by **clockShares.ts**: clockClient.ts:1057, :1359, :1374; clockShares.test.ts.
- `OUT_MAX_MS` / `outDrop`, owned by **pending.ts**:477, :527: toolWait.ts:17, :123. `CLICK_WAIT_MAX_MS`, owned by
  **toolWait.ts**:27: :94, :121.
- Worker stamp points: clock.worker.ts:623 (`runSetting`), :704 (`noteApplied`), :976 (outside); clockPatch.ts:144;
  clockMain.ts:825 (`rowsRead`); clockState.ts:322 (`send`).

### Deletes
- The page's arrival counter (`arrived`, `orders`, `orderOf`).
- The 30 s "edits out" backstop and `outDrop`.
- The 5 s click backstop.
- The duplicate `outside` send.
- The architecture.md sentences on arrival order and the 5 s wait (rewritten).

### What the player will see
On a big save where the network comes seconds after the clicks, track just placed stays drawn when she switches to
the station tool, and a station placed on it goes on it. A click made while an edit sent before it is still missing
from the map waits with the spinner until the map has it, then goes on that track. On her save that is up to the
worker's 5-6 s block until T-6767 lands. Before, it went ahead after 5 s on a map without the track. Deleting that
wait is in the approved review, section 3.
Changelog: one fix item (track, `--fix`): "Track just placed no longer disappears for a while after switching tools
on a big map, and stations can be placed on it right away". No player text.

### Edit time, derived state
- **Edit time:** no change. The same comparisons run, on numbers. No scan, no whole-save work.
- **Derived state:** none new. `cs.changes` is the worker's one counter. The page only reads it.

### Production files
- trainworld/app/src/workers/clockState.ts#cs#send
- trainworld/app/src/workers/clock.worker.ts#handleEdit#settingEdit#stationName
- trainworld/app/src/workers/clockPatch.ts#patchOutside#sendOutside
- trainworld/app/src/workers/clockMain.ts#buildStateSteps
- trainworld/app/src/workers/protocolState.ts#ClockState#FromClock
- trainworld/app/src/workers/clockClient.ts#orderOf#arrive#applyState#checkPatched#takePatch#receiveMessage
- trainworld/app/src/workers/clockShares.ts#ChargeShareTracker
- trainworld/app/src/game/pending.ts#pendingWord#pendingAnswer#pendingTaken#pendingNetIn#editsOut#outDrop
- trainworld/app/src/map/clickMap.ts#Patch#patchClickNet#patchFresh#clickNetIn
- trainworld/app/src/map/toolWait.ts#armWait#tryClicks
- trainworld/app/src/main.ts#onPatch#onState#checkHeld
- trainworld/docs/architecture.md, trainworld/DECISIONS.md

### Done, tests, estimate
- `npm run check --prefix trainworld/app`; `npx vite-node src/workers/clockShares.test.ts` (from app/).
  - If a test's expected result changes with `<=`, stop and ask (CLAUDE.md "A failing test").
- Run step 0's probe again on the same save with the change: no frame where a piece leaves while the drawn network
  lacks it; the station lands on segment 2's edge (read from the settled world); no "waited its longest" warning.
- Run it once more with full states held in the page for 15 s, as t4214-waiting-clicks does. With numbers this run is
  faithful, and it makes the slow-network window happen even after T-6767. The station must land on segment 2 while
  the states are still held.
- `node trainworld/checks/gates.mjs --change fix`; one changelog item.
- Orchestrator at landing: checks/t4214-waiting-clicks.mjs and checks/t4170-one-path.mjs. List her save under "Her
  saves" in docs/test-scenes.md.
- **Budget:** App logic (typecheck and game runs; no benchmarks).
- **Estimate:** 80-100 min (step 0 about 20 min, two big-save runs after). Similar: T-6760 (+111/-47) 26 min Astra;
  T-6729 (+140/-63) 46 min.

## L2: the stand-in is the edit's own patch, and the tools' points are the table
**Invariant:** the map ahead and the tools' points (`clickNet`) are one composition. It is the drawn network, minus
each waiting edit's gone ids, plus each waiting edit's patch edges whose points the drawn network lacks or holds
differently, laid in edit order (later over earlier), at the drawn anchor. An edit leaves it only by number or by
refusal.
- **Changes:**
  - `game/pending.ts`: `pendingWord` keeps the word's patch on the entry. An outside patch becomes an entry of its own
    (seq -1, its number, no show). `Composed` gets the laid patches, and loses `pieces` and `opened`; `Show.pieces`
    goes. `atWord`'s argument becomes "laid or not" (the station tool's `placedBox` stays). Export the laid list with
    a version.
  - `map/clickMap.ts`: the view is built from that list, cached on (drawn network, list version). A new patch lays
    only itself, as `patchClickNet` does now; a network set lays what is left. `rebuild` stays.
  - `map/aheadShow.ts` `draw`: pieces are each laid patch's set edges whose points differ from the drawn edge
    (`sameNumbers`, the test `openUnder` uses), drawn from the patch's own points, row and rails. That edge id, and
    the gone ids, are hidden in the drawn network. An edge whose row changed but whose points did not keeps the word's
    look, so a Construct still shows the lines on its track.
  - `map/trackDraw.ts`: `fromMap` and both `atWord` uses go.
  - `main.ts`: `client.onPatch` and the `clickNetIn` call go. The anchor test moves into the composition.
  - `workers/clockClient.ts`: the `onPatch` field and its call go; `takePatch` keeps only the rows half.
  - architecture.md: rewrite the stage E paragraph.
- **Readers:**
  - `openUnder`, owned by **clickMap.ts**:159: aheadShow.ts:32, :57, :66; trackStrokes.ts:334 (comment).
  - `Show.pieces` / `Composed.pieces` / `opened`, owned by **pending.ts**:50, :76-77: pending.ts:145, :171-174;
    aheadShow.ts:32-58.
  - `atWord`, owned by **pending.ts**:98: pending.ts:201, :203, :373; stationTool.ts:211; trackDraw.ts:132, :137.
  - `patchFresh`: trackDraw.ts:12, :94. `patchClickNet`: main.ts:424. `clickNetIn`: main.ts:442.
  - `onPatch`: clockClient.ts:378, :819; main.ts:421.
  - API unchanged: `clickNet` (tools.ts:413, aheadShow.ts:37) and `clickPatched` (main.ts:313).
- **Deletes:**
  - clickMap.ts: `patches`, `fresh`, `patchFresh`, `patchClickNet`, `clickNetIn`, and `openUnder`, `lyingOn`,
    `alongAt`, `offPolyline` and `UNDER_M`, `UNDER_Z_M`, `UNDER_SAMPLES` (the distance matching, about 100 lines).
  - pending.ts: `pieces` and `opened`. trackDraw.ts: `fromMap`. main.ts: `onPatch`. aheadShow.ts: `last.open`.
- **Player:** nothing new. The far half of an edge a station just split is drawn from the station's own patch
  instead of being found within 1.5 m.
- **Edit time:** at most the patch's edges per draw (≤ `PATCH_MAX` per patch); today's `openUnder` loops every
  touched id per sample. The view stays incremental. No whole-save work.
- **Derived state:** the view is derived from (drawn network, table), cached on both. The click map's second patch
  list goes.
- **Files:**
  - trainworld/app/src/game/pending.ts#Show#Composed#compose#pendingWord#ahead#pendingPatches
  - trainworld/app/src/map/clickMap.ts#*
  - trainworld/app/src/map/aheadShow.ts#draw#aheadNow#aheadMapMoved
  - trainworld/app/src/map/trackDraw.ts#segmentClick
  - trainworld/app/src/map/stationTool.ts#stationClick (only the `atWord` argument)
  - trainworld/app/src/main.ts#onPatch#onState
  - trainworld/app/src/workers/clockClient.ts#onPatch#takePatch#receiveMessage
  - trainworld/docs/architecture.md
- **Done:**
  - Typecheck; `gates.mjs --change refactor`.
  - Step 0's probe on her save, plus one station dropped on a blueprint segment still ahead: screenshot beside
    master's.
  - Orchestrator: t4214-waiting-clicks and t4170-one-path.
  - 90-110 min.

## L3: the tools' world is the table over the world
**Invariant:** `clickWorld()` is the last state's world with every patch whose number that state does not hold laid
on, in number order. There is nothing to drop and nothing to lay again.
- **Changes:**
  - `game/pending.ts`: an entry's patch stays until a state numbered at or past it (rows), as well as until its network.
  - `map/clickMap.ts`: `clickWorld()` is cached on (world, table version). It is built with the code moved from
    clockClient.ts `layPatch` (`patchRows`, `applyLinePatch`, `toWorld` with ids, `noteSide`).
  - `workers/clockClient.ts`: `checkPatched` reads the table's patches at or below the state's number (DEV, kept;
    it is the check that a number is honest).
  - architecture.md: rewrite the clickWorld sentences.
- **Readers:**
  - `patchLog`, owned by **clockClient.ts**:632: :826, :840, :856, :1051, :1052, :1089, :1352, :1362.
  - `setClickWorld`, owned by **clickMap.ts**:25: clockClient.ts:63, :849, :1049. `layPatch`: clockClient.ts:827,
    :831, :1052; worldDiff.ts:97 (comment).
  - `clickWorld()` keeps its API: blueprintPick.ts:87, :597, :611, :645, :699; remove.ts:58, :75, :97, :141, :179, :195;
    lineTool.ts:117, :148, :170-342, :391, :401; stationTool.ts:44, :62, :93, :260, :340, :417, :441, :483, :680-802;
    toolDelete.ts:41, :157, :231, :306, :368, :385, :417-471, :524; toolMarks.ts:112; toolPoint.ts:21;
    trackDraw.ts:337, :413, :514; trackSnap.ts:27, :284, :497, :511; xoDrop.ts:41, :57, :105; tools.ts:440, :814;
    aheadShow.ts:35; clockClient.ts:1357, :1359.
- **Deletes:**
  - clockClient.ts: `patchLog`, `patched`, `layPatch`, the null markers, the re-lay loop in `applyState`, and
    `pendingPatchIn`'s call (the entry holding its patch says it).
  - clickMap.ts: `setClickWorld` and `patchedWorld`.
  - The clickMap header's "Pairs" note (one source now).
- **Player:** nothing.
- **Edit time:** the same world build per patch as `layPatch` today, done when the world is first read after a change.
- **Derived state:** the click world, cached on (world, table). The second list of the same patches goes.
- **Files:**
  - trainworld/app/src/game/pending.ts#pendingTaken#pendingPatches
  - trainworld/app/src/map/clickMap.ts#clickWorld#setClickWorld
  - trainworld/app/src/workers/clockClient.ts#patchLog#takePatch#layPatch#applyState#checkPatched#receiveMessage
  - trainworld/docs/architecture.md
- **Done:**
  - Typecheck; `gates.mjs --change refactor`.
  - Step 0's probe on her save: a delete clicked on a segment still ahead removes it.
  - Orchestrator: t4214-waiting-clicks (its three sequences are the click world's test).
  - 70-90 min.

## L4: no backstop timers; one list
**Invariant:** every entry and every waiting click ends by a fact (a number, a refusal, a restart or a load). Only a
guess no edit was ever sent for, which is page-only, still times out.
- **Changes:**
  - `game/pending.ts`:
    - Delete `ANSWER_MAX_MS`, `ARMED_MAX_MS`, `swept` and its warning; the sweep keeps `GUESS_MAX_MS` for unkeyed
      entries only.
    - `pendingSent` always makes an entry (an empty show if nothing is guessed). `editsOut(run)` counts entries with no
      word yet, or with a word, no patch and a network to come (not stop clicks, not the run's own).
  - `map/toolWait.ts`: listens to the table's changes.
  - architecture.md: delete "An armed entry no state clears goes after 30 s".
- **Readers:**
  - Timers, owned by **pending.ts**: :102, :105, :109, :130, :136.
  - `editsOut`: toolWait.ts:65, :66. `setOutListener`: toolWait.ts:51. `pendingNetIn`: main.ts:445.
  - `pendingNow()`: `out` read at checks/t4214-waiting-clicks.mjs:58, :73 (kept, now derived). `armed` read at
    checks/t4170-one-path.mjs:352, :432. `swept` read at t4170-one-path.mjs:481 (the read changes, the expected result
    does not; name it in the report).
- **Deletes:**
  - pending.ts: `Out`, `out`, `outGone`, `pendingNetIn`, `setOutListener`, two timers, `swept`.
  - main.ts: the `pendingNetIn` call.
- **Player:** nothing.
- **Edit time:** none.
- **Derived state:** "edits out" is read off the table, not kept beside it.
- **Files:**
  - trainworld/app/src/game/pending.ts#changed#pendingSent#editsOut#pendingNow#pendingTaken
  - trainworld/app/src/map/toolWait.ts#startClickWait#mapBehind
  - trainworld/app/src/main.ts#onState
  - trainworld/docs/architecture.md
  - trainworld/checks/t4170-one-path.mjs (the `swept` read only)
- **Done:**
  - Typecheck; `gates.mjs --change delete`.
  - Step 0's probe once.
  - Orchestrator: t4170-one-path and t4214-waiting-clicks.
  - 60-80 min.

## editGuess and the word: neither goes in this redo
- **`game/editGuess.ts` stays.** It is the only thing drawn between a click and its word. On her save that gap is
  the worker's whole queue: 5-6 s today. T-6767 shortens it, but an edit behind another still waits.
- **`workers/clockWord*.ts` stay.** The word is the only show for edits that carry no patch: stop clicks, service
  edits, renames, line paths (T-4114), more than `PATCH_MAX` records, or a moving anchor. It also carries the charge.
- **After L2:** for track edits that do carry a patch, clockWordPieces' hides and looks repeat the patch. That part
  can go only if every track edit always gets a patch. That is a separate question with no plan here.

## Later, not planned: what this lets the worker queue drop (review section 2, "Worker queue")
Once states carry their own number, the page no longer needs "every state posted after a word was built after that
edit". A later task can let a state already begun go out with its number instead of starting again. Candidates:
- `later()`'s restart.
- `standAside`'s rows-before-edit, and `carry`/`joined`.
- `sendStateOutside`'s restart.
- The follow-up-first rules in clockFollowUpOrder.ts:36-106 that exist only for the page's reading of order. The
  review counts 34 of 58 message kinds in that class.

File it after L4, with a measurement first. Not part of this plan.

## Not asked for
Nothing goes in any build. Idea: once L1 lands, a T-6767 run on her save shows the whole wait a station click
still has after a track run. That is the number to judge T-6767 by.

VERDICT: simplest

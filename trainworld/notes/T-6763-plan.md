# T-6763 plan: later clicks wait less behind the station preview (next landing of T-4442)

Read-only planner, 12-16, master 7b2de2525 (T-6760 not yet landed; its tree only changes clockMain.ts and sim/, not
the files below). Nothing built or run. Paths under `trainworld/app/src/` unless they say otherwise. Figures:
artifacts/trainworld/scratch/t6760/b6760.md (Asia click run, T-6760 tree, 2 runs). The run's per-click `page` events
were not kept in the main tree, so the timeline below is read from the code and from `queued` against `behind`.

## What previewStation is, and who asks for it in a click run
- It is the station tool's hover check: "would a click here be taken, and where would its box and tracks go". The
  page's `checkGhost` (map/stationTool.ts) asks it through `ClockClient.checkStation` (workers/clockClient.ts, one in
  flight, the newest waiting) whenever the ghost's key changes: the spots under the pointer, platform, pick and the
  tools' world version (`Tools.altsKey`). It is called from the pointer move at once (tools.ts `move`, T-5163) and from
  every repaint of the tool marks (map/toolMarks.ts `placeMarks`). The worker answers it in clock.worker.ts
  (`previewStation` handler -> `preview_station_pick`: a trial `add_station` rolled back, plus pick rows and the
  platform's way). It is "preview" class (clockFollowUpOrder.ts): it goes ahead of an edit's follow-up pieces.
- The click run (tools/edit_bench.mjs `fireClicks(page, pts, 300, 0)`) moves the pointer, presses and releases at the
  same instant. The move asks the check for the spot at once; the click's edit follows about 14 ms later (`post`).
  T-6713 moves a check behind an edit only when the edit is already in the worker as the check comes up. At t=300 the
  worker is in the previous click's follow-up; T-6760 cut the read into 8 ms slices, so the worker comes up between
  slices inside those 14 ms and starts the check first. That is why it is behind 4 of 6 later clicks now (1 of 6 on
  b6750): in each, `queued` is the previewStation lap (34/34, 26/26, 60/59, 42/42), i.e. the click arrived while it ran.
- The check is worth nothing to that click: the click asks the same question, reads `tk.answer` at the click, before
  this check answers, and the answer is stored under the old world's scope, which the click's patch replaces.
- A player's case: Chrome hands the page a move still pending at a press right before the press (moves wait for the
  frame, a press flushes them), so a pointer still moving as the button goes down lands exactly like the bench. A
  longer press (about 0.1 s) mostly hides it, since the check answers before the release.

## Simplest model and invariant
- **Invariant: the station tool asks the worker no check while a click of the tool is on its way (waiting for the map
  or being carried out), and a move's check is asked after the input that came with it.** When the last click on its
  way ends, the ghost asks once for the spot under the pointer, on the world the click left.
- "A click on its way" is already stored: `Tools.waitingClicks` and `Tools.clicksOut` (T-4214). The new
  `Tools.clickOnWay()` reads them; nothing new is stored. The move's ask goes to a 0 ms timer: a press, release and
  click that arrived with the move are input, which Chrome runs before a timer task, so the click is on its way (and
  its edit posted, in `stationClick`'s first try) before the ask looks.
- **Why nothing simpler works:**
  - Worker only (T-6713's rule, a longer hop): the check reaches the worker before the edit exists; no worker rule can
    wait for an edit not yet posted without a guessed wait.
  - The page withdrawing the check at the press (`previewStale` for station checks): by then the worker has begun it
    and a WASM call cannot be stopped.
  - Station checks waiting behind follow-ups ("wait" class): the ghost's verdict after every edit waits the whole
    follow-up (0.3 s and more on Asia), and an idle worker still starts the check before the click.
  - A cheaper check: the right lever for the ghost and for short presses (see the end), but it needs a native profile
    first; not one landing.
  - The bench moving the pointer ahead of the press: hides the moving-pointer press above, which players make.
  - Dropping T-5163's immediate ask (the frame's `placeMarks` only): works the same way but costs every hover up to a
    frame; the 0 ms timer costs nothing.
- Track rules: none touched.

## Changes
1. **map/tools.ts `clickOnWay`** (new method): `waitingClicks.length > 0 || clicksOut > 0`. `takeBackSegment`
   (trackDraw.ts:253) and `startClickWait`'s busy test (toolWait.ts:59) use it in place of their own copy (they keep
   `placing` and `namesPending` beside it).
2. **map/tools.ts `move`** (station branch, :551-556): `checkGhost` goes to a 0 ms timer that re-reads the same
   condition (station tool, rail or tram kind, no open-ground station started) when it runs. Comment: why a timer
   (the input that came with the move goes first), replacing T-5163's line.
3. **map/stationTool.ts `checkGhost`**: the guess (page layout) is worked out and shown as now; the worker is asked
   only when `!tk.clickOnWay()`. The `firstAccepted` stale test also counts `clickOnWay()`, so a check over several
   spots stops at a click, and its `.then` takes that as it takes a superseded key (`refreshGuess`, no answer
   written).
4. **map/tools.ts `carrying`** (its `finally`): when no click is on its way any more and the station tool is in hand,
   `this.guess = null` and `this.place()`, so `placeMarks` -> `checkGhost` asks for the spot under the pointer even
   when a refused click left the world (and so the key) as it was (T-6713's "ghost of a refused click" case).
5. **docs/architecture.md** (:128, the "Previews go before an edit's follow-up" paragraph): one sentence: the station
   tool asks no check while its click is on its way, and asks a move's check after the input that came with it.

## Readers, from a search (one owner each)
| What moves or is shared | file:line | Owner |
|---|---|---|
| `checkGhost` callers | tools.ts:554 (move, becomes the timer); toolMarks.ts:253 (`placeMarks`) | stationTool.ts |
| `tk.guess` (reset at a click's end) | stationTool.ts:947, :950, :970, :973 (`checkGhost`), :997-1001 (`refreshGuess`); tools.ts:790, :811 (`verdict`) | stationTool.ts |
| `tk.answer`, `tk.verdict()` read at the click | stationTool.ts:203, :215 (`stationClick`, read before `carrying` runs: tools.ts:573, :614) | stationTool.ts |
| `clicksOut` | tools.ts:92, :627-629 (`carrying`); toolWait.ts:59, :64 (`mapBehind`), :123; trackDraw.ts:253 | tools.ts `carrying` |
| `waitingClicks` | tools.ts:89; toolWait.ts:53, :55, :59, :71, :91, :102, :106, :154-155, :162, :167; trackDraw.ts:253 | toolWait.ts |
| checks not gated (other kinds, own clicks awaiting them) | stationTool.ts:128 (`roadCheck`, BRT); stationFree.ts:133 (`freeGhost`); ferryDraw.ts:491, :519 (`checkPortNow` awaits its check inside its own click) | each tool |
| the check's post and the newest waiting | clockClient.ts:280-306 (`Newest`), :1574-1578, :1386-1391 | clockClient.ts |
| worker side (unchanged) | clock.worker.ts:212-214 (T-6713 move and stale answer), :1079-1113; clockFollowUpOrder.ts:58 | clock.worker.ts |
| moves with a button held never reach the tool | main.ts:774 | main.ts |
| the bench's input | tools/edit_bench.mjs:472-483 (`fireClicks`), :934 (lead 0) | edit_bench.mjs (unchanged) |

## Deletes
- The immediate `checkGhost(this)` in `Tools.move` (replaced by the timer).
- The two copies of "a click waiting or carried out" in trackDraw.ts:253 and toolWait.ts:59 (now `clickOnWay()`).

## What the player will see
On a big save, placing stations quickly along a line with the pointer still moving as each click goes down: a later
click no longer waits for the hover check of its own spot (26-59 ms of 72-112 ms per later click on her Asia save).
While a click is on its way, the ghost under the pointer shows the layout's guess and gets the worker's red or blue
once the click is answered (today it also waits, and its answer was for the world before the click). A refused click
still gets the worker's verdict on the ghost. No new text. Changelog: none new; c699 covers it, `--note` naming this
landing.

## Not asked for
- None.

## Edit time
No scan, no cache skipped, no whole-save work added. One 0 ms timer per pointer move with the station tool. Fewer
worker checks: none while a click is on its way (those ran after the edit on the new world, ahead of its follow-up
pieces, and their answers were dropped with the old scope); one after each click, which the world change asks today.

## Derived state
None stored. `clickOnWay()` reads `waitingClicks` and `clicksOut`, each with its one owner as today.

## Production files
- trainworld/app/src/map/tools.ts#move#carrying#clickOnWay
- trainworld/app/src/map/stationTool.ts#checkGhost
- trainworld/app/src/map/toolWait.ts#startClickWait
- trainworld/app/src/map/trackDraw.ts#takeBackSegment
- trainworld/docs/architecture.md

Tests: none new (the rule is the page's event order, which only a page shows; no Node test can run it).

## Done command, tests, stop rule
- Worker: `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change fix`. No Rust, no WASM.
- One game run, `node trainworld/checks/play.mjs` on the tree's Vite, real NYC save with `twPatchChecks(true)` (as
  T-6713): four stations along running edge 130, pointer moved and pressed together 300 ms apart (as `fireClicks`),
  all placed and named, no "sent previewStation" between a press and its click's answer (the page's posts); then a
  click on a station just placed, pointer left still: the refusal is said and the ghost shows the worker's verdict
  (not held); then a slow hover along the edge with no click: the ghost gets verdicts. No `T-4214 check`, no page
  error.
- **Stop rule, bench builder** (Sonnet, `bench_hold.ps1 -Cores 4`), tree then master back to back in one session:
  `edit_bench.mjs --save C:/Users/anita/projects/maps/artifacts/trainworld/perfbench/saves/asianita-day568.save --only
  clickrun --steps --runs 2`. Met when no tree later click lists `previewStation` in `behind` while master's later
  clicks do, every click ok with the same tries on both, `noPatch` 0 on both. If master's later clicks list none, the
  run did not reach the case: report and stop. If a tree later click still lists it, report that click's `page`
  events (when "sent previewStation" came against the press) and stop: the input did not come before the timer, and
  the next step is the frame (`placeMarks` only). Report later-click confirm median and max beside b6760's 87 / 112.
- Budget row: "Edit speed" (typecheck, one game run; the bench pair is the orchestrator's builder).

## Estimate and builder
- Similar: T-6713 (41/14 lines of TS, same queue, Astra 9.7 minutes on its last run; bench b6713 by Sonnet 33
  minutes), T-6701 (33/8). This: about 25 lines of TS and one doc sentence, no WASM: **about 25 minutes** for the
  worker with the NYC game run, plus the Asia pair by a Sonnet bench builder, **about 40 minutes**. One landing.
- **Builder: Astra** (app/).

## After this (each its own task, filed from the report if worth it)
- The check's own cost: 40-73 ms on her Asia trunk (10-19 ms on 11-29), more than the click's own apply. It is how
  long the ghost takes to turn red or blue there, and what a short press (shorter than the check) still waits behind.
  Needs a native profile of `preview_station_pick` on the Tokaido trunk (notes/T-4442/clickprobe.rs, stage 4's method):
  the forward trial, the rollback's derive, the pick rows. Worth asking whether it grows with the save (goal P1).
- Cousin: the track tool's preview in front of a track click (it has `previewStale`, `dropPreview`); read only if a
  track click run shows it.
- Left as is: a check in flight at a click with a newer one waiting in `Newest` still goes out when the first answers,
  after the edit; rare (needs a check in flight at the press) and never in front of that click.

VERDICT: simplest

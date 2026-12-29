# T-8310 build plan

**Call made mid-build, 12-29 14:00 (orchestrator, to t8310):** Go on with T-8310: do what trainworld/notes/T-8310-fix.md in the main checkout (C:/Users/anita/projects/maps) says, in your tree. It was written after replaying Anita's own recording on her save. Read it first; where your earlier note differs, it wins. Then typecheck, the unit tests you touched and gates, no benchmarks, and report with what a player will notice and 'Fate: done' or what is left.

**Call made mid-build, 12-29 14:08 (orchestrator, to t8310):** For your information: T-8262 is on master since 14:05 (4ba2475e7) and changed pickHere in map/pick.ts and startTrackHover in map/trackHover.ts, which you change too. Finish your work on your base; when your checks pass, rebase onto master through agent-tree.mjs if you may, keep both behaviours (Direction's selected line wins on a shared road; your grid before the first hover), and name the merged places in your report.

**Call made mid-build, 12-29 14:27 (orchestrator, answering t8310's question 1):** Bus set: yes, if the bus set's own search grid is built in the background as the lines' is, so a bus line answers the hover as soon as that is ready; bus networks can be far bigger than this save's. If it never gets a grid, leave its scan as it is (under 1 ms) and say so in the report, for then a skipped hover would never answer. Clicks always stay exact, on every set. Rebase: right, leave it to the landing, and name the T-8262 hunks in your report. Question: "T-8310 replay: 0 full line scans after fix, but 18 scans of the separate 1418-segment bus set under 1 ms each at zoom 5.8. Plan preserves unrelated sets, fix says zero hover scans. I would cover the bus set too via hoverOnly at its two topSeg calls while keeping blueprint candidates and other sets exact. OK? Also agent-tree rebase commits WIP and worker rules forbid commits, so I plan to leave the cleanly separated T-8262 hunks for landing unless authorized."

**Call made mid-build, 12-29 14:31 (orchestrator, to t8310):** Before you report: app/src/map/pick.ts still has debug probes (probe8310, about lines 75-149). Take them out, and anything else left from measuring.

**Call made mid-build, 12-29 14:32 (orchestrator, to t8310):** One more small piece in this tree, since you hold overlay.ts: T-8335, plan C:/Users/anita/projects/maps/trainworld/notes/T-8335-plan.md (checked; about 15 lines in Overlay.screenToLocal plus overlay.test.ts). First finish T-8310 with its checks, then build T-8335 and check it as its plan says, one game run on the globe on the save it names. One report for both, each with its own strings, changelog item (T-8335: dragging the map on the globe with a build tool is smooth on big networks, in our plain style) and Fate line. If T-8335 doesn't go as planned, report T-8310 alone and say why.

**Call made mid-build, 12-29 14:33 (orchestrator, answering t8310's question 2):** The former: no frame over 50 ms caused by picking. Frames where a new network arrives belong to T-8312. T-8310 is done with that; give the 2.4 s until the first line answers the hover, with what it was waiting for, in the report. Then T-8335 as I wrote. Question: "T-8310: across four 10 s sweeps zero full hover scans, max topSeg 9 ms. Chrome long-animation-frame still shows 5 and 3 frames over 50 ms in Line including incidental topSeg calls, e.g. 661 ms frame with only 2 ms picking during new network. First Line hit at 5.8 was 2.355 s, will report as instructed. Do you mean no topSeg-caused 50 ms frames (done) or literally no incidental calls either (left, network work belongs to T-8312)? I recommend the former."

## Calls after the check (12-29), these win over the text below

1. **C the simpler way:** one synchronous scope, `hoverOnly(fn)`, in `map/pick.ts`, around the places where a hover begins (`hoverMap` in main.ts, `update` in trackHover.ts, `show` in demandHover.ts, `rest` in hoverRest.ts). Inside it a pending grid answers nothing; outside it every query is exact as today. No new argument through the readers; toolDelete.ts, blueprintBox.ts and tripView.ts stay as they are, and busLayer.ts is covered by itself. The flag is put back in a `finally`. The cached first hit (`netFirstAt`) is read and written only inside a hover.
2. `CellLevels.for(reach)` keeps returning a grid or null; "not supported" is asked with its own small function.
3. **B:** `pictureReport` in overlay.ts draws outside `drawFrame`: it takes the last drawn time, or the live clock before any picture.
4. Unit tests cite their headings in `docs/architecture.md` or `docs/ui-map.md`. The game check is a script in your scratch folder against your own Vite, not scratch/t8267/run.mjs.

**One builder, one pass, three small changes.** They share a game check and touch two of the same files. No new worker, scheduler or saved state.

**Simplicity first.** The existing clock already owns game time. The existing grid already owns readiness and edit carry-over. Use both. Nothing here needs to be reconstructed from geometry, IDs or order.

Source paths below are relative to `trainworld/app/src/` unless shown otherwise.

## A. Give simplified track copies smaller turns

**Rule.** Background work should check its budget often enough to yield between frames.

**Checked.** `trainworld/notes/T-8267.md:103-106` is right. `map/rendererStrokes.ts:791-806` gives `workLod` eight milliseconds. `map/strokeLod.ts:157-185` checks every 256 runs, each potentially 512 segments long, including `placeLodError`.

**Change.** In `significance`, `map/strokeLod.ts:161`, change `(k & 255) === 255` to `(k & 7) === 7`. Keep the existing resume position, deadline and timer. Leave the separate box-building loops alone.

**Risk.** Copies finish later and the player may see detailed track for longer. Eight milliseconds remains a target because a single run cannot yield.

**Test.** Give many separate runs a fake clock that expires at the first check. Count completed runs before yielding. Resume to completion and compare every significance value with an uninterrupted run, including speed and placed-line cases.

**Size.** One production line, about 20 test lines.

## B. Draw everything at one game time

**Rule.** A picture belongs to its display frame. Events, timers and accounting belong to the live clock.

**Checked.** `trainworld/notes/T-8267.md:125-128` is right about the cause. There are actually separate reads for the minute, selected train, snapshot and main picture (`map/overlay.ts:207-250`, `main.ts:342-346`). The note's 10–20 lines looks low if all visual readers are covered.

**Change.** Give `GameClock.now` an optional wall timestamp defaulting to `performance.now()`. Use the existing anchor and rate, clamping elapsed time to zero when the timestamp predates the anchor (`game/clock.ts:82-95`). Let `tick` accept an already sampled game time, defaulting to live time (`game/clock.ts:113-117`).

In `Overlay.drawFrame`, sample once from `document.timeline.currentTime`, falling back to live time when unavailable. Both MapLibre and the overlay's own animation loop enter here (`map/overlay.ts:143-148,204-222,313-323`). Keep the last successfully drawn main-map time on the overlay for picking.

| Reader | Time and reason |
|---|---|
| Main picture and station snapshot | Frame. Pass the same number through `drawMain` and `drawSnapshot`, `map/overlay.ts:225-250`. |
| Display minute and selected train turning around | Frame during drawing. Pass it to `tick` and the options callback, `map/overlay.ts:108,211-215`, `main.ts:342-346`. |
| Train positions, trips and held trains | Frame. Already passed through `map/rendererDraw.ts:43-51,1054-1093,1214-1225` and `map/rendererTrains.ts:347-356`. Preserve the guard's lag and its own elapsed time, `map/trainGuard.ts:729,760-761`. |
| Hover, clicking a train and its tip | Last drawn frame. Hit the train the player sees, including lag and terminal loads, `map/pick.ts:493-509`, `map/networkTips.ts:81-101`. Use live time before any picture exists. |
| Camera following a train | Drawn time after drawing, current frame time during zoom, `map/cameraFollow.ts:32-38,59-84,104`. Keep the camera centred on the pictured train. |
| Sounds and faces | Live. Their independent interval checks arrivals between samples and rejects jumps, `map/stationLife.ts:178-197,235-246,296-299`. |
| Money and worker messages | Live. Settlement must continue independently of pictures, `game/clockFeeds.ts:18-21`, `workers/clockMoney.ts:278-289`. |
| Pause, speed buttons, slider, demand cap and loading hold | Live when reanchoring. Preserve the old rate up to the change and freeze when stopped, `game/clock.ts:103-110,125-169,187-194`. |
| Hidden tab and background play | Live. Preserve the existing background choice and reanchor on visibility changes, `game/clock.ts:93-100,172-185,198-201`. |
| Next-frame timers, inspector timers and accounting displays | Live. They must wake on time even between pictures, `map/overlay.ts:354-389`, `ui/inspector/StationInspector.tsx:574-583`, `game/today.ts:341`. |
| Recorder and replay | Record the actual draw argument. Replay explicit recorded game times unchanged. `artifacts/trainworld/scratch/t8267/run.mjs:104-127` wraps `draw` and forwards its time. I could not verify a separate replay implementation in this checkout. |

**Risk.** A stale timestamp could move trains backwards after a speed change, make a click miss, advance a held train twice, or make the camera jump. A globally frozen clock could delay sounds or money.

**Tests.** Fake equal display timestamps with different amounts of earlier work. Assert equal draw times, snapshot/main agreement, correct next-frame advance, unchanged live reads and exact picking of a held train. Cover pause/resume, all rate changes, load/set, both hidden-tab choices, crossing an hour and an explicit recorded draw time.

**Size.** About 30–45 production lines and 50–70 test lines.

## C. Stop scanning the network on early pointer moves

**Rule.** Hover can wait for a spatial index. A committed click must still get the correct answer.

**Checked.** `trainworld/notes/T-8267.md:113-116` is partly wrong. The scan exists (`map/pick.ts:114-117,184-203`), but **the grid is already queued on network arrival**. See `main.ts:452-462`, `map/pick.ts:88-102`, `map/cellIndex.ts:290-303,339-351`. No second queue is needed.

**Change.** Give segment queries an explicit hover mode. In `segsNear`/`topSeg`, return no candidates for a pending supported network grid in hover mode. Keep exact queries as the default. Do not cache a pending miss.

Distinguish a pending grid from an unsupported reach, which also returns null (`map/cellIndex.ts:354-374`). Preserve projection fallback, explicit blueprint candidates and unrelated segment sets (`map/pick.ts:163-169,184-200`).

Use hover mode for the cursor, hover priority, resting tags and their secondary searches (`main.ts:559-580,868`, `map/pick.ts:270-289,602-608`, `map/trackHover.ts:188,243-244,353`, `map/hoverRest.ts:86-101`). Include tool previews and the trip cursor (`map/toolDelete.ts:45-57`, `map/blueprintBox.ts:663`, `map/tripView.ts:382-384`).

**Click before readiness.** Keep the existing exact search, accepting one potentially slow click. The loading card leaves the map accessible. An empty answer can clear a selection or select a building underneath (`main.ts:741-777`). Never reuse a cached hover miss for click priority (`main.ts:565-580`).

**After an edit.** Use whichever exact or carried level is available. While a replacement builds, apply the same hover/click rule. Existing code retires old jobs and carries valid levels and pending work (`map/cellIndex.ts:377-410`). Never query obsolete segment indices.

**On the edge.** Passing hover intent through several readers costs more than the note estimated. It is justified by the shared click paths. A blanket `return 0` at `map/pick.ts:117` loses real clicks and can disable oversized queries permanently.

**Tests.** Count segment visits with a queued grid, a ready grid, an edit during building and a completed carried grid. Check zero full hover scans while pending, correct early clicks, ordinary selection priority, identical ready hits, and unsupported reaches. Extend the existing carry and queue cases at `map/cellIndex.test.ts:90-111,156-171`.

**Size.** About 35–55 production lines and 40–60 test lines.

## Game check

One focused run on `artifacts/trainworld/perfbench/saves/player-typical.save` (`artifacts/trainworld/scratch/t8267/run.mjs:14`). Move immediately after loading, click known track, move over trains at 1×, open Traffic, edit track and repeat.

- **A** Count significance runs between deadline checks, yields and completed copies. At most eight runs between checks.
- **B** Report uneven steps as a count and percentage. Deduplicate display timestamps, skip rate changes, nonpositive advances and display gaps over 40 ms. Count `abs(1000 × gameDelta / rate − displayDelta) / displayDelta > 0.25`. Expect zero during steady playback. Use `artifacts/trainworld/scratch/t8267/run.mjs:150-165`.
- **C** Count pending hover queries, full segment scans on those queries, exact early clicks and successful ready hits. Require zero pending hover scans and correct clicks. A run without pending queries leaves that case unproved.

No timing benchmark. The note's North America percentages are context, not a typical-save baseline. This is a read-only plan. I have not run the game or changed files.

## Production files
- `trainworld/app/src/game/clock.ts`
- `trainworld/app/src/main.ts`
- `trainworld/app/src/map/strokeLod.ts`
- `trainworld/app/src/map/overlay.ts`
- `trainworld/app/src/map/cameraFollow.ts`
- `trainworld/app/src/map/networkTips.ts`
- `trainworld/app/src/map/pick.ts`
- `trainworld/app/src/map/cellIndex.ts`
- `trainworld/app/src/map/trackHover.ts`
- `trainworld/app/src/map/hoverRest.ts`
- `trainworld/app/src/map/demandHover.ts`

VERDICT: PASS — one builder, one pass, reuse the clock and existing grid queue.

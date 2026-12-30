# T-8313: a pointer move picks once

Written by reading master at 982f9c153, the counts T-8337 left on disk, and the 12-29 recording and CPU profiles. No build or game run.

**Narrow the task to its third cause.** Of the three:

| Cause | On master | Verdict |
|---|---|---|
| 1. Fresh riders bring a whole new network in Traffic | Still sent: `workers/clock.worker.ts:134` (`placesCame`) asks for a state with a network when the lines are laid out for new widths. But not at every round (`widthDays`, map/demandLayers.ts:100), it goes as changes to the last network, and the track copies that made 3.2 of the 3.5 s now stop after 8 ms (`significance`, map/strokeLod.ts:161, T-8310). What is left is a network arriving, as after an edit: T-8312 and T-8363 | close |
| 2. Trip results added up on the page | Still there: `addParts` (demandSums.ts:334, from demandClientSolve.ts:661), and the results copied to the sums worker (`inSums`, demandQueries.ts:1335). Small: in 14.5 minutes of Anita's play the message that adds them held a slow frame over 20 ms three times (29, 42, 72 ms). In the profiles outside Profit no trip result task is over 50 ms: 19-26 ms for the copy, 20-37 for what follows. The long ones were Profit's sums (T-8338), and the longest other one, 44 ms, was mostly the progress bars (T-8380) | close |
| 3. Readers each pick under the pointer | Still there, below. T-8337 made each pick cheaper and T-8398 takes the riders on a piece; neither changes how many there are | build |

## What happens now
With the select tool one move of the mouse asks `pick` (map/pick.ts:475) from `netFirst` (main.ts:573), from the cursor (`hoverMap`, main.ts:868) and from the track tag (`trackTip`, map/trackHover.ts:188), all at the same point with the same trains setting. `netFirst` is asked three times and keeps its answer for 8 ms, **counted from before its pick**, so on a big save it has run out by the next question.
Counted on player-big with T-8337 (`artifacts/trainworld/scratch/hov/a-looks2.json`, about 61 moves a view, 32 in Level): 234 picks in Line at zoom 5.8, 219 in Line at 13, 220 in Speed at 13, 139 in Level at 15.5. That is 3.6 to 4.3 a move, each going through about 1,000 trips where trains show. One track tag there took 7 to 11 ms, 67 at most, so a move can pass 50 ms.

**Worth doing:** yes, it is small and takes out two thirds of the picks.
**The rule afterwards:** the readers of one mouse event share one pick.

## Steps
1. **map/pick.ts.** `hoverOnly(fn, move?: Event)` also remembers `move` while `fn` runs and puts the last one back in its `finally`. `pick` keeps its last answer with the event, point and trains setting it was for, and gives it again when all four match. Only for a plain hover: no `current`, `chooseShared`, `size` or `narrows`, and a `move`. It keeps an answer only while `cacheableHover()`, so one given before the search grid is ready is never kept.
2. **The three readers pass their event.** `hoverMap` passes `e.originalEvent`; `show` in map/demandHover.ts and the `mousemove` listener in map/trackHover.ts (through `update`) pass theirs. It is one object for all three.
3. **Those that ask later pass none**, so they pick afresh: `redoHover` (it calls `show` with the old event, so `show` needs the event to share as its own argument), `soon` in trackHover.ts, `rest` in hoverRest.ts. Clicks are outside `hoverOnly`.
4. **main.ts.** Delete `netFirstAt`, its 8 ms and the `cacheableHover` import. `netFirst` is its two early returns, then the pick and `badgeAt` as now.

**What keeps the kept answer true:** the listeners of one event, and the microtasks they queue, run before anything is drawn and before any message comes in, so the network, camera and trains are those of the first question. The next event is another object, so nothing has to clear it. This replaces a kept answer that went by the clock.

**Stays exactly the same:** what is named, lit and clicked at every point, and the cursor; that a bubble gives way to a line, station, train or badge; early hovers before the grid is ready; build tools (their two picks differ in the trains setting and stay two).
**Lines:** about +14 and -10 in four files. **Strings:** none. **Player notices:** only on big networks. Changelog, fixed: "moving the pointer over a big network is smoother".
**Docs:** one sentence under "Picking" in docs/ui-map.md: the cursor, the bubble tag and the track tag share one pick for each mouse event.

## Proof, by counting
- `crossoverPick.test.ts`, beside its `hoverOnly` cases, citing docs/ui-map.md "Picking". Count calls of the stand-in's `stationAt`: two `hoverOnly` picks with one event make 1; another event, another point, the other trains setting or no event each make a new one; a pick outside `hoverOnly` with the same event makes a new one; a pending answer isn't kept.
- One game run on player-big, select tool, **paused**, Line at 5.8 and 13, Level at 15.5. Wrap `tw.overlay.renderer.stationAt` on the page and count calls with a reach of 7 px: each pick makes one. 60 moves in each view, 60 ms apart: at most 65 calls (now about 220). Then at 20 spots the tag's text is what a fresh `trackTip` gives there.
- `npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app src/map/crossoverPick.test.ts`; `node trainworld/checks/play.mjs start C:/Users/anita/projects/maps/artifacts/trainworld/perfbench/saves/player-big.save --port N`, then `do --file`.

**Time:** 30 minutes, Astra. **Waits for:** T-8398, which has pick.ts and trackHover.ts open.

## After the check (this wins over the steps)
notes/T-8313-check.md has file and line for each point.
1. Only the map's own mousemove shares: `map.on("mousemove", ...)` passes its event on. `hoverWith(tools.hoverMouse)` (after a bus stop edit or undo) wraps a saved, older event and must pick afresh. One row in the test: an edit between two calls with the same event object, the second through `hoverWith`, gives the new answer.
2. The kept answer is matched on the overlay as well as on event, point and trains setting.
3. `capacityMarkers.ts` picks outside `hoverOnly` on the same event: give it the event too, if it is a line or two; else name it in the note as left out.
4. Changelog: `--area performance --fix`.
5. After T-8398 is on master, whose code this changes.

## Production files
trainworld/app/src/map/pick.ts
trainworld/app/src/map/demandHover.ts
trainworld/app/src/map/trackHover.ts
trainworld/app/src/main.ts

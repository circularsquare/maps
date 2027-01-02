# T-8788 plan: trains kept through a stop click also keep the path they were sampled on

Written anew 2027-01-02. The first plan (a mend in the sim's strokes) was wrong: its text is gone. Everything below was run on
`rateast.save` in Node, 1 core, or is marked "read only". Scripts and outputs: `artifacts/trainworld/scratch/stray-lines/t8788/`.

**This is a fault in the game, which a player can see, and the check also asks one question that has no answer. Both change.**

## What a player sees

A stop click is answered at once with the line's new strokes, while its trains keep their old samples until the services are
rebuilt (T-8348). In between, zoomed out (levels 8 to 15), trains of that line are drawn beside it, some far beside it. At zoom 17 nothing
is wrong, as trains are then drawn on their own rail. Trains don't vanish (none of 4,062 trains in the 63 clicks of `out.txt`).

"Off" is the distance on screen between where a train is drawn and where it would be on its line's nearest stroke, over 2 px counted.
Five moments a click, all trains of the clicked line, first and last stop of lines 0 to 11.

| Zoom | Before the click | Service stale, 14 clicks, 1,238 trains | Service alive, 9 clicks, 677 trains |
|---|---|---|---|
| 11 | 0 off | 284 off, worst 22 px | 11 off, worst 11 px |
| 13 | 0 off | 434 off, worst 80 px | 22 off, worst 37 px |
| 15 | 0 off | 629 off, worst 324 px | 43 off, worst 154 px |
| 17 | 0 off | 0 off | 0 off |

- **How long:** from the first state to the second, 0.3 to 1.8 s in Node (settle 40 to 450 ms, second state 260 to 1,350 ms). More clicks in a row make it longer.
- **The line is faded** at once on 27 of 28 stale clicks of the longer run. That is right and stays: the click lays a planned crossover (planned
  pieces go from 492 to 493), so after the settle the line is not running until Construct, is still faded, and its trains are gone.

## Cause

`buildLines` lays a run's samples along the run's path by the lengths of its pieces (`runSamples`, `makeSamples`). In this state the
samples are the old ones, but the path and the lengths are the new ones:

1. **Service stale** (line 0, stop 68: the crossover splits piece 37 into 37, 4024 and a crossover). `line_run_rows(0)` is empty, so the
   way out is laid along the new plan, which starts one stop later. Every sample then gets the stroke of a place up to 648 m away. The way back gets
   `line_back_path` with no `drawing`, so all 430 of its samples have no stroke.
2. **Service alive** (line 8, last stop). The rows are right, but a piece they name was split and is shorter now, so everything past it is laid too early.

`sampleBand` (metres sideways to the stroke) and `sampleCurve` (which bit of it) then point at the wrong place, and the train is moved there.
T-8784 on master makes both again after the settle. Live 0.6 has T-8348 without T-8784, so there they can also stay wrong after it (read only).

## The rule

**While trains are kept, their path and its lengths are kept with them. Only the strokes under them are new.**

T-8348's own rule was "times and path always go together". It kept the sample places and left out the run rows that say which pieces they are on.

Nothing simpler works:
- Only changing the check leaves the trains beside their line.
- Leaving those trains on their own rail takes them out of closed bundles on every stop click. It also does nothing for cause 2.
- Holding back the new strokes until the settle gives back the wait T-6460 removed.
- A search for the nearest stroke per sample costs every sample times the line's strokes, on each click.
- A mend in the sim (the first plan) can't work: `svc_geom(0)` is None, so there are no rows to mend.

## What changes

Changed after `notes/T-8788-check.md`, which is right that `NetCache` must stay a pure cache: the earlier trial (kept rows on the cache's
`LineEntry`) gives a T-1029 error on every kept state once `patchMode` is `'check'` (`out11.txt`, second half). The form below gives none.

1. `app/src/workers/clockMain.ts` (`buildStateSteps`, `stateSteps`) and `protocolState.ts#ClockRender`
   - **The source:** the line rows of the last state built **without** `trainsKept`, held beside `runningLines` and set at the same place, after the
     network is built. Not `posted.lines`: rows are posted ahead of the network, so they may be the new plan's already. A second or third click
     before the settle leaves it alone, so all of them use the rows from before the first click.
   - **`s.render.keptRuns`** (worker only, never posted), made only in a state with `trainsKept`, before the network: per line whose own rows are gone, or
     whose run has a piece that is gone or changed in length: the kept run rows, and for the way out and the way back the kept piece lengths plus
     which entries are still the same length. Lengths come from `posted.net`'s `pathTable`, `pathEntry`, `pathLen`, the same network the
     kept samples are from, found with `backSlotOf` for the way back. Compare at 0.01 m, as `pathLen` is Float32. If the path there isn't the rows' path, keep nothing for that line.
   - **The network gets its own copy of the line row** (`lines` in `ns`, and in `lineWayWorld`), with the kept rows and no `drawing` (it numbers the old plan's rows),
     where the line has none of its own. The posted row and the panel's `LineStats.runRows` keep the new ones.
2. `app/src/map/networkLines.ts`, all from `s.render.keptRuns`, so a build from the cache and one from nothing read the same
   - `rowStrokes` / `drawingRows`: with kept rows each entry takes the spine rows on the same piece in the same direction, its own run's first, then the other run's.
   - `runSamples`: the kept lengths. An entry whose piece is gone or changed in length gets **no stroke and no cuts**: stroke -1, band 0, so a train there stands on its own rail.
   - **The step that goes wrong quietly:** the cuts. Clearing only the stroke left 64 samples of line 2 up to 394 m off.
   - `buildSpeeds`: the same kept lengths. On a split piece the old speeds are squeezed onto the shorter stroke until the settle; the pieces after it are right.
3. `checks/t4153-net.mjs`, see "The check".
4. `docs/architecture.md`, "A line's drawn runs are sampled again only where...": the rule and what ends it, in two sentences.

## What ends the keeping

`keptRuns` exists only in a state with `trainsKept`, which needs `a.owes_trains()`. The first state that owes nothing has none. Nothing has to be cleared.

What could still keep the old path is the cache, in the two ways the check names:
- **A faded line** with no own run rows before and after the settle, same `l` and `lr`: the rebuild test (`sameRow`) skips it.
- **A straight split** where the sample points don't move: `xyHash` is the same, so the samples with no stroke are used again.

One key closes both: `LineEntry` records the line's `keptRuns` entry it was made from (or none), and is made again when this state's isn't the same one.
`LineSamples` needs no key of its own, which differs from the check: `runSamples` uses a record again only when `sm.c === c`, so a new entry drops its
samples. `LineSpeeds` doesn't hang on the entry, so it records the same thing.

**Not shown yet:** I left the key for the way out away on three clicks (`LEAK=1`, `out12.txt`) and no error came: in those the entry was made again for other
reasons. So both tests below must be seen failing without the key before they count. If one can't be made to fail, say so in the report, and keep the key.

## Proof: this form put into the bundle in memory, `patchMode = 'check'` on (`see6.mjs`, `FIXES=4`, `out10.txt`, `out13.txt`)

| Zoom 15 | Master | With the change |
|---|---|---|
| Service stale | 14 clicks: 629 of 1,238 off, worst 324 px | 7 clicks: 20 of 582 off, worst 10.1 px |
| Service alive | 9 clicks: 43 of 677 off, worst 154 px | 7 clicks: 2 of 420 off, worst 3.3 px |
| Line 0, first stop | 51 of 74 off, worst 221 px | 2 of 74 off, worst 5 px |
| A second click before the settle, line 0 | 12 of 18 off, worst 221 px | 1 of 18 off, worst 3.5 px |

- No T-1029 error and no console error in any state: the click, a second click, its undo, the settle, both undone.
- A second click undone before the settle gives the first click's gaps back. After everything is undone and settled, the path, lengths and strokes equal those
  from before the click, on all five clicks compared (lines 0, 8, 12, 17, 22; `out14.txt`, `out15.txt`).
- Trains on their own rail don't move with the change (0 m). With the earlier trial 2 moved by up to 12.6 m, and on master too.
- What is left are trains on the piece that was split, on their own rail until the settle. Leave it.
- Making `keptRuns` takes 4 to 7 ms on this save, 0 to 5 lines kept a click.
- The runs stop at a time limit, so the click counts differ. Line 0's are the same clicks.

If the builder's figures for line 0's first stop differ from this table, stop and report before changing anything more.

## The check

`runOwedStopClick` asks which piece the **new** rows put a train end on. With a stale service there are none, so `pieceAtRunOffset` answers from nothing or
from the way back alone (the three lines in `notes/T-8784.md`). With a live one it walks the new lengths, wrong after a split.

It asks this instead, over all samples of the clicked line, out and back, in the owed network. `preNet` is the network before the click:
- **Which piece a sample is on:** its distance along the run, looked up in `preNet`'s `pathTable`, `pathEntry`, `pathFrom`, `pathLen` (0.5 m of slack at the ends gives two answers; either will do).
- **Changed:** that piece isn't in `posted.edges`, or its length there isn't `pathLen`. Derived here, never read from `keptRuns`.
- **A sample that names a stroke** (`sampleStroke` itself; `sampleCurve` is 0 on lines without `places`) names one of its own line, on its piece or on the piece its row is drawn by, and the piece isn't changed.
- **A sample that names none** has band 0. Its piece is changed, or the new plan has no row on it.
- The faded question stays only where the line has run rows of its own.

Tried with `askOf` in `see9.mjs` on five clicks (`out16.txt`), samples with a wrong answer, both clicks together:

| | Before the click | After one click | After two | Settled |
|---|---|---|---|---|
| Master | 0 | 2,762 of 5,816 | 4,554 of 5,816 | 0 |
| With the change | 0 | 1 of 5,816 | 2 of 5,816 | 0 |

The 3 left name no stroke on a 36 to 40 m piece that has a row and kept its length. They have band 0, so nothing is drawn wrong; why is not known. The check allows
3 samples a click of that one kind and none of the others.

Not to use: my earlier measure, "no further from its stroke than the worst gap before the click". It fails on the right fix: line 12 goes from 3.5 m
to 11.75 m after a second click, where the new plan has two strokes side by side on one piece.

## Readers

- `runPathOf`: networkLines.ts `buildLines` only. `backPathOf`: network.ts (touched edges), networkLines.ts `buildLines`, networkMarks.ts (path table, when the entry has none).
- `LineEntry.runPath`, `windows`, `backPath`, `backWins`: networkLines.ts `buildSpeeds` and `runSamples`, networkMarks.ts `runPaths`.
- `LineSamples.lens`: networkLines.ts `runSamples`, networkMarks.ts (path table).
- `trainsKept`: clockMain.ts `buildStateSteps` (sets), `stateSteps` (rows only, and now makes `keptRuns`); clockPost.ts (removes it when posting, after the network is built).
- `keptRuns`: networkLines.ts `buildLines` and `buildSpeeds` only. Owner: the state's `render`. `networkFromState` gets the same one in `ns`.

## What the player will see

After a stop click on a running line, its trains stay on the line while the change is worked out, zoomed out too. Today they jump beside it for up to
a second or two. Changelog: one raw item, area `track`, `fix`.

## Not asked for

Nothing.

## Edit time

No new scan of the world. A kept state looks once over the line rows and makes one table of piece lengths: 4 to 7 ms of a first state of 195 to 450 ms (1 to 3%).
States that keep nothing only hold a reference. Budget row: Edit speed, so `edit-work.mjs <tree> --saves typical`, then `--saves big` before the report.

## Derived state

The held rows of the last state without kept trains. They have one writer, beside `runningLines`. After a new save `posted.net` is null, so nothing is kept
and they aren't read before the next whole state writes them again; the path test in point 1 guards the rest.

Track rules: 0 rows added, 0 removed. Goals: none made less true. Saves: untouched. No Rust, no WASM.

## Deletes

- In `t4153-net.mjs`: `pieceAtRunOffset`, and the piece test and `sampleSegs` of `runOwedStopClick` if nothing else reads them.
- The first plan's sim changes: don't build them.

## Production files

- trainworld/app/src/workers/clockMain.ts#buildStateSteps#stateSteps
- trainworld/app/src/workers/protocolState.ts#ClockRender
- trainworld/app/src/map/networkLines.ts#LineEntry#LineSpeeds#drawingRows#buildLines#rowStrokes#runSamples#buildSpeeds
- trainworld/checks/t4153-net.mjs#runOwedStopClick#stopClickCheck#pieceAtRunOffset
- trainworld/docs/architecture.md

## Tests and done

Commands from the maps root, through the cores ledger. SAVE is `C:/Users/anita/projects/maps/artifacts/trainworld/scratch/stray-lines/saves/rateast.save` (a player's: don't commit or copy it).

1. Change the check first, with the second click as one more step of `stopClickCheck`. On master's app code `node trainworld/checks/t4153-net.mjs 2 12 SAVE` must fail on line 0, first stop
   (about 740 of 860 samples). If it passes, the check is wrong.
2. Two scenes, each with patch check on and a click then a settle, each with a `--self-test` fault that leaves the key out and must be caught:
   - `kept-faded`: a line already faded with no own run rows at the click and at the settle;
   - `kept-split`: a straight piece split by the click, its sample points unmoved.
   Both ask for no T-1029 error, and that no sample is without a stroke after the settle where a build from nothing has one.
3. Then the app change; the command of step 1 passes, and `... 2 12 nyc`. Master's result there: PASS in 64 s (2027-01-02, `nyc.txt`).
   Its lines all load as not ok (`notes/T-6974.md`), so `stopClick` is skipped there: it only guards the rest. T-4149 messages are T-8785's.
4. `npm run check --prefix trainworld/app`, and the budget row above with its one game run: zoom 13 to 15, a line in a bundle, click its end stop away, Speed view once.

Estimate: about 90 minutes (T-8784, the same function and the same check, added 41 lines; this adds the two scenes). Builder: Gemini Neon, started with `--game`.

VERDICT: simplest

## After the second check (orchestrator, 01-02 06:00)
Check: notes/T-8788-check2.md, passed. One note for the builder: `LineSpeeds` compares its key at both places in `buildSpeeds`, the early skip and `same`, since at the settle the length comparison is skipped.

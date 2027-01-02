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

1. `app/src/map/networkLines.ts`
   - `LineEntry` also keeps the run rows its run paths, windows and strokes were laid by.
   - `buildLines`, per line, only in a state with `trainsKept`: where the line's row has no own rows and the kept entry has some, the kept
     rows give `runPath`, `backPath` and the windows. The entry made keeps those rows again, so a second click before the settle works the same way.
   - `rowStrokes` / `drawingRows`: kept rows have no usable `drawing` (it numbers the old plan's rows). Each entry takes the spine rows on the same piece in
     the same direction, its own run's first, then the other run's.
   - `runSamples`, only with `trainsKept`: the same numbers in the path, same count and same `xyHash` as the last record mean the record's lengths are used.
     An entry whose piece is gone, or whose length now differs from the record's, gets **no stroke and no cuts**: those samples have
     stroke -1 and band 0, so a train there stands on its own rail.
   - **The step that goes wrong quietly:** the cuts. My trial first cleared only the stroke; the cuts of piece 347 (line 2, last stop, a split piece) still
     put 64 samples on a stroke that ends before them, up to 394 m off.
   - `buildSpeeds` takes the same lengths where the path is the same, as `networkMarks.ts` already does for its path table. Read only, not run: look at Speed view once.
2. `checks/t4153-net.mjs#runOwedStopClick`, see below.
3. `docs/architecture.md`, "A line's drawn runs are sampled again only where...": the rule, in one sentence.

## Proof: the same change put into the bundle in memory (`see4.mjs`, `FIXES=2`, `out9.txt`)

| Zoom 15 | Master | With the change |
|---|---|---|
| Service stale | 14 clicks: 629 of 1,238 off, worst 324 px | 18 clicks: 43 of 1,478 off, worst 10 px |
| Service alive | 9 clicks: 43 of 677 off, worst 154 px | 14 clicks: 1 of 993 off, worst 2.8 px, the same as before the click |
| Line 0, first stop | 51 of 74 off, worst 221 px | 2 of 74 off, worst 5 px |
| A second click before the settle, line 0 | 12 of 18 off, worst 221 px | 1 of 18 off, worst 3.5 px |

- What is left are trains on the piece that was split, on their own rail until the settle. Worst at zoom 13: 4.5 px. Leave it.
- Furthest a sample is from the stroke it names, beyond its line's nearest stroke: 3.53 m before the clicks, 648 m on master after one (line 0),
  3.53 m with the change. After a second click before the settle it is 11.8 m at worst.
- Samples without a stroke, stale clicks: 1,363 of 21,562 with the change. On master the whole way back has none (430 of line 0's 860).
- The runs on both sides stop at a time limit, so the numbers of clicks differ. The first clicks are the same ones in the same order.

If the builder's figures for line 0's first stop differ from this table, stop and report before changing anything more.

## The check

`runOwedStopClick` asks which piece the **new** rows put a train end on. With a stale service there are no new rows, so `pieceAtRunOffset` answers from
nothing or from the way back alone. Those are the three lines in `notes/T-8784.md`. With a live service it walks the new lengths, which is wrong after a split.

It asks this instead, over all samples of the clicked line, out and back, in the owed network:
- A sample that names a stroke names one of its own line, and is no further from it than from the line's nearest stroke plus the worst such gap before the click.
- A sample that names none has band 0 and lies on a piece that the click removed or changed in length.
- The faded question stays only where the line has run rows of its own. With a stale service the whole line is rightly faded.

`see4.mjs` has both measures working (`oracle`, `gaps`); copy from there. The second click before the settle goes in as one more step of `stopClickCheck`.

## Readers

- `runPathOf`: networkLines.ts `buildLines` only. `backPathOf`: network.ts (touched edges), networkLines.ts `buildLines`, networkMarks.ts (path table, when the entry has none).
- `LineEntry.runPath`, `windows`, `backPath`, `backWins`: networkLines.ts `buildSpeeds` and `runSamples`, networkMarks.ts `runPaths`.
- `LineSamples.lens`: networkLines.ts `runSamples`, networkMarks.ts (path table).
- `trainsKept`: clockMain.ts `buildStateSteps` (sets), `stateSteps` (rows only); clockPost.ts (removes it when posting, after the network is built). `buildLines` is a new reader.
- Owner of the kept rows: the line's `LineEntry`. The panel's `LineStats.runRows` is not touched.

## What the player will see

After a stop click on a running line, its trains stay on the line while the change is worked out, zoomed out too. Today they jump beside it for up to
a second or two. Changelog: one raw item, area `trains`, `fix`.

## Not asked for

Nothing.

## Edit time

No new scan of the world. Per clicked line, one look over its rows to find pieces. Only states that kept their trains do it. The first state took 195 to 450 ms in
the trial and on master alike. Budget row: Edit speed, so `edit-work.mjs <tree> --saves typical`, then `--saves big` before the report.

## Derived state

None to keep in sync: the kept rows live on the entry made from them and go with it at the settle.

Track rules: 0 rows added, 0 removed. Goals: none made less true. Saves: untouched. No Rust, no WASM.

## Deletes

- In `t4153-net.mjs`: `pieceAtRunOffset`, and the piece test and `sampleSegs` of `runOwedStopClick` if nothing else reads them.
- The first plan's sim changes: don't build them.

## Production files

- trainworld/app/src/map/networkLines.ts#LineEntry#drawingRows#buildLines#rowStrokes#runSamples#buildSpeeds
- trainworld/checks/t4153-net.mjs#runOwedStopClick#stopClickCheck#pieceAtRunOffset
- trainworld/docs/architecture.md

## Tests and done

1. Change the check first. On master's app code it must fail on the save with line 0's gap of about 648 m. If it passes, the check is wrong.
2. Then the app change; the same command passes: `node trainworld/checks/t4153-net.mjs 2 12 C:/Users/anita/projects/maps/artifacts/trainworld/scratch/stray-lines/saves/rateast.save`
   (a player's save: don't commit it or copy it elsewhere), and `... 2 12 nyc`. Both from the maps root, through the cores ledger. T-4149 messages are T-8785's.
3. `npm run check --prefix trainworld/app`, and the budget row above with its one game run: zoom 13 to 15, a line in a bundle, click its end stop away.

Estimate: about 75 minutes (T-8784, the same function and the same check, added 41 lines). Builder: Gemini Neon.

VERDICT: simplest

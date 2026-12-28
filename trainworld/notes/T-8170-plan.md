# T-8170 plan: a station's pretend second track never stands beside real track that has narrowed

Written 2026-12-28 against master 210d47670. Nothing was run. Each cause is marked read (in the code) or inferred.
T-8172 (bare rails at merges) is a different fault with its own plan. One rule doesn't cover both.

A "split" is the second track the map draws at a station on two-way single track (T-3212, `singleSplitEnds`). The sim has one track there.

## Cause
- **Read:** the app draws the split at full width (4 m) at the station's node, for each single-track piece that ends there (`stationSplit`, `splitsAt`). It doesn't look at what is on the station's other side.
- **Read:** the sim narrows double track to a point where it meets single track (`end_eases`, stored on the track).
- **Read:** the two used to agree. The app kept the double wide at such a station (`own`, from `splits.stations` and `splits.full`). ed40cbb54 (T-5473 stage 5b) moved rails to the sim's and deleted that. The split stayed. `full` is still worked out and patched, but draws nothing.
- **Inferred, from the picture and the banner:** Rio Grande da Serra is such a station. Piece 364 is the double, which narrows to the node in the middle of the platform. Piece 443 is the single, whose split starts there 2 m to each side. That is the notch.
- **Read:** the dev check also misreads a correct split. A line's row lies on the single's middle, and `drawnEnd` expects it on one of the two drawn rails, so it says "parted rails, 2.00 m" at every split, right or wrong. T-8019 found this at Rydultowy (Poland, line 19). So some of line 6's 5 "parted rails" may be false. Its 3 "drawn gap" are the real step.

## The rule
**A split is as wide at each end as the track it meets there.**

At its station that means all of the station's track splits, or none does. At a split's far end it means it has closed, unless the next station splits too.

- Nothing simpler works. Checking for a double on the other side would be one more branch and would miss the cousins: a one-way single there, or a single joined to one track of a double. Both make the same step today.
- Not chosen: keeping the double wide again. The sim has it narrow, and R4 and R37 say the map draws the sim's track.
- Track rules: 0 rows added, 0 removed, none reworded. R37 is enforced.

## The change
- `terminalBays.ts`:
  - `splitsAt` becomes one question about a station: does every piece of track at it qualify? The per-piece conditions stay as they are.
  - `stationSplit` asks it once for its own station, and for a station at a walk's far end. The far station's pieces join the walk's read `edges`, so an edit there works this split out again.
  - The "reaches double track, stays two tracks all the way" case goes. A split that meets anything but another split closes before it. Where the platform itself reaches that node, it closes over the last half of the room it has.
- `stationTool.ts` `outsideSide` (the caller at :779) asks the same question, so the ghost and the placed station agree.
- `networkEdges.ts` `edgePieceDirty`: loses its `full` part.
- `drawnJoins.ts` `drawnEnd`: on a split stroke (`F_SPLIT`) the row's distance is measured to the stroke's middle, where the sim's one track is. The gap between two strokes is still measured on the drawn rails, so a notch still reports as "drawn gap".

## Who reads it (grep on master)
```
splitsAt:         terminalBays.ts:72, :84; stationTool.ts:779
splits.ends:      networkEdges.ts:425, :429, :561, :569
splits.stations:  networkEdges.ts:430; networkStations.ts:434, :435, :467 (the station's box)
splits.full:      networkEdges.ts:430 only (which pieces to make again)
split state:      network.ts:235-237 (patchSplits, splitsWhole)
F_SPLIT, splitEdge: networkLines.ts:887, :1123 (trains stand to the side on a split); lineAhead.ts:97; the stroke shader
drawnEnd:         drawnJoins.ts drawnJoinBreaks, from clockInvariants.ts:47
```
Owner: `terminalBays.ts` for where a split is. Everything else follows from its answer, with no edit.

## The same fault elsewhere
- **A split that reaches double track at a plain node within its 60 m:** the same step there today. Fixed by the rule.
- **A station with one-way single, or a single joined to a double, on one side:** fixed by the rule.
- **Trams:** same function, same fix. **Buses:** a busway is one road and never splits. **Cable cars:** nothing of their own here.
- **Waypoints:** no platform, so no split. They need nothing.
- **Dark mode:** the same shapes.
- **Schematic:** nothing under `app/src/diagram` reads splits.

## Deletes
`SplitEnds.full`, `StationSplit.full`, `SplitState.fullN`, `fullMoved` in `patchSplits`, the `all` branch in `stationSplit`, and `full` in `edgePieceDirty`.

No old model stays beside a new one. The split itself stays at stations with single track on both sides, where opposite trains stand side by side.

## What the player will see
At a station where double track becomes single, the line's two tracks come together in the middle of the platform and go on as one, with no step. That is the track that is there. The station's box may get narrower on its single side, since the box covers the split. Two trains meeting there stand on the one track where it is single, as the sim has them, where today they are moved 2 m apart on that half. Stations with single track on both sides look as they do now.

**Not asked for** (an idea, out of the build): drop the pretend track everywhere, so the map draws only real track. New stations already get a real passing loop, and old ones get it on load where it fits. Before asking her, someone would count how many stations in the held saves still have only the pretend one. T-8019 names one, Rydultowy.

**Goals:** none less true. Lines 2 ("no gaps at joins, on any save") and Lines 4 come nearer.

## Edit time and derived state
- One look at a station's own few pieces, and at the far station's when a walk ends at one. No scan. The patch path stays and does less.
- Derived state: none new, one kept set fewer.

## Must be on master first
- **T-7911 landing 1, required:** it changes `terminalBays.ts` (`terminalEnds`, `assignBays`, `trainRowAt`) and all of `networkLines.ts`, whose `runSamples` reads `splitEdge` to place trains. This plan edits other functions of `terminalBays.ts` and doesn't edit `networkLines.ts`. The game run must judge landing 1's trains.
- **T-8172, either order:** both edit `networkEdges.ts`, in different functions (`edgePieceDirty` here, `buildEdges` there).
- **T-8019:** no shared function. It left Sao Paulo as it was.
- **T-7883 stage 4 and T-8140:** no shared function. T-8140 changes no map drawing.

## Tests: what fails today
The brief says `checks/held-saves.mjs` counts "I5 parted rails" and "I5 drawn gap" on opening a save. On master it doesn't: it reads the sim only, and neither name is in it. The counts come from the app (`drawnJoinBreaks`, through `clockInvariants.ts`), so they need an open game.

1. `trackWorld.test.ts`, extended:
   - a station between a double that narrows and a two-way single: the single's stroke has lane 0 at the node (today full);
   - a station with single track on both sides: full at the node, as today;
   - a split that reaches a double at a plain node within its 60 m: 0 there (today full);
   - an edit that turns the far side from single to double gives the same through the patch path as a whole build.
2. `drawnJoins.test.ts`, extended: a line through a split on both sides reports nothing (today "parted rails", 2.00 m). A split beside a narrowed double still reports "drawn gap", which shows the check can still see this fault.
3. One game run: `artifacts/trainworld/held-saves/saves/trainsworld-sao-paulo-day-925.save`, opened with `--banner-task T-8170`. Before: 5 parted rails and 3 drawn gaps on line 6 (T-8019, 12-28). After: none on line 6. One picture at zoom 18 at `[-46.391835, -23.743397]`, against `artifacts/trainworld/scratch/t8019/saopaulo-tree.png`.

## Production files
- `trainworld/app/src/map/terminalBays.ts#splitsAt#stationSplit#SplitEnds#StationSplit#SplitState#splitsWhole#putSplit#patchSplits`
- `trainworld/app/src/map/stationTool.ts#outsideSide`
- `trainworld/app/src/map/networkEdges.ts#edgePieceDirty`
- `trainworld/app/src/map/drawnJoins.ts#drawnEnd`
- `trainworld/app/src/map/trackWorld.test.ts#*`
- `trainworld/app/src/map/drawnJoins.test.ts#*`
- `trainworld/docs/ui-map.md` (the split paragraph: the sentence on reaching double track, and the one that says a double doesn't narrow there)

## Done command
- `npm run test:ts --prefix trainworld/app src/map/trackWorld.test.ts`, and the same for `drawnJoins.test.ts`
- `npm run check --prefix trainworld/app` (for a Gemini builder the orchestrator runs it)
- the game run above. No Rust change, so no new WASM beyond the tree's own.

**Stop rule:** before changing code, open the save once and read every break's detail (`do 'see.invariants()'`, or the banner's Copy text). If 364 isn't the double and 443 the split single, the inferred part is wrong: stop and report the list. After the change, if line 6 still has a break, report its detail and don't widen the check to hide it.

**Changelog:** `--area schematic --fix`: "fixed a sideways step in a line at a station where double track becomes single"

**Estimate:** 50 minutes, a guess from the size: about 30 lines added and 40 removed, 4 code files. **Builder:** Gemini Neon.

VERDICT: simplest
edit time ok
derived state: none (one kept set removed)
visible: as asked

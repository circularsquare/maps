# T-6212 plan: the Speed view colors each track by the trains that run on it

**Agreed while building (orchestrator, 12-27).** From far out, where a bundle's tracks lie over each other, the fastest one shows: a depth test for the speed paint, as Reach has, the level counting first so a slow bridge stays over a fast track (rendererDraw.ts, rendererShaders.ts). `runTracks` keeps each run's direction; `tracks` is skipped for lines whose way didn't change. Track that is really fading (a ramp to a hidden level, an opening crossover, faded track) has no place in that order and goes to the back; thin track keeps its place.


Written 12-27 from master (5b739c4fd) by reading; nothing was run. Checked, fixes folded in (T-6212-check.md). Anita, 12-11: the color-by-speed map should look at which trains run on
each individual track, so with a local and an express on one bundle the express's track looks fast and the local's slow.

**Rule:** where a piece is drawn track by track, each track has the speed of the fastest train that runs on that track.
Exceptions: a double drawn as one stroke keeps the faster of its two tracks, since one stroke has one color along its width; a track no train
runs on shows its speed limit, as a piece without trains does today.

## True today
- `app/src/map/networkLines.ts#lineTrainSpeeds` gives a line's speed for every stroke segment of a piece it runs over, whichever track the
  segment is on, and takes the faster of the line's two directions. `buildSpeeds` then keeps the fastest line per segment. So all four tracks
  of a bundle get the express's speed.
- A piece of more than two tracks, or whose two tracks part, is already drawn as one stroke per track (`networkEdges.ts#railPoints`, `more`;
  `buildEdges` adds them in the order of `rails`), so the color can differ by track. Each such
  segment already carries its track's place from the left, 1 up, in `TrackStrokes.flags` (`railFlags`); `EdgeEntry.order` turns that into the
  track's index.
- The app is already sent which track each run uses: `ClockLine.runRows` (`map/runRows.ts`), rows of `[piece, track, w0, w1, dir, stretch,
  pair]` for run 0, and for run 1 unless it mirrors run 0.
- The hover reads the segment under the pointer (`trackHover.ts#trackFacts`), so it follows with no change.

## The change (about 55 lines in, 10 out)
1. `networkTypes.ts`: `railOf(flags)` beside `railFlags`, its inverse in one line (the shader's copy is in `RAIL_GLSL`). 0: the whole piece.
2. `runRows.ts`, new `runTracks(rr)`: per piece, for each of the two runs, its `[track, w0, w1]`. For a mirrored run 1, track `t` is
   `pair >= 0 ? 1 - t : t`: a double whose two tracks part too far for one stroke is drawn track by track and still has a `pair`. Kept by `rr`,
   as `ownPathOf` is.
3. `lineTrainSpeeds`: a segment with `railOf(flags[j]) > 0` is on track `order[railOf(flags[j]) - 1]` of its piece. A run counts there only if
   one of its rows has that track and holds the segment's place `f`; neither run: -1, "no train". Without a rail, `flags` or `runRows`: as
   today. It is handed the piece's `EdgeEntry` in place of its strokes, to read `order`.
4. **The kept numbers.** Moving a line from the local to the express track can leave its path, windows, lengths and strokes the same, so
   today's comparison would keep the old speeds. `LineSpeeds` gets `tracks`, per entry a short key of each run's `[track, w0, w1]` on that piece
   ("" on a piece drawn as one stroke). It joins the test for `same` in `buildSpeeds` and the test for `kept` in `lineTrainSpeeds`.
5. docs/ui-map.md, the **Speed** item (lines 451-456, "the fastest of every such line in either direction"): the rule and its two exceptions.

**Goes away:** nothing; the fold per segment stays and is now right per track.

## Traps
- `track` in the rows and the index in `rails` count alike: both are the piece's tracks in id order (`runrows.rs#rows`; `EdgeRails` in
  protocolState.ts).
  `railOf` counts from the left, so it always goes through `order`.
- `dist` starts again at the piece's end a for each track, and `total` is taken from the last segment. Fine for `f`; don't rework it.
- The return run is read at the outward run's distances, today's approximation. Where it takes other pieces they show what they show today.
- Trains in passing tracks: only the path the rows give is colored, so a siding used now and then shows its limit.
- Work: the row lookup is per piece, not per segment. The Speed view may be off while this runs, so don't add a pass over all lines.

## Proof
- Typecheck, and one game run on player-typical: a four-track stretch with a local and an express, Speed view, one picture; the hover on an
  express track and on a local track of the same piece gives two speeds. No such stretch there: take a scene from docs/test-scenes.md and say so.
- In the same run move the local to the other track and take the hover again: it must change without a reload (the kept numbers).
- For the landing, not the tree: `checks/t4153-net.mjs`, which compares a kept build with a fresh one (`--self-test=speeds` breaks it on purpose).
- Player text: none. Changelog, `schematic`: "In the speed view each track is colored by the trains that run on it."

## Production files
- `trainworld/app/src/map/networkLines.ts#lineTrainSpeeds#LineSpeeds#buildSpeeds`
- `trainworld/app/src/map/networkTypes.ts#railFlags`
- `trainworld/app/src/map/runRows.ts#*`
- `trainworld/docs/ui-map.md`

**Size:** 65 lines, about 70 minutes. Opus: a wrong key for the kept numbers shows old colors only after some edits.

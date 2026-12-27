# T-6212 plan: the Speed view colors each track by the trains that run on it

Written 12-27 from master (5b739c4fd) by reading; nothing was run. Anita, 12-11: the color-by-speed map should look at which trains run on
each individual track, so with a local and an express on one bundle the express's track looks fast and the local's slow.

**Rule:** where a piece is drawn track by track, each track has the speed of the fastest train that runs on that track.
Exceptions: a double drawn as one stroke keeps the faster of its two tracks, since one stroke has one color along its width; a track no train
runs on shows its speed limit, as a piece without trains does today.

## True today
- `app/src/map/networkLines.ts#lineTrainSpeeds` gives a line's speed for every stroke segment of a piece it runs over, whichever track the
  segment is on, and takes the faster of the line's two directions. `buildSpeeds` then keeps the fastest line per segment. So all four tracks
  of a bundle get the express's speed.
- A piece of more than two tracks, or whose two tracks part, is already drawn as one stroke per track (`networkEdges.ts#railPoints`, `more`;
  `buildEdges` adds them in the order of `rails`), so the color can differ by track. Nothing remembers which segment is which track.
- The app is already sent which track each run uses: `ClockLine.runRows` (`map/runRows.ts`), rows of `[piece, track, w0, w1, dir, stretch,
  pair]` for run 0, and for run 1 unless it mirrors run 0.
- The hover reads the segment under the pointer (`trackHover.ts#trackFacts`), so it follows with no change.

## The change (about 70 lines in, 10 out)
1. `networkTypes.ts#TrackStrokes`: `track?: Uint8Array`, per segment the index in `rails` it belongs to. Set only where a piece of two or
   more tracks is drawn track by track. A single track that splits at a station also has `more`: leave `track` off there.
2. `networkEdges.ts#buildEdges`: fill it while the strokes are added: 0 for the first, `j + 1` for `more[j]`.
3. `runRows.ts`, new `runTracks(rr)`: per piece, for each of the two runs, its `[track, w0, w1]`. A mirrored run 1 has run 0's own tracks: a
   row with a partner (`pair` not -1) only occurs on a double drawn as one stroke, which has no `track`. Kept by `rr`, as `ownPathOf` is.
4. `lineTrainSpeeds`: on a segment with a track, a run counts only if one of its rows there has that track and holds the segment's place `f`;
   neither run: -1, "no train". Without `track` or without `runRows`: as today.
5. **The kept numbers.** Moving a line from the local to the express track can leave its path, windows, lengths and strokes the same, so
   today's comparison would keep the old speeds. `LineSpeeds` gets `tracks`, per entry the runs' tracks on that piece as a short key ("" on a
   piece without `track`). It joins the test for `same` in `buildSpeeds` and the test for `kept` in `lineTrainSpeeds`.
6. docs/ui-map.md, beside "the Speed view's fastest train": the rule and its two exceptions.

**Goes away:** nothing; the fold per segment stays and is now right per track.

## Traps
- `track` in the rows and the index in `rails` count alike: both are the piece's tracks in id order (`runrows.rs#rows`; `EdgeRails` in
  protocolState.ts). Slots count from the left and need `EdgeEntry.order`, so don't mix a slot in.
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
- `trainworld/app/src/map/networkLines.ts#lineTrainSpeeds#LineSpeeds#buildSpeeds#use`
- `trainworld/app/src/map/networkEdges.ts#buildEdges`
- `trainworld/app/src/map/networkTypes.ts#TrackStrokes`
- `trainworld/app/src/map/runRows.ts#*`
- `trainworld/docs/ui-map.md`

**Size:** 80 lines, about 75 minutes. Opus: a wrong key for the kept numbers shows old colors only after some edits.

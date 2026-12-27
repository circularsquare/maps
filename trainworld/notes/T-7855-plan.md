# T-7855: a line swells where its two tracks close in

Lead diagnosis, 2026-12-27. Read only: code, the picture's pixels, the 12-25 tester report. Nothing run.

**Verdict: not worth a fix. Close it.** One station in one save, a line about 7 px too thick for about 130 px, and only at
zooms where lines are still bundled (it goes by zoom 16.7). The line is unbroken and on the right track, and no player has reported it.
A fix changes how bundles are found, which moves lines elsewhere, against Anita's 12-23 limit on line drawing work.

## What draws it

- Tracks up to 7 m apart are drawn as one stroke (`PAIR_COVER_M`); further apart, one stroke per track.
- While lines are bundled, each stroke is moved off its track onto the bundle's middle by a stored place (`places/table.rs`, read by
  `placeAt` in `app/src/map/linePlace.ts`). At this spot (0.755 m a px, 4 m = 5.3 px) bundles are 99.6% closed, so
  both strokes should lie on one middle and read as one line, 10.6 px wide.

## Why it comes out thick

**Shown by the picture and the arithmetic:**
- It is not the one-stroke width rule (`lineSpreadPx`): 7 m is 9.3 px there, under the line's 10.6, so that rule adds nothing.
- It is two strokes that are only partly moved. The station's tracks are about 24 m apart and the blue is one line in their middle.
  From x = 368 the upper stroke falls short of the middle, 7 px short by x = 410. The lower one is short too from
  about x = 424. They come together again at about x = 540, where the tracks are 10 to 13 m apart.

**Guess: why the moves fall short.** The bundle breaks off for a short stretch between the station and the closer track beyond.
- Two tracks bundle by themselves when closer than one line's width at zoom 15 (`cluster` in `places/bundle.rs`): 19.8 m here,
  19.3 m in New York. The station is wider, so it is bundled only by the gap filling step in `find_bundles`.
- That step fills a gap only where the same chain of track is in the bundle on both sides of it. If one track's chain ends in the
  closing stretch, nothing fills it there. The strokes go back to their own tracks, and `table.rs` spreads that jump
  over 30 px or more each side. That is the lump's shape.

**The one observation that would prove it:** on that save, line 219, print the zoom 15 bundle and the chain id under each of the two
tracks every 10 m, 200 m either side of -77.0199, 38.9015. The guess holds if both tracks are in no bundle for a
stretch and one chain id changes there. The ignored `places_real_save_*` tests already load a save.

**Not explained:** the game's check listed 3 "drawn gap" places here, 3.4 to 4.0 px, on a build that has T-7672's fix.
`notes/T-7672.md` says every pair of ends that check compares shares one stored place, so there should be none. The same
print, with the piece numbers from the check's Copy button, would show which of the two is wrong.

## On today's master

Still there, by reading: `sim/src/track/places/`, `wasm/bundles.rs`, `wasm/polylines.rs`, `linePlace.ts` and `drawnJoins.ts` have not changed
since cb51ccb9e, the build in the picture. T-7959 stores where ramps are along the track (heights), T-7966 is still open and is about
undo. Neither moves track sideways.

## Other places with the same fault

If the guess is right: any station whose two tracks are over about 20 m apart (25 m on the equator, less further from it) and
close in where one track's chain ends. The same report has one other "drawn gap" in that save (line 233, 9.96 px near Atlantic City), with
nothing to see at zoom 17.2 or 19.

## If it is ever reopened

Reopen when a player reports it, or when the check lists "drawn gap" at a second wide station. Take the print above first.
- **Rule:** a line's two tracks stay in one bundle from where they first share it to where they last do, whichever pieces they are made of.
- **Smallest general fix, if the guess holds:** the gap filling in `find_bundles` asks for the same line on both sides of the gap, where
  it now asks for the same chain. That replaces a condition and adds no case. About 20 lines and 60 minutes, not proved to be enough.
- **Trap:** it can bundle two tracks that really part and come back, so the `places_real_save_*` tests have to run on the typical and big saves.
- **Proof:** one existing `places_tests.rs` test extended with a 24 m station closing to 12 m, and one picture.

No file meets t7964 or t7993: neither touches `places/`.

## Production files

None: no change is proposed.

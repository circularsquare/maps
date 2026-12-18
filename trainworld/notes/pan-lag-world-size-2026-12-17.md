# Panning with the station or track tool is slow on big saves (diagnosis, 12-17 evening)

Read-only diagnosis; no code changed. Measured on her Asia save `asianita-day633.save` (280 lines, 3,207 stations,
9,401 track pieces, 128k track chevrons), headless Chrome on this machine, served from the 8800 snapshot tree
(`.tw-snap`, commit 5cfe45175, so T-6891, T-6892 and T-6894 are all in). Probe scripts are in the agent's
scratchpad, not kept.

## Cause

One CSS rule makes every DOM insertion anywhere in the page restyle the whole page:

    trainworld/app/src/ui/style-inspector.css:23
    .line-sub > .sub:has(.alert-mark) > :first-child { overflow: hidden; text-overflow: ellipsis; }

Added 12-12 in 0c2c26dd2 (the "turns back without a crossover" alert in the line panel). Its last part is a bare
`:first-child`, so any element that gains or loses a first child (any insertion or removal) sends Chrome back to
re-check `:has(.alert-mark)` on its parent, page wide. The cost follows the number of elements on the page, and on a
big save that count is set by the whole world, not the view: one station label per station (2,726 here) and the
capacity marks with their SVG (2,213 elements) stay in the page even when the network is in another country.

The station tool puts new elements in the page on every frame the camera moves: the cursor tag's rows are rebuilt
(toolMarks.ts `helpLines` and `showTag`, `replaceChildren`), and so are the ghost's SVG paths. T-6894 only keeps the
marks on the snapped branch during a plain drag. Open ground (the "different country" case), keyboard pans, the glide
after letting go of a drag and wheel zooms still rebuild every frame. The track tool does the same once a segment is
started: `placeMarks` builds the price tag's rows (`placementTag`) fresh on every call, every frame.
On a fresh Berlin game the page is small, which is why the earlier checks saw no problem.

## Numbers (this machine)

- One element put into the tool tag, plus the style pass: 16-29 ms with the rule, 0.9 ms with only this rule taken out of
  the live stylesheet, 0.4 ms with all 36 `:has()` rules out. `Tools.place()` with the station tool on open ground:
  21 ms per call, 4.4 ms without the `:has()` rules. Hiding the capacity marks alone: 16.5 ms to 5.3 ms.
- Three drag strokes with the station tool, pointer on open ground near New York: style recalculation 8.0 s of 17.6 s
  main-thread time (45%), 23 long tasks of 50-130 ms. The same strokes with no tool: 0.07 s of style, 4.4 s main thread, no long tasks.
- Everything else the tools run per frame is small here: `Tools.move` 0.1-0.3 ms per call, the bus-route scan
  (`busNetUnder`) 0.3 ms, our WebGL draw 1-4 ms, and the GPU time with the whole-world track chevrons on is unchanged.

## Second cause, track tool with Snap beside on

`drawBand` (toolMarks.ts) projects every point of every piece of track in the world (325k points here) on every frame
the camera moves. Measured 22 ms per moving frame near New York with nothing on screen. Off by default (saved
setting `build.beside`); a player who turned it on gets this on every pan.

## Also seen (not per frame)

`terrainTint.ts` `redraw` runs on every camera stop with a build tool and Terrain on: 150-300 ms in one go (pixel loop
plus `toBlob` PNG encoding), a hitch at the end of each pan stroke. It scales with the window size, not the world.

## Fix, in order

1. style-inspector.css line 23: drop the `:has()`. Put a class on the text element in `ConstructButton.tsx` (the
   `.line-sub` block) or on `.sub` when `AlertMark` renders, and select on that. Nothing a player sees changes. Worth a
   one-line rule for the CSS: no `:has()` with a broad part after it (a bare `:first-child`, `*`, a tag name). A
   check that greps for it would be cheap; of the other 35 `:has()` rules none measured above 1 ms.
2. toolMarks.ts `drawBand`: only the pieces near the view (the snap grid, `edgesNear`, or a kept bounding box per
   piece) before projecting. No visible change.
3. Later, smaller: reuse the tag's rows and the ghost's paths (set text and attributes rather than new elements) in
   `helpLines`/`showTag` and the track tool's `placementTag`, and extend T-6894's kept marks to the open-ground
   branch. No visible change.
4. terrainTint `redraw` off the main thread or cached by tile: a separate task, if a pan-stop hitch is still felt.

## Side finding

The main tree's uncommitted `app/src/game/registry.json` has first city `tor` instead of `nyc`, so a dev server
from the main tree refuses her saves with "This save is for another world." `play.mjs start` then reports
"still loading" until its timeout, without the reason. This probe used the `.tw-snap` tree for that reason.

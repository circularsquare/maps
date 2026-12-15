# T-6622: edit_bench stops at its first track draw (diagnosis, read-only; nothing was run)

## What the error names
- The error text is "<cover element> <nearest aria-label>" from `reads.mjs` toScreen (line 265). `svg.rtl-chevron` is the shared
  chevron icon (`map/icons.tsx:150`, `Icon.chevron`), and "Track" is the aria-label of the track bar
  (`ToolBar.tsx:190`, `class="tool-bar track-bar"`). So the thing in the way is the **Advanced** button's chevron
  (`ToolBar.tsx:236`, `.tb-advanced`, pushed to the bar's right edge by `margin-left:auto`, style-main.css:490).
  The track bar sits in `.map-top-center` (top-centre stack). It is not a new component; the icon dates from 1c964e223 (12-01).
- So the draw point is under the track bar itself, not under a side panel. Nothing was "opened wrongly".

## How edit_bench picks the point
- `PLACES` (edit_bench.mjs:284-318): 16 sites off the end of the biggest rail line, each three points a, b, c, 0.85 km apart
  along the line direction. `play()` (553) puts the camera on b at zoom 14.5, draws a-b (inside `sample`, which swallows
  errors), then draws b-c at line 558 (not wrapped; this is the throw).
- c lies about 330 px from the view centre in a direction that depends on the save's line end. The page is 1400x900 (line 1122).
  At that width the map column is under 1350 px, so `.map-top-center` starts 80 px down (style-main.css:146), and the track
  bar stacks with the notices under it, reaching past y=200. c at page px (1023, 201) lands on the bar's right end.
- The pick ignores UI entirely: it is geometry on the map, with the camera on b. `at()` in actions.mjs:77-87 refuses a covered
  point, which is working as designed.

## When it last worked
- Newest NYC figures in `notes/edit-ledger.jsonl`: run label `b922-nyc-r2`, 2026-12-13 13:33, tree commit b922922ef.
  (Later ledger rows are the North America save, 12-15 09:54, `c295359c`, station and construct only.)
- Between then and now, changes that can make the top stack taller or the bar wider: 6b10e68d2 (12-14, track warning banner, one
  row per cause), ea5ed798b (12-15, new notices "track that can't be laid says why", adds routeFaults), 332284ea7 and 1b4d73927
  (12-14, station tool and Add a point button). I did not run anything, so which one pushed the bar over y=201 is not proven.
  The cheap proof: screenshot after `act.tool('track')` at the bench's 1400x900 size and read the bar's bottom edge.

## Premise, test, fix
- Premise: a point 0.85 km from the camera centre is on open map. It holds only while the top stack is shorter than about
  120 px; the bench never checked.
- Observation that tests it: `state('toScreen', [pt])` already returns `onMap` and `cover`. That is the check; it fires correctly.
- Smallest general fix, in `checks/lib/actions.mjs` `drawTrack` (and `at()` for the same use in placeStation/pressAt): when a
  point is not `onMap` because a UI element covers it, pan the camera so the point sits clear (centre the camera on the point's
  midpoint with the others, or shift the camera by the overlap), then re-read. `aimAt` (actions.mjs:58-67) already does this
  for edge aims ("centre on it and aim again"); array points do not. Make `at()` do the same for plain lon/lat points
  (re-centre on the point, zoom kept, re-resolve, throw only if still covered). It fixes every caller, not just edit_bench's sites.
  For drawTrack of several points, the centre has to hold all of them (centre on their mean) or each press re-pans after the
  first, which is fine as the camera move is not a drawing input.
- Not recommended: nudging the site offsets in PLACES or shrinking zoom; that moves with the next bar change.

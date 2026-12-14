# Stops strip running into the Schedule section (diagnosis, 2026-12-14)

Status: component found, root cause NOT pinned by reading alone. No repro was run (read-only brief).

## 1. Which component
- Tram "Line 3" is a rail-style line (st.bus false), so the panel is RailLineInspector in
  app/src/ui/inspector/LineInspector.tsx. Schedule table: schedule.tsx:362-414 (labels schedule.title / schedule.period).
- Stop list = `stopsBlock` (LineInspector.tsx:868-918). Shown ABOVE Schedule only while stops are being edited
  (line 947); otherwise it comes after PastDay (line 968). A player's screenshot with Schedule under the stops
  means Edit stops was on.
- Three drawings of the strip, by mode:
  - plain: PlainStops (LineInspector.tsx:398), CSS `.stops li::before` bar + `li::after` dot, style-inspector.css:296-317. Each li draws its own bar and dot, so it cannot reach past its ul.
  - related lines (the toggle in the Stops heading): RelatedStops.tsx. ONE absolutely positioned SVG (`.related-draw`,
    style-inspector.css:467, `overflow: visible`) draws the spine and a pill (dot) per layout row; the li rows draw nothing (css:478).
  - exact mode: ExactStops.
- Only the related-lines SVG can paint past the list: its pills sit at `rowY(i)` = `geo.ys[i] ?? i*25 + 12.5`
  (RelatedStops.tsx:97) and its spine goes to `lay.rows[spine[1]].y` (line 168). Dots at even 25 px steps below
  the list match that fallback. The plain li strip cannot do this.

## 2. Why (best reading, unverified)
- Layout rows (`lay.rows`, relatedLayout.ts:180 `kept`) are one per drawn row, and RelatedStops renders one li per
  layout row (lines 130-145), so counts normally agree. The SVG height/padding come from measured `geo.ys`
  (lines 101-115), which read only `:scope > li[data-r]` and fall back to `i*25+12.5` when a row has offsetHeight 0
  (e.g. `.guess-out`, `display:none`, stopRowGuess.ts / style-inspector.css:316).
- So the strip runs long when `geo.ys` is shorter than `lay.rows` (a li without data-r, or hidden), or `geo` is
  stale from a longer list (component keeps `geo` across lines; first render uses old ys). Rows beyond ys.length
  are then drawn at 25 px steps below the ul, over the Schedule section, because the SVG is `overflow: visible`.
- Single owner that is missing: strip length is derived twice (layout rows vs measured DOM rows) and `pad`/`listH`
  feed back into the measurement.

## 3. Which lines / which commit
- Not determined. Needs related-lines view (or exact mode) on; plain view is immune. Likely tied to editing stops
  (the `after`/`adder` rows, and a hidden guessed row while a click is in flight).
- Recent related commits (last two weeks): ff5c5ffdc 12-13 (removed stop dragging; stopRow now has
  `data-r={drawn ? true : undefined}`, `drag`/`order` classes gone; checked, it does not change row counts),
  c390619ad 12-05 (stopRowGuess/relatedLayout import move), e4f89c0a9 12-07 (CSS split, same rules).
  None of them clearly introduces it.

## 4. Fix (proposed)
Make RelatedStops draw only as many rows as it measured: build the SVG from the DOM-measured row list (one source,
`geo.ys`), clamp `lay.rows`/pills/spine to `ys.length`, and give `.related` `overflow: hidden` (or clip the SVG to
its box) so nothing paints past the list.

## Next step to settle it
Open Line 3 with stops editing on, related lines on; in devtools compare `.related-draw` height with `ul.related-rows`
height and count `li[data-r]` vs svg `.pill` rects. A mismatch confirms section 2.

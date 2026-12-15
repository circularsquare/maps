# Side platforms on outer tracks drawn narrower (d-outer, 2026-12-15)

Her report (8800, master 14b8256bd, Berlin, four parallel tracks): side platforms on the outer tracks, from the
Outer template or as two one-way stations, are drawn narrower than a normal side platform. Her: "for some reason it
makes their platforms less wide than usual. would appreciate some more consistency". Read from code only; no run.

## Cause

The grey platform strip runs from the track's edge out to the box rim (`PLATFORM_VS` in `app/src/map/rendererShaders.ts`,
modes 3 and 4: `hw - rimGap`). So the strip is as wide as the box reaches past the track. Box widths:

- **Plain box** (a 1-track or standard 4 m double, `standardLayout` -> no span) and any **unhemmed** span: half width =
  max(true width, the fixed box floor) (`boxHalfPx` in `app/src/map/stationGeometry.ts`, GPU twin `BOX_HW_GLSL`). The floor
  is about 24 m wide at New York, about 19 m at Berlin at zoom 15, and keeps its pixel width from 15 out to 14. On a
  standard double the track is 2 m off the middle, so the strip is about 7.5 m of ground past the track centre at Berlin.
- **Hemmed** box (`ST_HEMMED`: a track of the same piece with no platform lies right beside it): true width only, no
  floor (T-4874, T-5438). Its rim is `SPAN_RIM_M` = 4 m past the track centre (`spanForRun`, called from `platformSpans`
  with no face) or `ONE_FACE_RIM_M` = 6.8 m on a one-platform box's platform side (`oneBox`, T-5891).

The Outer template on 4 tracks has platforms on slots 0 and 3 only, so `platformSpans` makes two one-track runs; each
has a bare track beside it, so each is hemmed and gets a 4 m rim: about half the normal strip at zoom 15, less zoomed
out to 14. Two one-way stations on the outer tracks go through `oneBox` (always hemmed): 6.8 m, about 90% of normal at
zoom 15 at Berlin, less zoomed out.

The hemmed rule exists to keep a bare track beside the box clear. It only needs to limit the side facing that bare
track; it also strips the floor from the platform side, where nothing lies beyond. That side effect is not a stated
rule: docs/ui-map.md says span boxes keep the normal width (T-5438) "except" hemmed ones, and `spanForRun` gives a
run's outward side the same 4 m whether or not it carries a platform. docs/track-rules.md has no drawn-width rule
(it covers track, not drawing). So: a slip from combining T-4874's 4 m rim and T-5438's hemmed exception, made visible
by T-6316's Outer template (332284ea7, 2026-12-14), which always makes hemmed runs on 3+ tracks.

## Invariant and fix

Invariant: a platform's strip reaches the same distance past its track wherever that side has no track beyond it.
Fix: give a box's outward platform side (the side with no track beyond it) the plain box's reach, floor included,
and keep the hemmed clamp only on a side facing a bare track. Smallest step: in `platformSpans`, pass the run's
outward face to `spanForRun` so outer-track runs get `ONE_FACE_RIM_M` like one-platform boxes (Outer and one-way
stations then match); full parity with the plain double also needs the floor applied to the outward side only in
`boxHalfPx` / `BOX_HW_GLSL` (the box is symmetric today, so that means an offset shift too).

No match in notes/repeats.md (line 89 is line width near islands, T-6176), ARCHIVE.md has T-5438 (the hemmed rule
itself), no open task in TASKS.md covers it.

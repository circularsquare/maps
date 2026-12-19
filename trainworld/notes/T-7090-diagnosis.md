# T-7090 diagnosis (d7090, 2026-12-19): I5 "drawn gap ... (pair)" at ~8.1 px

Reproduced on her Leeds save (`artifacts/trainworld/scratch/t7082/fetched/trainsworld-leeds-day-26.save`), main tree at
ff2ca40f8, own Vite :6297, `?invariants=1`: the same banner, 2 places, 8.12 px, line 10 "Line 11", pieces 122 -> 128 and
126 -> 122. Probes and output: `artifacts/trainworld/scratch/d7090/` (probe.js, probe3.js and their -out.json).

## A real jump, and the check measures it right
- Screenshot `artifacts/trainworld/scratch/d7090/hd-z14.5-x6.png` (z14.5, scaled up 6x). The joint is the east edge of the
  station box. Line 11 (lime) and Line 10 (magenta) share a 2-line ribbon. Inside the box lime is south of magenta; past
  the edge lime is north. Magenta crosses over gradually across about 120 m (its slot goes +0.27 -> 0 at the joint -> -0.28).
  Lime jumps in one step at the joint.
- Stroke data: lime's stroke 0 (piece 122, runs east) is at slot -0.4 on every segment up to the joint. Stroke 2 (piece 126,
  runs west, the `dir 1` pair) is at slot -0.4 on every segment from the joint. Their across axes are opposite (dot -1), so
  the two slots sit on opposite sides. Each slot is right for its own side; nothing eases from one to the other.
- The terms in `drawnJoins.ts` are the same whether I take the pair edge the shader's way or the check's way (pair edge 0
  here). The shared `lineShiftPx` from T-7029 does its job. This break is a real one.

## Why 8.1 px keeps coming up
A full slot swap in a 2-line ribbon is 2 x BAND_SHARE/2 = 0.8 line widths. The check's widest view is z12 at
LINE_SCALE_MAX (line 10.14 px): 0.8 x 10.14 = 8.11 px. That is in pixels, so latitude doesn't change it. At the default
line scale the jump is 4.1 px at z12 and 7 px at z15.5. The 9-15 px cases are probably 3-line ribbons or carry metres
(not checked).

## Cause: T-7021, in `ribbonSlots.ts`
- T-7021 (94f0edc84) draws a station split with its host pair. Lime's stroke 2 is the pair for piece 126 and also draws
  row piece 128. Because of that, `buildLines` (networkLines.ts) gives it `tracks` = 1 track and `drawnOff = true`.
- `lineSlots` joints (`ribbonSlots.ts` around lines 503-542) compare `points[x]`. A stroke with 2 or more tracks offers its
  rail ends. A stroke with fewer offers only `origin`, its drawn end, which for this pair is its middle.
- Stroke 0's rail ends are 5 m off the middle (lane 2.5 x HALF_GAP_M 2). Stroke 2's origin is the middle.
  JOINT_M is 0.5 m. So the ends never join, no pin is made, each chain stops at the node, and `easeChain` never eases
  -0.4 into +0.4. Magenta's strokes at the same spot are ordinary 2-track pairs. They join and ease.
- Not T-7029: the old rail term would have shown the same swap. Not T-7027: it only changes widths and tapers.

## Fix
- Join stroke ends where they are drawn. In `ribbonSlots.ts`, also treat two ends of a candidate group as meeting when
  `near(origins[x], origins[y])`. A simpler alternative: always include the origin in `points[x]`.
- This is the slot ease, not the end shift, so it doesn't belong in T-7025's `lineShiftPx` (bandConstants.ts). Two cautions:
  T-7025 also touches `ribbonSlots`, and any test for this should check that the ease meets at the joint.

## Release
- Players never see the banner itself: invariants are on for dev, 8800 and `?invariants=1` only.
- The jump is drawn for players wherever a split beside a station meets a shared ribbon. She has 44 such places on her
  world save, 4-8 px.
- If T-7021 ships in 0.5.0.4, this is a visible regression. The fix is small, so fix it before the release.

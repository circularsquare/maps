# T-6241 diagnosis: start menu logo trains look static

**Cause: her browser reports `prefers-reduced-motion: reduce`, and the logo then draws one still frame by design.** No commit stopped it.

- What drives it: `app/src/ui/StartLogo.tsx#StartLogo`, a WebGL canvas drawn by the game's own `NetworkRenderer` (network from `map/logoNetwork.ts#logoNetwork`), with a rAF loop that advances timetable time at 10.5x. When `matchMedia("(prefers-reduced-motion: reduce)")` matches, `still` is true: no rAF, one frame at timetable time 300, redrawn only on resize. The gate has been there since the logo first landed (2340733da, 10-27). The file is the same on master, v0.4.7.2 and tw/t5900, apart from the OPTIONS line. There is no in-game animation setting. The only input is the OS or browser setting (on Windows: Settings > Accessibility > Visual effects > Animation effects).
- Evidence, live v0.4.7.2 in headless Chrome with reduced motion off: 179 frames in 3 s, the trains' `u_time` uniform ran 300 to 411, and the trains moved between shots. So live animates.
- Evidence it is reduced motion on her machine: live rendered with `reducedMotion: 'reduce'` matches her screenshot (artifacts/trainworld/review/logo-static-live.png) train for train. All nine train dashes sit in the same spots, which is the time-300 still frame. Side by side: scratchpad `side.png` (temporary).
- Ruled out: CSS or class rename (nothing CSS-driven), component not mounted (it draws), timer before the element (the effect runs after mount), the train guard (returns early: the logo network has no path table), lane, band and passing shifts (all uniforms 0 on live), `trainCull` (master only).

**Second finding (why it reads as "static" even when running):** since a945e323c (10-29, T-1821, lines 30% thicker through `LINE_VIEW_WIDTH` 1.3), a line at zoom 15 is 8.6 CSS px and a train pill is 9 px. A hollow logo train's rim is the line's own colour, so a train shows only as a thin white dash inside the line. The station boxes, which are white with a dark outline, look like the trains, and they never move. Before T-1821 the pill was 1.36x the line and read as a train (artifacts/trainworld/t1711-logo-zoom.png).

**Fixes (her call which ones):**
1. If the logo should run even with reduced motion on: in `app/src/ui/StartLogo.tsx#StartLogo`, drop `still` (always schedule rAF; `onResize` then only calls `fit()`). It applies to tw/t5900 as is.
2. If she keeps the reduced-motion gate: no code change. She turns Animation effects back on, or accepts a still logo there.
3. Train visibility (optional): in `app/src/map/rendererDraw.ts#trainsPass`, scale `tw` by `LINE_VIEW_WIDTH` when `opt.hollowTrains` (only the logo sets it), back to the 10-28 ratio. Master imports `LINE_VIEW_WIDTH` from `bandConstants.ts`, tw/t5900 from `lineBands.ts`. The `tw` line itself is identical on both (master rendererDraw.ts:962, t5900 :643), so the same one-line edit works with a different import.

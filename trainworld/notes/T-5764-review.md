Model is the simplest that works: one 2D canvas in `Modal` over the shared `PackedOutlines`, no extra state or repair passes.

1. **Dots painted under shapes** — [regionMap.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t5764/trainworld/app/src/map/regionMap.ts#L168-L201) vs [regionMap.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t5764/trainworld/app/src/map/regionMap.ts#L209-L214).
   Dots (< 4 px regions) and polygons draw in one pass per goal tier in `CITIES` order, while `regionAt` always tests `dots` before `shapes`.
   *Player sees:* tiny enclaves/coastal regions (Monaco, San Marino, Vatican, Ceuta, Macau, Singapore) get painted over by later shapes in the same or higher goal tier; hovering the solid shape then pops up an invisible region's name. Draw all shapes (0..5) before all dots (0..5).

2. **Antimeridian regions never become dots or cull** — [regionMap.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t5764/trainworld/app/src/map/regionMap.ts#L119-L133), [regionMap.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t5764/trainworld/app/src/map/regionMap.ts#L172), [regionMap.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t5764/trainworld/app/src/map/regionMap.ts#L182), [regionMap.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t5764/trainworld/app/src/map/regionMap.ts#L218).
   `boxesOf` takes raw `min(x)`/`max(x)` across rings, so regions split across ±180° (Fiji, Chukotka, Aleutians, etc.) get a ~360° box.
   *Player sees:* small antimeridian regions never satisfy `< 4` px and vanish as sub-pixel specks at world zoom instead of showing as 2 px dots; they also bypass horizontal culling and run `inOutline` on every hover in their latitude band.

3. **Desktop hover from sea onto a region misses the first move; stale `data-tip` on leave** — [regionMap.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t5764/trainworld/app/src/map/regionMap.ts#L287-L289) with [tip.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t5764/trainworld/app/src/ui/tip.ts#L249-L255), [tip.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t5764/trainworld/app/src/ui/tip.ts#L271-L274), [tip.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t5764/trainworld/app/src/ui/tip.ts#L304-L314).
   `tip.ts` handles `pointermove`/`pointerover` in document capture (before `canvas.onpointermove`), and `fill()` calls `hide()` (disconnecting its `MutationObserver` and nulling `el`) whenever `data-tip` is `""`.
   *Player sees:* moving the cursor from ocean onto a region (especially a 2 px dot) and stopping shows no tag until the mouse moves again; leaving the canvas from a region and re-entering over ocean briefly flashes the old region's tag because `data-tip` is not cleared on `pointerleave`.

4. **Hardcoded `"%"` instead of existing locale helper** — [RegionGoals.tsx](file:///C:/Users/anita/projects/maps/.tw-trees/t5764/trainworld/app/src/ui/RegionGoals.tsx#L357).
   Uses `tNumber(share) + "%"` instead of `pctWhole(share / 100)` from [tripText.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t5764/trainworld/app/src/game/tripText.ts#L28).
   *Player sees:* wrong percent formatting in locales like French (`10 %`), Turkish (`%10`), and Arabic (`١٠٪`).

5. **Uncaught error on unrecognized goal tier** — [regionMap.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t5764/trainworld/app/src/map/regionMap.ts#L167).
   `groups[shares.indexOf(goals[city.id] ?? 0)].push(city)` indexes `groups[-1]` if a save ever carries a share outside `GOAL_SHARES`.
   *Player sees:* blank map canvas and console error on open. Clamp or map to the highest tier `<= share`.

Checked and fine: (1) goal sources/exclusions (current, other, sandbox, modded, copies, viewed networks, `fillEarned` + `currentZones`), (2) close cleanup (`width = height = 0`, observer/listener/timer/rAF teardown, unmounted when closed), (3) `evenodd` holes, world-edge clamping, wheel/pinch zoom about pointer and limits, touch tap/hold, (4) theme/shade, `drawnRatio()`, resize, phone width, (5) `Modal` keyboard/focus/a11y, (7) new i18n keys and `context.json`. Note [T-5764.md](file:///C:/Users/anita/projects/maps/.tw-trees/t5764/trainworld/notes/T-5764.md#L15) still lists the four screenshots and second-game toggle check as pending.

VERDICT: FIX 5

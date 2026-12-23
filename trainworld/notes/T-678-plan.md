# T-678: Day/Night shading on the base map

I read the code but ran nothing. The contrast figures are worked out from the palette. I wrote no plan file, because this role is read-only; the whole plan is below.

## Context
Anita wants an optional toggle that makes the base map follow the time of day. The network, bubbles, labels and panels keep their colors.

**Simplest model:** add one tint layer to the map style, above land, water and streets and below everything else. Its color depends only on the theme and the sun's height at the view's center. The base palette, tiles and theme repaint stay as they are.

## 1. How to tint only the base map

| Way | Per frame | Per step | Verdict |
|---|---|---|---|
| Repaint each base map layer | nothing | Dozens of paint calls. It must also be combined with theme, contrast and satellite. | No |
| CSS filter on the base canvas | A full-screen filter pass whenever the page is composed, so also for train-only frames | cheap | No: it also tints place names, the real world network and zone shading, which share that canvas |
| **One MapLibre `background` layer** | One see-through fill, only when MapLibre draws | One layer's color and opacity, then a base map redraw | **Yes** |

**Placement**
- Insert it in `restyle()` in `basemap.ts`, after `addSatellite(style)`, just before the first symbol layer (at the end if there is none).
- Every base map fill, road and boundary comes before the first symbol in `positron.json`.
- The real world network, real stations, zone shade and bus and tram street hints are added later at `firstSymbolId`, so they land above the tint without any ordering code.
- Lines, trains and bubbles are on separate canvases.

**Two details that matter**
- **Turn off MapLibre's fade.** Paint changes fade over 300 ms by default, which redraws the map on every frame of the fade. Set `background-color-transition` and `background-opacity-transition` to `{ duration: 0 }`.
- **Off means opacity 0.** MapLibre returns before drawing anything, so off costs nothing. Light mode by day is also opacity 0.

**Step size: half a degree of sun height, held between -6 and +5 degrees**
- That is 22 steps per sunrise or sunset, and none during full day or full night.
- Use a `computed` signal that reads the game minute. It only notifies when the rounded value changes, so no timer or rate limiter is needed.

| Speed | New York sunrise, about 1 game hour | Base map redraws |
|---|---|---|
| 1x | about 1 minute | about one every 3 s |
| 100x (a day is 14.4 s) | about 0.6 s | at most 22 in that burst, 44 per game day |

- While panning, MapLibre redraws anyway, so a step adds no extra redraw.
- **Paused:** the minute doesn't change, so nothing redraws. A pan, theme change or toggle still updates the tint once.

## 2. Labels
Place names sit above the tint and keep their color. Estimated contrast against the ground:

| | Today | With shading |
|---|---|---|
| Light, land | 4.5 | 3.4 at night |
| Light, water | 3.4 | 2.7 at night |
| Dark, land | 5.0 | 5.3 at night, 4.3 by day |

Light mode names over water at night are the weak spot. If they read badly in the pictures, lower the light night strength from 0.18 to 0.14. Don't recolor labels, because changing a label layer makes MapLibre place all names again.

## 3. Whose time
- **Follow the same sun as the day and night strip:** `sunElevation` with `viewCentre` and `viewShift`. The whole view gets one tint, even zoomed out over several time zones.
- **Crossing a time zone line causes no jump.** The local hour and the zone offset change together and cancel out, so sun height depends on longitude.
- **The tint updates when a pan stops**, because `viewCentre` does. A jump from New York to Tokyo switches from day to night once, on arrival.
- Season, latitude and polar day or night already work in `sunElevation`.

## 4. Colors
Put these in one table, `DAY_TINT`, beside the palette in `shadeTable.ts`:

| | Night (sun at -6° or lower) | Sunrise and sunset (+1°) | Day (+5° or higher) |
|---|---|---|---|
| Light | `#2a48a0` at 0.18 | `#ff9a4d` at 0.10 | `#ff9a4d` at 0 |
| Dark | `#0a1440` at 0.30 | `#ff8a4a` at 0.08 | `#fff4e0` at 0.05 |

Mix color and opacity in a straight line between neighbors. The warmth is just the middle entry, so it adds no cost. Resulting ground colors:

| | Today | Night | Sunrise | Day |
|---|---|---|---|---|
| Light land | `#f3eee5` | `#cfd0d9` | `#f4e6d6` | unchanged |
| Light water | `#b7d9d6` | `#9ebfcc` | `#bed3c8` | unchanged |
| Dark land | `#292520` | `#20202a` | `#3a2d23` | `#342f2a` |
| Dark water | `#2b4762` | `#213858` | `#3c4c60` | `#365068` |

## 5. The setting
- Add `dayNightShading: false` to `DisplaySettings`. It is saved per browser like the others and needs no settings version bump.
- Put a checkbox in the Theme section, under the pink, blue and green buttons.
- **Settle the default before the first publish.** Settings are stored all together, so existing players would have "off" saved. Turning it on later would need a one-time reset.
- **Satellite:** the imagery is tinted too, using the panel theme. It sits below the first symbol, so this needs no special case.
- **Globe:** the same layer works there.

## 6. Build steps
1. `sun.ts`: add `SUN_EDGES = { night: -6, glow: 1, day: 5 }`, and use it in the strip's `STOPS` so both change at the same moment.
2. `shadeTable.ts`: add `DAY_TINT`.
3. New `dayTint.ts`: the rounded sun height as a `computed` (full day if there is no view center yet), and `dayTint(shade, elevation)` returning color and opacity through the existing `mixHex`.
4. `basemap.ts`: add the layer and `setDayTint(map, tint | null)`. Remember the last value and reapply it in the existing `style.load` recovery, as `shadeAs` does.
5. `main.ts`: one effect beside `setBasemapShade`. Read the sun only when the setting is on, so off has no clock work. Use `shade`, not `mapShade`.
6. Add the setting, checkbox, string, translator note, docs and one changelog item.

**Production files**
- `trainworld/app/src/map/dayTint.ts` (new)
- `trainworld/app/src/map/basemap.ts`
- `trainworld/app/src/game/shadeTable.ts`
- `trainworld/app/src/game/sun.ts`
- `trainworld/app/src/game/ui.ts`
- `trainworld/app/src/ui/SkyBanner.tsx`
- `trainworld/app/src/ui/SettingsTab.tsx`
- `trainworld/app/src/main.ts`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`

**Docs:** `trainworld/docs/ui-map.md` (base map section) and `trainworld/docs/ui-panels.md` (Settings list).

**String:** new -> "Day/Night shading". These are Anita's words. No hover. Settings search already finds the Theme section by "night".

## 7. Checks
All from one throwaway script in the scratchpad, on the agent's own Vite.

1. **Typecheck**, then `gates.mjs --change feature`.
2. **Redraw count:** still camera, 100x, two game days, counting MapLibre `render` events with the setting on and off. Pass: about 44 extra per game day, and none at noon, midnight or while paused. Many more means the 300 ms fade is still on.
3. **Paired frame times:** the real New York save with real map tiles, same pan at zoom 12 and 15, dark theme at night (the tint is always drawn there). Run off, on, off, on in one page. Pass: the on/off gap in median and 95th percentile is no bigger than the gap between the two off runs. `fps_bench.mjs` won't do as it is, because it blocks the map tiles.
4. **Pictures, same New York view with land, water, streets and names:** light day, light night, dark day, dark night, and sunrise in both themes. Add one satellite and one globe picture at night to check order and seams.
5. **Setting off:** the picture matches today's map.

The paired timing goes beyond the usual budget for a UI change, but this brief asks for it.

## 8. Shared or deleted
- The strip and the tint share `sunElevation` and the new sun edges.
- Nothing can be deleted. The strip's `daylight()` is a different fade, for its clouds and rails.

**Goals:** none gets worse. Edits, loading and saves are untouched.

**Time:** about 15 to 20 minutes for one Sonnet agent. A similar map toggle took 7 minutes (hide stations), and `basemap.ts` drawing work with a settled look took about 12 (bus speed tags). The rest is pictures and the paired run. Color changes after Anita looks are table edits.

## For Anita
Nothing blocks the build. Ask these once it is on 8800:

- Ask Anita: do the four looks and the sunrise look right, or should any be stronger, weaker or bluer? Check light mode names over water at night first.
- Ask Anita: should Day/Night shading start on or off for players? I'd keep it off until you've seen it, but it needs deciding before the first publish.

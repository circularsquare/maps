# T-7830: planned platforms and track look like blueprint in the station panel's picture

**Her words, 12-25 afternoon**: "itd be nice if like blueprinted platforms and track showed up kinda blueprint looking (blueish) in the platforms view."

The picture under "Platforms" in the station panel (`PlatformPicture.tsx`) draws a planned station the same as a built one. Only a platform added to a built station is blue already (`held`, solid dark blue).

1. **Platforms**: planned ones get the map's blueprint look, light blue `#a9cdf3` with a `#2f62b3` edge, in light and dark alike. That is every platform of a station not built yet (asked for each group's own
   station, since the picture draws a complex's stations together), and the solid `held` ones, which
   change from dark blue so there is one look. Dashed boxes stay: grey for a free place, blue for one going at Construct.
   The small arrows for boarding only are drawn in the edge's blue on these, and an island's two halves have no line between them.
2. **Track**: a planned track (`!trackBuilt(edge, row.slot)`) is drawn as on the map, two blue rails with light blue between, in place of the red or blue line. Each row asks its own piece. Its arrows stay, in the rail colour, so its direction still shows. Two
   rails, since one blue line already means "runs left".
3. The three colours come from one place: CSS variables in `style.css`, used by `.blueprint-tag`, `.held` (its dark `#8fb6ec` becomes `#8db6ee`) and this.
4. No text. One line in `docs/ui-inspectors.md`, where the picture is described. A changelog item.

Done: one screenshot, light and dark, of a station with a planned complex beside a built one (her Pasig River Ferry, day 66, `artifacts/trainworld/scratch/t7828/`). She judges the look.
Files: `PlatformPicture.tsx`, `style-inspector.css`, `style.css`, `style-main.css`, `docs/ui-inspectors.md`. Checked 12-25 with T-7829 (`notes/T-7829-check.md`): pass with fixes, all in. About 25 minutes, app only.

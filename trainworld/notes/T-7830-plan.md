# T-7830: planned platforms and track look like blueprint in the station panel's picture

**Call made mid-build, 12-25 13:48 (orchestrator, answering t7830's question 1):** Yes, run the same screenshot probe once more, both themes: it never reached the picture, so it doesn't count as a failed check. Wait for the loading screen to be gone first (play.mjs has the wait). Then finish and report. Question: "The close-check fix sets flat line ends on both blueprint strokes. My screenshot probe first timed out on the previous DOM before reload, then the reloaded day 66 game still had a loading screen at the map click. It has cleared. Given the one setup retry rule, may I rerun the same screenshot probe once now to verify both themes? I recommend yes to provide the requested corrected screenshots."

**Call made mid-build, 12-25 13:49 (orchestrator, answering t7830's question 2):** Yes: wait for attached instead of visible, and take the screenshots in place, light and dark. Question: "The updated Pasig picture is open with the new SVG group in the DOM. The approved probe timed out waiting for Playwright visibility because a group of horizontal lines has zero layout height despite painted strokes. May I correct that setup wait to attached and capture the screenshots in place? I recommend yes, retaining the computed style and clearance reads."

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

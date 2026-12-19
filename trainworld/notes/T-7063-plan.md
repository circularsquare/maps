# T-7063 and T-7064 plan: the biggest attractions per screen, and an icon per kind

**Call made mid-build, 12-19 00:37 (orchestrator, to t7063):** Change from Anita (00:40): ONE Show toggle for both attractions and airports, not two. One checkbox under Settings' Show heading, label 'Attractions and airports', one stored display flag (on by default) read by both attractionMarks.ts and airportMarks.ts. List the string old -> new in your report. Also her OK on your top-15 rule: 'ye that rule is fine'.

**Call made mid-build, 12-19 00:49 (orchestrator, to t7063):** Orchestrator 0: your change is in code review now; don't edit code until the findings come back. The UI budget row needs 1 screenshot pair you skipped: on your own Vite, one city at a zoom where more than 15 attractions would fall in view (London z12 or z13), toggle on, then the same view with Settings > Show > Attractions and airports off. Save them as artifacts/trainworld/review/t7063-on.png and t7063-off.png, judge them yourself (count of icons, airports gone when off, the Show row's spacing) and report.

**Call made mid-build, 12-19 00:51 (orchestrator, to t7063):** Orchestrator 0: review FAIL, findings: artifacts/trainworld/claude-reviews/t7063-code.md. Build the approved rule from notes/T-7063-plan.md: top 15 per screen-sized box (Anita OK'd it 12-19 00:40), so panning never changes which marks show; not the first 15 in the exact view. Also don't let marks outside the screen take one of the 15. Docs/ui-demand-views.md follows the plan's wording. Keep everything the review passed. Then take the two screenshots I asked for, rerun typecheck and gates, and report.

Planner p7063, 12-19, against master 5c56712f4 with T-7070's attractions.json (7 columns). Two landings, T-7063 first.
Both are for beta 0.5.0.4 (her 12-19 00:30: "without them people will see lots of clutter on the screen").

**Differs from the literal ask (9c).** She asked for "the biggest like 15 or so on screen". The plan counts the 15
inside a screen-sized box around each attraction, not inside the exact view. The set shown then depends only on the
zoom and the screen size, never on where the map is panned, so nothing pops in or out while panning. Measured on the
real file at 1600x900 (scratch prototype, below), a screen holds 15 at the centre and 9-24 after a half-screen pan,
mostly 14-18. The literal rule ("first 15 in view") changes the set on every pan step: a mark in the middle goes out
when a bigger one comes in at the edge, every 100 ms while moving (`MOVING_PLACE_MS`).

**Goals:** none made less true; no refusal or rollback. **Track rules:** not touched, 0 rows added, 0 removed.

## Simplest model and invariant
- **Invariant:** an attraction shows at zoom z iff z >= its shows-from zoom and z is at or above today's floor (12,
  or 10 with the purpose filter on Attractions). Its shows-from zoom is the zoom at which fewer than 15 bigger
  attractions lie inside a screen-sized box centred on it. Bigger = more visitors a year, ties to the lower row.
- One formula, no levels: on one grid of cells the size of the screen at the floor zoom 10, take the bigger attractions
  in the 3x3 cells around i, each one's distance t = max(|dx| / half screen width, |dy| / half screen height) in
  Mercator units at zoom 10. With t15 the 15th smallest t at most 1, shows-from = 10 - log2(t15); with fewer than 15,
  it shows from the floor.
- A pure function of (attraction, screen size): computed on first need and kept in a Float32Array (NaN = not yet), the
  grid and memo dropped when `overlay.cssW`/`cssH` change. Prototype: the whole world takes 146 ms in Node, so lazy is
  worth it; the points in one view cost about 1 ms the first time.
- Zooming in only adds marks, one at a time as each one's zoom is passed; zooming out takes them away in reverse order.
- Why nothing simpler works: the "first 15 in view" loop flickers on pans (above); freezing it while moving leaves new
  ground empty until the camera stops, then pops. A column in attractions.json would store it once, but 15 and the
  screen size would be data-pipeline numbers, and a phone would show about 4.
- The lie: across the antimeridian the cells don't wrap (a few extra marks in Fiji). Rotation (some build tools) leaves
  the box unrotated.

**Live bug this also fixes.** T-7070's file is two sorted runs: 1,267 rows with a visitor figure, then 49,111
estimated or OSM rows (first rise at row 1267: Sciencenter 100k, then Temple of Heaven 19.5M). `place()` stops at the
first row under `smallestAt(z)`, so below zoom 14 no estimated row ever shows. The new loop has no `break`.
attractions.ts says "largest first" in two comments; they become "rows with a figure first, each part largest first".

## T-7063 changes (landing 1)
- **app/src/map/attractionMarks.ts**
  - `smallestAt` goes. New consts `ON_SCREEN = 15` (her number) and the floor zoom (`MIN_ZOOM_FILTERED`, already 10).
  - A small `showsFrom(i)` closure in `startAttractionMarks`: grid of all attractions by floor-zoom cell, built on
    first call and rebuilt when the overlay's size differs from the one it was built for; memo as above.
  - `place`: the loop over all rows keeps its bounds test and adds `z >= showsFrom(i)`; no `break`.
  - The file's top comment says the new rule.
- **app/src/game/attractions.ts:** comments only (the order of rows).
- **docs/ui-demand-views.md** "Attractions" (the bullet starting "a small classical front"): replace "the biggest first
  as the map zooms in (from 11 those of 1M ... from 14 all)" with: about the 15 biggest within a screen around each
  show, more as the map zooms in, and panning never changes which.

## Show toggles (her 12-19 00:34), in T-7063's run and landing
Her ask: "a 'show' toggle for attractions / airport icons". The orchestrator files a task id; it lands in the same
commit as T-7063 (both edit attractionMarks.ts, and a second tree would wait on the first).
- **Where:** Settings, the "Show" heading's checkboxes (SettingsTab.tsx, after Terrain), stored like the others in
  `display` (game/ui.ts `DisplaySettings` and `DEFAULT_DISPLAY`, both default on, per browser; a stored display without
  them takes the defaults through the existing merge). Not visibility.ts: that is the network's own hiding.
- **Attractions:** `place` and `ensure` in attractionMarks.ts do nothing (and draw nothing) while `display.attractions`
  is off; its effect also reads `display.value` so a change redraws at once. The hover finder already returns nothing
  with `shown` empty.
- **Airports:** `wanted` in airportMarks.ts adds `display.peek().airports` (its effect already reads `display.value`).
  The badges show only with Destinations or Total bubbles, as now.
- **Strings, old -> new** (the section's items are bare plural nouns under "Show": Trains, Stations, Ramps):
  - (none) -> "Attractions" (`settingsTab.attractions`; the word reused from the purpose filter)
  - (none) -> "Airports" (`settingsTab.airports`; reused likewise)
  - If she prefers her wording: "Show attractions", "Show airports"; that breaks the section's pattern, since it sits
    under the "Show" heading already.
  - Each key gets its context.json note ("Settings, Show: checkbox for the attraction icons on the map. One word, a
    plural noun like the other items."; the same for the airport plane badges). No hover tip.
- **Docs:** docs/ui-demand-views.md "Airports" and "Attractions" bullets each add that Settings' Show checkbox hides them.
- **Changelog:** one item, "Settings can hide attraction and airport icons".
- About 25 lines, **15 min** added to T-7063's run. Test: in the same play.mjs game, untick Attractions:
  `twAttractionMarks().length` is 0; tick it again: the count is back.

## T-7064 changes (landing 2)
- **Sheet and glyphs in one run.** Not track work, and there is a house style: the map mark is a filled silhouette in
  a 16 box, drawn at 12 px in map ink (#2b2b2b) with a 1.6 land-coloured halo (`.attraction-mark svg`). So one set,
  in that style. For the three kinds with no obvious picture, two candidates each, lettered: **other** (a: ticket, b:
  four-point sparkle; not `Icon.star`, which means a starred city), **theatre** (a: one mask, b: stage arch with
  curtains), **temple** (a: two-tier pagoda roof, b: Hindu tower). The builder builds each "a"; she swaps by letter in
  the morning, a one-entry change.
- The rest, one each: museum keeps today's pediment; church a gabled front with a cross; mosque a dome with a crescent
  and a minaret; synagogue a six-point star; castle a crenellated tower with a gate; ruins broken columns of uneven
  height (no pediment); monument an obelisk on a plinth; tower a tall shaft with a pod and needle; amusement a Ferris
  wheel; casino a die; nature a conifer (her "park icons").
- Detail survives the halo only if gaps are at least 1.5 units: the builder checks each glyph at 12 px on the land
  colour before it lands.
- **Sheet:** `artifacts/trainworld/T-7064/sheet.html` plus a 1:1 PNG: each kind's glyph at 12 px on #f2f2ef beside a
  48 px copy, its name and its rows (from the handoff counts), the lettered candidates side by side. A scratch script
  writes the sheet from the glyph table, so the paths are never retyped.
- **app/src/game/attractions.ts:** `ATTRACTION_KINDS`, the 14 names in pipeline `ICONS` order; `Row` gets its 7th
  field; `Attractions` (page-side only) gets `kind: Uint8Array`, filled in `packAttractions`, an unknown name -> other.
  `AttractionPoints` is unchanged, so the demand workers get nothing new (demandAttractions.ts:8 posts 4 fields).
- **app/src/map/glyphs.ts:** `ATTRACTION_GLYPHS: Record<AttractionKind, string>`, beside `PLANE_PATH`; the typecheck
  makes sure every kind has one. The candidates live in the sheet script only.
- **app/src/map/attractionMarks.ts:** `MARK_PATH` goes; each mark record keeps its kind, and `place` sets the path's `d`
  when the attraction in that slot is of another kind.
- **docs/ui-demand-views.md** "Attractions": "a small classical front" -> a small picture of its kind (church, mosque,
  museum and so on).
- One copy per rule: the kind names exist in Python (`ICONS`) and TS (`ATTRACTION_KINDS`), across languages; a new
  Python group shows as other until the TS list adds it. Name it in the report.

## Readers, from a search
- `smallestAt`, `MARK_PATH`: attractionMarks.ts:35, :133; :26, :152 only (owner attractionMarks.ts).
- `Row`, `packAttractions`: attractions.ts:35, :44-65 only (owner attractions.ts).
- `Attractions` / `loadAttractions`: attractionMarks.ts:11, :47-48, :202; demand.worker.ts:25, :56 (packs in the worker,
  ignores `kind`); demandAttractions.ts:4, :8 (posts n, lng, lat, visitors).
- `AttractionPoints` / `attractionsLoaded`: cities.ts:13, :64-66 (sim market); demandProtocol.ts:5, :368;
  demandWorkerPacks.ts:5, :135-136; demandWorkerState.ts:5, :79. Unchanged.
- `twAttractionMarks` (debug hook): attractionMarks.ts:171, no check reads it. T-7064 adds `kind` to its entries.
- Pipeline `ICONS`: pipeline/attractions_json.py:145-164 (owner world data).
- Docs: docs/ui-demand-views.md:229 (Airports), :247-252 (Attractions); no wiki page mentions the marks.
- `display` (toggles): read by attractionMarks.ts only after this change; airportMarks.ts:15, :111, :160; the Show
  checkboxes SettingsTab.tsx:131-163 (owner game/ui.ts `DEFAULT_DISPLAY`); `VIDEO_DISPLAY` ui.ts:331 needs no entry.

## Deletes
- `smallestAt` and its zoom table (T-7063).
- The `break` on visitors in `place` (T-7063).
- `MARK_PATH` (T-7064; its pediment moves to `ATTRACTION_GLYPHS.museum`).

## What the player will see
In busy cities like Paris, about 15 attraction marks on screen at any zoom from 12 instead of up to 100 or more; the
biggest show first and more come as you zoom in. Panning never makes marks appear or vanish, except at the screen's
edges. Big places that had no visitor figure (Temple of Heaven) now show at zoom 12-13. In quiet places, small
attractions show from zoom 12 when nothing bigger crowds them. After T-7064 each mark is a little picture of its
kind: churches, mosques, temples, castles, parks and so on. The hover is unchanged. Settings' Show list gains
Attractions and Airports checkboxes, both on to start (the two strings above). Changelog,
one item each: "Only the biggest attractions show on screen, about 15 at a time" (T-7063, with --fix for the missing
big places) and "Attractions have an icon for their kind" (T-7064).

## Not asked for
- Should the hover name the kind ("Church") under the name? Not in the build.
- Should marks be drawn at 14 px instead of 12 so the new pictures read better? The sheet can show both. Not in the build.
- With the purpose filter on Attractions, show more per screen (say 30)? Not in the build.
- Temple covers Buddhist temples, Shinto shrines and Hindu temples; split it into three pictures (a torii for
  shrines)? That needs world data to split the group in `ICONS`. Not in the build.

## Edit time and derived state
- **Edit time:** no change; marks don't follow edits. Per placement the loop over all rows is as today (it already
  tests 50k bounds); the shows-from zooms are computed once per attraction per screen size.
- **Derived state:** the grid and the shows-from memo, kept in sync with the screen size in one place (`showsFrom`
  compares the overlay's size). Nothing saved.

## Production files
- **T-7063 with the toggles:** app/src/map/attractionMarks.ts#startAttractionMarks#smallestAt;
  app/src/map/airportMarks.ts#startAirportMarks; app/src/game/ui.ts#DisplaySettings#DEFAULT_DISPLAY;
  app/src/ui/SettingsTab.tsx#SettingsTab; app/src/i18n/messages/en.json; app/src/i18n/context.json;
  app/src/game/attractions.ts (comments); docs/ui-demand-views.md.
- **T-7064:** app/src/game/attractions.ts#Row#Attractions#EMPTY_ATTRACTIONS#packAttractions#ATTRACTION_KINDS;
  app/src/map/glyphs.ts#ATTRACTION_GLYPHS; app/src/map/attractionMarks.ts#MARK_PATH#startAttractionMarks;
  docs/ui-demand-views.md. The sheet and its script go in artifacts/, not production.

## Done command and tests
- Both: `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change feature` (T-7063 with
  `--change fix` if the orchestrator files it as the fix). Budget row "UI, text, CSS": typecheck + 1 screenshot.
- **T-7063:** one `play.mjs` game in Paris with `--query debug=1 --size 1600x900`, `act.camera([2.3522, 48.8566], z)`
  for z 12, 13, 14, then a half-screen pan at z13: report `twAttractionMarks().length` each time beside master's figure
  on 8800 in the same run, and show that every mark in view both before and after the pan is in both lists. One
  screenshot at z13.
- **T-7064:** the sheet PNG, and one screenshot of Paris at z13 with the new marks. Report the 14 kinds and which
  letter each candidate kind was built with.
- No unit test: the rule is one formula, and the probe shows it.

## Estimate and builders
- Similar: T-5697 (construct icon, 40 lines) took about 28 min launch to landing; T-5724 (map marks refactor, 100
  lines) about 115 min.
- **T-7063 with the toggles:** about 65 lines, **45-55 min**, Claude Sonnet (the brief settles the rule; prototype in
  `C:\Users\anita\AppData\Local\Temp\claude\s\723078776732\scratchpad\p7063\showfrom3.mjs`).
- **T-7064:** 14 glyphs plus the sheet plus about 30 lines, **50-60 min**, Claude Opus (drawing glyphs that read at
  12 px is a judgement call). After T-7063 lands, since both edit attractionMarks.ts.

VERDICT: simplest

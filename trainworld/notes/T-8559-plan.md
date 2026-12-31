# T-8559 plan: the Effective time window

Written 12-31. Ready to build after T-8567 (Maglev's fare multiple 1.25) and T-8564 (planes orange). Pictures: `../artifacts/trainworld/review/effective-time-3.png`,
`effective-time-3-dark.png`, `effective-time-3-phone.png`. Page: `../artifacts/trainworld/scratch/helppanels/work/c3.html` (`c3.js`, `c3.css`, `modes3.js`, `calc.js`,
`common.js`). Facts, sources and assumptions: `T-8559-design.md`. App and one generated table from Rust; no rule and no trip figure changes.

Anita 12-31: "lets maybe do A plus just the plot part of B, plus like a link to the modes panel at the bottom", then "make the highlighting of the lowest line
more subtle, just like double thickness", "2 different y axes", "put train on the left plot as well? and maybe intercity on the right?"

## What the player will see
- **Help panel**: the Effective time button opens a window like Modes and Demand (1080 px `Modal`; Esc, X or a press outside closes it).
- **Trip panel**: the "?" beside the title opens the same window. The trip stays selected behind it.
- Four trips with a bar for each way of making them; the plot in two halves, each on its own scale, lowest line at double width; the two lists; the share curve; the Modes button.
- **The selected trip keeps its dot** on the share curve: filled, labeled "This trip", from `selectedRatio()` as today, clamped to the axis (now 2.5x). Commute,
  Friends and Weekend stay as outlined dots. A trip between zones (`tripView.market`) has no dot, as today.
- **Phone**: as the phone picture. The two halves stand under each other, the Time column goes, lists and curve full width.
- **Hover on every bar part**, so those with no room for a name have one: the name, then what it is and what it counts as: `Walk to the station` / `5 min, counts
  as 7.5 min`; `Fare` / `$3.10, counts as 17 min`; `Boarding` / `Counts as 2 min`. A tap shows it on a phone (`data-tip`, tip.ts).
- No hover on the plot, the lists or the mode names.

## Where each number comes from
**Live: read from the game's own code, so a changed rule changes the window**

| Number | Source |
|---|---|
| A minute counts as: bus, driving, walking, full train; boarding and disembarking, change, finding a space, walk between platforms, walking speed and detour, ownership, walk logit, `band` scales | generated `effectiveTable.ts` from `Params::default()` (`w_walk`, `w_drive`, `park_min`, `w_xfer`, `beta`, `walk_tier`, ...), `ends_min`, `BUS_RIDE_WEIGHT`; full train = 1 + `crowd_alpha` |
| Car in town: drive, parking, parking at home for the three trips, and at 61 distances for the plot | same table, by `place_min_per_km`, `drive_min`, `car_drive`, `home_park_at` |
| Ride minutes: the trips' lines, and each plot line's | same table, by `profile::stop_to_stop_s`, which includes one dwell: n stretches take n times that minus one dwell |
| A US dollar of fare counts as | `income.ts` `fareWeight(country)` |
| A dollar between cities, the 40% in the note | `travelWeight("CA")`; `LONG_TRIP_MONEY` |
| Fares | `fareDefault.ts` `startNodesAt(incomeScale("CA"))` with `HSR_FARE`, `MAGLEV_FARE` and the bus multiple of `fareCurve.ts`: a new game's, never the player's own |
| Car between cities | `marketRule.ts` `carCost`, `carUsdPerKm("CA")` |
| Plane | `AIR_*` of `marketRule.ts` |
| Share curves | `ratioShare` (moves to `effectiveTime.ts`); between cities 1 / (1 + q^`LONG_POWER`), the power in the table |
| Shares of the Weekend trip | `incomeGroups("CA", eps)`, each group choosing alone |

**Fixed: the worked example's situation**, constants at the top of `effectiveTime.ts`: distances, walks, waits, stop spacing, densities (people and jobs per km²),
the routed drive of the Weekend trip (time ratio 0.8964), its drives to and from the airports (39.7 and 33.5 min), the station legs of the High speed trip. All in `calc.js` and `modes3.js`.

## Changes
1. **`sim/src/demand/kernel/effective_table.rs`** (new, tests only): `render_ts`, `write_effective_table` (ignored) and `effective_table_file_is_current`, in the shape of
   `purpose.rs`'s two; under `kernel`, since `ends_min` is private there; `cfg(all(test, feature = "track-api"))`, since it reads both `demand` and `track`. It writes `app/src/game/effectiveTable.ts`.
2. **`app/src/game/effectiveTime.ts`** (new): the situations, `TRIPS`, `NEAR`, `FAR`, the shares; a port of `calc.js` and `modes3.js` on the table. Worked out once,
   when the window first opens. `ratioShare` moves here.
3. **`app/src/ui/EffectiveTimeSheet.tsx`** (new): `openEffectiveTime()`, the window, its bars, plot, lists and curve. It is imported by `HelpPanel.tsx` and mounted in `Dock.tsx` beside `ModesSheet`.
4. **`HelpPanel.tsx`**: `EXPLAINERS`' third entry becomes `openEffectiveTime`; `HelpTopicButton` keeps its look and calls it; `selectedRatio` moves to the new file.
   `helpTopic`, `HelpTopicPanel`, `TRAIN`, `CAR` go.
5. **`demandScenes.tsx`**: export the plain drawing of a `Scene` (errands, work, social, far) for the four trips. Nothing else there changes.
6. **Colors**: modes from `MODE_ICON_COLOURS`; walk, car and plane from `modeColours()` once T-8564 is in, so Color blind mode applies; the five kinds of minutes are
   `KIND` in `common.js`. Mode names and icons come from `LINE_TYPE_BY_ID` and `MODE_BY_ID`, never typed again.
7. Distances go through `format.ts` `distance` (miles too): the axis ticks stay at round km, or at 0.25, 0.5, 1, 2, 5, 15 and 30, 60, 125, 250, 500, 1,000 miles.
   Money goes through the game's own formatter.
8. `style.css`: `.effective-panel` joins the `:is(.modes-panel, .demand-panel)` rules; the new classes start with `et-`. `.help-topic` and `.split-graph`, `.sg-*` go.

## Readers, from a search
- `HelpTopicButton`: TripInspector.tsx:8, :435, the only one. `HelpTopicPanel`: Dock.tsx:24, :166. `EXPLAINERS`: HelpPanel.tsx only.
- `ratioShare`: TripSplitGraph.tsx only. `helpTopic`: HelpPanel.tsx only.
- No check, wiki page or tool names any of them.

## Deletes
`app/src/ui/TripSplitGraph.tsx`, `HelpTopicPanel` with its key and press listeners, the CSS above, and every `helpTopic.*` string except `timeTitle` and `timeIntro`
(removed from every language as `docs/localization.md` says).

## Strings
Shown to Anita in the pictures; checked by Neon (`T-8559-text-check.md`) except those marked new. Under `effectiveTime.*`, each with a line in `context.json`.
- Effective minutes of four trips | Walking | Waiting | On the way | Hassle | Money | Time | Effective time | Share of trips | Share
- Local errand: Finding a space takes longer than the drive. | Commute to the city center: Parking is expensive here. | Friends in a nearby town: Parking is free, but the
  station is a long walk away. | Weekend in a distant city: The airports take longer than the flight.
- In the bars, longest that fits, "min" dropped before the name: walk, wait, ride, fare, drive, finding a space / space, parking, parking at home / home, car, fuel, airports
- Effective time by distance | Lowest | To the city center | Between cities | A dollar counts for 40% as much here, and two people share the car.
- A minute counts as: Riding, waiting | Riding a bus | Driving | Driving between cities | Walking | On a full train
- A US dollar of fare counts as (country names from the game's own) | Share by transit | In town | Commute | Friends | Weekend | same | Transit effective time compared with car or plane
- **New**: This trip | `{time}, counts as {effective}` | `Counts as {effective}` | hover names: Walk to the stop, Walk from the stop, Walk to the station, Walk from the station,
  Walk between platforms, Wait, Boarding, Disembarking, Changing trains, Ride, Fare, Drive, Finding a space, Parking, Parking at home, Car ownership, Fuel and tolls,
  To the station, From the station, Drive to the airport, Wait for the flight, At the airports, Flight, Drive from the airport

**Changelog**: "the effective time help is now a window with example trips, and a chart of every mode by distance"

## Edit time and derived state
Edit time ok: nothing runs until the window opens, then one sum of about 120 points a line. Derived state: `effectiveTable.ts`, a committed file held to the Rust rules by a test
that fails when it is stale, as `purposeTable.ts` and `trackSpecs.ts` are.

## Order
T-8562 and T-8560 are changing `DemandSheet.tsx`, `CountryArcs.tsx` and `demandSheet.ts`. This plan touches none of those three. It shares `style.css`, `en.json`,
`context.json` and possibly `demandScenes.tsx` and `docs/ui-panels.md` with them: other lines, so a merge, not a wait. T-8564 owns `palette.ts`. One landing.

## Production files
- `trainworld/sim/src/demand/kernel/effective_table.rs` (new)
- `trainworld/sim/src/demand/kernel.rs` (the test module's line only)
- `trainworld/app/src/game/effectiveTable.ts` (new)
- `trainworld/app/src/game/effectiveTime.ts` (new)
- `trainworld/app/src/game/effectiveTime.test.ts` (new)
- `trainworld/app/src/ui/EffectiveTimeSheet.tsx` (new)
- `trainworld/app/src/ui/HelpPanel.tsx`
- `trainworld/app/src/ui/TripSplitGraph.tsx` (deleted)
- `trainworld/app/src/ui/Dock.tsx`
- `trainworld/app/src/ui/demandScenes.tsx`
- `trainworld/app/src/ui/style.css`
- `trainworld/app/src/ui/style-screens.css`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/docs/ui-panels.md` ("Help": the third explainer; a paragraph after the Demand window's)
- `trainworld/docs/code-map.md` (the `HelpPanel.tsx` line, the two new files, the generated table)

## Tests and done command
- `effectiveTime.test.ts` must show:
  - what the sentences claim: finding a space costs more minutes than the errand's drive; the airports take longer than the flight; paid parking is 0 on the Friends
    trip and above 0 on the Commute;
  - walking against driving gives 67, 52, 23 and 8% at 0.5, 1, 2 and 3 km, the wiki's example;
  - each trip's shares add to 1, and its parts to its total;
  - Maglev stays under High speed at 100, 500 and 2,000 km, and Train under Metro at 25 km.
  Totals are not pinned: a rule change should move them.
- For the builder's own comparison, the drawing's totals: errand 19.5 / 26.1 / 29.9, commute 50.0 / 54.2 / 62.0, friends 82.6 / 115.5, weekend 412.6 / 505.7 / 585.6 min.
  A difference over 0.5 min is a fault in the port, or a rule changed since 12-31: say which.
- Commands:
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand write_effective_table -- --ignored`, then `... test --demand effective_table`
  - `npm run check --prefix trainworld/app`
  - `npm run test:ts --prefix trainworld/app src/game/effectiveTime.test.ts`
  - `node trainworld/checks/i18n.mjs`
  - `node trainworld/checks/gates.mjs --change feature`
- Screenshots, one game load: the window from the help panel; from the "?" with a trip selected (its dot); dark; 390 px. Look for clipped German mode names in the bars' name column.

## Checking one trip against the trip explorer (optional, not part of done)
The Commute is the one to check. It needs a Toronto game with the trip explorer set from Yonge and Eglinton to King and Bay, work, morning.
- **Car and walk**: any Toronto game will do, with no lines. One load, two picks on the map, then the panel's car parts beside the bar's 24 / 7 / 12 / 9 / 10. About 15 minutes, one browser.
  Expect a few percent: the example uses one density for each end, the game uses each tile's own.
- **Metro**: a line has to be built on that way with 10 stretches and a train every 5 minutes, then a calculated result. About 45 minutes more, and the walks and waits
  will be the map's, so only the ride, the boarding and the fare can be compared.
Worth doing for the car, before the release. The metro parts are already held by the generated table.

## Stop and report
- `place_min_per_km`, `home_park_at` or `stop_to_stop_s` can't be reached from the test module without changing production code.
- A sentence under a trip stops being true.
- Longer languages need more than two lines for a trip's name.

## Estimate
90 minutes, one builder. The layout is copied from `c3.js`; the care is in the port and the Rust table.

## After the check (orchestrator, 12-31; overrides the above)

- Also in this landing: `app/src/i18n/glossary.json`, `app/src/i18n/messages/*.json` and `app/src/i18n/sources/*.json`, where a deleted key
  leaves an entry; `.help-topic ul` goes from `style-screens.css`.
- The table is written by `agent_cargo.py test --demand write_effective_table --ignored` (no bare `--`).
- `{time}, counts as {effective}` becomes `{value}, counts as {effective}`.
- `effectiveTime.test.ts` cites `docs/ui-panels.md` "Help". The changelog item's area is ui: "effective time help is now a window with example
  trips and a chart of modes by distance".
- Maglev's fare is read from the code (`railFare`), never copied: T-8567 changes it to 1.25.
- It doesn't wait for T-8567 or T-8564 to land: merge at the end.

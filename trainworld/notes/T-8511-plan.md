# Help panel buttons and the demand sheet: plan (2026-12-30)

Design only, no game code yet. Pictures in `../artifacts/trainworld/review/`: `help-panel.png`, `demand-explainer-a.png`,
`demand-explainer-b.png`, `demand-explainer-b-dark.png`, `demand-arcs.png`. Mock pages: `../artifacts/trainworld/scratch/help-explainer/`.
Anita 12-30: made from scratch, the game's demand colours, what is special about each type, long trips in several greens, drawn
live in the game, a world map of arcs (thickness by trips, colour by border factor).

## What a player sees

**Help panel.** Three buttons on top (icon and name), then the questions, then the controls: Modes (the existing sheet), Demand
(new sheet), Effective time (the existing explainer, today reachable only from the trip panel's "?"). On a phone the panel is
the full width and the three fit on one row at 380 px; longer languages wrap to a second row.
- A button closes the help panel and opens its sheet. Esc, X or a press outside closes the sheet and returns to the game,
  not to help. One thing is open at a time, as `HelpTopicButton` does now. Leaving help open under a sheet would also fail:
  its press-outside listener closes it on the first click in the sheet.

**Demand sheet**, 1080 px like Modes, scrolls, weekday / Saturday / Sunday on top, figures of the player's own city.
- **B (recommended)**: one row per type on one shared distance axis, 500 m to 16,000 km, with a little landscape over it.
  Each row: tile, name, one line, distance curve, going / coming home bars, trips per day and share. Nearest first.
- **A**: a card per type with two or three sentences, day bars and its own small distance curve. More facts, more reading.
- Both: the long trips in four greens, holidays in yellow as a part of all four, then the arcs map.
- Curves are scaled per row (each to its own peak); the number at the right carries the size.
- On a phone B's row becomes tile, name and line, with the curve full width under it and the day bars left out. Not drawn yet.

**Arcs map.** Default: pairs of 20,000+ trips a day, plus each country's biggest partner (300+ a day), 188 arcs. Tried 5,000 plus
the top two: 515 arcs, unreadable in Europe. Europe (15,000) and Asia (8,000) are zooms. Picking a country shows its 25 biggest.

## Colours

Types: `purposes.ts` as they are. Greens: Nearby #93b93a, Faraway #2f6b3a (today's Long trips), Nearby abroad #63c596, Faraway
abroad #0f8f6b. Told apart by eye in light and dark; no colour blindness check done, and every row also has its name and tile.
Faraway is the weakest on dark. Border colours are the Modes ends, --mode-worst and --mode-best, on a log scale 0.2 to 5.

## Texts, word for word

Already in the game with the same words: the type names, "Long trips", "Modes", "Effective time", "Weekday", "Saturday", "Sunday",
"Demand", "World", "Europe", "Asia", "Trips per day", "Distance" (a key is shared only where its translator note fits). New, both:
"Nearby", "Faraway", "Nearby abroad", "Faraway abroad", "Trips between countries", "Border multiplier", "Time of day".

| Type | B, one line | A, the card |
|---|---|---|
| Work | Big job centers pull people from far away, and most of them at the same hours | Out in the morning, home in the evening. A big job center pulls people from far away. |
| School | Driving a kid counts double, because a parent has to come along | Kids go close by, university students farther. Driving a kid counts double, because a parent has to come along. Weekends are nearly empty. |
| Errands | Mostly the shops around the corner, but 1 in 5 goes to a big center | Mostly the shops around the corner. 1 in 5 goes to a big center instead. Saturday is the busiest day. |
| Leisure | About half visit someone at home, the rest go out for food, fun and parks | About half visit someone at home. The rest go out for food, fun and parks. People stay out late, and Sunday is the busiest day. |
| Medical | Hospitals, clinics, doctors and dentists, mostly around midday | Hospitals, clinics, doctors and dentists. Mostly around midday, and far fewer on weekends. |
| Airports | Big airports pull people from up to 150 km away | Catching a flight, or coming home from one. Big airports pull people from up to 150 km away. Driving there counts 1.5 times as much. |
| Attractions | Museums, zoos, theme parks and temples, with everyone at the same few spots | Museums, zoos, theme parks and temples. Everyone goes to the same few spots, so a station there gets a lot of them. |
| Nearby | The next towns over, from 25 km out | The next towns over, from 25 km out. Closer ones get a lot more. |
| Faraway | Across the country, mostly to big, dense cities | Across the country, from 300 km out. Big, dense cities get the most. |
| Nearby abroad | The next towns over, across a border. Most borders mean fewer trips | The next towns over, across a border. Most borders mean fewer trips. |
| Faraway abroad | Anywhere in the world, more where there are lots of hotels | Anywhere in the world. Places with lots of hotels get more. |
| Holidays | The part of all four greens that's for fun, busiest around long holidays | Long trips for fun, a part of all four greens. Almost double when a long holiday starts and ends. |

B only: "{city}", "trips/day". A only: "{city}, {n} trips per weekday", "How to read these", "Up is going out,
down is coming home", "From home, in a straight line".

## Where each fact comes from

- Hours, weekend rates, car weights, reach: `sim/src/demand/purpose.rs` TABLE. Work out 6-10 70%, home 16-20 58%. School Sat .11
  Sun .06, car 2 (multiplies the drive's time and money). Errands Sat 1.39. Leisure Sun 1.67. Medical 10-16 55%, .30/.18. Airport car 1.5.
- 1 in 5 errands: CENTRAL_SHARE. Leisure: 46% to homes, 46% leisure jobs, 8% parks. Airport 150 km: M29.
- Long trips: start 25 km (M147); nearby fades into faraway from 300 to 700 km; faraway weighs density and hotels (M147-M157);
  nearby abroad starts at 30% before the border number (M159); holiday outward and return days about twice a weekday (M52).
- A country's own survey changes the errands, leisure and medical amounts, so amounts and shares are always the city's, read live.
  The sentences hold everywhere. Check before building: any country whose busiest leisure or errands day differs.

**Not the game's own answer yet**: Toronto's figures in the pictures. Everyday types come from a stand-in gravity on the pack of freeze
20261230-214916: 18.70M a day against the registry's 18.89M. Attractions (130k) is a rough guess. Long trips follow the
market rule on the same freeze, and the map's pairs too; neither was compared with the game's own `countrySums`.

## Parts and files

- `ui/HelpPanel.tsx`: the row (`.btn.text`), icons `train`, `people`, `travel`. `ui/DemandSheet.tsx` (new) on `Modal`, opened by
  `openDemand()`, mounted in `ui/Dock.tsx` beside `ModesSheet`. `ui/CountryArcs.tsx` (new, SVG). Scenes in `map/icons.tsx`.
- Figures: `lengthsOf(city)` for the everyday types, `marketRule.ts` `placeTrips` and `holidayShare` for the long ones, split into
  four kinds. Hours and rates: `purposeTable.ts`, generated from `purpose.rs`; add `ret` and `car_mul` to what the Rust test writes.
- No city open: a line asking for one is needed (not written), and the map still shows. `marketOff()`: hide the long rows and the map.

**Map data.** Land outline 36 KB (14 KB gzipped) and 1,498 pairs (1,000+ a day, or in a country's top 8) 32 KB (12 KB gzipped).
Load both when the sheet opens. Written by the freeze step beside `market-rows.json`, so new world data brings new arcs. One test
holds the table to `borderShare`, so it can't disagree with the country view's Border multipliers.

## Landings

1. Help row with Modes and Effective time. 2. Demand sheet with the types and long trips, and its button. 3. The arcs map and its file.
Tests per the UI row: typecheck and one screenshot each, no benchmarks; landing 3 adds the pair test. All new strings are translated
(`checks/l10n.mjs`); country names come from the browser. Changelog: one item for the sheet, one for the map.

## Risks

- The sheet's 12 rows must not hold up the page: compute on open, once per city and day.
- Two lines per row in English; German and French may need three.
- **Sensitive, Anita's call**: Hong Kong, Macao, Taiwan, Palestine and Kosovo are counted as separate places and named as such. The land has
  no borders drawn on purpose. War or closed borders still have trips: Russia-Ukraine 9.5k a day, India-Pakistan 33k, Israel-Palestine
  6.5k, the two Koreas 3.9k. Most of Africa has no arcs, because the game has few zones there, and looks forgotten.

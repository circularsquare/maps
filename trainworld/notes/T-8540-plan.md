# T-8540 plan: city, country and all cities views count lines alike

Written 2026-12-31 against master 74746bb24, from code-health-2026-12-31-app.md finding 1, each claim read in the code. Nothing was run. App only, no track rules. One landing.

## 1. The model

**Invariant: a line belongs to a place when it has a built stop there, of any kind, on either way. `cityScope` in `CityDetails.tsx` is the only code that decides it.**

- **Built**: yes, only built stops count. The Stations row beside it counts built ones only, and `builtCitiesOf` ("the one rule for built") decides which cities appear by built stops, street bus stops included. Trips, points and profit only come from lines that run. A line with some stops built and some still blueprint counts where it has a built one.
- **Bus stops**: `stopsById` holds stations and street bus stops, each with `built` (a bus stop takes its line's). `stationsById`, used now, has no street stops.
- **Both ways**: `linesAtMap` already goes through `runsOf` (out and back). Nothing to add.
- Nothing simpler works: one of the three copies has to become the rule, and `cityScope` is the one that also gives Top lines and By purpose their stops. It stays in `CityDetails.tsx`, since all its readers are in `inspector/`.

**What is shared, and what isn't**
- **The summary list: shared by the country and all cities views only.** Their seven rows are the same but for the name in the profit hover. The city view's list stays its own: it has a Goals row and no Cities row, hides rows with nothing built, and its share hover adds distances. Sharing it would need options only it uses.
- **The boardings header**: `BoardingsHeader` as it is, no option needed.

## 2. What changes

- `CityDetails.tsx#cityScope`: exported; takes `ids` and `w`, goes through `stopsById(w)`, skips stops not built.
- `CityDetails.tsx#CityFigures`: calls it, no other change. Its props stay (CityInspector.tsx is held by running work).
- `CityDetails.tsx#PlacesNetwork`: calls it; `byId` can be `stopsById` too. Both headings use `<BoardingsHeader />`. The Top stations heading and list are left out when there are no station rows: a city with only buses now gets this far and has none.
- `CityDetails.tsx#PlacesFigures` (new): the seven rows, from the city ids, the totals (`ReturnType<typeof placesTotals>`, so Cities.tsx needs no edit) and the name for the profit hover. It works out Lines with `cityScope`. The trips hover is `cities.tripsTip` with `where` trimmed, as the country view and the Cities tab do now.
- `AllCitiesView.tsx#AllCitiesView`: title and buttons, then `PlacesFigures` over `builtCities()`'s keys.
- `CountryView.tsx#CountryView`: the same over its ids. `BorderRows` untouched.
- `docs/ui-inspectors.md`: "The city view" (Lines: lines with a built stop in the zone, street bus stops and either way included; By purpose and the lists for a zone with a built stop; Top stations left out where there are none) and "The all cities view" (the same Lines rule, by reference).

## 3. Readers (grep, `app/src`)

| Thing | Read at | Owner after |
|---|---|---|
| `cityScope` | CityDetails.tsx:55, :109 | CityDetails.tsx, plus `PlacesFigures` |
| the other line count | AllCitiesView.tsx:25, CountryView.tsx:38 | deleted |
| `PlacesNetwork` | CityDetails.tsx:100, CountryView.tsx:70 | unchanged |
| `CityFigures`, `CityNetwork` | CityInspector.tsx:105, :169 | unchanged props |
| hand-written boardings header | CityDetails.tsx:145, :155 | widgets.tsx:63 `BoardingsHeader` |
| `allCitiesView.tripsTip` | AllCitiesView.tsx:54 | dropped for `cities.tripsTip` (CountryView.tsx:59, Cities.tsx:173) |

## Deletes

- The two inline line counts, one copy of the seven rows, two hand-written headers, and imports left unused.
- The message `allCitiesView.tripsTip`, with `node trainworld/checks/l10n.mjs drop allCitiesView.tripsTip` (never by hand).

## 4. What the player will see

Example (made up): Porto has 2 metro lines, 4 bus lines that stop only on the street, and 1 metro line still in blueprint. Portugal has no other city.

- **City view**: Lines goes from 3 (2 metro, 1 blueprint) to 6. Top lines gains the bus lines and loses the blueprint one. By purpose and the boardings of lines that stop on the street now include street stops. With only buses, Lines was 0 and everything under it was missing: now the count, By purpose and Top lines are there, with no Top stations.
- **Country view**: Lines stays 6. By purpose and Top lines change as in the city view.
- **All cities view**: Lines stays 6.
- **Country and all cities**: a line that stops in a place only on its way back now counts. It already did in the city view.
- **Hover**: "boardings today" over Top lines and Top stations gets the hover the station and line panels have.

A country whose stops have no trip figures yet says "Calculating trips" where By purpose goes, as one with rail does now. That now includes a country with only buses.

**Strings**: none new. Reused: "boardings in past 24h" (that hover). The all cities trips hover changes key, not English: "{count} transit trips per day in all cities". In Turkish it takes the Cities tab's wording.

## 5. Edit time and derived state

Edit time: nothing per edit. With a panel open, one pass over the stops, on maps kept per world, in place of lines times stops. Derived state: none.

## 6. Production files

- `trainworld/app/src/ui/inspector/CityDetails.tsx#cityScope#CityFigures#PlacesNetwork#PlacesFigures` (`PlacesFigures` new)
- `trainworld/app/src/ui/inspector/AllCitiesView.tsx#AllCitiesView`
- `trainworld/app/src/ui/inspector/CountryView.tsx#CountryView`
- `trainworld/docs/ui-inspectors.md`
- `trainworld/app/src/i18n/context.json`
- `trainworld/app/src/i18n/messages/en.json`
- The `drop` command also takes the key out of these, one line each: `trainworld/app/src/i18n/messages/ar.json`, `trainworld/app/src/i18n/messages/ca.json`, `trainworld/app/src/i18n/messages/de.json`, `trainworld/app/src/i18n/messages/es.json`, `trainworld/app/src/i18n/messages/fr.json`, `trainworld/app/src/i18n/messages/id.json`, `trainworld/app/src/i18n/messages/it.json`, `trainworld/app/src/i18n/messages/ja.json`, `trainworld/app/src/i18n/messages/ko.json`, `trainworld/app/src/i18n/messages/pl.json`, `trainworld/app/src/i18n/messages/pt.json`, `trainworld/app/src/i18n/messages/ru.json`, `trainworld/app/src/i18n/messages/tr.json`, `trainworld/app/src/i18n/messages/zh-Hans.json`, `trainworld/app/src/i18n/messages/zh-TW.json`, `trainworld/app/src/i18n/sources/ar.json`, `trainworld/app/src/i18n/sources/ca.json`, `trainworld/app/src/i18n/sources/de.json`, `trainworld/app/src/i18n/sources/es.json`, `trainworld/app/src/i18n/sources/fr.json`, `trainworld/app/src/i18n/sources/id.json`, `trainworld/app/src/i18n/sources/it.json`, `trainworld/app/src/i18n/sources/ja.json`, `trainworld/app/src/i18n/sources/ko.json`, `trainworld/app/src/i18n/sources/pl.json`, `trainworld/app/src/i18n/sources/pt.json`, `trainworld/app/src/i18n/sources/ru.json`, `trainworld/app/src/i18n/sources/tr.json`, `trainworld/app/src/i18n/sources/zh-Hans.json`, `trainworld/app/src/i18n/sources/zh-TW.json`

## 7. Check

- `npm run check --prefix trainworld/app`.
- One game through `play.mjs` on `artifacts/trainworld/perfbench/saves/sao-paulo-buses-day207.save` (a player's bus network). For a country with one built city there, Lines must be the same number in the city view and the country view, and the bus lines must be in Top lines. By the code, master gives a smaller city count wherever a line stops only on the street. If no country there has just one built city, compare that city's count with its lines on the map.
- One screenshot, of that city view.
- No new test: one short function, and the screenshot shows it.
- Changelog, one fix, area demand: "fixed Lines leaving out bus lines in the city view".

Builder: Sonnet, 30 minutes (the task's estimate; recent landings of this kind record no working time). Goals: none less true. Not asked for: nothing.

VERDICT: simplest

## After the check (this wins over the steps)
1. Not the São Paulo bus save for the game look: it is for counting only and needs hours to settle. Any normal held save with street bus lines; don't wait for the
   last trip figures, the line counts don't need them. Not shown after 2 runs: stop and say what kind of save you need.
2. Run `node trainworld/checks/i18n.mjs` after the key is dropped (it is red on `sideSwitch.ask` on master, T-8405: only new lines count).
3. `cityScope` stays unexported: all its callers are in `CityDetails.tsx`.
4. A line that is only planned but stops at a station already built there still counts, as in the country view today.

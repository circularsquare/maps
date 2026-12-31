# T-8511 plan: help panel buttons and the demand sheet

Written 12-30, ready to build. Picture: `../artifacts/trainworld/review/demand-explainer-final.png` (computer, map with Japan pointed at,
phone), dark in `demand-explainer-b-dark.png`, help row in `help-panel.png`. Mock page: `../artifacts/trainworld/scratch/help-explainer/final.html`.
Read from the code; the game was not run for this version. App and pipeline, one Rust test's output, no change to any trip figure.

Anita 12-30: "wow nice edemand explainer! i liek version b. also i think in the map, the placenames are a bit cluttered. i think we can
drop the country names. and also maybe have it be interactive / mouse over a country to show all its arcs?"
**Version B is her pick**: every type on one distance axis, so they compare at a glance. The cards of version A are dropped.

## What a player sees

**Help panel.** A row of buttons on top (icon and name), then the questions and controls as now. Each closes help and opens its sheet; Esc, X
or a press outside closes the sheet and returns to the game. The row wraps where names are long.

**Demand sheet**, 1080 px on `Modal` like the Modes window, scrolls.
- Head: "Demand", then the Settings row's own Day choice (Average, Weekday, Sat, Sun) on the same setting `dayShown`. It changes the day for the
  whole game, so the sheet always agrees with the city view and the bubbles.
- One row per type, nearest first: School, Errands, Leisure, Medical, Work, Attractions, Airports, Nearby, Nearby abroad, Faraway, Faraway
  abroad, Holidays. Tile, name, one line, distance curve, hour bars (up out, down home), trips a day, share.
- Each curve is scaled to its own peak; the number carries the size. Holidays are a part of the four greens, so they have no share.
- One log axis, 400 m to 18,000 km, with the little landscape over it. Labels go through `format.ts` `distance` (US units too).
- Tags: a curve, its trips in the length band under the pointer (the band and wording of `ui/inspector/TripGraph.tsx`, its `bandTitle` exported);
  an hour bar, `purposeBreakdown.slotTip`. Where there are no amounts (no city open, still calculating, no trips), the bar's tag gives only the
  share, "To destination, 6-10: 70% of the day's trips", never "0 trips": `Timing` takes rows without counts and picks that wording itself.

**Phone.** One column. Day choice under the title, then the city's name, then the landscape and axis once. Each row: tile, name and line with
trips and share at the right, under them the curve (about 70% of the width) and the hour bars. The map is full width and opens on Europe.

**Which city.** The top bar's: `!worldView.value && viewedZone.value ? activeCity.value : null`. With none, "No city open" stands where the
city's name goes; tiles, lines, hour bars and map stay, curves, amounts and shares are left out. While figures are on the way: "Calculating
trips" there instead. `noTrips` (game opened without trips): the same as no city, under the city's name. `marketOff()`: the four greens,
Holidays and the map are left out.

**Saturday and Sunday.** Amounts and shares change by each type's weekend rate (Sat / Sun, a weekday is 1): work .37 / .24, errands 1.39 /
1.05, leisure and attractions 1.54 / 1.67, school .11 / .06, university .30 / .14, medical .30 / .18, airports .92 / 1.11, long trips 1.40 /
1.30. Hour bars change for work, errands, leisure, attractions and long trips; school, medical and airports keep theirs. Curves keep nearly the
same shape. The map's thickness changes with the day too, its colors don't. On a superholiday day the sheet follows `dayShown` as Settings does.

## The map

- **No names and no borders drawn.** World view: pairs of 20,000+ trips a day, plus each country's biggest partner if 300+; about 200 arcs.
- **Pointing at a country's land** shows its arcs at full strength, fades the rest to 9% and its unlinked dots to 20%, with the game's hover tag:
  the name, then "460k trips/day to and from other countries". Leaving the land goes back to the world view.
- **Touch**: a tap picks the country; it stays until a tap on the sea or another country (the tag goes after 3 s as every tag does).
- **Floor for "all its arcs"**: pairs of 300+ trips a day, the biggest 40 at most, and at least a country's 8 biggest (of 20+). The old limit was
  25. Median country 23 arcs, holding 96% of its trips; the lowest 48%. Drawn for the US, China and Germany: 40 thin arcs read well.
- **World / Europe / Asia stay.** At world scale Switzerland is about 15 px wide and Luxembourg 3, hard to point at (a third of that on a phone). Same switch as the day.
- Thickness by trips, color by border multiplier on a log scale 0.2 to 5, --mode-worst to --mode-best. Key under the map.
- **Pointer**: one clear rect over the map with a changing `data-tip`, as `TripGraph.tsx` `.tg-hover`. Position to country by the grid below, or
  the nearest dot within 10 px (16 for a finger), which catches the 6 countries too small for the grid (Bahrain, Luxembourg, Macao...).
  Land of a country the game has no zones in (Sudan, Greenland) gives nothing.

**Left out in every view**: Russia with Ukraine (9.5k a day) and North with South Korea (3.9k). Anita was told; it stands unless she says otherwise.
Their trips are left out of the tag's total too. The one list of left-out pairs is `NO_ARC = ("KP|KR", "RU|UA")` at the top of
`country_arcs.py`; the app has no copy. **Anita is asked about India-Pakistan and Israel-Palestine**: a yes adds `"IN|PK"` or `"IL|PS"` to that line.
After the file is on master, a change shows from the next freeze and sync.

**Other borders closed or mostly closed, as far as I know (not looked up), that would show an arc on hover. Not decided** (trips a day, * = also
in the world view): India-Pakistan 33k*, Israel-Palestine 81k*, Israel-Lebanon 2.9k, Israel-Syria 1.7k, Israel-Saudi Arabia 2.2k,
Armenia-Azerbaijan 1.8k, Armenia-Turkey 3.2k, Algeria-Morocco 1.6k, Belarus-Ukraine 3.3k, Finland-Russia 5.1k, Cambodia-Thailand 53k*,
Afghanistan-Pakistan 23k*, Azerbaijan-Georgia 1.5k, Azerbaijan-Russia 4.4k, Azerbaijan-Iran 38k*, Cyprus-Turkey 14k*, Haiti-Dominican Republic
18k*, Poland-Russia 24k*, Poland-Belarus 22k*, Lithuania-Belarus 25k*, Latvia-Belarus 4.6k, Russia with Estonia 15k, Latvia 8.3k and Lithuania
8.5k, Bhutan-China 118, Bangladesh-Myanmar 2.8k, North Korea with China 2.6k*, Russia 133, Japan 187 and the US 59, Cuba-US 6.4k.
Taiwan, Hong Kong, Macao, Palestine and Kosovo count
as places of their own, as in the rest of the game (DECISIONS.md, T-897).

**File** `app/src/game/country-arcs.json`, fetched when the sheet opens, about 40 KB gzipped: 2,211 pairs `[pair, long trips, commuters, border
multiplier]` 18 KB, a 0.5 degree country grid as runs 8 KB, land outline 14 KB, and each country's dot and totals.
- Written by a new `pipeline/country_arcs.py`, called in `freeze.py` `_freeze` on the freeze's own registry, market rows and outlines, after
  the `GAME` copy loop. That loop records only files it copied, so `_freeze` also writes
  `man["files"]["game/country-arcs.json"] = [st.st_size, st.st_mtime_ns]`, or `freeze.py check` wouldn't track it. Added to `freeze.GAME`, so `run_commit.py sync` brings it to master and it always fits the packs. The grid is Natural
  Earth land (`realms.countries_ne`) of the game's countries with the zones' outlines drawn over it, so disputed land follows the zones.
- **Order**: a landing may not add a `freeze.GAME` file. The code lands first; the file comes with the next freeze and sync. The app fetches it by
  URL as `loadMarketRows` does and leaves the map section out while it is missing (404).
- The drawn figure is `borderTrips`' own sum: long trips x `borderX(a, b)` x `longDay(day)` + 2 x commuters x commute ratio x `workDay(day)`,
  color = multiplier x `borderX(a, b)`. So a sandbox player's Border multipliers show on the map. Export `longDay` and `workDay` from
  `borderMults.ts`. The lie: a sandbox commute set for one named city pair isn't in the arc.

## Where each number comes from (checked in the code)

| Number | Source |
|---|---|
| Trips and curve of the 7 everyday types, Attractions too | `zoneLengths.ts` `wantLengths(city.id)`, `lengthsOf(city.id)?.purposes`, trips a day per length bin for the day shown; University is in School (`shownKey`) |
| Long trips by other place | `zoneLengths.ts` `farTrips(city.place, corridors)`: each place's km, trips, holidays. Add `commutes` and the other place's id to what it returns |
| Work | the everyday bins plus `farTrips` commutes at their distance (the city view's By purpose graph keeps those in Long trips) |
| Abroad or not | `marketRow(a).country !== marketRow(b).country` |
| Nearby or Faraway | new `farawayShare(a, b)` in `marketRule.ts` beside `holidayShare`: the second part of `directed()` over the whole, both ways; 0 under `RULE.near_km` (250). Row trips = (trips - commutes) x share |
| Holidays | `farTrips` `holidays` |
| Share | row / sum of the rows without Holidays |
| Hour bars | `purposeTable.ts` `PURPOSE_DAYS`: `out`, `dayRate`, `dayOut`, plus `ret` and `dayRet`, which `purpose.rs` has and its `write_purpose_table` test must also write. Average = (5 weekdays + Sat + Sun) / 7 as `days.rs` `share`; a null `dayOut` or `dayRet` means the weekday's. School uses School's own row. **The five long trip rows use `out` and `dayOut` for both directions**: `LONGER_ROW.ret` is all zeros, since a long trip's two ways share one set of hours |
| Map | the file above |

**Attractions stays**: the game has its own figure. The old picture's 130k was a guess. By the game's rule Toronto has 162k on a weekday, 190k on the
average day, and all everyday types then add to within 0.1% of the registry. The picture's split among types is still my own working-out from the
freeze's pack, so the built sheet will differ a little. Nothing had to be dropped.

Facts in the lines: school driving counts 2 (`car_mul`), 1 in 5 errands `CENTRAL_SHARE`, leisure 46% to homes, airports 150 km `AIR_REACH_MAX_M`,
long trips from 25 km `RULE.onset_km`. The 150 and 25 km go into the messages as values through `distance`.

## Strings

New: "Nearby", "Faraway", "Nearby abroad", "Faraway abroad", "Time of day", "trips/day", "Trips between countries", "Border multiplier", "Europe",
"Asia", "No city open", "{trips} trips/day to and from other countries", "{dir}, {span}: {share} of the day's trips", and the lines:

| Type | Line |
|---|---|
| School | Driving a kid counts double, because a parent has to come along |
| Errands | Mostly the shops around the corner, but 1 in 5 goes to a big center |
| Leisure | About half visit someone at home, the rest go out for food, fun and parks |
| Medical | Hospitals, clinics, doctors and dentists, mostly around midday |
| Work | Big job centers pull people from far away, and most of them at the same hours |
| Attractions | Museums, zoos, theme parks and temples, with everyone at the same few spots |
| Airports | Big airports pull people from up to {150 km} away |
| Nearby | The next towns over, from {25 km} out |
| Nearby abroad | The next towns over, across a border. Most borders mean fewer trips |
| Faraway | Across the country, mostly to big, dense cities |
| Faraway abroad | Anywhere in the world, more where there are lots of hotels |
| Holidays | The part of all four greens that's for fun, busiest around long holidays |

Reused: the type names, "Modes", "Effective time", "Demand", "Average", "Weekday", "Sat", "Sun", "World", "Trips per day", "Calculating trips",
"To destination", "Return home", the length bands of `tripGraph.*`. A key is shared only where its translator note fits.
Country names: `countryLabel`.

Colors: `purposes.ts` as they are; Nearby #93b93a, Faraway #2f6b3a (today's Long trips), Nearby abroad #63c596, Faraway abroad #0f8f6b.

## Landing 1: the help buttons and the demand sheet (waits for nothing)

One tree, one builder. Help row: Modes (`openModes()`), Demand (`openDemand()`), Effective time (`helpTopic.value = "time"`), each with
`helpOpen.value = false`; `.btn.text` with icons `train`, `people`, `travel`. The sheet: everything above but the map section, which comes with
landing 2. `DemandSheet.tsx` is mounted in `Dock.tsx` beside `ModesSheet`. Tiles and landscape: `SCENE` in
`../artifacts/trainworld/scratch/help-explainer/sheet2.js` (newer than `sheet.js`), layout in `final.html` beside it. `Timing` is exported and reused
for the hour bars. Rows are worked out in `demandSheet.ts` once per city, day and answer. The Day options move out of `SettingsTab.tsx` to one
shared list. Docs: `docs/ui-panels.md` "Help" and a "Demand sheet" paragraph after it, `docs/code-map.md`. Wiki: none, no rule changes. Changelog: one item.
**Check**: typecheck, the Rust tests (they write and hold `purposeTable.ts`), and one game run on the typical save: each row's trips equal the city
view's By purpose graph (Work + the greens together, since commutes to other places move). Screenshots: the sheet, and the help panel at 390 px.

### Production files
- `trainworld/app/src/ui/HelpPanel.tsx#HelpPanel`
- `trainworld/app/src/ui/DemandSheet.tsx` (new)
- `trainworld/app/src/game/demandSheet.ts` (new)
- `trainworld/app/src/ui/Dock.tsx`
- `trainworld/app/src/ui/SettingsTab.tsx`
- `trainworld/app/src/ui/inspector/PurposeBreakdown.tsx#Timing`
- `trainworld/app/src/ui/inspector/TripGraph.tsx#bandTitle`
- `trainworld/app/src/ui/style.css`
- `trainworld/app/src/ui/style-screens.css`
- `trainworld/app/src/map/icons.tsx`
- `trainworld/app/src/game/zoneLengths.ts#farTrips`
- `trainworld/app/src/game/tripLengths.ts#FarTrips`
- `trainworld/app/src/game/marketRule.ts#farawayShare`
- `trainworld/app/src/game/purposeTable.ts`
- `trainworld/sim/src/demand/purpose.rs`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/docs/ui-panels.md`
- `trainworld/docs/code-map.md`

## Landing 2: the map

After landing 1. The section is left out of the sheet while `country-arcs.json` is missing, so it appears by itself after the next freeze and sync.
Docs: `docs/world-run.md` (the `freeze.GAME` list), `docs/ui-panels.md`, `docs/code-map.md`. Wiki: none. Changelog: one item, once the file is on master.

**Before it starts** (the orchestrator):
- **Master's result of `node trainworld/checks/t1148-market-rule.mjs`: to run before this landing starts.** Write it here.
- One line on master in `tools/worker_allowlist.py` `PIPELINE_READS`: `"country_arcs.py": ("--tree",),`. Smaller than a test file, and within that
  list's rule: the form writes one file inside the worker's own tree. The builder can't add it, since its commands are judged by master's copy.

**The data file while building**: `venv/Scripts/python.exe trainworld/pipeline/country_arcs.py --tree` reads the newest complete freeze and writes
the tree's own `app/src/game/country-arcs.json`. Before the report, `node trainworld/checks/agent-tree.mjs delete <tree>
trainworld/app/src/game/country-arcs.json` removes it: a landing with it is refused.
**Check**: typecheck, one screenshot with Japan pointed at, and `t1148-market-rule.mjs`, which already works out Norway's `countrySums` and now also
compares Norway's pairs in the file with `borderTrips` (within 1%; skipped while the file is missing). Run it before the file is removed.

### Files of landing 2
- `trainworld/pipeline/country_arcs.py` (new)
- `trainworld/pipeline/freeze.py#GAME#_freeze`
- `trainworld/app/src/ui/CountryArcs.tsx` (new)
- `trainworld/app/src/ui/DemandSheet.tsx`
- `trainworld/app/src/ui/style-screens.css`
- `trainworld/app/src/game/borderMults.ts#longDay#workDay`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/checks/t1148-market-rule.mjs`
- `trainworld/docs/world-run.md`
- `trainworld/docs/ui-panels.md`
- `trainworld/docs/code-map.md`

**Launching**: `tools/tasks.py` takes one "Production files" heading per plan, so only landing 1's list has it. When landing 1 is in, rename its
heading and give landing 2's list the name.

## Stop and report
- A figure in the sheet differs from the city view's for the same city and day.
- Norway's pairs in the file differ from the country view by more than 1%: my script and the game's rule were never compared directly.
- Lines need more than three rows of text in German or French.
- Any country whose own survey makes a line untrue (leisure, errands and medical amounts differ by country).

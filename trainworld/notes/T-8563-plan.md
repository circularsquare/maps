# T-8563 plan: one country's holiday visitors, by region
Designer, 2027-01-01. Build after 0.6. **Anita, 2027-01-01: "A looks ok", plus a line on why regions differ.** Revised after `notes/T-8563-check.md`: the game works out visitors and shares itself. Pictures in `artifacts/trainworld/review/`, drawn before that line and the lower map, and with other words in the key ("Share of visitors"): `regions-japan-a.png` (**the one to ship**), `regions-second-country.png` (Italy, with a hover), `regions-phone.png` (375 px, after a tap). Page and scripts: `artifacts/trainworld/scratch/t8563/` (`page.js` draws, `visitors.py` works the figures, `towns.py` the dots).
## The simplest model
A fourth button on the map of trips between countries, named after a country. It shows that country's regions, colored by **the share of their visitors who are on holiday**, with a dot per hotel town sized by **hotel rooms**. The color says which regions people visit for fun, the dots say why: that is where the hotels are. No arcs, no neighbors' land, no names on the map.
## What the old number meant
Visitors from the rest of the country, divided by what the same region would get without its hotels and listed visitor counts. Foreign visitors have a number of their own. It covers trips of 25 km and more from other regions, never local trips, and hotels move trips between regions without adding any (M173-M178). On an average day:

| Region | Multiple | Domestic visitors a day, without and with hotels | Trips gained (two a visitor) | Foreign visitors | On holiday, all visitors |
|---|---|---|---|---|---|
| Okinawa | 9.1 | 1.1k, 10.4k | 18.5k | 5.6k | 90% |
| Shimane | 1.8 | 13.7k, 25.2k | 22.9k | 0.5k | 59% |
| Nagano | 1.4 | 55.0k, 77.0k | 44.0k | 0.4k | 46% |

So 9 gains fewer trips than 1.4: Okinawa is far from everyone, so it starts from almost nothing. It gets 11 visitors a day per 1,000 residents, second fewest in Japan. Anita was right that 9 misleads.
## The quantity: share of visitors on holiday
It is the game's own holiday label (M180, the Demand window's Holidays row), counts domestic and foreign visitors, and cannot be read as "nine times the trips". The other counts mostly show how many people live nearby: by visitors a day Tokyo wins, by visitors per resident Shiga does, being next door to Kyoto.
- The lowest a region can have is 25%, since the game calls a quarter of ordinary domestic long trips holidays (40% from abroad). That is a game assumption, the same in every country. **Income: left out.** It changes how many trips a region's people make, not where visitors go (only China's also draws visitors, M156).
- **Dots**: OpenStreetMap hotel rooms, gaps estimated (`data/built/hotels/rooms.json.gz`), gathered within 20 km; the country's 40 biggest of 1,000 rooms or more. Kyoto has 24k, fourth in Japan. A dot whose middle is within 0.8 of a bigger dot's radius is left out. A well-known town can have a big dot in a pale region: its region has no more hotels than usual for its people (Florence).
## The line for players, and what is flat
"Most long trips go to nearby places with many people. Regions with many hotels per resident get extra holiday visitors." Settled by the orchestrator, and true to the code: only rooms beyond the country's usual number per resident count (`holiday_places.py` `over`).
- True of 84% of the domestic long trips between regions, those under 250 km (Japan 82%): a region draws by its people times income, nearer ones first. The rest, farther, lean to dense cities too (M154; in China also to richer places, M156). The one thing that favors a region besides is visitors: hotel rooms beyond the usual number for its people, and listed counts for some resorts (M173-M178). That is 4% of domestic visitors (Japan 11%, US 8%, Italy 7%), and 89% in Okinawa.
- **Not flat per person:** domestic visitors a day per 1,000 residents run from 7 (Okinawa) to 71 (Shiga), by how many people live nearby. So the line says "nearby", never "the same everywhere". It leaves out jobs: they only share out visitors inside a region (M150). Trips inside a region were not measured. **Place:** country view only, under the title and above the map, 12 px muted. One line on a computer, about three on a phone. The window stops 60 px short of the screen and scrolls inside. On a computer the map takes the World view's height (`TALLEST_WIDE`, about 480 px, where the picture has 560), so the section is about 600 px. On a phone the map is at most 1.12 of its width, the section about 520 px. Worked out, not measured: the builder's screenshots check both.
## How it works
- 114 of 145 have two regions or more, and all 114 have figures. In 11 the regions are within 5 points (Belarus, Afghanistan), so the map is nearly one color, which is true. Three have no town of 1,000 rooms (Lesotho, North Korea, US Virgin Islands): no dots. The 31 with one region get no fourth button.
- The button names the pinned country, else that of the city in view; neither, no button. So any country is reached by clicking it on the world map. The view keeps its country when Esc unpins it (`unpinCountry`). A long name is cut with an ellipsis at the box's width.
- Hover or tap a region: outline and tag (pictured). Visitors follow the Day setting (`longDay`), the share does not. **Dots take no pointer and have no tag in this version**, so a tap on a dot picks the region under it. Off all land, the nearest region center within `REACH` (`REACH_TOUCH` for a finger) is picked, for small islands; else the tag closes.
- **Loading:** the section keeps the map's height, with the reused muted "Loading…", until every realm of the country has its outlines (India 6, China 7, US 4, most 1). Then all regions are drawn at once in the plain land color (`.ds-coast`) with the dots, and take their colors together when the figures are in. A region without an outline is left out; with none at all, the button goes back to World.
- **Colors**, light then dark, from the pictures, as variables beside `--arc-mid`: 25% `#f5ebcb`, `#4a4231`; 40% `#efcb52`, `#8f752a`; 60% `#cf8f0e`, `#dcae2b`; 90% `#7d4406`, `#ffeba0`; mixed in between (`colour` in `page.js`). Dots `#6b5d56`, `#d9cec7` at 62%. Borders between regions and around dots are `var(--bg)`.
- Far regions get a box in the emptiest corner: main land over 300 km from the rest, and the rest then drawn 1.2 times bigger or more. Worked out in `CountryRegions.tsx` from the loaded outlines, once per country, with the map's own `frameOf`: each region's largest ring, at most about 60 of its points as unit vectors (so Russia's far side of the 180th meridian is near), joined when two points are under 300 km apart. Pairs already joined are skipped, then pairs whose boxes are over 300 km apart, before any points are compared. At most 28,000 box checks for the US, 16,000 for Russia and 305,000 for India, and points only for near pairs not yet joined, so milliseconds (from the counts, not measured). `scratch/t8563/insets.py` has the same rule. By that rule: Chile, Colombia, Spain, France, Japan, Malaysia, Netherlands, Oman, Portugal, Russia, US. An island partly outside the view is not drawn. Only Japan and Italy are drawn so far: look at the US, France and Russia while building. What the lie is: the weekend lean to touristy places (M51) doesn't change these figures. A sandbox's own border multipliers do.
## Texts, all of them
| Text | Where | |
|---|---|---|
| Holiday visitors | title, in place of Trips between countries | new |
| The line above | under the title | new |
| On holiday | color key, then 25% 40% 60% 90%; and the tag | new |
| Hotel rooms | dot key, then 5k 25k 200k; and the tag | new |
| Visitors per day | tag, under the region's name | new |
| Loading… | while the outlines load | reused |
| World, Europe, Asia, the country's and region's names | buttons, tag | reused |
## Data and code
- **Visitors and share: in the game.** New `countryVisitors(code)` in `marketRule.ts`, beside `countrySums` and built like it: each region of the country against all 4,950 rows, in 12 ms slices, kept until the country or `borderRatios` changes. The Demand window already loads the rows. Visitors to a place from another are `placeTrips` times that direction's part (`ab / (ab + ba)`); the holiday ones are that times its holiday part. Both parts are already inside `holidayShare`: take its `way` out as a helper the two share, with the hotel draw worked out once per region, so the rule stays written once. **Time:** India 781 regions (3.9 million pairs), China 716, US 237, Japan about 41. `countrySums` does the same loop for India in "a few hundred ms in all" (its comment, and T-8511's check). Expect up to twice that here, since pairs at home and the hotel draw come on top, and a third of India's time for the US. Nothing freezes meanwhile, and a phone takes several times longer with the map already drawn. An estimate: the builder times India once.
- **In the file:** new key `regions` in `country-arcs.json`, per country: hotel rooms by region and hotel towns. About 95 KB, 40 KB gzipped (estimated; 140 and 54 with the visitors), and up to 45 s more per freeze. `write` takes the path of `rooms.json.gz`, which `freeze.py` passes from its `root`; without that file there is no key, and no fourth button. Outlines: `packs/outlines/<realm>.json` (Japan 245 KB, Italy 177 KB before gzip), already loaded for shown realms, else `ensureRealmOutlines`.
- Reused from `CountryArcs.tsx`: the projection and `frameOf` (given a box), the key, the tag, `picked`, the buttons. Hit test: `inOutline`. The region drawing goes in its own file.
## Production files
- `trainworld/pipeline/country_arcs.py#table#write`
- `trainworld/pipeline/freeze.py` (the call of `country_arcs.write`)
- `trainworld/pipeline/test_freeze_carry.py` (a root with no hotel file)
- `trainworld/app/src/game/countryArcs.ts#Table#open`
- `trainworld/app/src/game/marketRule.ts#holidayShare#countryVisitors` (the second is new)
- `trainworld/app/src/ui/CountryArcs.tsx#CountryArcs#frameOf`
- `trainworld/app/src/ui/CountryRegions.tsx` (new)
- `trainworld/app/src/ui/style.css`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/checks/t1148-market-rule.mjs`
- `trainworld/docs/ui-panels.md`
- `trainworld/docs/code-map.md`
- `trainworld/docs/world-run.md`
## Done and estimate
Done command: `node trainworld/checks/t1148-market-rule.mjs`, with one new case: over all of Japan's regions, the domestic visitors of `countryVisitors` add up to `placeTrips` over every pair, and the holiday ones to `placeTrips` times `holidayShare`. Once, outside the check: Okinawa, Nagano and Tokyo against the separate `scratch/t8563/visitors.json`. Then the typecheck and one screenshot each of Japan, the US, and a phone in dark colors. For the orchestrator: run `country_arcs.py --tree` for the builder's tree (the copy is deleted before landing, as for T-8511); the button appears after the next freeze; the other languages follow through `checks/l10n.mjs` once Anita has settled the English. Estimate: 3 to 4 hours for one builder. T-8511's pinning a country on this map (229 lines) took 3 hours.

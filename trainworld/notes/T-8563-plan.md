# T-8563 plan: one country's holiday visitors, by region

Designer, 2027-01-01. Build after 0.6. Pictures in `artifacts/trainworld/review/`: `regions-japan-a.png` (**the one to ship**), `regions-japan-b.png` (the other way), `regions-second-country.png` (Italy, with a hover), `regions-phone.png` (375 px, after a tap). Page and scripts: `artifacts/trainworld/scratch/t8563/` (`page.js` draws, `visitors.py` works the figures, `towns.py` the dots).
## The simplest model
A fourth button on the map of trips between countries, named after a country. It shows that country's regions, colored by **the share of their visitors who are on holiday**, with a dot per hotel town sized by **hotel rooms**. The color says which regions people visit for fun, the dots say why: that is where the hotels are. No arcs, no neighbors' land, no names on the map.
## What the old number meant
Visitors from the rest of the country, divided by what the same region would get from its residents and jobs alone. Foreign visitors have a number of their own. It covers trips of 25 km and more from other regions, never local trips, and hotels move trips between regions without adding any (M173-M178). On an average day:

| Region | Multiple | Domestic visitors a day, without and with hotels | Trips gained (two a visitor) | Foreign visitors | On holiday, all visitors |
|---|---|---|---|---|---|
| Okinawa | 9.1 | 1.1k, 10.4k | 18.5k | 5.6k | 90% |
| Shimane | 1.8 | 13.7k, 25.2k | 22.9k | 0.5k | 59% |
| Nagano | 1.4 | 55.0k, 77.0k | 44.0k | 0.4k | 46% |

So 9 gains fewer trips than 1.4: Okinawa is far from everyone, so it starts from almost nothing. It gets 11 visitors a day per 1,000 residents, second fewest in Japan. Anita was right that 9 misleads.
## The quantity: share of visitors on holiday
It is the game's own holiday label (M180, the Demand window's Holidays row), counts domestic and foreign visitors, and cannot be read as "nine times the trips". The other counts mostly show how many people live nearby: by visitors a day Tokyo wins, by visitors per resident Shiga does, being next door to Kyoto.
- The lowest a region can have is 25%, since the game calls a quarter of ordinary domestic long trips holidays (40% from abroad). That is a game assumption, the same in every country.
- Version B shows visitors a day as circles with the holiday part inside. True too, but it mostly shows population, and Kyoto is missing.
- **Dots**: OpenStreetMap hotel rooms, gaps estimated (`data/built/hotels/rooms.json.gz`), gathered within 20 km; the country's 40 biggest of 1,000 rooms or more. Kyoto has 24k, fourth in Japan. A dot whose middle is within 0.8 of a bigger dot's radius is left out. A well-known town can have a big dot in a pale region: its region has no more hotels than usual for its people (Florence).
- **Income: left out.** It changes how many trips a region's people make, not where visitors go (only China's also draws visitors, M156).
## Countries
114 of 145 have two regions or more, and all 114 have figures. In 11 the regions are within 5 points (Belarus, Afghanistan), so the map is nearly one color, which is true. Three have no town of 1,000 rooms (Lesotho, North Korea, US Virgin Islands): no dots. The 31 with one region get no fourth button.
## How it works
- The button names the pinned country, else that of the city in view; neither, no button. So any country is reached by clicking it on the world map. A long name is cut with an ellipsis at the box's width.
- Hover or tap a region: outline and tag (pictured). On a dot: its rooms. Visitors follow the Day setting (`longDay`), the share does not.
- Far regions get a box in the emptiest corner: main land over 300 km from the rest, and the rest then drawn 1.2 times bigger or more. By that rule: Chile, Colombia, Spain, France, Japan, Malaysia, Netherlands, Oman, Portugal, Russia, US. An island partly outside the view is not drawn. Only Japan and Italy are drawn so far: look at the US, France and Russia while building.
- What the lie is: a player's own border multipliers and the weekend lean to touristy places (M51) don't change these figures.
## Texts, all of them
| Text | Where | |
|---|---|---|
| Holiday visitors | title, in place of Trips between countries | new |
| Share of all visitors | color key, then 25% 40% 60% 90% | new |
| Hotel rooms | dot key, then 5k 25k 200k; and the tag | new |
| On holiday | tag, under the region's name and Visitors per day (new too) | new |
| {rooms} hotel rooms | tag on a dot (not pictured) | new |
| World, Europe, Asia, the country's and region's names | buttons, tag | reused |
B alone adds "Visitors to each region".
## Data and code
- New key `regions` in `country-arcs.json`: per country its regions (visitors, share, rooms), towns and far groups. 140 KB, **54 KB gzipped**, on top of 45 KB; the window downloads that file already. Adds about 45 s to a freeze. Worked out like `visitors.py`, which matches `placeTrips` and `holidayShare` on every pair inside Japan, and on the foreign totals of Okinawa, Tokyo, Bolzano and Milan. A build whose file lacks the key shows no fourth button.
- Outlines: `packs/outlines/<realm>.json` (Japan 245 KB, Italy 177 KB before gzip), already loaded for shown realms, else `ensureRealmOutlines`.
- Reused from `CountryArcs.tsx`: the projection and `frameOf` (given a box), the key, the tag, `picked`, the buttons. Hit test: `inOutline`. The region drawing goes in its own file.
## Production files
- `trainworld/pipeline/country_arcs.py#table#write`
- `trainworld/pipeline/test_freeze_carry.py` (a root with no hotel file)
- `trainworld/app/src/game/countryArcs.ts#Table#open`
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
Done command: `node trainworld/checks/t1148-market-rule.mjs`, with Okinawa's and Nagano's share and visitors held to `holidayShare` and `placeTrips`; then the typecheck and one screenshot each of Japan, the US and a phone.
Estimate: 3 to 4 hours for one builder. T-8511's pinning a country on this map (229 lines) took 3 hours from launch to landing.

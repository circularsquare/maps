# T-8634 plan: famous nature draws visitors where people really go

Planner, 2027-01-01, read only. Evidence: `T-8634-research.md`. Scripts and tables: `artifacts/trainworld/scratch/t8634/`
(`world6.py` the world test, `top.txt` all 781 places). Comes after T-7201 (same files).

## Say first
- **Different from what Anita asked.** Her idea was to spread visits over nearby tourist sites. This spreads them over the area's **hotels**, and from there to the nearest natural sight. Listed sights nearby don't work: 301 of the 781 places (39%) have none within 25 km, and Table Mountain's visitors would go to Cape Town's castle and a hospital.
- **Her limit on sights per area (12-18: at most 21 visits for each person within 25 km) will not apply to famous nature.** It can't: 2,412 people live near the Grand Canyon, so the limit gives it 51,000 visits, under the floor. This has to be told to her.
- **Uluru and the Serengeti stay empty.** No zone is within 1,000 km of either. Uluru gets its visitors when Australia's interior has a zone.
- No goal in GOALS.md becomes less true (3: attractions count as places people travel to).

## Settled by world data, 01-01 (this section wins)
Anita left the design to world data and wants to be told what it is ("do research and think of the best way ot handle this urself, and make sure im made aware"). The rule below is taken, with these changes:
1. **Visits kept at hotels stand at the 2 km with the most weighted rooms** (rooms times nearness, the weight the sharing already uses), not the most rooms. Hallasan must not land in Jeju City only because the city is big. If it still does, it stays; no second rule.
2. **Kathmandu Valley and Kashmir Valley join `LEFT_OUT`** (regions people live in). What is near them (Dal Lake, say) then forms its own group.
3. **The biggest estimates are looked up before the file lands.** Every uncounted place over 1M with under 2,000 rooms, and the 20 biggest uncounted, are checked on the web; a published count goes into `FIGURES` with its year and source, in its existing form but without the spared-the-limit flag unless the code needs it. Without a published count the estimate stays. Remote Himalayan peaks that stay too high are a known limit, told to Anita.
4. **Fuji-Hakone-Izu National Park** (0.41M at hotels, its point over 25 km from Fuji): the worker says in the report whether it counts Fuji twice. If so it is left out by hand.
5. **From the plan check** (T-8634-check.md), all taken:
   - `pack_cells()` reads the packs' `jobs` too, and builds its cache again when that has none, or when a pack or the registry is newer than it (today it keeps its first answer forever: T-7201's builder found it still on 12-18's packs, about 110 OSM places short).
   - `FIGURES` rows keep three parts: count, year, `False`.
   - `ICONS["nature"]` gains the new classes (valley, glacier, fjord, bay, inselberg, monolith, and any other class this rule brings), so no sight here gets the "other" icon.
   - Three behaviors of world6.py are part of the rule: waterfalls, caves and hot springs with 20 or more editions can take visitors for a sight nearby (Yosemite Falls, Shiraito Falls); national parks and protected areas can't, since their point is in the wild; towns, ports and buildings are never famous nature (Q486972, Q44782, Q811979).
   - `nature.json` is keyed on its query, like the script's other caches.
   - "Done when" by step. Step 1 (code): the unit tests, py_compile and ruff. Step 2 (data): the `--report` run, the look-ups in 3, no row changed outside the famous groups, the look at Fuji and Ha Long.
6. **The build now is step 1, the code only.** T-7201's step 1 is on master (1af347bd0). Steps 2 and 3 come later: no write to attractions.json, the changelog or trainworld/data, and docs say the shipped list is from before the rule, as T-7201 did.
7. **Leave every User-Agent line alone** (`UA` in attractions_json.py and its like in attractions_osm.py): T-8631 changes them at the same time. A new request uses the script's own `UA`.
8. The new Wikidata query may be sent once or twice to see that it answers (about 6,300 items); keep the answer in your scratch folder. If your run can't reach the network, say so and world data sends it.
The limit on sights per area (M35) is Anita's from 12-18. Famous nature being spared it is told to her before the data step, which waits for her yes to the 4.0 GB file anyway; if she objects, the data step waits.

## The rule
**A famous natural sight's yearly visitors are shared among the hotels within 25 km, nearer hotels taking more. Each hotel's share goes to the natural sight nearest to it that has people living or working by it, or stays at the area's main hotel town when there is none.**

The details that make it run:
- **Famous**: 20 or more Wikipedia editions, and a mountain, lake, national park, canyon, valley, glacier, fjord, beach or rock. A bay only if it is a World Heritage Site. Islands, ranges, deserts and forests are out: hotels already stand for them.
- **One visit, not several**: the most read sight comes first, and everything natural within 25 km belongs to it. A mountain in a park in a heritage site is one visit.
- **The total**: the largest published count in the group (at most 25M). Without one, the estimate attractions already use (M31 to M34: local outings and the country's tourists, by page views), at most 2,000 visits for each hotel room above the area's usual number.
- **A sight takes visitors only with 100 or more people and jobs within 2 km.** Without this the Grand Canyon's visitors land at Phantom Ranch on the canyon floor and Fuji's on the summit.
- **On top**: existing sights keep their visits. A listed sight that is given a share keeps the larger of the two figures. M36's 100,000 floor applies last.

One hotel town gives a point, several give a spread, so nobody decides place by place.

**Why nothing simpler.** One point for each sight (at the nearest sight or town) is simpler and would differ at only 22 places, but Fuji is one of them and is what she asked about. The park's own point fails: it is in the wilderness. A size limit (point when small) needs areas that Wikidata gives in mixed units, and still doesn't say where people go. OpenStreetMap viewpoints and piers would need every extract downloaded and read again. Leaving it to hotels brings people to the town and never to the sight.

Track rule rows: 0 added, 0 removed. Demand rule rows: 1 added (M31a or the next free number), M35 and M36 reworded.

## The test places (millions a year)
| Place | Rule | Where | Real |
|---|---|---|---|
| Ha Long Bay | 2.27 | Bai Chay's hotels, by the wharf | 3.1 to 3.4 |
| Uluru | none (0.27 once a zone exists) | no zone; would be Yulara's hotels | 0.25 |
| Fuji | 1.57 new, with today's sights 4.45 | Yamanaka 0.75, Kawaguchi 0.71, Sai 0.11, Shiraito Falls 0.12 (stays at its own 0.34) | 22.5 visits on the north side, 3.6 at the 5th station |
| Grand Canyon | 5.52, counted | Grand Canyon Village, South Rim | 4.4 to 4.9, 90% South Rim |
| Yosemite | 4.12, counted | Yosemite Falls, in the Valley | 4.3 to 4.4, 70% see the Valley |
| Table Mountain | 2.84 | the mountain, by the city | 2.8 for the whole park, cableway 0.98 |
| Matterhorn | 1.07 | Gornergrat | 0.90 on one cable car, Gornergrat not found |
| Zhangjiajie | 5.94 | Wulingyuan's hotels, by the gate | about 7 (4.04 in 7 months) |
| Jiuzhaigou | 5.07 | the hotels by the gate | about 4.9 to October 2024 |
| Banff | 4.56, counted | Banff town | 4.2 to 4.5 |
| Lake Louise | 0.51 | the lake | over 10,000 a day in season |
| Hallasan (Jeju) | 1.56 | **Jeju City's hotels** | about 1, on the mountain |
| Bled | 0.11, and the castle's 0.41 | Lake Bled, as part of Triglav | 0.48 arrivals |
| Lake District | 0.28 | Windermere | 18.1 for the region |
| Phi Phi, Serengeti | none | islands are left to hotels; no zone | 1.7; 0.5 |

Second-best, **giving the visits to listed sights nearby by size**: Fuji's go to Fuji-Q, two temples, a waterfall and two caves, Zhangjiajie's all to Huanglong Cave, and the Grand Canyon, Yosemite, Jiuzhaigou and Ha Long get nothing. Rejected.

## The world
- **781 places draw visitors** (56 with a published count, 725 from page views), at 806 points. 552 send some or all to their hotels, and 22 are split over two or more points that pass the floor.
- **World total 18,815M to about 19,298M: 483M more, 2.6%.**
- **By country, millions added**: United States 84, China 69, India 22, Indonesia 19, Japan 15, Canada 13, Russia 12, France 11, Britain 10, Spain 10, Germany 9, Poland 9, Nepal 9, Austria 8, Italy 8. Nepal moves most for its size (42 today).
- **The 30 biggest** (c = counted): Great Smoky Mountains 14.2c, West Lake 10.6, Dian Lake 9.1c, Mount Tai 6.7, Zhangjiajie 5.9, Grand Canyon 5.5c, Jiuzhaigou 5.1, Mount Lu 4.9, Banff 4.6c, Jade Dragon Snow Mountain 4.3, Yellowstone 4.3c, Yosemite 4.1c, Mount Qingcheng 4.0, Zion 3.6c, Mount Sanqing 3.6, Purple Mountain 3.5, Grand Teton 3.5c, Rocky Mountain 3.3c, Erhai Lake 3.2, Tianmen Mountain 3.2, Glacier 3.1c, Lake Tai 3.0, Table Mountain 2.8, Cuyahoga Valley 2.8c, Acadia 2.7c, Kanas Lake 2.5, Kashmir Valley 2.4, Lugu Lake 2.3, Crescent Lake 2.3, Sugarloaf Mountain 2.3.
- **How good the estimates are**, on the 56 counted places: before the room limit the middle one is 0.93 of its count and 68% are within 3 times. With the limit it is about 0.43 and 52%, because American parks are visited by car and tent. Outside the US the middle is 0.81. The limit stays because without it Cho Oyu gets 5.2M and Mount Kailash 5.6M. 2,000 a room was picked over 1,000 on these counts (0.81 against 0.51 outside the US).

## Where it goes wrong
- **Remote Chinese and Himalayan peaks are still high**: Mount Kailash 1.8M, Cho Oyu 1.2M (China's estimates count 5 times, M34).
- **Visitors sit at the hotels in 552 places.** Trips under 500 m are not counted, so part of the visits make no trip: about 39% start within 500 m at Banff, 26% at the Grand Canyon, 2 to 3% at Ha Long and Jiuzhaigou. A rail line from Williams to the South Rim still gains its visitors.
- **Wrong spot**: Jade Dragon's visitors at Tiger Leaping Gorge, Hallasan's in Jeju City. Kathmandu and Kashmir "valleys" are really regions.
- **Too low**: Fuji, Lake Louise, Bled, the Lake District.
- Mount Arafat is left out by hand: its pilgrims are in the mosques' counts.
- Page views in the test are stand-ins from the number of editions (typical error 2.7 times) for all but 6 places. The real run reads real ones, so every uncounted figure will move.

## What changes
**One function, `famous_nature`, in `trainworld/pipeline/attractions_json.py`**, called by `build` after `area_limit`; it returns rows in the file's existing form. New cached answer `nature.json` beside `wikidata.json`, from one query (natural classes, 20 or more editions: about 6,300 items).
- `fetch_nature` asks it. `sitelinks`, `pageviews`, `figure`, `budget` and `people_within` are used as they are. `budget` runs a second time on copies of the list with nature added, and only nature's figures are kept, so no other sight moves.
- Rooms come from `hotel_rooms.OUT`, and people and jobs near a spot from the packs' cells, as T-7201 reads them (`pack_cells`). Only hotels within 2 km of a zone's homes or jobs count.
- A hotel's weight is its rooms times (1 minus its distance to the sight over 25 km), at least 2%.
- Visits kept at hotels stand at the 2 km with the most weighted rooms, under the sight's own name, item number and nature icon.
- `LEFT_OUT` gains Mount Arafat, Kathmandu Valley and Kashmir Valley. `report` prints places by total, where each goes, sums by country, and the estimate against counts.
- T-7201's canyon class stays for small canyons. A canyon already in a famous group gets no second row.

Nothing in the app or the simulation changes.

## Readers
`attractions.json` keeps its format, so none changes: app/src/game/attractions.ts:57 (then attractionMarks.ts, demand.worker.ts, demandAttractions.ts, achievements.ts); sim/src/demand/pack.rs:504 (then the market's touristiness); sim/src/bin/calib.rs:89, demand_mem.rs:105, trip_bands.rs:378; checks/lib.mjs:328; pipeline/longtrip_fit.py:209.
`rooms.json.gz` has one reader today, pipeline/holiday_places.py:46; this adds a second through the same constant. Owner of both files' writing: unchanged.
Effects through readers, not measured: more weekend long trips to these places (touristiness, M181), and "100 attractions" can be reached with nature.

## Deletes
- The old rows of 14 sights that now come from this rule (24.6M, such as West Lake, Mount Tai and Jiuzhaigou). Jiuzhaigou goes from 0.30M to 5.07M.
- No code is replaced: `SCENIC` still serves smaller scenic places.

Edit time: none. Derived state: none.

## What the player will see
Ha Long Bay, the Grand Canyon, Yosemite, Banff, Table Mountain and about 750 other famous natural sights show as attractions and draw trips. Around Fuji the lakes do, with no mark on the mountain. Many marks stand in the hotel town people visit from, with the sight's name: "Grand Canyon" is at Grand Canyon Village. Lines there gain riders, mostly from hotels. No new text, button or setting.

**Not asked for**: the mark standing in the town, and Jiuzhaigou's jump.

## Steps and time
1. **Code, one landing, about 75 minutes for one worker** (Opus: joins where a wrong answer looks fine). T-7070 was 243 lines and T-7064 52; this is about 150. Starts after T-7201's step 1 has landed.
2. **Data: shares T-7201's step 2.** It adds one small query and about 5,000 more articles to the same single pass of the 4.0 GB page view file (Anita's yes to that download is already needed there). About 5 to 10 minutes more, no other download, 1 core. Waiting would mean streaming it twice.
3. **Land the file with docs and the changelog item**, about 20 minutes.

## Done when
- `venv/Scripts/python.exe trainworld/pipeline/attractions_json.py --report --out <scratch>` gives Ha Long, Yosemite, the Grand Canyon (South Rim) and two or more Fuji lakes over 100,000, and nothing on Fuji's summit.
- No row outside the famous groups differs from the same run without the rule.
- The worker reads the 50 biggest and everything over 1M with under 2,000 rooms.
- `trainworld/pipeline/test_attractions.py` gains one test on made-up places: one hotel town gives one point, two lakes split, a mountain in a park counts once, an empty summit gets nothing, a listed sight keeps its larger figure. It cites `data-register.md` "Which places are attractions".
- One look at Fuji and Ha Long on the map.

## Production files
- `trainworld/pipeline/attractions_json.py#fetch_nature#famous_nature#build#report#LEFT_OUT` (first two new)
- `trainworld/pipeline/attractions_osm.py#pack_cells`
- `trainworld/pipeline/test_attractions.py`
- `trainworld/docs/demand-rules.md` (M35, M36, one new row), `trainworld/docs/data-register.md` ("Which places are attractions"), `trainworld/wiki/who-travels.md` ("Attractions")

VERDICT: simplest that spreads Fuji. One point for each sight is simpler, and differs at 22 places.

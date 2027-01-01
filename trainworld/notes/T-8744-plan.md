# T-8744 plan: a real line keeps its stations past the region's border

Written 2027-01-01 against master 006644502 and the trees ringway (T-8653) and regionsmap (T-8563). Counted from the 61 published saves (`data/packs/real`; the 0.6 page has the same stations, lines and track, `same.py`), the kept plans and map extracts they were built from (`artifacts/trainworld/scratch/real63/out`), and the timetables. No build and no game run.
Scripts and lists: `artifacts/trainworld/scratch/realstations/` (`count.py` > `count.txt`, `count.json`; `zones.py` > `zones.txt`; `tracks.py` > `tracks.txt`; `guess.py`, `bus2.py`, `tor.py`, `cor2.py`, `ends.py`, `blank.py`).

**Anita's yes, 01-01 18:24**: lines run on to their real end when at least half their stations are inside. "thats not really a bug thats kinda just how we desigend it. but yeah sure we can make this change." So this is **a change of design, not a bug**: the docs, the landing note and the changelog say what real lines do now, never that something was broken.
`T-8744-check.md` (pass with fixes) is worked in below.

## How it is today
- **Who drops them: the pipeline, on purpose.** `realnet.py` keeps the stations inside the region's outline plus 0.01 degree, about 1 km (`boundary`, then `keep` in `load_gtfs`, `load_osm` and `load_trips_csv`). The save never holds the others, and the game hides nothing.
- **Bradford, Braeside and Ravinia Park** are in that 1 km rim: they are the only stations of the two networks outside the outline.
- **The track does not run on, in Chicago or Toronto.** This differs from the task's text. Each line ends at its last kept station: UP-N at Ravinia Park, Barrie at Bradford, Kitchener at Acton. The nearest missing station is 0.8 km from any built track, most are 5 to 80 km away. What goes on past there on the map is presumably the real world rail layer (not checked in the game).
  So of the task's goal, "or stops at the border" already holds there. What players ask for is the other half.
- **How many:** 47 of 61 networks have lines cut at the border: 234 of 1,642 routes, about 1,870 stations (a station mapped as two stops counts twice, and very rare trains are in it). Chicago 35, Toronto 7 (3 of them with 2 trains a day). No station lies beyond the rim in any save. Nothing is cut in 14: Taiwan, Shenzhen, Hong Kong, Xi'an, Singapore, Mexico City, Istanbul, Shenyang, Sapporo, Kunming, Dubai, Riyadh, Tashkent, Montreal.
- **A side effect of that design: a line that leaves the region and comes back skips the stations between, and there its track does run past them.** About 35 stations within 150 m of built track, in ten networks:
  Cairo 6 (New Heliopolis, Badr, Capital Airport ...), Brussels 6 (Leuven, Herent, Tienen ...), London 5 (Billericay, Aldershot, Maidstone West ...), Fukuoka 4 (Tosu, Tashiro ...), Sendai 3, Changsha 3, Moscow 2, Chongqing 2, Suzhou 2, Rome 2 (Aprilia, Campo di Carne).

## The rule
**A line calls at every station it has between the first and the last one inside the region. If at least half its stations are inside, it also runs on, both ways, to its real ends, as far as its stations lie in a region of the same country that no other starting network has.**
- **Half** is the extract's own line between a region's route and a passing one (`INSIDE_SHARE`). A route with under half inside is only there because it has 8 or more stations inside (Sendai's Tohoku line: 32 of 115), and it still ends at the border.
- **Another starting network's region** ends the line because a new game can open several networks as one and merges nothing: both would lay the same track. It costs 18 stations in four places (Osaka towards Nagoya 14, Shanghai to Suzhou 2, Guangzhou to Shenzhen 1, Hangzhou to Ningbo 1).
- **A country's border ends it too**: the track graph a city is built on is one country's, so track can't be laid past it. No line meets this today: of the stations the rule adds, none is abroad (`ends.py`). It is a guard for later extracts and timetables.
- **Land in no region ends it.** Today that is Mumbai's last three stations towards Roha (Nagothane, Nidi, Roha, 4 to 10 km outside any region). Portsmouth Harbour, on its pier, is within the 1 km rim of its region and stays. When the land between zones gets its zone, the next rebuild picks the three up by itself.
- **Why not simpler.** Every line whole: 1,867 stations, but Sendai gets 188 and runs into Tokyo, Nagoya into both Tokyo and Osaka. Only the stations in between: mends the ten networks and gives Chicago and Toronto nothing. Ending the track at the last station inside is what happens today.

| | Stations added | Networks | Other regions their stations open |
|---|---|---|---|
| Only the stations between | 62, 35 of them in London | 10 | 14 |
| **The rule** | at most 995 | 45 | 133, about 3 each |
| Every line whole | 1,867 | 47 | 160 |

Most: London 174, Moscow 84, Osaka 51 (37 after Nagoya's region), Berlin 48, Saint Petersburg 46, Melbourne 44, Barcelona 41, Guangzhou 37, Chicago 35. Toronto gets 4 (Allandale Waterfront, Barrie South, Guelph, Kitchener); Stratford, Niagara Falls and St. Catharines have 2 trains a day, under the 4 a pattern needs.

## A station in a region that isn't open
There is no such thing: a region a built station reaches opens by itself, with its people and its market (docs/architecture.md "A save's packs open while its network is worked out"). So the riders out there are counted, and nothing in the game has to change.
- **The save:** about 120 to 165 bytes a station, so all the saves together grow by about 0.15 MB of 4.6.
- **The cost is the regions:** about 4.7 MB of region files a network (size on disk), on top of 2 to 11 for its own. Most: Melbourne 17, Toronto 13 (less, since Niagara and Stratford drop out), Guangzhou 12, Osaka, Berlin, Paris and London 11.
- **More to calculate:** the added regions' local trips, as a share of the city's own: Chicago 21%, Toronto at most 46%, London 58% (17 regions), Berlin 81%, Osaka 85%, Brussels 155%, Guangzhou 239% (Foshan, Dongguan). The first trip figures take longer there. Not timed: see "Proof".

## The two single places
**College and Spadina: ours, from the timetable. OpenStreetMap isn't used for Toronto.** The TTC's October 2026 timetable files replacement buses under the tram routes: "506B Carlton Replacement Bus towards Spadina Station". We made trams of them.
They come down Spadina and turn into College, so all four arms had to meet at one shared platform set across the crossing. Without them the 506 and the 510 only cross, as the 505 and 510 do at Dundas, which looks right in the same picture.
- The same on the 512 (265 of 613 weekday trips, 512B), and the 503 and 507 are buses on every trip. Long Island's feed has "(Bus)" trips on three routes, too few to check by eye.
- **Rule:** a trip whose headsign has the word "bus" (the whole word, any case) is left out when its route also runs trains on the chosen day. The 503 and 507 stay, since those streetcars are real and the buses stand in for them.
- No other timetable has any (GO, UP, PATH, Metro-North, NJ Transit, Paris, Britain: none).

**Chicago at Ashland: ours, from guessed frequencies.** OpenStreetMap has 2 tracks there, in our own extract (no request was needed). No Chicago line has a mapped frequency, so each route gets the usual guess: Green 17.75 and Pink 18.75 trains an hour at the peak. Together that is 1.22 of what one double track carries, and past 1.15 the planner lays a second one.
- **Not a one-off:** 969 km in 38 networks has more track than the map shows; about 675 km of it is there for guessed trains (counted in the networks made from OpenStreetMap only): suburban 410, metro 216 in 18 networks (Chengdu 45, New Delhi 26, Washington 23, Shanghai 22, Beijing 21, Chicago 9), trams 34, mixed 15.
- **T-8638 already has the cure, for suburban lines only**: guessed lines share what the mapped track carries. **Let it take metro and tram lines too**: one condition fewer, no new rule. At Ashland Green and Pink then ask for about 22 trains an hour together instead of 36, on one double track.
  This is now the next step in `T-8638-plan.md`: counts per city first, then Anita. Nothing of it is built here.

## Changes
1. **`realnet.py#called` (new), the one owner of the rule.** Takes a line's stations in order, the area test and the "may run on" test; gives back which stations it calls at. Finds the first and last inside, keeps all between, and if half are inside grows each end while the next station may be run on to. Fewer than two inside: none, as now.
2. **`realnet.py#runs_on` (new), the "may run on" test for a network:** true in a region (1 km rim included) of the network's own country, false inside the outline (no rim) of a region another shipping network has (`SHIPPED`). Our own area always wins.
   - It reads outlines only when asked about a station outside, and only those whose registry box comes near, so a network with everything inside reads none.
   - It doesn't call `boundary`: `test_realauto_rates.py` counts those calls (two, for Taiwan). The outline reading inside `boundary` becomes a small helper both use.
   - `boundary: False` and the Japan stress tests get no test, and run nothing on.
3. **`load_gtfs`, `load_osm`, `load_trips_csv`:** each asks `called` per trip or relation where it now tests `k in keep`, and returns the stations called at. In `load_osm` the ring check's "a stop outside the area" becomes "a stop it doesn't call at". Guards in `load_gtfs`:
   - Repeated stations are merged first, as now (the later time wins), and `called` gets the merged list: a station listed twice must not count twice towards half.
   - A feed with no `trip_headsign` column, or an empty one, has no replacement buses. Match `\bbus\b` without case, so "Columbus" isn't one.
   - Whether a route "also runs trains" is judged on the trips of the chosen services only. `net` prints how many bus trips it left out per route, so a new feed's surprise shows.
   - Times of stations outside are now read too. All ten feeds have both times and a headsign on every row (`blank.py`), so a blank time needs no rule.
4. **`cmd_net`:** passes `runs_on` beside `inside`, and its line on stations inside also prints how many were kept past the border.
5. **`realextract.py#cut`:** `keep` holds what `called` says, so the stations outside get names and platform endings like the rest. `add_ends` and `add_stops` get, for a line that runs on, `inside` or `runs_on`. Which routes are kept at all (`INSIDE_SHARE`, `INSIDE_ENOUGH`, `MAX_SPACING_M`, `route_drop`) stays judged on the stations inside. Ask `called` after `route_line` has put the stops in order, not at `keep[rid]` (`:340`) before it: an unordered relation would miss a station between.
6. **Text:** the module head of `realnet.py` ("Stations outside the pack boundary are dropped"), the head of `realextract.py`, `docs/architecture.md` "Real networks" (two places: "route relations cut to the pack", and what a city network covers). Written as the rule that holds now: "A line runs on past the region to its real ends when at least half its stations are inside ..."; no word of a fault or of how it was.

## Readers
| Thing | Where (master) | After |
|---|---|---|
| `inside` in `realnet.py` | made `:922`, passed `:930`; `:370, :392` gtfs; `:475, :573` osm; `:672, :682` trips; `:703` n02 | the three ask `called`; n02 unchanged (it cuts a route to its pieces inside) |
| `boundary` | `realnet.py:311, :316, :918, :920, :1830`; `realextract.py:263`; `calib_lon.py:144, :214`; mocked in `test_realauto_rates.py:127, 229, 259, 277, 313`, and `:282` asserts exactly two calls | same result and same calls, so neither the calibration nor that test changes |
| `in_pack` in `realextract.py` | `:269, :303, :390, :393, :413, :450, :453` | `:390, :393, :413` per line; the rest unchanged |
| `INSIDE_SHARE`, `INSIDE_ENOUGH` | set twice, `realextract.py:52` and `realtracks.py:48`; read at `:326` and `:302` | set once, in `realconfig.py`; `called` reads the share too |
| Direct calls of `load_osm` | `test_real_line_names.py:22`, `test_realauto_rates.py:35, 69, 248, 328`, `test_realnet_world.py:36` | the new argument is optional, so none changes |
| A line's ends | `realnet_ends.json`, 8 rows; `net` stops on a row that no longer fits | **all 8 still fit** (`ends.py`): New York's three, Osaka's two, Madrid's and Fukuoka's Yukuhashi are real ends inside the region. Fukuoka's line has 9 of 58 inside, so it isn't extended and keeps its name. Toronto's 512 still has a line ending St Clair Ave West at Yonge > St. Clair with the buses out |
| Kept lists | `realauto.py#kept`: most shared station names | follows by itself |
| Shipped against rebuilt | `realcompare.py#pairs`: half the shorter line's stops | follows; gains never hold a city |

**Left as it is:** Osaka's and Nagoya's lines that the map has only as track (19, `realtracks.py#_cut`) still end at the border, and are in no count here. Britain's timetable was cut to London and the South East before it came here, so a line that leaves that area ends there.

## Deletes
- The three `keep` sets by station in `load_gtfs`, `load_osm` and `load_trips_csv`.
- The second copy of `INSIDE_SHARE` and `INSIDE_ENOUGH`.
- Nothing old stays beside it. Running games keep the network they started with.

## What the player will see
In a new game on a real network, a commuter line goes to its real end: Chicago's UP-N to Kenosha, the NCS to Antioch, the MD-N to Fox Lake; Toronto's Barrie line to Allandale Waterfront and the Kitchener line to Kitchener. The regions out there that the line reaches are open from the start, with their riders. A long line with most of its stations elsewhere still ends at the border. Cairo, Brussels and others get the stations their trains now pass. Toronto's 506 and 510 cross at College and Spadina.
No new text in the game. Changelog: one item, as something new and not a fix, added when the rebuilt networks ship, not with this landing.

## Not asked for
- None to build. An idea: while picking a region in the New game window, show how far its lines run.

Goals: none made less true. Loading 2 and 3 are about opening saves; a new game on these networks does get slower to its first figures, which Anita's yes covers. Track rules: 0 rows added, 0 removed. Edit time: nothing. Derived state: none, only the build's own files change.

## Order and overlap
- T-8653 > T-8715 > T-8661 > **T-8744** > T-8638 > T-8657 > T-8670 > the one rebuild.
  - After T-8653 and T-8661: both change `load_osm` or `build_lines` in the same file.
  - Before T-8638: it counts again after T-8661 anyway, and this changes which lines there are. Some of Moscow's and Saint Petersburg's twins are twins only because the border cut off their different ends. T-8661's rule then simply finds fewer.
  - T-8657 and T-8670 judge trains that fit, so they come after the lines have their length.
- **T-8715** is in `realcorridors.py` and `realshared.py`: no overlap. **T-8563** (regionsmap) has no file in common with this, and its map of visitors doesn't read real networks.

## Proof
- **Unit tests** (`test_realauto_places.py`, a new `BorderTests`), each on a made-up line of a few stations: leaves and comes back, keeps the ones between; half inside runs to both ends; under half ends at the border; another network's region, another country and land in no region each stop it; all inside is unchanged and reads no outline. One on a small made-up timetable: replacement buses go where the route has trams, and stay where it has nothing else.
- **The worker runs**, each tried with `worker_allowlist.py`:
  - `venv/Scripts/python.exe -m unittest discover -s trainworld/pipeline -p "test_real*.py"`, then `node trainworld/checks/gates.mjs --change feature`. No expected result changes.
  - **The network step, no track**, through its own script: `C:/Users/anita/projects/maps/venv/Scripts/python.exe C:/Users/anita/projects/maps/artifacts/trainworld/scratch/<tree>/proof.py` (only this full path is allowed; `realnet.py net` and `realauto.py extract` are refused). Once with master's `pipeline/` and once with the tree's, each into its own folder there.
    The script sets `REALNET_OUT` before importing, and points `CITIES[c]["out"]` there as well: the hand-made cities (Toronto, Sendai) otherwise write into the shared `data/work/realnet`. 1 core, about 10 minutes.
  - Chicago, Toronto, Cairo, Sendai, Osaka, Fukuoka, Mumbai, Mexico City. Mexico City comes out identical to master's; Chicago ends at Kenosha, Fox Lake and Antioch; no Toronto 506 calls at Spadina station; Cairo's line calls at Badr; no Osaka station lies in Nagoya's region; Mumbai's line stops before Nagothane; Toronto's, Osaka's and Fukuoka's rows in `realnet_ends.json` apply. **Stop and report** if one differs.
- **The orchestrator runs**, from the worker's tree before landing: one full build, `REALNET_OUT=<a scratch folder> venv/Scripts/python.exe trainworld/pipeline/realauto.py build chi` (1 core, 1 to 3 minutes). Every line runs, no refused end.
- **At the rebuild** (the orchestrator's, already its job): one timed start each of London and Guangzhou against today's, reported to Anita if the first figures take much longer.

## What has to be rebuilt, and reaching players
- **Data only: no game code changes.** But it can't reach players without a publish: the published page names its own folder of files, and a release converts the starts itself. So it goes out with the next update.
- **45 of the 61 networks change**, plus Toronto, New York and every guessed one through T-8638. It rides on the joint rebuild of all 63, which is planned anyway: the last one took about an hour (12-31, 11:21 to 12:19, Sendai apart). Then `ship`'s comparison and a freeze. Its own cost there is a few minutes, for the longer lines.
- Not worth a rebuild of its own.

## Estimate
60 to 80 minutes: 35 code, 20 tests and docs, 15 network steps and Chicago. **One landing for both parts**, the whole lines and the replacement buses: they share the file and the rebuild. Builder: Claude Sonnet, since the calls are made here (T-8661 doesn't touch the loaders).

## Production files
- `trainworld/pipeline/realnet.py#called#runs_on#boundary#load_gtfs#load_osm#load_trips_csv#cmd_net` (`called` and `runs_on` are new)
- `trainworld/pipeline/realextract.py#cut`
- `trainworld/pipeline/realtracks.py` (only its two constants, which go)
- `trainworld/pipeline/realconfig.py` (the two constants, set once here)
- `trainworld/pipeline/test_realauto_places.py#BorderTests` (new class)
- `trainworld/docs/architecture.md`

VERDICT: simplest

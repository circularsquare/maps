# Holiday places (T-6846): the rule, the list and the build plan

From the T-7600 planning session, 12-24 and 25. Settled with Anita: the rule ("i think this is fine to build"), both kinds of trips sized apart. The list is hers to change at any time. Released with domestic trips and trips abroad only (`T-7600-joint.md`, step 3 of the switch days).
How it was reached, with her words: this file's git history (da673cb85) and the calls table in `T-7600.md`. Scripts: `artifacts/trainworld/scratch/t7600/s3/`.

## The rule

rule: a place draws long trips by its people, plus extra people for its holidays; the extra moves trips and adds none.

1. **Any place: rooms beyond the usual number** for its people in its country, x the share of guests from home: 100 people a room for faraway trips, 50 for nearby. Below the usual number: nothing.
2. **A place on the hand list: the list's number in place of rule 1**, for faraway trips; for nearby trips only Jeju (5M), Dalmatia (0.6M) and Japan's 79 towns (as today, 13 x published visitors a day) have a number.
3. Density doesn't multiply the extra.
4. **Travelers from abroad:** a listed place gets its share of its country's faraway visitors from abroad (62 places, `T-6730-plan.md`); an unlisted one its rooms x the share of guests from abroad.

It replaces today's resort boost and the six countries without one.

## The list

`artifacts/trainworld/review/holiday-places.md` (56 places, same country), `holiday-places-abroad.md` (62, the trips abroad session's). How the domestic numbers are set: US and Japan from counted trips, all solved together (`hand2.py`); elsewhere so that half of a year's arriving domestic flyers come as
faraway trips (`size4.py 0.5 x 0.15`), from visitors where flight data is thin, and a country's list cut together where its other places would lose over 15%. Half of the flyers agrees with the counted trips in most US and Japanese places (Las Vegas 13.7M and 13.9M a year, Miami 16.2 and 16.0). The number is worked out once and written down; the pipeline solves nothing.

| Thousand trips a day, both ways | Counted | No holidays | Rooms | Rooms and list |
|---|---|---|---|---|
| New York - Orlando | 28.0 | 6.1 | 7.2 | 13.2 |
| New York - Miami | 58.4 | 17.6 | 16.1 | 20.3 |
| New York - Fort Myers | 8.3 | 3.0 | 3.4 | 5.7 |
| Chicago - Orlando | 9.5 | 1.1 | 1.3 | 2.5 |
| San Francisco - Las Vegas | 13.3 | 6.3 | 9.8 | 12.2 |
| Tokyo - Okinawa | 15.3 | 4.2 | 4.8 | 10.5 |
| Tokyo - Sapporo | 25.2 | 16.0 | 16.2 | 18.5 |
| Ordinary: New York - Chicago | 27.3 | 32.1 | 27.8 | 24.8 |
| Ordinary: New York - Los Angeles | 13.8 | 18.6 | 15.8 | 14.2 |
| Ordinary: Tokyo - Osaka | 138.5 | 118.0 | 115.2 | 108.7 |

Typical miss, all counted far pairs: US 2.28x, 2.07x, 1.95x; Japan 2.07x, 1.97x, 1.81x. On pairs not used for the sizes (an earlier list, `holdout.py`): listed places US 2.4x to 1.9x, Japan 2.2x to 1.8x, other pairs unchanged.
Small countries get theirs from rooms and nearby trips (100 km up, M a year, no holidays / rooms / real): Rhodes, Kos and the Cyclades 0.60 / 2.55 / 1.6, Tyrol 1.15 / 2.18 / 1.5, Corfu 0.52 / 2.08 / 0.2 (too strong).

**Known misses:** Florida still at about half to a third of its counts; Seoul - Jeju a quarter; places reached by car or train and not in the list (national parks, lakes); islands without a place of their own (Ishigaki, Key West); seasons; Goa and Sochi are rough. Denver and Salt Lake City are left out on purpose: hubs, whose counts hold people changing planes.

# The build

**Data pass: yes, one small one.** Only the nearby half needs it: it changes the sum behind `zone_ng`. Faraway needs none, at home or abroad, because every rows run makes `fh`, `fx` and `tx` again. Summing only the extra people, not all people again, is about 47 core-minutes
(0.57 s a place, measured on a few places) plus about 10 to rewrite the files: **20 to 30 min on 3 or 4 cores**, where the joint file first had 2.5 to 3 h. `near_open` is remade by the same command (about 2 min).

### 1. What is stored
| What | Where | Size | Written by | Made again when |
|---|---|---|---|---|
| Hand list: name, lon, lat, place id, km, faraway people, nearby people, share of its country's visitors from abroad, visits a year, source | `pipeline/holiday_places.csv` | 56 domestic rows, 62 abroad (many the same place), 79 Japanese towns | by hand | she changes a number |
| Hotel rooms: lon, lat, rooms, summed per cell of about 5 km2 at the hotels' mean point | `data/built/hotels/rooms.json.gz` | about 200,000 cells, 2-3 MB | `hotel_rooms.py`, new | a country's hotels are read |
| Usual rooms per resident, and share of guests from home | same file | 2 a country | same | same |
| Each place's extra: faraway, nearby, from abroad, by cell | `data/built/hotels/extras.json` | about 27,000 cells | `market_zones.py` | its place is built, or the list changes |
| `hol`: [zone, faraway, nearby, visits a year] for zones that have any | zone file | a few a place | `market_zones.build` | with the file |
| `zone_nh`: the near sum with the extras in; takes over from `zone_ng` | zone file | 1 a zone | same | with the file |

- Blank faraway or nearby = rule 1. Blank share abroad = not on the abroad list.
- **No new row field and no second weight for visitors from abroad.** `tx` is already one number a place, so the place's whole weight abroad goes into it. Inside a place, visitors from abroad then spread over its zones as visitors from home do. That is the one approximation.
- The mean hotel point matters: with the cell's middle, 6% of rooms fall in the sea; with hotel points 1.2%.
- Usual rooms per resident is a fixed number per country, or adding one place would change every other place in the country.

**How the extras get into each sum**

| Sum | What changes | Needs |
|---|---|---|
| `fh`'s Q (domestic faraway) | `Field` adds the faraway extra at its cells, inside its country | a rows run |
| `fx`'s Q and `tx` (abroad) | weight of an unlisted place = its people part + 100 x extra rooms x share from abroad; listed = its share of the country. `tx` = that weight / `ta` | a rows run |
| `zone_ng` | becomes `zone_nh` = `zone_ng` - Japan's towns as they are in it + all nearby extras | the pass |
| `near_open` | same extras in both of its sums | the pass |
| `zone_nt`, today's faraway abroad | not redone: T-6730 F deletes it one step later in the same landing | - |

The pass is "add the new extras, take off the old". For this first run the old ones are the 79 towns. Each file keeps a hash of the extras it was made with, so a stopped run carries on without adding twice, and `market_check.py` finds a file left behind. A changed nearby number later is the same command over its own cells: minutes.

### 2. A zone's part of its place's extra
- Each hotel cell goes to the zone of its 6 km square, or the nearest one (`Groups.index`, there already). A zone's part is its share of **all** the rooms in the place. No hotels: the zone nearest the row's point.
- A row with a km uses only the rooms inside that circle.
- Zones get `ta += faraway x s` and `a += nearby x s` **before** anything is added up. `build.rs` makes a place's `a` and `ta` as the sum of its zones, so a place pair stays exactly the sum of its zone pairs.
- `Field` works on larger cells (H3 res 5), as it does for people.
- **Inside a zone nothing changes: every arrival, holiday or not, is spread over the zone's 600 m squares by people + 2 x jobs** (`build.rs`, the access lists; hotel jobs count, rooms don't). Measured (`s3/inzone.py`): between zones the extra lands well (Miami Beach's zone has 24% of Miami's rooms and 1.1% of its people and jobs;
  Waikiki's 69% and 5.9%); inside the big hotel zones the hotels' middle and the people-and-jobs middle are 0.6 to 2.3 km apart (Disney's and International Drive's zones 1.2 to 2.3, the Las Vegas Strip 0.6). Left so for this update. A follow-up could give each square its share of the zone's extra by rooms, at the arriving end only.

### 3. What it replaces
| Goes | Where it is read |
|---|---|
| `market_pull.py/.json`, `market_resorts.py/.json` | `market_zones.py` (`PULL`, `pull_rule`, `cell_excess`, `ptb`, the pull in `_terms`), `longtrip_fit.py`, `purpose_fit.py`, `gtmdview_plan.py`, wiki values |
| `px`, `pull_gamma`, `pull_gamma_x`, `pull_off` | Rust: `Rule`, `ZoneRaw`, `ZoneIn`, `Row`, `Place`, `PairRule.pull`, `pair_trip_rule`, `corridor_file.rs`, `borders.rs`, `market.rs`, `selection.rs`. App: `marketRule.ts` (`pullOf`, `directed`, `acrossOf`, `workSums`) |
| `market_tourism.py/.csv/.json`, `test_market_tourism.py`, `zone_tw`, `tw_beta` | `market_zones.py` (`site_tourism`, `Field.__init__`, `zone_tourism`), `build.rs` 285-300, `longtrip_fit.py` 82-112, `purpose_fit.py` |
| `test_purpose_fit.py`, `purpose_fit.py` | T-6730 F deletes them, one step too late: they read both files above. Delete them in step 3 |

**Japan's 79 towns fit the nearby column, as points with a km, not as place ids.** Rule 1 looks at whole places, and Tokyo has fewer rooms than usual for its size, so Hakone and Kamakura (in Tokyo), Ise and Takayama (Nagoya) and Atami (Shizuoka) would get nothing. A number for all of Tokyo would land on the city's hotels.
Their number is 13 x visitors a day, as now, written out as people (9.8M in all). Their hotels leave their place's count, so nothing counts twice. The outlines and the 3 km rule go, and lines 58-59 of `worker_allowlist.py`.

**The weekend tilt** (T-5958, T-6048) reads `zone_tw` as visits a year. It takes the list's "visits a year" instead, filled for the 79 towns only, so weekends stay as they are.

### 4. Places added, redrawn or retired later
- **A row belongs to the place that holds its point.** A redraw or retirement moves it with no hand work. The id in the row is only a check: if the point is now in another place, `market_check.py` fails and names both, until someone looks at the number and corrects the id. `zone-successors.json` isn't needed.
- A point in no place, two whole-place rows in one place, or a row with no source: `market_zones.py` refuses.
- If a place is split, the whole number goes to the part with the point, and nothing fails if that part keeps the id. Left as it is until it happens.
- A new place gets rule 1 in `build`, from the rooms file. Its neighbors' near sums don't have its extra until they are built again, the same as for its people today.
- **A new country needs its hotels read first**: one line in `docs/adding-a-country.md` step 1 (hotel sweep, then `hotel_rooms.py`). No sweep: no extra, and the build says so.

### 5. Landings
| Landing | Owner | Minutes | Beside | When | Moves trips |
|---|---|---|---|---|---|
| H1. Hotel rooms and the list | world data | 45 | T-7609, 33 | any time | no |
| H2. Extras in the zone files, unread; then the pass | world data | 65, then 20-30 of machine and a rows run | T-6730 B, 50 (a guess) | after T-6730 B | no |
| H3a. The switch, sim and app | trainworld | 50 | T-6048, 42 | step 3 of the switch | yes |
| H3b. The switch, pipeline and text | world data | 55 | T-7577, 47 | step 3, after H3a | yes |

215 in all; the joint file has 110 + 100. All Opus: a wrong number here is quiet.

**H1.** From the tree `t6846` take only `attractions_osm.py`'s hotel part and its line in `docs/data-register.md`; the rest there is the old rule. New: `hotel_rooms.py` (fills untagged hotels as `s2/tourists/work/roomsrule.py` does), `holiday_places.csv`, `test_holidays.py`.
Done when: the rooms file gives about 25.1M rooms and 1,347 places over their usual number, and each row's point is in the place its id names.

**H2.** `market_zones.py`: `extras()`, `build` writes `hol` and `zone_nh`, a `--holidays` command shaped like `parts_only`. `market_check.py`: lengths, hash, ids. The orchestrator runs the pass with the world queue empty. It rewrites `near_open` in place, which only the border fit reads before the switch; any country built in between is picked up by the command.
Done when: master's rows come out byte for byte the same; `zone_nh` = `zone_ng` where no extra is near; ten places summed in full agree with the pass to 0.1%.

**H3a.** `ZoneRaw`, `ZoneIn`, `build.rs` read `hol` and `zone_nh`; the pull goes, in Rust and `marketRule.ts`; `set_tourism` takes the visits. A file without `zone_nh` is refused.
**H3b.** `Field` adds the extras to Q; everything in section 3 goes; docs (`regional.md`, `demand-worldwide.md`, `demand-market.md`, `code-map.md`, `data-register.md`), wiki `between-cities.md`, one changelog item. The `tx` part (list shares, rooms from abroad) is F's code; H3b hands it the numbers in `extras.json`.

Tests that change: `long_trip_pull_by_destination_excess` (goes), `resort_towns_join_a_zones_ground_attraction` (now on `hol`), `test_longtrip_fit.py`, `t1148-market-rule.mjs`. New: a place pair is the sum of its zone pairs with extras on both sides.

Done when, for step 3 (before domestic's last factor):
- Every country's domestic faraway trips within 1%. **Trips abroad are not held still here**: the stored `ta` is one number for both kinds, so the old rule abroad moves too, until F replaces it. Nothing between the two steps ships. F is proved against its own table.
- Listed places within 10% of "Game with the list" in `review/holiday-places.md`; Jeju about 12M visitors a year, Rhodes and Kos about 2.5M, Dalmatia about 1.2M.
- New York - Orlando, Tokyo - Okinawa and New York - Chicago against the table above. 

**Commands a worker may run** (asked of `worker_allowlist.py`, all allowed): `pytest` on `test_holidays.py` and `test_market_zones.py`, `agent_cargo.py test --demand`, `agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, `t1148-market-rule.mjs`, `market_check.py`, `longtrip_fit.py --check`, `wiki_build.py`, `gates.mjs --change feature`.
Refused, so the orchestrator's: `hotel_rooms.py`, `market_zones.py --rows` and `--holidays`. H1 adds `hotel_rooms.py --dry` to the list.

**Risks**, worst first
1. **The sums and the sim disagree about an extra** (in one, not the other). Nothing crashes, trips are just wrong. The ten full sums in H2 and the country totals in H3 are there for this.
2. The list's sizes hold only for the final model. They were solved with places at their centres and UN Tourism's shares, and are in the units of `ta`: C must keep `u_ref_people` and 0.75 as the what-if had them. **The T-7600 session runs `hand2.py` and `size4.py` (and the trips abroad session `abroad18.py`) again on the switch tree's rows after H3b, before step 5's refit**; the orchestrator puts the changed numbers in the CSV and makes the rows.
3. Only 7% of hotels have a room count; the rest are filled in. Corfu already looks too strong.
4. More zone pairs get solved around holiday places: the joint file's solve-work check covers it.
5. A world run on old code after the pass writes files without `zone_nh`. The hash check finds them.

### 6. Licences, and the share of guests from home
- **OpenStreetMap: already credited** (`tools/opensource/files/NOTICE.md`, the map's own credit). Only the data-register line for hotels is missing.
- **UN Tourism's shares can't ship.** Simplest replacement, from numbers we have: **home share = 1.9 x people / (1.9 x people + visitors from abroad a year)**, visitors from `border_factors.json`'s targets (half its trips). Against the official shares of 74 countries the typical miss is x1.22, and one in five is over x1.67.

| | US | Japan | France | Spain | Greece | Austria | Croatia | Turkey | Korea |
|---|---|---|---|---|---|---|---|---|---|
| UN Tourism | 0.97 | 0.84 | 0.69 | 0.49 | 0.27 | 0.33 | 0.15 | 0.51 | 0.58 |
| Formula | 0.85 | 0.88 | 0.66 | 0.54 | 0.38 | 0.23 | 0.22 | 0.78 | 0.84 |

  The 1.9 was fitted on their figures, but none of them ships. Greece's islands would get about 40% more nearby extra, Tyrol 30% less. Dropping the share altogether would give Greece 3.7 times as much and Croatia 6.7 times.
- Many list sizes come from FR24 flyer counts; only our own rounded number ships, as with the border targets.

### 7. Where the rule costs more than it gives
- **The nearby half is the only reason for the pass, `zone_nh` and redoing `near_open`.** Without it, H2 is about 30 minutes shorter. It costs the Greek islands (2.6M back to 0.6M visitors a year), Tyrol, Salzburg and Jeju, and US pairs of 100-300 km to holiday places stay 28% under ordinary ones (3% with it). **Keep it**, now that the pass is small.
- Its test in Japan ran on rows that still had the 79 towns in, so 50 a room isn't really tested there.

### 8. Decided here, and left for later
- Japan's towns keep their published numbers (her T-3280 call stands). The extra weekend trips stay theirs alone, as today.
- The share of guests from home: the formula in section 6. It touches only places not on the list.
- Hotels for Brazil outside the southeast, Syria, Jordan, Lebanon: later, a download needs her OK. The big Brazilian beaches are on the list.

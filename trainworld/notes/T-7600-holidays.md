# Holiday places (T-6846): the rule, the list and the build plan

**Off hold (Anita, 12-25 11:08, in the trips abroad session: "and yeah things are no longer on hold. i dont see any issues with current plan").** H1 can be queued. H3 moves trips and waits for the switch days.

From the T-7600 planning session, 12-24 and 25. Checked 12-24 (PASS WITH FIXES, all in; the corrected text was not checked again). Hers: the rule from all rooms plus a hand list ("i think this is fine to build", 12-24), both kinds of trips sized apart, the list at 70% ("maybe lets try", 12-25), the abroad list ("im pertty happy with holiday list too", 12-25 10:14, in the trips abroad session). The domestic list, 53 places at 70%: "yeah, seems fine." (12-25). Both lists stay hers to change at any time. Released with domestic trips and trips abroad only (`T-7600-joint.md`, step 3 of the switch days).
How it was reached, with her words: this file's git history (da673cb85) and the calls table in `T-7600.md`. Scripts: `artifacts/trainworld/scratch/t7600/s3/`.

## The rule

rule: a place draws long trips by its people, plus extra people for its holidays; the extra moves trips and adds none.

1. **Any place: rooms beyond the usual number** for its people in its country, x the share of guests from home: 100 people a room for faraway trips, 50 for nearby. Below the usual number: nothing.
2. **A place on the hand list: 70% of the way from rule 1's number to the list's number**, for faraway trips (her 12-25: "maybe lets try 70% list for both domestic and international?"); for nearby trips only Jeju (6.3M), Dalmatia (0.9M) and Japan's 79 towns (as today, 13 x published visitors a day) have a number, used in full: those come from counted visitors.
3. Density doesn't multiply the extra.
4. **Travelers from abroad:** the same 70%: a listed place gets 70% of the way from the share it would have with no list (its people and its rooms, over its country's whole weight) to its list share of its country's faraway visitors from abroad (59 places, `T-6730-plan.md`); the unlisted places share what is left after the 70%; an unlisted one its rooms x the share of guests from abroad.

It replaces today's resort boost and the six countries without one.

## The list

`artifacts/trainworld/review/holiday-places.md` (53 places, same country; ids and sizes for the build: `T-7600-list.md`), `holiday-places-abroad.md` (59, the trips abroad session's; shares: `artifacts/trainworld/scratch/t6730-plan/r16/shares70.json`, not `r15`'s). How the domestic numbers are set: US and Japan from counted trips, all solved together (`hand2.py`); elsewhere so that half of a year's arriving domestic flyers come as
faraway trips (`size4.py 0.5 x 0.15`), from visitors where flight data is thin, and a country's list cut together where its other places would lose over 15%. Half of the flyers agrees with the counted trips in most US and Japanese places (Las Vegas 13.7M and 13.9M a year, Miami 16.2 and 16.0). The number is worked out once and written down; the pipeline solves nothing.

| Thousand trips a day, both ways | Counted | No holidays | Rooms | Rooms and list at 70% (at full) |
|---|---|---|---|---|
| New York - Orlando | 28.0 | 6.1 | 7.2 | 11.5 (13.2) |
| New York - Miami | 58.4 | 17.6 | 16.1 | 19.2 (20.3) |
| Chicago - Orlando | 9.5 | 1.1 | 1.3 | 2.2 (2.5) |
| San Francisco - Las Vegas | 13.3 | 6.3 | 9.8 | 11.5 (12.2) |
| Tokyo - Okinawa | 15.3 | 4.2 | 4.8 | 8.9 (10.5) |
| Tokyo - Sapporo | 25.2 | 16.0 | 16.2 | 17.9 (18.5) |
| Ordinary: New York - Chicago | 27.3 | 32.1 | 27.8 | 25.6 (24.8) |
| Ordinary: New York - Los Angeles | 13.8 | 18.6 | 15.8 | 14.7 (14.2) |
| Ordinary: Tokyo - Osaka | 138.5 | 118.0 | 115.2 | 110.5 (108.7) |

Typical miss on counted pairs not used for the sizes (`s3/s70a.txt`), rooms / 70% / full: listed places US 2.35x / 1.91x / 1.88x, Japan 2.32x / 1.58x / 1.60x; other pairs unchanged.
Small countries get theirs from rooms and nearby trips (100 km up, M a year, no holidays / rooms / real): Rhodes, Kos and the Cyclades 0.60 / 1.86 / 1.6, Crete 1.01 / 1.69 / 1.2, Tyrol 1.15 / 2.06 / 1.5, Salzburg 1.34 / 2.38 / 2.2, Istria 0.70 / 0.80 / 0.9, Corfu 0.52 / 1.51 / 0.2 (too strong); with their numbers Jeju 12.0 (11.9 real) and Dalmatia 1.17 (1.2).
**Every number is in people, before the income factor `s`** (the first runs left `s` out of the nearby part; `s3/check/small_s.py` has it in).

**Known misses:** Florida still at about half to a third of its counts; Seoul - Jeju a quarter; places reached by car or train and not in the list (national parks, lakes); islands without a place of their own (Ishigaki, Key West); seasons; Goa and Sochi are rough. Denver and Salt Lake City are left out on purpose: hubs, whose counts hold people changing planes.

**Weak spots of the list, found 12-25** (she asked, after faults in the abroad list; the trips abroad session's `t6730-plan/r15/domloss.py`, faraway arrivals only):
- **Catania, Palermo and Kota Kinabalu are off** (her "ok idk. maybe sure", 12-25: a lean). They were sized from flyers alone, and an island with no quick way over the sea has flyers anyway: Kuching, an ordinary city, has 5.1M a year both ways against Kota Kinabalu's 6.3M. Without them the list takes 5% from Italy's other places (14% with) and 4% from Malaysia's (15%); Naples loses 6% (18%), Kuching 8% (29%) (`s3/domloss3.py`, sizes of the rest not solved again).
- **Strength 70%, to try (hers, 12-25).** Listed places' miss on unused pairs at none / 25 / 50 / 70 / 75 / 100%: US 2.35x, 2.10, 1.97, 1.91, 1.90, 1.88; Japan 2.32x, 1.81, 1.63, 1.58, 1.58, 1.60. Ordinary pairs pay in step with it: Tokyo - Osaka 115.2 / 110.5 / 108.7 (none / 70% / full, 138.5 counted), New York - Atlanta 14.6 / 13.0 / 12.4 (24.9).
  Other places in Thailand and Vietnam lose 10% (14% at full), Colombia and Saudi Arabia 11% (14%). Stored as one number for both kinds, `list_strength` 0.7 in `longhaul.json`, used in `extras()` and for the shares abroad; the CSV keeps the full numbers, so another strength is one edit, `--holidays` for the listed places, then rows.
- The 15% limit is on a country's other places together; single ones lose more: Barranquilla 26%, Jeddah 24%, Medina 23%, Ho Chi Minh City 20%, Bangkok 18%. No real figure to say whether that is wrong.
- The pot is fixed, so ordinary pairs lose what holiday places gain, and most shown were already low: at full strength Tokyo - Osaka 118.0 to 108.7 (138.5 counted), New York - Atlanta 15.0 to 12.4 (24.9). New York - Chicago and New York - Los Angeles get closer.

# The build

**Data pass: yes, one small one.** Only the nearby half needs it: it changes the sum behind `zone_ng`. The whole near sum over people and extras is 49 to 57 core-minutes (measured, 1.9-2.3 ms a zone x 1.53M zones) plus about 10 to rewrite the files: **20 to 30 min on 3 or 4 cores**. `near_open` is remade by the same command.
Faraway needs no pass: every rows run makes `fh`, `fx` and `tx`. But a place's `ta` comes from `hol` in its zone file, so **a changed faraway number is two steps: `--holidays <ids>` (rewrites `hol`), then rows**.

### 1. What is stored
| What | Where | Size | Written by | Made again when |
|---|---|---|---|---|
| Hand list: name, lon, lat, place id, the place's people, km, faraway people, nearby people, share of its country's visitors from abroad, visits a year, source | `pipeline/holiday_places.csv` | 53 domestic rows, 59 abroad (many the same place), 79 Japanese towns | by hand | she changes a number |
| Hotel rooms: lon, lat, rooms, summed per cell of about 5 km2 at the hotels' mean point | `data/built/hotels/rooms.json.gz` | about 200,000 cells, 2-3 MB | `hotel_rooms.py`, new | a country's hotels are read |
| Usual rooms per resident, and share of guests from home | same file | 2 a country | same | same |
| `hol`: [zone, faraway, nearby, visits a year] for zones that have any | zone file | a few a place | `market_zones.build` | with the file |
| `zone_nh`: the near sum with the extras in; takes over from `zone_ng` | zone file | 1 a zone | same | with the file |

- A place's extras are worked out by one function in `market_zones.py`, `extras()`, from the rooms file, the list and the place outlines (18 s for all 4,944 outlines, measured). `build`, `Field`, the pass and T-6730 F all call it; nothing else stores them.
- Blank faraway or nearby = rule 1. Blank share abroad = not on the abroad list.
- **The CSV takes `full_share` from `r16/shares70.json`, never `share_70`**: `list_strength` puts the 70% on, and with `share_70` it would count twice. `share_70` is what the code has to come out at (F's check). H1 copies the numbers into the CSV; nothing in the build reads scratch.
- **Display only (T-7842): the switch's rows also carry `hh` and `hx`**, the holiday part of a place's draw from home and from abroad; see notes/T-7842.md "Where x is stored". No trip sum reads them.
- **No new row field and no second weight for visitors from abroad.** `tx` is already one number a place, so the place's whole weight abroad goes into it. Inside a place, visitors from abroad then spread over its zones as visitors from home do. That is the one approximation.
- The mean hotel point matters: with the cell's middle, 6% of rooms fall in the sea; with hotel points 1.2%.
- Usual rooms per resident is a fixed number per country, or adding one place would change every other place in the country.

**How the extras get into each sum**

| Sum | What changes | Needs |
|---|---|---|
| `fh`'s Q (domestic faraway) | `Field` adds the faraway extra at its cells, inside its country | a rows run |
| `fx`'s Q and `tx` (abroad) | weight of an unlisted place = its people part + `s` x 100 x extra rooms x share from abroad (one weight per place, not one per country); listed = its share of the country after the 70%, sitting in Q at its hotel cells, its residents' cells counting 0. `tx` = that weight / `ta` | a rows run |
| `zone_ng` | becomes `zone_nh`: the whole near sum over people + nearby extras (the 79 towns are among them), by the function `build` uses | the pass |
| `near_open` | same extras in both of its sums | the pass |
| `zone_nt`, today's faraway abroad | not redone: T-6730 F deletes it one step later in the same landing | - |

The pass writes whole sums, so running it again overwrites and can't count twice. Each file keeps a hash of the list's nearby column and the rooms file, not of the places: a rerun skips the files that have it, and `market_check.py` finds one left behind. A changed nearby number later is the pass again.
An extra takes its place's country and the nearest field cell (0.8% of rooms fall in another country's cell, 0.03% in none, measured).

### 2. A zone's part of its place's extra
- Each hotel cell goes to the zone of its 6 km square, or the nearest one (`Groups.index`, there already). A zone's part is its share of **all** the rooms in the place. No hotels: the zone nearest the row's point.
- A row with a km uses only the rooms inside that circle.
- Zones get `ta += faraway x s` and `a += nearby x s` **before** anything is added up. `build.rs` makes a place's `a` and `ta` as the sum of its zones, so a place pair stays exactly the sum of its zone pairs.
- `Field` works on larger cells (H3 res 5), as it does for people.
- **Inside a zone nothing changes: every arrival, holiday or not, is spread over the zone's 600 m squares by people + 2 x jobs** (`build.rs`, the access lists; hotel jobs count, rooms don't). Measured (`s3/inzone.py`): between zones the extra lands well (Miami Beach's zone has 24% of Miami's rooms and 1.1% of its people and jobs;
  Waikiki's 69% and 5.9%); inside the big hotel zones the hotels' middle and the people-and-jobs middle are 0.6 to 2.3 km apart (Disney's and International Drive's zones 1.2 to 2.3, the Las Vegas Strip 0.6). Left so for this update. **Follow-up, 60 to 80 builder minutes (a guess):** the zone file gets rooms by square, `build.rs` makes one arriving share per square, and the five places that work it out now (`setup.rs:450`, `selection.rs:388, 606, 1202`, `market_trip.rs:93`) read it. Zone files with hotels are rewritten; no new sums, rows or zone pairs, about 4 bytes a square.

### 3. What it replaces
| Goes | Where it is read |
|---|---|
| `market_pull.py/.json`, `market_resorts.py/.json` | `market_zones.py` (`PULL`, `pull_rule`, `cell_excess`, `ptb`, the pull in `_terms`), `longtrip_fit.py`, `purpose_fit.py`, `gtmdview_plan.py` with `gtmdview/index.html` and `plan-places.json` (the twtrips page stays; it stops showing the boost), wiki values |
| `px`, `pull_gamma`, `pull_gamma_x`, `pull_off` | Rust: `Rule`, `ZoneRaw`, `ZoneIn`, `Row`, `Place`, `PairRule.pull`, `pair_trip_rule`, `corridor_file.rs`, `mem.rs`, `build.rs`, `borders.rs`, `market.rs`, `selection.rs`. App: `marketRule.ts` (`pullOf`, `directed`, `acrossOf`, `workSums`) |
| `market_tourism.py/.csv/.json`, `test_market_tourism.py`, `zone_tw`, `tw_beta` | `market_zones.py` (`site_tourism`, `Field.__init__`, `zone_tourism`), `mem.rs:123`, `build.rs` 285-300, `longtrip_fit.py` 82-112, `purpose_fit.py` |
| `test_purpose_fit.py`, `purpose_fit.py` | T-6730 F deletes them, one step too late: they read both files above. Delete them in step 3 |

**Japan's 79 towns fit the nearby column, as points with a km, not as place ids.** Rule 1 looks at whole places, and Tokyo has fewer rooms than usual for its size, so Hakone and Kamakura (in Tokyo), Ise and Takayama (Nagoya) and Atami (Shizuoka) would get nothing. A number for all of Tokyo would land on the city's hotels.
Their number is 13 x visitors a day, as now, written out as people (9.8M in all). Their hotels leave their place's **nearby** count, so nothing counts twice; the faraway count keeps them. The outlines and the 3 km rule go, and lines 58-59 of `worker_allowlist.py`.

**The weekend tilt** (T-5958, T-6048) reads `zone_tw` as visits a year. It takes the list's "visits a year" instead, filled for the 79 towns only, so weekends stay as they are.

### 4. Places added, redrawn or retired later
- **A row belongs to the place that holds its point.** A redraw or retirement moves it with no hand work. The id in the row is only a check: if the point is now in another place, `market_check.py` fails and names both, until someone looks at the number and corrects the id. `zone-successors.json` isn't needed.
- A point in no place, two whole-place rows in one place, or a row with no source: the row is left out of both `hol` and Q and printed, and `market_check.py` fails. It never stops a world run: a place being rebuilt is out of the registry on purpose (`freeze.py:379`), and its point is then in no place.
- If a place is split, the whole number goes to the part with the point, even if that part keeps the id. The CSV therefore has a `people` column, and `market_check.py` fails when the place's people are over 20% off it.
- A new place gets rule 1 in `build`, from the rooms file. Its neighbors' near sums don't have its extra until they are built again, the same as for its people today.
- **A new country needs its hotels read first**: one line in `docs/adding-a-country.md` step 1 (hotel sweep, then `hotel_rooms.py`). No sweep: no extra, and the build says so.

### 5. Landings
| Landing | Owner | Minutes | Beside | When | Moves trips |
|---|---|---|---|---|---|
| H1. Hotel rooms and the list | world data | 45 | T-7609, 33 | any time | no |
| H2. Extras in the zone files, unread; then the pass | world data | 65, then 20-30 of machine and a rows run | T-6730 B, 50 (a guess) | after T-6730 B; the pass after A3's fit has run | no |
| H3a. The switch, sim and app | trainworld | 50 | T-6048, 42 | step 3 of the switch | yes |
| H3b. The switch, pipeline and text | world data | 65 | T-7577, 47 | step 3, after H3a | yes |

225 in all. All Opus: a wrong number here is quiet.

**H1.** From the tree `t6846` take only `attractions_osm.py`'s hotel part and its line in `docs/data-register.md`; the rest there is the old rule. New: `hotel_rooms.py` (fills untagged hotels as `s2/tourists/work/roomsrule.py` does), `holiday_places.csv` (domestic from `T-7600-list.md`, abroad from `r16/shares70.json`'s `full_share`), `test_holidays.py`.
Done when: the rooms file gives about 25.1M rooms and 1,347 places over their usual number, and each row's point is in the place its id names.

**H2.** `market_zones.py`: `extras()`, `build` writes `hol` and `zone_nh`, a `--holidays` command shaped like `parts_only`. `market_check.py`: lengths, hash, ids. The orchestrator runs the pass with the world queue empty. It rewrites `near_open` in place, which only the border fit reads before the switch; any country built in between is picked up by the command.
**H2 also writes rooms by 600 m square** (`hol_sq`, beside `hol`: [square, rooms], only squares with rooms), so T-7840 needs no second pass. Measured 12-25: 321,865 squares, about 2.6 MB on 1,636 MB of zone files (0.2%); median 19 squares a place, at most 1,803 (Innsbruck). The rooms file has cells of 5 km2 today, too coarse for this: `hotel_rooms.py` writes finer ones first (H3 res 9 mean points in place of res 7, one list for both uses; a 36 s run). Nothing reads `hol_sq` until T-7840's sim half; the sim skips fields it doesn't know (no `deny_unknown_fields` in it), and H2 proves that the game loads a file with it and gives the same trips, and measures load time and size again. **If it costs more than that, leave it out and tell the trainworld orchestrator**: Anita wants T-7840 only if it is easy.
Done when: master's rows come out the same byte for byte but for `near_open` (then corridor file, freeze, sync); with the extras left out the pass gives ten places' `zone_ng` back within 1e-5; each place's summed `hol` is what `extras()` says (`market_check.py`, a standing check). The near sum has no distance limit, so an extra moves every sum a little.

**H3a.** `ZoneRaw`, `ZoneIn`, `build.rs` read `hol` and `zone_nh`; the pull goes, in Rust and `marketRule.ts`; `set_tourism` takes the visits. A file without `zone_nh` is refused.
**H3b.** `Field` adds the extras to Q; everything in section 3 goes; docs (`regional.md`, `demand-worldwide.md`, `demand-market.md`, `code-map.md`, `data-register.md`), wiki `between-cities.md`, one changelog item. The `tx` part (list shares, rooms from abroad) is F's code; H3b gives it `extras()`. `border_fit.py` (after T-6730 A3) sums zone pairs from the zone files: H3b moves it to `zone_nh` and `hol`, or F's table lacks the extras. `checks/t1177-data.mjs` and `market_check.py:69` read `zone_ng`: they move to `zone_nh`, and `build` stops writing `zone_ng` here.
- **H3b also writes two row fields for T-7842** (Holidays shown as their own purpose), left out where 0, display only: no trip sum reads them. `notes/T-7842-plan.md`, "Where x is stored", has the formulas and the `market_check.py` checks.
- `hh` is the holiday extra's part of the place's faraway draw for visitors from home; `hx` is the same for visitors from abroad.
- For this `hol` keeps the faraway and nearby extras apart and before the strength s, as H2 writes them.

Tests that change: `long_trip_pull_by_destination_excess` (goes), `resort_towns_join_a_zones_ground_attraction` (now on `hol`), `test_longtrip_fit.py`, `t1148-market-rule.mjs`. New: a place pair is the sum of its zone pairs with extras on both sides.

Done when, for step 3:
- Every country's domestic faraway trips within 1% (countries built under 90% aside, as in C: the extras sit only in built places). **Trips abroad are not held still here**: the stored `ta` is one number for both kinds, so the old rule abroad moves too, until F replaces it. Nothing between the two steps ships. F is proved against its own table.
- Listed places within 10% of "At 70%" in `review/holiday-places.md`; Jeju about 12M visitors a year, Rhodes and Kos about 1.9M, Dalmatia about 1.2M.
- New York - Orlando, Tokyo - Okinawa and New York - Chicago against the table above. 

**Commands a worker may run** (asked of `worker_allowlist.py`, all allowed): `pytest` on `test_holidays.py` and `test_market_zones.py`, `agent_cargo.py test --demand`, `agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, `t1148-market-rule.mjs`, `market_check.py`, `longtrip_fit.py --check`, `wiki_build.py`, `gates.mjs --change feature`.
Refused, so the orchestrator's: `hotel_rooms.py`, `market_zones.py --rows` and `--holidays`. H1 adds `hotel_rooms.py --dry` to the list.

**Risks**, worst first
1. **The sums and the sim disagree about an extra** (in one, not the other). Nothing crashes, trips are just wrong. The one function, `market_check.py`'s sum of `hol` and the country totals in H3 are there for this.
2. The list's sizes hold only for the final model. They were solved with places at their centres and UN Tourism's shares, and are in people, before `s`: C must keep `u_ref_people` and 0.75 as the what-if had them. **The T-7600 session runs `hand2.py` and `size4.py` (and the trips abroad session `abroad18.py`) again on the switch tree's rows after H3b, before step 5's refit**; the orchestrator puts the changed numbers in the CSV, runs `--holidays` for the changed places (or the pass, if a nearby number changed), then rows.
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
- **The nearby half is the only reason for the pass, `zone_nh` and redoing `near_open`.** Without it, H2 is about 30 minutes shorter. It costs the Greek islands (1.9M back to 0.6M visitors a year), Tyrol, Salzburg and Jeju, and US pairs of 100-300 km to holiday places stay 28% under ordinary ones (3% with it). **Keep it**, now that the pass is small.
- Its test in Japan ran on rows that still had the 79 towns in, so 50 a room isn't really tested there.

### 8. Decided here, and left for later
- Japan's towns keep their published numbers (her T-3280 call stands). The extra weekend trips stay theirs alone, as today.
- The share of guests from home: the formula in section 6. It touches only places not on the list.
- Hotels for Brazil outside the southeast, Syria, Jordan, Lebanon, Liechtenstein, Andorra, San Marino: **read 12-25 with her OK**; all 415 extracts are in. Rooms 25,398,394 to 25,707,143, places over usual 1,345 to 1,363. **Brazil's usual rate more than doubled** (0.95 to 2.12 rooms per 1,000), so its southeast gets less extra than when the sizes were solved; Spain +1.3% (Andorra), Israel +4%, every other country under 1%. The sizes are solved again after H3b anyway.

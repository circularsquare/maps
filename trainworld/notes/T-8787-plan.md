# T-8787 plan: a country's zones end at OpenStreetMap's border

Planned 2027-01-02 by the planner of T-8745, T-8755 and T-8756 (agent a87f9643db0d568ea). No code, plan row or file under `data/` was changed.
Scripts and outputs: `C:\Users\anita\projects\maps\artifacts\trainworld\scratch\wline\`. People are GHSL 2020 unless a line says otherwise.
Track rules, edit time, game controls and saves: don't apply (no app or sim code).

**Stage 1, for batch 6: Uzbekistan, Kyrgyzstan, Kazakhstan, Tajikistan, Turkmenistan.** This file plans it in full.
**Stage 2: the rest of the world**, 16 more countries in the list and a few small additions. Planned at the end of this file.

# Stage 1

## Finding
Uzbekistan's zones hold **412,600 people** of its neighbors: the units they are drawn from are geoBoundaries' simplified districts, and where no OSM relation matches, the build fills from them.

| Holder | Kyrgyzstan | Kazakhstan | Tajikistan | Turkmenistan |
|---|---|---|---|---|
| Uzbek zones | 222,300: kge 114,800, frg 40,600, ynk 37,300, adj 28,400, sxa 960 | 130,200: sjl 68,800, tas 58,800, pse 1,400, srv 1,200 | 32,600: srv 20,000, cbv 10,900, sjl 1,200 | 27,600: ure 20,200, nuk 6,700 |

The other way, the four neighbors hold 4,100 of Uzbekistan's people. Every other pair in Russia, the Caucasus and Central Asia is under 2,100 people, apart from Azerbaijan's `agj` with 5,000 of Armenia's, which stays (disputed list).

## Model and invariant
**Between two countries on a list, each zone ends where OSM's border runs.** A zone loses the land OSM gives to any other listed country, in the drawing and in the settling.
- `country_rules.OSM_BORDERS`: one file (`data/raw/worldplan/osm_borders.fgb`, each country's outline cut into cells of one degree) and the set of countries it is used for. Stage 2 adds countries to both.
- **It only takes foreign land away. It never cuts a zone to its own outline** ("in", as `LINES` does for Bhutan). Two reasons:
  - An outline in OSM can have a gap, where a relation is broken in the map file (Fergana District, Manas District). "In" would drop those people; this leaves them where they are.
  - Kyzyl-Kiya (56,870 people) moves from `kcd` to `llk`, as wanted. batch-ready tried Kyrgyzstan as "in": the town stayed in `kcd`, which also took 15,354 more people from `llk`.
- **Why not more `LINES` entries**: countries that share a file there count as one side when land is settled. Kyrgyzstan, Tajikistan and Kazakhstan would stop being kept apart from each other.
- Between a listed and an unlisted country (Russia, China, Afghanistan, Iran) nothing changes: Natural Earth in the settling, no cut in the drawing. Tried on 14 zones along those borders (`cmp2.log`: `pvl uln qos smy atu tld wek byr cje blb gkd kcd bkd qab`): against today's code only `kcd`, `cje` and `qab` change, each on a listed border.
- Between two listed countries, Natural Earth still decides where no outline covers the land.
- `LINES` stays as it is for Israel, Palestine, India and Bhutan. Stage 2 moves India, Nepal, Bhutan and Bangladesh over; the first two stay for good.

**A second, small fix in the settling.** A gap between two zones goes to the zone with the longest edge. When the line puts that gap in the other country, today it is dropped and lies in no zone.
In the first drawing that left 6,600 people outside, 1,600 of them on the edge of Sokh. Now such a gap goes to the zone with the longest edge on its own side.

## The line file
- Made by a new tool, `tools/country/osm_borders.py`, from my model `scratch/wline/mkline.py`: each country's level 4 relations, and lower levels where one of those is missing. A relation belongs to the country that has most of its land in Natural Earth.
- By hand in the tool, each with its reason: Shohimardon (relation 2560214) and Jangail (18606887) are Uzbekistan's, since no whole Uzbek relation holds them; Lotfabad is Iran's, though Natural Earth puts it in Turkmenistan; the gaps left by Fergana District (545 km2, Uzbekistan) and Manas District (1,025 km2, Kyrgyzstan) go to their country.
- **Format: a map file (.fgb), one row per cell: `iso` and the shape.** Each outline is cut along whole degrees. As one outline per country in JSON, stage 2's 21 countries would be 44 MB, read in 6.4 s by every build.
  Last step of the tool, model `scratch/wline/mkcells.py`. The tool also joins each country's cells again and stops if that isn't the outline it cut.
- **It is made already:** `scratch/wline/osm_borders.fgb`, 2.8 MB, 642 cells. Joined again, each country has the same area, parts and holes as before.
- **Who and when: the orchestrator copies it to `data/raw/worldplan/osm_borders.fgb` and removes the .geojson there, before the builder is started.** Nothing reads that name today, so this can be done at once, also while batch 5 runs. The builder's tests open it, and a worker can't write under `data/`.
- After landing, world data runs the tool with `--out` into scratch and compares it with that file (the same outlines once each country's cells are joined).

## Code
`osm_units.py`:
```python
@cache
def osm_borders():
    """(countries, shapes, index) of the cells of the countries in country_rules.OSM_BORDERS, as OSM draws them (T-8787)."""
    path, listed = country_rules.OSM_BORDERS
    d = pyogrio.read_dataframe(path)
    d = d[d.iso.isin(listed)]
    if missing := listed - set(d.iso):
        raise SystemExit(f"{path.name} has no outline for {sorted(missing)}")
    shapes = d.geometry.to_numpy()
    return d.iso.to_numpy(), shapes, shapely.STRtree(shapes)

def osm_land(countries, bounds):
    """OSM's land of those countries within the box. Every cell in reach is joined, so no cell edge is left in it."""
    isos, shapes, tree = osm_borders()
    parts = [clip(shapes[k], *bounds) for k in sorted(tree.query(shapely.box(*bounds))) if isos[k] in countries]
    parts = [p for p in parts if not p.is_empty]
    return unite(parts) if parts else shapely.Polygon()

def beyond(own, bounds):
    """The land OSM gives to listed countries not in own; none when own holds no listed country."""
    listed = country_rules.OSM_BORDERS[1]
    return osm_land(listed - own, bounds) if own & listed else shapely.Polygon()
```
- `foreign_land(own, bounds)`: as today when `own` has no listed country. Otherwise the union of three parts (corrected after the check, `scratch/wline/draw.py`):
  1. Natural Earth's land of every foreign country that isn't listed, whole;
  2. Natural Earth's land of every foreign listed country, minus `osm_land(listed, bounds)`, all outlines within the box;
  3. `beyond(own, bounds)`.
  `zone_borders.own_side` needs no change.
- `line_cut`: at the end, the outline minus `beyond(set(row["units"]), whole.bounds)`, with a line in the log.

`zone_borders.settle`: `at_home(i, p)` (the part of a gap that is zone i's country's, if it is most of it), and the choice of another owner when that is empty, for gaps of 0.1 km2 or more (`RECLAIM_MIN_KM2`; asking it for every hair-thin gap along a border made settling half as long again). Tried code: `scratch/wline/zb_try.py` against master, about 10 lines. T-8745 is on master since 1d708a0e8.

## Steps, in order
1. The orchestrator copies the line file (above). Now.
2. Builder: the code, the tool, the tests, the docs. T-8745 is on master.
3. World data: compare the tool's output with the file. Land it before batch 6 starts.
4. `scratch/batchready/apply.py 6 --go`, then **`scratch/wline/uz-edit.py --go`** (after `bgdparked/edit.py`; dry run passes): two rows.
   - `llk`: plan people 410,301 -> 510,619. Without it the gate would read about 1.35 (warning from 1.2, stop at 1.5), with it about 1.08.
   - `sjl`: center [68.5054, 40.8438], in Kazakhstan, -> [68.7713, 40.5026], Guliston, the densest square km of its own land.
   - **`kge`, `frg` and `sjl` keep their plan people.** The gate compares the pack's people, which follow the census, with the plan's. By that measure they come out at 0.98, 0.95 and 1.08. Lowering `sjl` to its satellite figure would give 1.23, a warning it doesn't have now.
5. Build `scratch/batchready/build-6-uz.txt` (107 zones) as one job. The 11 Uzbek zones (`kge frg ynk adj sjl tas pse cbv ure nuk srv`) and the 8 that take the land (`kcd szk llk aky mkr pnk ghf blz`) must be in the same job: a zone cut alone leaves its land in no zone.
6. Check (see Done).

## Test drawing
23 zones drawn and settled together, with the tried code, batch 6's own plan edits and the corrected settling (`scratch/wline/draw-uz3.log`, outlines in `work/uz3/zones.json`). Lakes left out.
- **No zone holds anyone of another listed country.** 48 people who were in a zone are in none afterwards (178 km2 of the Kyzylkum, `mkr`'s today).
- 44,000 people who are in no zone today come into one: 23,000 by Kuvasay (72.00, 40.29) to `frg`, 17,700 near Kokand (70.98, 40.49) to `bdv`, 2,800 at (71.62, 40.23) to `frg`. The large gains of `nuk` and `srv` are batch 6's own edits.

| Zone | People now | After | After, as the gate sees it / plan |
|---|---|---|---|
| kge Kurgantepa | 959,000 | 844,000 | 0.98 |
| tas Tashkent | 4,585,000 | 4,527,000 | 0.99 |
| sjl Sirdarya | 1,014,000 | 944,000 | 1.08 |
| ynk Yangikurgan | 1,170,000 | 1,133,000 | 1.10 |
| adj Andijan | 1,355,000 | 1,327,000 | 1.03 |
| ure Urgench | 1,277,000 | 1,257,000 | 0.99 |
| frg Fergana | 783,000 | 770,000 | 0.95 |
| cbv Chust | 499,000 | 488,000 | 0.97 |
| llk Leilek | 415,000 | 511,000 | 1.08 with the new plan people |
| mkr Maktaaral | 1,245,000 | 1,375,000 | 0.99 |
| szk Suzak | 865,000 | 930,000 | 1.01 |
| aky Aksy | 578,000 | 613,000 | 1.06 |
| kcd Kara-Suu | 1,556,000 | 1,580,000 | 1.05 |
| blz Boldumsaz | 1,261,000 | 1,286,000 | 0.96 |
| pnk Panjakent | 951,000 | 971,000 | 0.94 |
| ghf Ghafurov | 1,199,000 | 1,211,000 | 0.91 |

Warnings that are there today and stay: `pse` 1.45, `srv` 1.34. **`nuk` needs a look after batch 6's edits**: 1.48 against today's row, and the gate stops at 1.5. Its four new districts must bring their people into the row (batch 6's edit does that by its specs; check the number).

**Exclaves.** Each lies wholly in one zone in the drawing, none in no zone.

| Exclave | Country | km2 | Zone today | Zone after |
|---|---|---|---|---|
| Sokh | Uzbekistan | 224.3 | frg | frg |
| Shohimardon | Uzbekistan | 45.2 | frg | frg |
| Chon-Gara (Qalacha) | Uzbekistan | 4.2 | frg | frg |
| Jangail | Uzbekistan | 0.7 | llk | frg |
| Vorukh | Tajikistan | 144.5 | isd | isd |
| Western Qalacha | Tajikistan | 5.4 | isd | isd |
| Sarvan | Tajikistan | 9.1 | cbv | ghf |
| Barak | handed over, Uzbekistan in OSM | - | kge | kge |

## What the player will see
Border towns such as Saryagash and the Kyrgyz side of the Fergana valley belong to their own country's zone, with their people, jobs and trips. Lines and stations stay where they are.

## Production files
- `trainworld/pipeline/country_rules.py` (`OSM_BORDERS` and its comment)
- `trainworld/pipeline/osm_units.py` (`osm_borders`, `osm_land`, `beyond`, `foreign_land`, `line_cut`)
- `trainworld/pipeline/zone_borders.py` (`settle`)
- `trainworld/pipeline/test_zone_borders.py` (four tests)
- `trainworld/tools/country/osm_borders.py` (new)
- `trainworld/pipeline/world_plan.json` (rows `llk`, `sjl`; data, on master under the lock)
- `trainworld/docs/zones.md` (the rule, beside "India against Nepal and Bhutan")
- `trainworld/docs/world-run.md` (the `LINES` sentence, and which side a gap goes to)
- `trainworld/docs/data-register.md` (the five countries' rows: the line, OSM, ODbL)

## Readers
Readers of `foreign_land`: `zone_borders.own_side` only. Readers of `line_cut`: `osm_units.build` only. Owner of the list: `country_rules.py`.
Derived state: `osm_borders.fgb`, made again only when one of its countries' map files is read anew.

## Deletes
None in stage 1. After the run passes: `scratch/wline/work/`.

## Done
- `venv/Scripts/python.exe -m unittest discover -s trainworld/pipeline -p "test_zone_borders.py"`, and the same for `test_osm_units_cut_packs.py` and `test_osm_units_held.py`. All 49 of today's tests pass with the tried code.
- **The cells change nothing** (`scratch/wline/both.py`): the 23 zones drawn and settled both ways come out the same, with the same parts and holes (largest difference 0.00000000005 km2), 184 s of settling against 224 s. The same holds for 649 random boxes along the borders, most of them over a cell edge.
- Four new tests, written and passing in `scratch/wline/test_try.py`: seven places on the right side and refused to the other (Sokh, Shohimardon, Vorukh, Sarvan, Barak, Saryagash, Uzgen); an unlisted pair still on Natural Earth; a gap on the other side of the line goes to that side's zone (fails without the fix). A fourth: a piece at (78.673, 52.447), which OSM gives to Kazakhstan and Natural Earth to Russia, stays Russia's in the settling, as today.
- After the run, `exact.py UZB KGZ KAZ TJK TKM` on the new packs: no built zone holds 1,000 people of another listed country, and the exclaves are where the table says.
- No goal in GOALS.md is touched. Estimate: 1 hour to build and land (Sonnet). In the run: 15 more full builds x 95 s = 24 core-minutes, about 6 minutes at 4 cores. Settling costs about what it does today: 225 s of one core against 211 s for 14 zones with long borders. `at_home` is cached for that reason.

VERDICT: simplest

# Stage 2: the rest of the world

Written 2027-01-02, on stage 1's built code (`.tw-trees/rowsfollow`). Scripts in `scratch/wline/`.
Measured for every pair of neighbors whose map files are on disk: `exact.py`, then `net.py`, which leaves out land that the holder's own outline claims too. Without that, border communes that lie in the neighbor's map file gave false cases (Bernardo de Irigoyen in Argentina, Riehen in Switzerland, Erching in France).
**Not measured:** Yemen, Libya, Sri Lanka, Papua New Guinea and most of Africa south of Egypt have no border relations on disk. By the rough line only Saudi Arabia's `abr` stands out there (52,000 people of Yemen), and that line overstates many times over. Measure a country when its map file is read.

## Finding
**3,596,000 people worldwide are in a zone of the wrong country, in 116 pairs of countries.** 790,000 of them are disputed or deliberate and stay. Of the other 2,806,000, **a list of 21 countries covers 98%**.

| # | Zones of | hold people of | People | Largest holders | What happens |
|---|---|---|---|---|---|
| 1 | India | Bangladesh | 1,736,000 | dit 457,000, zik 402,000, soj 122,000 | T-8756's rows and builds |
| 2 | Palestine | Israel | 476,000 | ram | deliberate, stays |
| 3 | India | Pakistan | 450,000 | mdr 228,000, jau 69,000, ghr 59,000 | 194,000 fixed, 256,000 in Kashmir stay |
| 4 | Uzbekistan | Kyrgyzstan | 222,000 | kge 115,000 | stage 1 |
| 5 | Uzbekistan | Kazakhstan | 130,000 | sjl 69,000, tas 59,000 | stage 1 |
| 6 | China | Vietnam | 116,000 | qie, jgx, fsu, about 37,000 each | job Southeast Asia |
| 7 | Thailand | Laos | 52,000 | mkh 50,000 | job Southeast Asia |
| 8 | Iran | Azerbaijan | 49,000 | mbu 37,500, grm 11,300 | job Iran |
| 9 | China | Myanmar | 47,000 | lcg 24,000, mng 16,000 | job Southeast Asia |
| 10 | Vietnam | Cambodia | 38,000 | hot 13,000, cup 10,000 | job Southeast Asia |
| 11 | Uzbekistan | Tajikistan | 32,000 | srv 19,000, cbv 11,000 | stage 1 |
| 12 | Argentina | Paraguay | 30,000 | foo | job Paraguay |
| 13 | Uzbekistan | Turkmenistan | 28,000 | ure 20,000 | stage 1 |
| 14 | Finland | Aland | 27,000 | aan | not a fault: Aland is Finland's |
| 15 | Thailand | Myanmar | 27,000 | mso 19,000, mpr 7,500 | job Southeast Asia |

- Every pair below these is under 11,000. `ktx` fell from 492,000 to 80,000 when batch 5's extra round built it.
- Too small to rebuild shipped zones for, and not on the list: Syria and Lebanon 8,600, Bosnia and Croatia 8,000, Brunei and Malaysia 7,100 both ways, Belgium and Germany 4,400, Iraq and Syria 4,200, Syria and Jordan 3,300, and smaller ones.
- `obe` (Argentina) is fine: the 28,000 people of Brazil in my first count are Argentina's own towns.

**Disputed or deliberate. They stay as they are; how they are drawn is Anita's:**

| Where | Zones | People |
|---|---|---|
| East Jerusalem and the West Bank line (her choice, 2026-11-10) | ram | 476,000 |
| Kashmir, Indian zones over the Line of Control | mdr, bmu | 256,000 |
| Kashmir, Pakistani zones over it | rwa, gil | 3,800 |
| Northern Cyprus and the British bases | kyp | 10,100 |
| Gaza's side of Rafah | rfa | 7,300 |
| Azerbaijan and Armenia | agj | 5,000 |
| Israel's line with Lebanon, and the Golan | hif, skb, auw | 3,500 |
| China with India | cga, tnr, kru | 1,800 |
| Russia and Ukraine | bey | 1,700 |
| Western Sahara | not measured, no map file | |

## Design
**The list: stage 1's five, and IND NPL BTN BGD PAK, CHN VNM LAO THA KHM MMR, IRN AZE ARM, ARG PRY.**

1. **Pairs left alone: a third part of `OSM_BORDERS`**, `{AZE, ARM}`, `{CHN, IND}`, `{CHN, BTN}`. Between the two, Natural Earth decides in the settling and the drawing isn't cut, as for a country that isn't listed.
   One function, `across(own)`: the listed countries whose land zones of `own` lose, which is none when `own` has no listed country. `beyond` uses it in place of `listed - own`, and `foreign_land` in place of its own `listed`; the outlines it subtracts stay those of the whole list. Tried: `scratch/wline/mkd6.py`.
   `osm_borders()` unpacks `OSM_BORDERS` as two values today; it needs three.
2. **Kashmir and Jabrayil are gaps in the line file.** Where no outline covers the land, it stays as it is; stage 1 works that way already. The tool gets a list of relations that belong to no outline, each with its reason, and none of their lower relations may fill them either:
   - Jammu and Kashmir 1943188, Ladakh 5515045, Azad Kashmir 3780130, Gilgit-Baltistan 357995. The rest of the border between India and Pakistan follows OSM. That includes `jau`'s 69,000 people by Sialkot, in Pakistan's Punjab, which India doesn't claim.
   - Jabrayil District 7861847 (Azerbaijan). `grm` holds 99 km2 of it with 9,345 people by the satellite count. They are displaced people spread over the ruins: the 2019 census found 420 in the district, the satellite count has 85,000 (notes/T-3764.md). So the piece stays with `grm` and no row names it. The other 2,000 people of `grm`'s lie in Beylagan and go to `agj`.
3. **The tool has its own list of the 21 countries.** `OSM_BORDERS` names only the ones switched on, so the tool can't take its list from there. It stops when a country that is switched on isn't on its own list.
4. **The tool: where two outlines overlap**, the land goes to the country that has it in a level 4 relation. Where both do, it becomes a gap. Without this Cambodia gets Khanh Binh (39,800 people of Vietnam) and Myanmar gets Jiegao (21,000 of China).
5. **The tool: writing the live file needs its own flag.** Without `--live` or `--out FILE` it stops. Today leaving out `--out` overwrites the file that builds read.
6. **`LINES` keeps only Israel and Palestine in the end.** India and Bhutan stay in it until the India job's countries are switched on, and leave it in that same change, together with the `line` command of `himalaya_units.py`. Before that, India's zones would have no line at all toward Nepal and Bhutan. Bangladesh never enters it.
   **The orchestrator deletes `data/raw/worldplan/osm_npl_btn.geojson`** after that change has landed. This replaces T-8756's step 2; its rows, build list and order stay.
7. **`zone_borders.waiting()`**: a detached piece isn't listed when both zones are built and the owner's own plan units cover more of it than the host's (`ou.row_extents` of those rows, `raw=True`, one comparison). Tried on batch 5's twelve (`kept.py`): all twelve go, 1.4 s. A piece on the host's units, or on nobody's, is still listed.
8. **`settle`, who gets a gap on the other side of a border: the reviewer is right.** An inland gap is only ever offered to a zone that touches it, so a zone 100 m away can win it and then never take it. Use one tolerance for both the test and the edge length: `TOUCH` for a gap on the coast, `SHARED` inland. On the 23 zones of stage 1 nothing changes (`tol.py`); in a made-up case the gap goes to the zone that touches it, where today's code leaves it in no zone (`tol2.py`).

## Jobs, in order
**A zone that loses land and the zone that takes it must be built in one job**, or the land is in no zone in between. So a group of countries goes on the list just before its job. The line file holds all 21 from the start; only the countries in `OSM_BORDERS` are read from it.
**Stage 2's code lands with Paraguay's two countries switched on.** Each later group is a change of one line in `country_rules.py` (India's also takes IND and BTN out of `LINES`).

| Job | Countries switched on | Zones | When |
|---|---|---|---|
| Paraguay | ARG PRY | foo enc asu, after batch-ready's `apply.py pry`. `foo` goes back into `build-8.txt` | in batch 8; stage 2's code lands before it |
| Iran | IRN AZE ARM | mbu grm sgv agj aat | with or after batch 7 |
| India | IND NPL BTN BGD PAK | T-8756's list (`build-ind.txt`). Pakistan: ghr mkt sda btl bde fio jad mjt jau, and bwg hro foa dep cbq skg kbd mcq mcv cbu nrl zaf psr sia. Nepal: bfb neg mhr khn nut mhi | an update of its own, after batch 5 |
| Southeast Asia | CHN VNM LAO THA KHM MMR | fsu jgx qie wmi lcg mkh meb mso hot cup rah duc trg thc, and hlo baq cba huu tgy cmh tkh svn hpa prs bti cuk mmo sng veg | after batch 8 |

- Who is in: a zone that holds 1,000 or more people of the other country, and a zone that gets back 1,000 people or 5 km2 (T-8756's rule).
- **Left out on purpose: `teo mpr dai dib mnh tdo`**, 22,000 people. The land they hold is in districts no row names, so the cut would leave those people in no zone. The districts are listed at the end of `scratch/norow/left.md`; name them in a row before one of these zones is built again.
- **`mng` waits too** (16,000 people of Myanmar): `bmo` (Bhamo), which takes the land, is parked at the gate for too many jobs in one cell (97.5949, 23.8294). Build the two together once that is solved.
- Also left out, 2,700 to 6,500 people each: `hom yni tnr`. They wait until they and their neighbor are built for another reason.
- Cost: 3 + 5 + 29 + 29 = 66 builds besides T-8756's, x 95 s = 105 core-minutes, about 26 minutes at 4 cores. No map file has to be fetched.
- Settling takes longer where a border is a river: the three Paraguay zones took 515 s of one core against 383 s with master's code. Long river borders were slow already.

## Test drawings
Plan rows as they are today, lakes left out (`draw5-*.log`). In all of them nobody of another listed country is left over the line, and every center stays in its zone.

| Zone | People now | After |
|---|---|---|
| foo Formosa | 593,000 | 564,000 |
| asu Asuncion | 2,034,000 | 2,039,000 |
| mbu Marand | 403,000 | 361,000 |
| sgv Sharur | 436,000 | 474,000 |
| aat Ararat | 457,000 | 467,000 |
| ghr Gharsana | 1,441,000 | 1,382,000 |
| mkt Muktsar | 2,447,000 | 2,422,000 |
| mkh Nakhon Phanom | 591,000 | 541,000 |
| cmh Champhone | 1,000,000 | 1,035,000 |
| mso Mae Sot | 502,000 | 483,000 |
| hpa Hpa-An | 1,180,000 | 1,199,000 |
| qie Qinbei | 1,916,000 | 1,879,000 |
| hlo Ha Long | 716,000 | 754,000 |
| thp Thimphu | 802,000 | 803,000 |

- Pilar (25,400 people) is in no zone in the drawing, because `enc` names it only after `apply.py pry`. So that edit comes first.
- `ghr`, `mkt` and `mkh` left 62,000 and 16,000 people in no zone, because `bwg`, `hro`, `cbq` and `tkh` weren't drawn. They are in the jobs above.
- `mbu` ends at 0.88 of its plan people by the gate's measure (0.98 today). No row needs new people.
- Bhutan comes out the same as with `LINES` to within 16 km2 and 800 people.

## What the player will see, stage 2
Border towns are in their own country's zone: Savannakhet's side of the Mekong in Laos, the Vietnamese side by Mong Cai, Pilar in Paraguay, Julfa in Azerbaijan.

## Production files, stage 2
- `trainworld/pipeline/country_rules.py` (`OSM_BORDERS`; `LINES` with the India job)
- `trainworld/pipeline/osm_units.py` (`osm_borders`, `across`, `beyond`, `foreign_land`)
- `trainworld/pipeline/zone_borders.py` (`waiting`, and `settle` for point 8)
- `trainworld/pipeline/test_zone_borders.py`
- `trainworld/tools/country/osm_borders.py`, `trainworld/tools/country/himalaya_units.py` (its `line` command goes with the India job)
- `trainworld/docs/zones.md`, `trainworld/docs/world-run.md`, `trainworld/docs/data-register.md`

Line file: world data runs the tool with `--out` into scratch for all 21 countries (about 10 minutes, one core), compares it with `scratch/wline/osm_borders2c.fgb` (28 MB, 3,287 cells), then writes it with `--live`. They differ only where mine still has the overlap of Thailand and Myanmar (162 km2, nobody there), and in Jabrayil and Kashmir if a lower relation fills them. This comes before the builder's last tests, which open the file.

## Done, stage 2
- The border tests pass, with four more. Those on countries that aren't switched on yet patch `OSM_BORDERS` to all 21 and call `osm_borders.cache_clear()` before and after. All points below hold on the built code (`pt.py`).
  - A pair left alone stays on Natural Earth: (46.497, 39.115) is Azerbaijan's and refused to Armenia. Without the exception OSM's line turns it round.
  - Kashmir stays as it is: (74.124, 33.115) is India's and refused to Pakistan, as today. OSM gives it to Pakistan, so this fails if Azad Kashmir gets into the line file.
  - `waiting` lists a detached piece on the host's unit, and not one on the owner's.
  - An inland gap goes only to a zone that touches it (the case of `tol2.py`).
- `test_unlisted_pair_stays_on_natural_earth` uses India and Pakistan today, which go onto the list. It moves to France and Germany, which stay off it: (7.74, 48.58), Strasbourg, is France's and refused to Germany.
- After each job, `exact.py` and `net.py` for its countries: no built zone holds 1,000 people of another listed country, apart from the pairs left alone, Kashmir and Jabrayil.
- No goal in GOALS.md is touched. Estimate: 1 hour to build and land (Sonnet), and a check first, since it changes the list for 16 countries.

VERDICT stage 2: simplest. One list and one file replace T-7722's line and the one T-8756 planned.

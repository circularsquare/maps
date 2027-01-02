# T-8787 plan: a country's zones end at OpenStreetMap's border

Planned 2027-01-02 by the planner of T-8745, T-8755 and T-8756 (agent a87f9643db0d568ea). No code, plan row or file under `data/` was changed.
Scripts and outputs: `C:\Users\anita\projects\maps\artifacts\trainworld\scratch\wline\`. People are GHSL 2020 unless a line says otherwise.
Track rules, edit time, game controls and saves: don't apply (no app or sim code).

**Stage 1, for batch 6: Uzbekistan, Kyrgyzstan, Kazakhstan, Tajikistan, Turkmenistan.** This file plans it in full.
**Stage 2: the rest of the world**, same code, more countries in the list. Planned at the end of this file once the worldwide table is in.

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

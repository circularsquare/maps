# T-7722 plan: Indian zones give back Nepali and Bhutanese land, inside batch 5

Planned 2027-01-01 by agent t7722-plan against master 1a6dec230. Nothing was built. Scripts and outputs: `C:\Users\anita\projects\maps\artifacts\trainworld\scratch\t7722\`.
The forecast drew 42 zones with today's `osm_units.build` into that folder and settled them with `zone_borders.borders`, lakes left out (their cache is gone).
People without "census" are GHSL 2020. Track rules, edit time, game controls and saves: don't apply (no app or sim code).

## Finding: a full build alone gives nothing back
- `osm_units.held_land` only sees units of the row's **own** countries (`other_units` loops over `row["units"]`), so an Indian build never sees a Nepali unit.
  T-3764-himalaya.md is wrong there.
- The land comes from geoBoundaries' Indian units, which run up to 5 km over the line. Where OSM has no matching relation, the build fills from them (`mhi`: all six units).
- In `settle` the earlier plan row wins an overlap, and India's rows (1709-2052) come before Nepal's and Bhutan's (5009-5026).
- Forecast with both sides built in full and no change: people of Nepal and Bhutan in Indian and Chinese zones **227,800 -> 240,600** (`dap` passes 41,000 to `maz`). No hole, no gain.

## Model and invariant
**India's zones end, and Bhutan's begin, at the line OSM draws for Nepal and Bhutan.** The mechanism exists: `country_rules.LINES`, built for Israel and Palestine, read by
`osm_units.line_cut` (drawing) and `zone_borders.own_side` (settling). Two entries and one file; no new rule.
- `"IND": (RAW / "osm_npl_btn.geojson", "out")`, `"BTN": (the same file, "in")`.
- Bhutan needs its entry: without it Lhamoyzingkha (2 km2, 253 people) falls in no zone, because Natural Earth calls it India.
- Nepal needs none: its units follow OSM, and "in" would redraw its inner borders.
- **Samdrup Jongkhar needs no hand fix**: the line covers it.
- Why nothing simpler: with no entry nothing moves (above). Passing foreign units to `held_land` misses everything under a tenth of a unit, Samdrup Jongkhar first.
- Kalapani stays as shipped: OSM's line leaves it with India.

Forecast with the line: 227,800 -> **4,036**, of which 2,697 in China's `tnr`. The rest is strips under 3 km2 in zones not rebuilt (`kkr` 318 people, `mjh` 286, `jlp` 254).
People in no zone along the line: 8,988 -> 8,705, nearly all in Arunachal and there today.

## Steps, in order
**Who does what (from the check, 01-01).** World data: the line file is on disk already (`data/raw/worldplan/osm_npl_btn.geojson`, copied from `scratch/t7722/line2.geojson` on 01-01, read by nothing until the two
entries land), the `bfb` edit in `world_plan.json` under the `plan` lock after landing, the links to the map files, the build, `check.py after`. The builder: the two `LINES` entries, the `line` command and the docs.
Its `line` takes `--out`, and its proof is a file in its scratch folder equal in shape to the one on disk (area of the difference 0); it can't run scripts in `tools/` subfolders itself, so world data runs that proof
on the tree before the review. It writes nothing under `data/`.
1. **Line file first**: `himalaya_units.py line` writes `data/raw/worldplan/osm_npl_btn.geojson` from `data/raw/osm/asia_{nepal,bhutan}.admin.fgb` (levels 4 to 7 inside the country,
   about 32,000 points) joined with the shipped `thp` outline, since OSM's cache lacks about 1,100 km2 of Bhutan. Model: `line.py` and `line2.py` in the scratch folder.
   It must be on disk before the LINES entries land: every Indian outline opens it.
2. **Land the code**, then the one plan edit, with the `plan` lock held: row `bfb` (Butwal) gains NPL unit `92635248B22756811545273` Marchawari, in no row today. Add its name to
   `unit_names`, people 2,376,095 -> 2,416,975, `bbox` south edge 27.336 -> 27.33, and `source.hand_edit`.
3. **Map files**: link `asia_nepal` and `asia_bhutan` from `data/undo/keep-osm` with India's. Nothing to download.
4. **One build job** (`world_run.py build T-6033 <list>`) with India and Nepal and Bhutan together. Order inside it doesn't matter, since `prepare` draws and settles everything
   before the first pack is built. Split over two jobs it breaks: a side built first is cut along the other's old outline.

`to_build` can't name these zones (it compares shipped outlines), so add them by hand:

| | Already in batch 5's list | Add |
|---|---|---|
| India | dhk maz dmr nut cch tmu gab kcu tus oda mhi | **dap nrp khn nug mtx faa sup** |
| Nepal | bfc ghh | **bfb bmd ith kcg neg jnk lbm** |
| Bhutan | thp | |

`sup` and `faa` are there as takers: `nrp` gives `sup` 1.4 km2 with 565 people, and `cch`, in the batch already, gives `faa` Kalchini (227 km2, 10,000 people).
Left out: `jlp kkr cua` (575 people, no town) and `dhg pkr bfd pcu` (nothing to gain).

## A hole in batch 5's own list (not this task, same job)
When a full build gives land back to another zone of its country, that zone must be built too, or the land is in no zone. `takers.py build5` forecasts 33 zones missing from the
list (`takers-build5.txt`). `faa` and `dap` are in the table above. The other 31:
bbn biv bmn brp bwl cxx fal gov hbr kbs kma kpo loh mbc mcj mhg mwa njb ped pip pnj pnv sfo sfp srr tnu tnx ujj umk wac wra.
- Biggest: Shigar 1,107 km2 (`sfp`), Washuk 972 (`pnj`), Nag 911 (`kbs`), Pipad Shahar 585 (`mbc`). About 49 core-minutes, 12 minutes at 4 cores.
- Why: `to_build` names zones whose border changes, never the takers of `held_land`'s cut. Batches 3 and 4 may have left the same holes; `takers.py <ids.json>` on their lists tells.
- `maz` also lets go of Banglabandha in Bangladesh (6 km2, 4,845 people). No row holds that unit and `pch` isn't in the list: give `pch` the unit and build it, or it is in no zone.

## Solve and time
- Solve regions: India's `uttar`, `bihar`, `west`, `assam`; `bfb-np` (Nepal, 18 zones) and `thp-bt`. All are in batch 5 by notes/big-data-run.md's table, so **no solve is added**.
  Check that the solve command names NP and BT; if it doesn't, add them (308 s and 25 s on 12-24, plus their gate).
- **Added: 14 full builds x 95 s = 22 core-minutes, about 6 minutes at 4 cores, and about 3 more for drawing them one by one. Call it 10 minutes.** Routed drives may add a few where a center moves 1 km.

## Check after the build
`venv\Scripts\python.exe artifacts\trainworld\scratch\t7722\check.py after` (2 minutes, one core, reads only). `check-before.json` was saved on 01-01.
- It prints each zone's people before and after, how many of Nepal's and Bhutan's people another country's zone holds, the land in no zone along the line, and who holds six towns.
- PASS: no rebuilt Indian zone keeps 1 km2 or more over the line (`to_build`'s own size for a change), all six towns are in their country, and no more people are in no zone than before.
  Today it says LOOK: Kakarbhitta, Bhadrapur, Marchawari and Samdrup Jongkhar are in India.
- It counts people by pack cell, so a few hundred per zone remain beside an exact line. Its total today is 241,149.
- Before the builds start, search the run's `borders.log` for "for their rows' next build": every zone named in brackets must be in the job, or hold that land already.
- `check.py` covers only land along this line. For the 31 takers, run `gone.py` on the run's outlines or look at the biggest four on the map.

## What the player will see
Towns along Nepal's and Bhutan's southern edge belong to their own country, with their people, jobs and trips. Lines and stations stay where they are.

| Zone | People now | After (forecast) | | Zone | People now | After (census) |
|---|---|---|---|---|---|---|
| dap Darjeeling | 1,942,900 | 1,880,100 | | bfb Butwal | 2,364,500 | 2,417,000 |
| nut Nautanwa | 1,942,000 | 1,910,000 | | bmd Birtamod | 1,298,100 | 1,364,400 |
| nrp Narpatganj | 1,453,200 | 1,422,700 | | ith Itahari | 1,497,300 | 1,512,700 |
| khn Khuniyaon | 1,515,300 | 1,495,000 | | kcg Kalaiya | 2,039,100 | 2,072,200 |
| mhi Mihinpurwa | 1,788,100 | 1,772,000 | | neg Nepalgunj | 1,034,800 | 1,054,900 |
| tmu Tamulpur | 1,971,900 | 1,930,300 | | ghh Ghorahi | 1,595,300 | 1,613,300 |
| mtx Motihari | 1,398,700 | 1,390,500 | | jnk, lbm | 1,835,200, 1,474,300 | 1,842,600, 1,476,900 |
| faa Falakata | 857,800 | 868,300 | | thp Thimphu | 761,300 | 777,200 |

**Outline changes across the two borders are border land only.** The biggest is `dap`, minus 332 km2 of 5,198, about 220 of it empty mountain that goes to `ith`.
**Bigger changes in the same job come from batch 5, not from this**, each zone taking back its own plan unit: `prp` gives Bijuwa to `kug` (329 km2, 66,000 people), `cch` gives
Kalchini to `faa` (227 km2), `tmu` gives Sualkuchi and Bihdia to `guw` and `dlg` (about 190 km2), `dhk` and `dmr` trade land with about 50,000 people.

## China's tnr: wait for China's next run
- Tibet isn't in batch 5, so it would add a solve region and a map file outside the 75 (asia/china/tibet, 51.3 MB on 2026-12-31, not on disk).
- It holds 1,745 km2 but 2,700 people, and the sources disagree: Natural Earth puts all but 4 km2 of it in China, as geoBoundaries does; OSM puts it in Nepal.
- It can't share India's file in LINES: `own_side` treats countries with one file as one side, which would drop the India-China line. It needs a file of its own.

## Production files
- `trainworld/pipeline/country_rules.py` (`LINES`: two entries and a two-line comment)
- `trainworld/tools/country/himalaya_units.py` (`main`, new `line`)
- `trainworld/pipeline/world_plan.json` (row `bfb`; data, on master under the lock)
- `trainworld/docs/world-run.md` (the `LINES` sentence under "The world plan": India and Bhutan too)
- `trainworld/docs/data-register.md` (Nepal's row: "Indian packs still hold some Nepali land" goes; India's and Bhutan's rows name the line, OSM, ODbL)
- `trainworld/notes/T-3764-himalaya.md` (the `held_land` claim), `trainworld/notes/zone-fixes-by-country.md` (Bhutan's line on Samdrup Jongkhar)

## Readers
Readers of `LINES` (grep): `osm_units.py:587-590` line_cut, `zone_borders.py:48-50` own_side, `world_plan.py:70` re-export. Owner: `country_rules.py:52`.
Derived state: the line file, made again only when Nepal's or Bhutan's map file is read anew.

## Deletes
None in code. After the run passes: the scratch folder's `work/` and `zones_*.json`.

## Done
The line file is written; `pipeline/test_zone_borders.py` and `pipeline/test_osm_units_cut_packs.py`, `pipeline/test_osm_units_held.py` pass as on master; `check.py after` says PASS; the freeze is publishable. No new test: `line_cut` and `own_side` are unchanged.
No goal in GOALS.md is touched. Estimate: 25 minutes to build and land (Sonnet or Neon, the scratch scripts are the pattern), then the 10 minutes in the run.

VERDICT: simplest

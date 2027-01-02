# T-8756 plan: India's zones give back Bangladesh's land, at OpenStreetMap's border

**No builder (2027-01-02): T-8787's stage 2 takes over this plan's line file and `LINES` change (step 2). Its plan rows, its build list and their order stay.**

Planned 2027-01-01 by the planner of T-8745 and T-8755 (agent a87f9643db0d568ea). Nothing was built, and no code or plan row was changed.
Scripts and outputs: `C:\Users\anita\projects\maps\artifacts\trainworld\scratch\bdline\`. People are GHSL 2020. Zones of batch 5 were measured on their settled outlines of 01-01 evening, all others on their shipped packs.
Test drawings used today's `osm_units.build` and T-8745's settling (`scratch/gaps50/zone_borders_try.py`), lakes left out.
Track rules, edit time, game controls and saves: don't apply (no app or sim code).

## Finding
- **2,148,000 people of Bangladesh are in Indian zones**, in 22 zones with 1 km2 or more each. The earlier figure for seven zones (about 340,000) counted only land that a Bangladeshi plan row names, by geoBoundaries' rough lines.
- **30 Bangladeshi unions with 849,000 people are in no plan row at all**, because the planner took them for India's: all of Patgram with Dahagram, Raumari, half of Bhurungamari, four unions of Hatibandha, and others.
  The line alone would leave most of that land in no zone. T-8745 only places unnamed land up to 50 km2, and Patgram alone is 235 km2. T-8755 doesn't cover it either. So these units go to rows by hand (step 3).
- The other way round, Bangladesh's zones hold 4,100 people of India, 3,700 of them in `zai` (2.3 km2).

| Indian zone | Bangladesh's people | km2 | | Indian zone | Bangladesh's people | km2 |
|---|---|---|---|---|---|---|
| ktx | 492,000 | 310 | | maz (batch 5) | 27,400 | 48 |
| dit | 457,000 | 462 | | cch (batch 5) | 24,600 | 28 |
| zik | 402,000 | 466 | | bsn (batch 5) | 24,100 | 46 |
| soj (batch 5) | 123,000 | 156 | | dom (batch 5) | 17,600 | 34 |
| mha (batch 5) | 112,000 | 187 | | mti (batch 5) | 15,900 | 108 |
| myl (batch 5) | 109,000 | 90 | | krh | 14,000 | 20 |
| jlp | 70,700 | 81 | | tla (batch 5) | 11,200 | 492 |
| lla (batch 5) | 63,100 | 136 | | kcu (batch 5) | 8,800 | 9 |
| blu | 56,100 | 79 | | gap (batch 5) | 4,100 | 10 |
| gig | 46,800 | 18 | | rni | 530 | 20 |
| rng (batch 5) | 38,500 | 60 | | bgn eng dgg rna kng dhu rig muk | 83 together | under 0.4 each |
| nka | 29,600 | 62 | | | | |

ktx's row is from its shipped pack. Batch 5's last builds redo ktx with com, so measure it again first (step 1).

## Model and invariant
**India's zones end, and Bangladesh's begin, at the line OSM draws for Bangladesh.** Same mechanism as T-7722: `country_rules.LINES`, read by `osm_units.line_cut` and `zone_borders.own_side`. No new rule.
- **The line is OSM's eight divisions (admin level 4), and only those.** They are on disk (`data/raw/osm/asia_bangladesh.admin.fgb`): 167,160 km2 with the sea, no holes, no overlap with India's states in OSM, one gap of 0.11 km2.
  T-7722's levels 4 to 7 would be wrong here: they take in India's Karimganj district (172 km2 outside the divisions), whose point passes the Natural Earth test.
- **One file for all three countries**, `osm_npl_btn_bgd.geojson`, since a country has one path in `LINES`: `IND` "out", `BTN` "in", `BGD` "in". Nepal and Bhutan don't touch Bangladesh.
  A new name, so that a run still reading the old file doesn't get a different line halfway.
- **Bangladesh needs its "in".** Drawn both ways: without it `fug` keeps 7.8 km2 of India, `com` 7.4 and `nge` 0.4; with it all are 0. Land more than 3 km inside Bangladesh comes out nearly the same (`nge` gives up 6 km2 instead of 0.1).
  On its other side "in" ends Bangladesh at OSM's line with Myanmar, for zones there when they are next built.
- **Kashmir stays as it is**: no entry for Pakistan or China, and India's line there is still Natural Earth with today's corrections.

**Former enclaves.** OSM has the border as it is since the 2015 exchange: no holes, no Indian islands. What is left is Dahagram-Angarpota (18.9 km2, really Bangladesh's, joined by the Tin Bigha corridor) and one piece of 0.1 km2.
`dit` holds Dahagram today. In the test drawing it goes to `jld` as a separate part, and `dit`, `jlp` and `zik` come out in one piece.

**River border.** OSM's line is fixed, and the sandbanks on either side go to the country it names.
- Brahmaputra: `zik` gives `kgm` 63 km2 and 18,500 people (Saheber Alga), `clr` 45 km2 and 31,600, `gib` 13 km2 and 11,700.
- Ganges: `dhu` holds 1 person over the line. Its 14,000 came from geoBoundaries' rough line, so **`dhu` and its neighbor `gdg` leave the build list**. `rni` holds 20 km2 of sand with 530 people.

**Threshold: an Indian zone is rebuilt for this when it holds 1,000 or more people of Bangladesh.** There is nothing between `gap` (4,116) and `rni` (530), so the exact number doesn't matter.
The rest (`rni`, the eight slivers, about 600 people together) change whenever they are next built. A Bangladeshi zone joins when it gets back 1,000 people or 5 km2, or gets units in step 3.
- That puts 13 batch 5 zones on the list. They aren't slivers: together they hold 580,000 people, and `soj`, `mha`, `myl` and `lla` each hold more than `blu` or `gig`.

## Steps, in order
1. **Measure again once batch 5 is frozen** (1 minute each): `hold.py`, then `who.py`. In `hold.py` and `who.py` read every zone from `data/packs/`, no longer batch 5's settled outlines. Apply the threshold to that output; the list below is from 01-01.
   `com` joins only if it still gets 1,000 people or 5 km2 from `ktx` after batch 5's last builds.
2. **Line file first**, in `tools/country/himalaya_units.py line`: each country gets its levels (Nepal and Bhutan 4 to 7 as now, Bangladesh `["4"]`). `line --out` into scratch, then compare: Nepal and Bhutan equal to `osm_npl_btn.geojson`, Bangladesh equal to `bdline/bgd.geojson`.
   Then world data writes `data/raw/worldplan/osm_npl_btn_bgd.geojson`.
   From the check (notes/T-8756-check.md): the tests open the line file through `LINES`, and a builder may not run scripts in `tools/`. So the builder changes `himalaya_units.py` first and hands back; world data runs `line` from the tree, compares, and puts the file in `data/raw/worldplan/`; then the same builder changes `LINES` and runs the tests.
3. **Plan rows**, by a script after `scratch/bgdparked/edit.py` (dry first, under the `plan` lock, `bbox` widened, `source.hand_edit`). `units.py` and `give.py` made the list of units, `bdline/give.json` holds it.

   | Row | Change |
   |---|---|
   | jld | +13 units (Patgram 8, Hatibandha 4, Bhogdabari): people 1,369,496 -> 1,736,154 |
   | nge | +7 units (Bhurungamari 4, Nageshwari 2, Naodanga): 675,331 -> 871,310 |
   | clr | +4 units (Raumari): 723,744 -> 874,833 |
   | lln | +Durgapur: 601,592 -> 657,232 |
   | zai | +Zakiganj Paurashava: 573,268 -> 621,554 |
   | kbt | +Fultala: 524,386 -> 537,881 |
   | rnm | +Bara Harina, Dumdumya: 1,357,301 -> 1,366,371 |
   | smj | +Jahangirnagar: 1,264,474 -> 1,273,013 |
   | **zik** | people 853,429 -> 499,090; center [89.8382, 25.573], in Bangladesh today, -> [89.8651, 25.5393] (Mankachar, its densest square km) |
   | **fug** | people 152,339 -> 276,932: four of its 11 units were added by T-3764 without their people; the built zone would be 1.67 times the plan and fail `pop_vs_plan` |

   - `ktx` needs nothing beyond the edit batch 5 makes (809,832 people, center [91.4584, 23.2511]): it comes out at 710,645, 0.88 of that. Check that edit is in before the run.
   - No other center moves: all others lie in their own country. `dit` comes out at 0.86 of its plan. `soj` at about 0.84 will get the gate's warning (under 0.85), which is fine.
   - `zik` ends under India's floor of 1M. Merging it is a zone decision for another day, not part of this.
4. **Land the two code files and the rows just before the run**, after T-8745 and T-8755. With the line in place, an Indian border zone built without its Bangladeshi neighbors leaves the land in no zone.
5. **One build job, both sides together**, so the settling sees them all:
   - India (21). Region assam: `zik ktx soj mha myl lla rng mti tla kcu gap`. Region west: `dit blu gig jlp nka krh maz cch bsn dom`.
   - Bangladesh (33): `dej clr kgm nge gib ism jld gng lln spa bmp sfy pch cdn mpa klj fug mdf bza kbt zai bjo mhp sfw smj ckx hlh sft kgj sym bdf rnm kgc`, and `com` if step 1 says so.
   - In `build-ind.txt`: take out `dhu` and `gdg`, keep `bhj jis pru lsb`, add the rest of this list.
   - Before the builds start, search `borders.log` for "Gap waits for" and "for their rows' next build". A zone named there with 1,000 people or 5 km2 joins the job. Left waiting on purpose: `tku` (733 people) and `cha` (222).
6. Solve India's `assam` and `west`, and Bangladesh.
7. `hold.py` again on the new packs (see Done).

**Map files:** Bangladesh, India's eastern zone and north-eastern zone are in `data/undo/keep-osm` (716 MB together). They are to be deleted after batch 5, so **keep these three until this has run**.

## Test drawings
| Zone | km2 now | km2 after | People after / new plan |
|---|---|---|---|
| zik | 1,143 | 673 | 499,000 / 499,000 |
| dit | 2,339 | 1,872 | 1,690,000 / 1,974,000 |
| jlp | 2,238 | 2,160 | 2,040,000 / 2,117,000 |
| ktx | 2,247 | 1,925 | 711,000 / 810,000 |
| jld | 1,321 | 1,745 | 1,746,000 / 1,736,000 |
| clr | 664 | 851 | 886,000 / 875,000 |
| nge | 586 | 740 | 818,000 / 871,000 |
| kgm | 829 | 899 | 1,000,000 / 995,000 |
| fug | 156 | 230 | 254,000 / 277,000 |

No drawn zone crosses the line. Land left in no zone in these drawings belonged to neighbors I didn't draw (`dej`, `lln`, `gng`, `pch`, and `nge` in the second drawing), plus strips along the line that wait for an undrawn zone such as `kcu`.
Not drawn: the rest of the list, and all of it in one settling.

## What the player will see
Border towns such as Patgram, Raumari and Parshuram belong to Bangladesh, with their people, jobs and trips. `dit` goes from about 2.15M people to 1.69M, `zik` from about 0.9M to 0.5M, `jld` from 1.34M to 1.75M. Lines and stations stay where they are.

## Production files
- `trainworld/pipeline/country_rules.py` (`LINES`: the new path, `BGD`, the comment)
- `trainworld/tools/country/himalaya_units.py` (`line`: Bangladesh, levels per country)
- `trainworld/pipeline/world_plan.json` (the ten rows of step 3; data, on master under the lock)
- `trainworld/docs/zones.md` (the paragraph "India against Nepal and Bhutan": Bangladesh too, and why its level 4 only)
- `trainworld/docs/world-run.md` (the `LINES` sentence)
- `trainworld/docs/data-register.md` (Bangladesh's and India's rows: the line, OSM, ODbL)

## Readers
Readers of `LINES`: `osm_units.py` line_cut, `zone_borders.py` own_side, `himalaya_units.py` line (its output path), `world_plan.py` re-export. Owner: `country_rules.py`.
Derived state: the line file, made again only when one of the three countries' map files is read anew.

## Deletes
`data/raw/worldplan/osm_npl_btn.geojson`, once no run reads it. After the run passes: `scratch/bdline/work/`.

## Done
- `venv/Scripts/python.exe -m unittest discover -s trainworld/pipeline -p "test_zone_borders.py"`, and the same for `test_osm_units_cut_packs.py` and `test_osm_units_held.py`, pass as on master. World data runs the comparison of step 2, since a worker can't run scripts in `tools/`. No new test: `line_cut` and `own_side` are unchanged.
- After the run `hold.py` shows: no rebuilt zone with 1 km2 or more over the line on either side, and no more people in no zone within 5 km of the line than in step 1 (34,391 on 01-01).
- Dahagram (88.95, 26.305) is in `jld`, and the freeze is publishable.
- No goal in GOALS.md is touched. Estimate: 30 minutes to build and land (Sonnet, the scripts are the pattern). In the run: 54 full builds x 95 s (T-7722's figure) = 86 core-minutes, about 21 minutes at 4 cores, plus the three solves; `com` comes on top if it joins.

VERDICT: simplest

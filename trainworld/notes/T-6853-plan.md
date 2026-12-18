# T-6853 plan: Syria, Lebanon and Jordan (2026-12-17)

**Call made mid-build, 12-17 16:34 (orchestrator, to t6853):** Anita answered both asks: JO|PS uses the regular default 0.05 (her: 'seems like it's not a closed border'), not 0.01. Syria as planned, pre-war pattern, no bespoke rules (her: 'the best we can do without any weird bespoke complexity').

**Call made mid-build, 12-17 17:32 (orchestrator, to t6853):** Dry 1 read (artifacts/trainworld/scratch/t6853-dry1-read/): Syria left 0.45M dead (Tadmor, Suluk, Markada), Jordan 0.29M (Al-Jizah with Queen Alia, Ma'an, Ar-Ruwayshid). Apply the existing desert rule as Mexico for Dry 2: in pipeline/country_rules.py ZONE_RULES after the LBN line add SYR and JOR with min_density 0.0, plan_units True, task T-6853, with a short comment giving those figures. LBN and ARCHETYPE stay. Nothing else; run no pipeline step; report.

**Call made mid-build, 12-17 19:55 (orch 18):** Dry 2 read (artifacts/trainworld/scratch/t6853-dry2-read/findings.md): dead space gone, Syria (21 rows) and Jordan (10) ready for preflight. Lebanon: fill_gaps hands Sour the whole 83 km2 coastal sliver from Tyre to Khalde (Sidon's seafront), linking Sour to Chouf. Fix it generally (Option A in the findings), not by a hand move: fill_gaps splits each sliver among the units along it, each part to its nearest unit (pipeline/plan_sources.py, with a GB_CACHE bump); LBN's zone rule drops plan_units so its units are read fresh (Iran is the precedent). Before landing, check that no queued rebuild of a fresh-read country (Cambodia, Laos, Iran) would change unseen, and add a DECISIONS.md line. Then Dry 3 for Lebanon, and preflight for all three (country_preflight.py each, state_gaps.py SYR,LBN,JOR). The live-plan edits (Wadi Araba to aqa, Arwad to ttu, Tayybeh renamed North Shuna) are the orchestrator's desk rows after preflight; list them in the report, don't make them.

Her 12-17: "after we finish with the US build stuff could we actually try adding new regions for syria/lebanon/jordan?
they're like the only remaining 'hole' in asia ... people want to play here to connect their networks on either side."
Procedure: docs/adding-a-country.md. Modelled on notes/T-3764.md (Caucasus, Afghanistan, batch 3). Planner probes:
`artifacts/trainworld/scratch/t6853p/` (probe.txt, lb.txt, xlsx.txt; read-only scripts beside them).

**Plan check (Neon, 12-17 14:00, notes/T-6853-check.md): VERDICT: simplest, PASS WITH FIXES.** Two fixes, part of
the plan: (1) in the desk step, add `"LBN": ("C", "admin_totals")` to `ARCHETYPE` in pipeline/country_rules.py beside
`ZONE_RULES["LBN"]`, before Dry 2 and live zones (plan_zones.py indexes `ARCHETYPE[iso][0]` whenever a module is set,
else `KeyError: 'LBN'`); (2) the cleanup line also runs `setup_sim.py <kit> remove` (docs/adding-a-country.md).

**Simplest model**: three new countries on the world plan's own procedure, no new code; one `admin_totals` entry (Lebanon),
three reaches, two closed pairs in borders.json. No neighbour is rebuilt: the solve only re-registers their market packs.

## Already in the plan (pipeline/world_plan.json, status planned, archetype D, no module)
amm Amman 6.87M (JO), daa Damascus 5.01M (SY), alp Aleppo 3.41M (SY), beu Beirut 1.96M (LB). The Golan is already
Israel's (`country_rules.DE_FACTO` SYR -> ISR, GOLAN box), so Syria's units lose it with no new rule.

## Sources (section 1)
| | Population | Why |
|---|---|---|
| SY | **D, GHSL alone** (GHS-POP: 25.16M over 61 ADM2) | No census since 2004. OCHA's 2025 baseline is "confidential" (HDX); CBS end-2011 and USCB's 2014-16 are pre-war or wartime; Kontur sits on census-era totals (religiondots/sources/sy.md 4). Afghanistan's precedent: no usable recent count, GHSL alone. People sit where they lived before the war (Idlib's camps and the emptied east not seen). |
| LB | **C, admin_totals `LB`**: OCHA Lebanon Response Plan 2026 planning figures by district (26 districts, 5,373,184: Lebanese 3.86M from CAS's labour force survey, Syrians, Palestinians, migrants), on COD-AB LBN adm2 | No census since 1932, no COD-PS. GHSL against it by district 0.45-3.08: Akkar 0.45, Koura 0.55, Aley 0.61, Chouf 0.70 (where Syrians live) low; Marjayoun 3.08, Hasbaya 1.81, Bent Jbeil 1.68 (the emptied south) high; nationally 4.95M vs 5.37M. Both files already mirrored: `religiondots/data/raw/lb/05.-2026-lrp-population-package.xlsx` (sheet ALL POPULATION SUMMARY, col TOTAL POPULATION (2026)) and `lbn_admin_boundaries.geojson.zip` (`lbn_admin2.geojson`). A 26-row name join (`tools/country/lebanon_lrp.py` -> `LB/lb_districts_2026.csv`, KH's shape), `parent` None, `national_total` (5_373_184, 0.001), mode factor. `admin_totals.py check LB` / `dry LB` before the run. Not a census: the only district figure that exists. |
| JO | **D, GHSL alone** | DoS end-2025 estimates (2015 census aged) by governorate: GHSL within 0.82-1.17 of all 12 (Mafraq 0.82, Ma'an 0.87, Irbid 0.85, Zarqa 1.11); none past a third or 3x. DoS has liwa and sub-district rows too (`religiondots/data/raw/jo/PopulationEstimates.xlsx` sheets 2.4-2.6) but no codes, and geoBoundaries' 52 ADM2 are not liwas: a district config needs COD-AB JOR (not on disk) and a name join. Filed as a P3 if a player shows a reason. |

National figures (tier0, cached): jobs a resident SY 0.228, LB 0.283, JO 0.233; under-15 0.284 / 0.267 / 0.302; tertiary
0.036 (2016) / 0.042 (2019) / 0.031 (2018), so no campus parks. **SY and JO under the gate's 0.25**: every SY and JO row
gets `jobs_per_resident` relaxed before the gate (setbuilt), as Afghanistan, Tajikistan, Iraq.

## Zones (sections 2-4)
- Units: geoBoundaries SYR ADM2 (61 districts; ADM3 272 if the planner takes subdistricts), LBN ADM2 (26 qadas, the
  LRP's districts), JOR ADM2 (52).
- **SY** about 14-20 zones + daa, alp (16.7M outside the two metros, floor 0.5M, cap 1.5M). Under the default 20/km2
  floor Tadmor (Palmyra, 30,830 km2, 3.5/km2) and Al Makhrim go dead.
- **JO** about 4-6 zones + amm (4.6M outside Amman: Irbid 1.9M, Mafraq, Jerash-Ajloun, Karak-Tafilah, Aqaba-Ma'an). Under
  the default floor Ma'an (30,809 km2, 2.2/km2, Ma'an town), Ar-Ruwayshid, Al-Azraq, Al-Jizah, Wadi Araba go dead.
- **LB** about 3-5 zones + beu (North with Tripoli and Akkar, the South, Nabatieh, the Bekaa). Dense everywhere: default.
- Dry 1 all three on the default rule (`step world_plan zones --countries SY,LB,JO --out <kit>\lev1.json`, ~25 min). If
  Ma'an and Palmyra are dead as above, rule row "huge desert units, each round one town" -> `min_density` 0 as `MEX` for
  JOR and SYR, with `plan_units` (metro rows exist); LBN gets `plan_units` with its module entry. Dry 2, preflight
  (`country_preflight.py` each), `state_gaps.py SYR,LBN,JOR`.
- Expect phantom FLAGs on Damascus and Aleppo pixels (42,000-52,000) inside urban centres: left as real. The Lebanese
  south's GHSL surplus is replaced by the census config, so no hold.
- **By hand under the plan lock**: beu (planned before LB's ARCHETYPE) gets module admin_totals and archetype C (Baku's
  lesson, T-3764); origins off town moved (`zone_new_origins.py`); names in zone-names.json (Homs, Hama, Latakia,
  Tartus, Deir ez-Zor, Raqqa, Hasakah, Qamishli, Idlib, Daraa, Suwayda; Irbid, Zarqa if split, Aqaba, Karak; Tripoli,
  Saida, Tyre, Nabatieh, Zahle, Baalbek) before the run; realms.json: **SY its own realm "Syria"** (25M, as Iraq);
  **LB and JO join `levant`** with IL and PS.
- Land another side holds: none left out. The north-east (SDF) and the Turkish-backed north are zoned as Syria; Israel's
  post-2024 strip in Quneitra and Mount Hermon too (small). Hers to overturn, as Abkhazia was.
- Golan: Israel's geoBoundaries unit (40,683 people) is in no row; her 11-21 words were "joins an Israeli row when Syria
  is added". Under her 12-15 no-piecemeal rule it folds into Israel's no-cut rebuild (a queue note), not this run.

## Reach and borders (pipeline/borders.json, before the build)
- `commute_reach_km` **SY 5, LB 5, JO 5**: no survey in any; every unsurveyed low/middle-income country measured so far
  (India, Indonesia, Mexico, Brazil centro-oeste, Korea's southeast, the Philippines) landed at her 5 km floor.
- `national` (alphabetical keys), each with its why in the note:
  - **IL|SY 0**: the Golan line, closed to civilians since 1967 (Quneitra crossing shut since 2014).
  - **IL|LB 0**: the Blue Line, no crossing.
  - LB|SY default 0.05: open (Masnaa and five more posts), the most-crossed of the three.
  - SY|TR default: Bab al-Hawa, Bab al-Salam and Kassab open for travel and returns since 12-2024; no daily commuting.
  - IQ|SY default: Al-Qaim/Al-Bukamal and Rabia; **verify at write time** that Al-Qaim is open to people (Iraq shut it
    12-2024); if still shut, 0.
  - JO|SY default (Jaber-Nassib, open since 2018); IQ|JO default (Karameh-Turaibil); JO|SA default (Al-Omari, Durra by
    Aqaba-Haql); IL|JO default (Sheikh Hussein, Wadi Araba; Jordanian day workers in Eilat).
  - **JO|PS: Anita's call.** The King Hussein (Allenby) Bridge is the West Bank's one gate abroad, run by Israel, no
    commuting: I'd set 0.01 as IL|PS ("pretty closed"); else the default.
- Long trips across these pairs are T-6730's (closed = 10% of open). Before the solve, check T-6845's border table has
  rows for SY, LB, JO; if it holds only built countries, its fit runs again after the join.

## Airports
OurAirports scheduled: OJAI Queen Alia, OJAQ Aqaba, OJAM Marka, OLBA Beirut, OSDI Damascus, OSAP Aleppo, OSLK Latakia,
OSKL Qamishli. Boardings: Wikidata P3872 / 2 (no national rows in airport_passengers.csv). Pre-run desk check: print
`best_boardings` for these; a figure older than 2019 (Damascus and Aleppo are likely 2010) goes into the config's
`boardings` from a current source (flights/routes_fr24.json has Damascus; else Wikidata's newest) or the airport left
for T-3270. Not a gate blocker.

## Runs (after the US solve frees `packs`; queue jobs, `locks: own`)
| Step | Command (from the maps root) | Cores | Minutes |
|---|---|---|---|
| desk | LB config + check/dry, borders.json, dry 1-2, preflight, live plan, names, realms, origins, setbuilt jobs relax | 1 | ~150 |
| test | `world_run.py build T-6853 beu,<one SY zone> --jobs 4` (extracts, LB hook, sim copy, gate) | 4 | ~20 |
| build | `world_run.py build T-6853 SY,LB,JO --jobs 6` (`--dry` first; TW_QUIET_S 3600) | 6 | ~60-80 |
| parks | one setbuilt relax + `build T-6853 <ids>` | 4 | ~15 |
| solve | `backup.py T6853 prejoin SY,LB,JO,TR,IQ,IL,PS,SA`; `world_run.py solve T-6853 SY,LB,JO --jobs 6` (`--dry`: every unit in the region) | 6 | ~60-100 |
| tiers | `start_difficulty.py --fresh --jobs 6` | 6 | ~20 |
Geofabrik `asia/syria`, `asia/lebanon`, `asia/jordan` download in the build (none on disk); if `-latest` 404s
(T-4027), put the dated files by hand. Gravity zones expected well under 400,000: no SOLVE_REGIONS.

## After (section 8 + fit)
- `fit_board.py measure SY|LB|JO`: the first no-cut measure passes every bar against the worldwide ranges (trips
  1.93-3.13, far 0.22-0.28, between 0.6-10 per 100, a miss over 40% past an end). A miss goes to her with one line on
  whether it is plausible there. TR, IQ, IL, PS, SA re-measure on their new market files: a >40% move holds them.
- `stale.py` 0, `market_check.py` 0 problems, `zone_origins.py`, `state_gaps.py SYR,LBN,JOR --min 5000` (Golan's ISR
  unit expected), load check daa and one rural SY zone, `build_inputs.py` 0 flags, smoke 22/22, real save within 0.1%.
- `admin_totals.py shipped LB` near 1.00x per district; `country_table.mjs` (server redeploy waits for her word).
- Docs: data-register rows (all tables), DECISIONS (borders, Syria's pre-war people, nothing left out, LB on LRP),
  changelog "added syria, lebanon and jordan", backups deleted, cores released.

## What a player sees
Zones from Antakya and Gaziantep south through Aleppo, Homs, Damascus and Amman to Aqaba, and from Beirut over to
Deir ez-Zor and Al-Qaim, so a line can run Turkey-Syria-Jordan-Saudi Arabia or Syria-Iraq. Start cities Damascus,
Aleppo, Amman, Beirut. Little traffic across the Israeli lines.

## For Anita
- JO|PS factor: 0.01 (my pick) or the default 0.05.
- Syria is drawn with its pre-war population pattern (no current source allows it); north-east and north zoned as Syria.

VERDICT: simplest, but for Lebanon's census config (one entry, 26 rows, ~60 min). Simpler: Lebanon on GHSL too, leaving
Akkar at 0.45x and Marjayoun at 3x its people.

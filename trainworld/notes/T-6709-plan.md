# T-6709 plan: China rebuilt with no cut, on its newest populations

Planner p6709b, 12-15 ~23:50, read-only. Replaces p6709's plan; Neon's four fixes (T-6709-check.md) are in, marked
"fix". Her calls 12-15: T-4044 folded in, all of China rebuilt once; first reach run at 8 km, floor about 5 km.

## The simplest model
**Invariant: every China pack is built once in T-6709, at borders.json's CN reach, from the 2020 township counts
scaled so each published unit (province, prefecture, district) sums to its newest year-end total; then one solve of
all 28 units, one fit settle, one freeze.** T-4044 changes every row and every held China job (T-6052 splits, T-1765
origins, T-4876 airport staff, T-5571 Hefei) is a row rebuild, so building every row covers them all; the old plan's
per-job waves go. Two orders stay, both forced by files on disk: givers before takers (a build cuts every outline in
data/packs out of its own, world-run.md "A replan's order") and fii's retire before hef's build. Nothing simpler: a
solve can't move people (they are fixed at the build), and the reach must be in borders.json before the first build
(build_city.add_gravity builds each pack at it). Track rules: not touched, 0 rows added or removed.

## 1. T-4044's prep: its own landing, before any China job
**Stored once**: `pipeline/china_totals.csv`, a row a published unit: `codes` (2018 GB/T 2260 codes as townships.fgb's
`county` column has them, 2 digits a province, 4 a prefecture, 6 a county; joined by `+` where merged or redrawn since
2018, as Laiwu into Jinan or Hangzhou's 2021 districts), `name`, `year`, `total` (year-end residents), `source` (URL).
The factor is derived at read, never stored: a township takes the factor of the longest code holding it, a unit's
factor being (its total minus its child rows') over the 2020 count of its townships no child covers, over the whole
table, not the pack, so a township the outline cuts scales like a whole one. townships.fgb is untouched.

**Sources**, the newest year a province has out (2025 year-end where its 2026 bulletins are up, else 2024), one year
for a province and all under it: provinces (31) from their statistical or population sample bulletins; prefectures
(about 335) from the provincial population bulletin's table by city, else the yearbook's, else the prefecture's own
bulletin; districts for the four municipalities, then Shenzhen, Chengdu, Guangzhou, Hangzhou, Wuhan, Xi'an,
Zhengzhou, Suzhou, Changsha, Hefei, Foshan, Nanjing, Qingdao, Jinan until the time box ends, each city as one whole
table. Not hongheiku's later years (paywalled), citypopulation.de (blocks Claude) or aggregators (T-4028). Check: a
province's prefectures sum to its row, a city's districts to its prefecture, to the table's rounding. Tianfu and
Binhu are functional areas, not districts: their growth shows through their host districts only.

**Code** (pipeline only, nothing in app/ or sim/):
- `pipeline/china.py`: `newest_factors` (new; read once, cached; refuses, naming the row, an unknown code, a code in
  two rows of one level, two years under one province, a remainder below zero with townships under it; a parent its
  children cover whole is a check row only); `townships` (2020 count times factor); `township_population` (source
  text names the CSV); `census_population` and its hold go (it would put Shanghai's 2020 bulletin back); `SHANGHAI`
  keeps names and pinyin; `districts`, `districts_file` drop the 2020 count (second check), so `districts` returns
  (name, polygon) pairs: `census_jobs` unpacks two, not three, and reads pinyin as `SHANGHAI[name]`, and `__main__`
  prints each district's area with no people sum; `CENSUS_URL` goes; a `totals` command prints each province's rows
  against its total and the largest factors.
- `pipeline/build_city.py` CITIES["sha"]: population hook to `china.township_population`; its `curve` key goes (dead
  since T-6640: every country has a reach, and tier0.choose_curve skips a curve then).
- `pipeline/test_china_totals.py` (the rule breaks again as the CSV grows): on a fixture (three counties, two
  prefectures, one province, one `+` set) each row's scaled sum over the whole table equals its total, a parent's
  remainder covers what its children don't, and each refusal names its row. Docs: data-register.md China population
  cell, demand-worldwide.md China "Population", zones.md's China line.

Readers (grep; owner china.py): china.py:124 `township_population` reads `townships()`; china.py:252 `plan_hooks`
and build_city.py:319 (sha) call the population hook; china.py:152, 219, 233, 267 read `DISTRICTS`/`SHANGHAI`;
china.py:208, 234, 260 read `districts()`; sha's `curve` (build_city.py:328) is read by tier0.py:985-987 and
build_city.py:974, both skipped while a reach exists; notes/archive/t1000-1499/t1150/check.py:122-147, archived, left.

**Who and how long**: three Opus helpers in parallel, a scratchpad folder each (A: provinces and prefectures of 15
eastern and northern provinces, B: the other 16, C: district tables), each a part CSV with codes checked against
townships.fgb; at most 50 web searches each (200 a session, shared), no name or e-mail in any request, a blocked
site's URL handed back for Anita. Census-totals agents took 35-76 min (T-2714, T-4823, T-4656, T-2002): **60-75 min
each**. One Sonnet world worker in a tree (Tooling) starts with them on the fixture, then is resumed with the merged
CSV: **30-40 min** (hook stages took 11-12 min, T-4656c, T-2714r2). Landing 15. **Wall 90-110 min, about 250
agent-minutes.** Done (from the maps root): `venv/Scripts/python.exe -m unittest
trainworld/pipeline/test_china_totals.py` and `node trainworld/checks/gates.mjs --change tooling` pass, and
`china.py totals` refuses nothing.
T-4044 lands its code and table then, and closes when job 5 ships China on them.

## 2. The reach (beside the prep; set before the first China build)
- **Target**: no figure checks "between" (no place of work in China's census, no national survey). CAUPD-Baidu's
  yearly report has commute length (about 45 cities' mean home-to-work distance from phone locations, and the share
  under 5 km; Shanghai 9.8 km for 2024, notes/T-291.md). None of the board's numbers is a commute length (trips and
  far count every purpose, between counts zone-line crossings), so it is the reach's own target beside the board,
  commutes against commutes, as India's bands were (T-6293): the sweep's commute layer for a city pack's residents,
  under-5 km share exact (a band edge), mean from band midpoints. Report: central city; pack: all of it (rough).
- **Runs**, T-6293 "Picking the reach" on the Jiangsu unit (its rows and sha, about 120M), scratch root, driver
  artifacts/trainworld/scratch/t6293/mxbr/work/sweep.py copied, one world-pool core, packs within 150 km held; 20-35
  min each on one thread (Java 19, Gujarat 31-35). (1) 8 km: sha's mean and under-5 km share, plus nan, suz, chz,
  xuz's if a helper (20 min, web) brings their CAUPD figures. (2) Where the line through the long-commuter floor
  (about 1 km of mean at 0 km) and the 8 km point meets 9.8 km, never under 5; a third only if that misses by a lot.
  (3) borders.json `commute_reach_km` "CN" committed while no job runs. Today's packs (2020 people) are fine for
  this: T-4044's 2-7% by city leaves a commute length nearly where it is.

## 3. Queue jobs, in order (6 cores, chained with `after`, at the top)
First (fix) `rebuildq.py drop` all 21 old China jobs, since `add` refuses rows two unfinished jobs share:
t3033-cn-w1, -w2, -k2-w1, -k2-w2, t1765-cn, the 13 t4876-*-cn-*, t5571-cn-hfe-plan, -ret, -build. Then add jobs 1-4
together; job 5 is added by the orchestrator only once jobs 3 and 4 have ended clean (second check: `add` counts the
solve's rows against the unfinished builds and refuses it), with no rebuildq.py change:

| # | Job | Command and fields | Rows | Est. |
|---|---|---|---|---|
| 1 | t6709-cn-hfe-plan | `plan_edit.py notes/T-5571/t5571-cn-hefei.json --go`, cores 1, writes plan | fii, hef | 2 min |
| 2 | t6709-cn-hfe-ret | same, `retire --go`, cores 1, writes packs, registry, successors; **locks own, no backup** | fii | 10 min |
| 3 | t6709-cn-test | `build T-6709 hef,sha,wuq,ksg,yrk` | 5 | 45-75 min |
| 4 | t6709-cn-build | `build T-6709 <711 ids>` | 711 | 5.5-8 h |
| 5 | t6709-cn-solve | `solve T-6709 CN` | 28 units | 5.5-7.5 h |

- **2** (fix): plan_edit's `packs_lock` takes the packs lock itself when the queue doesn't, so with `locks: "own"`
  the runner's finish_data (full-China fit settle and freeze, about 2 h) never runs; fii's files go to
  pre-T5571/retired. Unregister and market heal took 5 min (T-1974).
- **3** is the small test: both population paths (hef by plan_hooks with Feixi in, sha by its hand config) and the
  three givers (wuq gives Jinghai to tia, ksg and yrk give Akto and Peyziwat to pey), so job 4 holds no giver and
  taker pair. A build neither settles nor freezes (world_run does both only for solve and rebuild). **The Tibet test
  goes** (fix): the sweep runs the no-cut solve on Jiangsu, the steps after it ran on today's code for Indonesia,
  Europe and Bolivia this week, and a Tibet solve would settle and freeze all of China (about 2.5 h).
- **4**: every CN row of world_plan.json but fii, hef, sha, wuq, ksg, yrk (tia and pey in); `rebuildq.py check`
  prints 711 zones. Not `build T-6709 CN`: that overlaps job 3 and `add` refuses it. A park ends it failed (exit 3,
  world_run `end`): relax as T-1185 did, `rebuildq.py again t6709-cn-build` (only gates again), then add job 5.
- **Nothing else writes packs from job 2 to job 5** (built rows sit gated on old gravity, Feixi in no pack until job
  3): Mexico's and Brazil's 5 km solves go before job 1 or after job 5; `hold` any other packs writer meanwhile.
- **Hours.** Builds 1.4 core-min a row (China's 660 zones, 15.1 machine hours, T-1185) to 1.7 (Sumatra 12-15):
  711 rows 2.8-3.4 h on 6. Regions go one at a time; download, read and gate tail took 23 min (Sumatra), 12 (Java);
  China's 27-30 smaller province extracts, mostly not on disk, 3-8 min each: 1.5-4 h. Job 4 5.5-8 h (T-1185: 638 rows
  in 2 h 47 min on 10 cores, 4.6 h at 6 by core time). Solve: Guangdong's unit (45 packs) 891 s, Jingjinji's (50)
  1,030 s on 4 cores (11-29), so 6-9 s a million people on 6, China's 1,412M 2.4-3.5 h; market, drives, outlines
  0.5-1 h; the fit settle of 716 packs (fii retired) about 2 h. **Queue about 12-17 h**, after the prep's 2 h.

## 4. Before China's run
1. Read each job again: age, task T-6709, kind, places against this plan; rows planned or shipped; fii registered
   until job 2, hef planned after job 1.
2. `--dry` jobs 3-5 (about 9 min each): job 3's four regions; job 4's 711 rows; job 5's units all China's, sha in
   jiangsu, Wei (wix) and Linquan (lnq) where the plan's solve_region puts them (henan, T-985). Fixed neighbours (fix:
   `--dry` prints members only) from `intercity.solve_units` read directly, done 12-15 23:36 (629 s; script
   C:\Users\anita\AppData\Local\Temp\claude\s\368416923006\scratchpad\units_cn.py): all 28 units `*-cn-*`; foreign
   packs only in `fixed`: hon, mcu, jiw beside Guangdong, jiw beside Fujian, KP, RU, MN in the north and northeast,
   VN, LA, MM, TH, IN beside Yunnan and Guangxi, IN and BD beside Tibet; Xinjiang none. Again after job 2.
3. Beside the prep, before job 1: `fit_board.py measure CN --label "With cut, 12-15"` (plain python, about 2 h). It
   also times job 5's settle: near STEP_LIMIT_S["fit_board"] (7,200 s, world_run.py), raise it (a landing) first.

After job 5: the three fit numbers against the default ranges (trips 1.93-3.13, far 0.22-0.28, between 0.6-10; no
fit_ranges region without her word) and the CAUPD reading. Expected: between up (cut gone), far a little up, trips
flat; as expected ships with `fit_board.py yes CN`. Then each province's packs against its CSV total;
`checks/zone_origins.py` (no China row over 25 km, T-1765); `checks/split_zones.py --ids wuq,tia,ksg,yrk,pey`
(T-6052); airport staff against notes/T-4876.md; macau_check on zhu; T-5549's HK and MO test.

## 5. Disk and risks
- **Disk**: 81 GB free (12-15 23:30), floor 40 (rebuildq MIN_FREE_GB). Backups are copies (tools/country/backup.py
  of every country the rows' units touch): job 3 CN only, 1.0 GB; job 4 CN and its 12 neighbours, 3.3 GB (measured
  today). OSM: China's province extracts and caches, 3-4 GB until the batch ends. Rebuilt then re-solved packs kept
  alive in freezes, about 2 GB. T-1185's 638-row build saw free disk fall 14 GB (72 to 58). **Low point about 57-70
  GB.** need_gb: job 3 3, job 4 10, job 5 3. pre-T4876 (12-14) goes first if checked clean.
- **pop_vs_plan parks** (gate fails outside 0.7-1.5, checks/pack_gate.py): a pack's people move by its factor, most
  in the shrinking northeast and new districts; T-1185 parked 2 of 638 on it. Before job 4, each row's last
  pop_vs_plan times its factor: a row that crosses gets a T-4044 relax (plan edit `set`) first.
- **Long steps** (hour rule): job 4's region gates (Hebei's 15 min for one row, 11-29); job 5's biggest units (Henan,
  Shandong, Jingjinji, about 50 packs, 100M+ each); slow no-cut settling. **Earlier faults**: t3033-cn-w1 (12-06),
  t1765-cn (12-07) stopped on "sim/ did not compile (lib test)", which job 3 meets within minutes; 11-29's
  market_drives failed in fetch_ferries.

## What the player will see
China's zones hold their newest year-end people (cities 2-7% up on 2020, the northeast and much of the countryside
down), more commuters across zone lines at commute lengths fitted to CAUPD's figures, Feixi joined into Hefei, 61
county towns as zone origins, Jinghai, Akto and Peyziwat moved, airport staff at 19 airports. Saves in China shift.

## Not asked for
- The same table works for any country with an old census; India's (2011) is the oldest big one, though only
  projections exist since. Should India's no-cut rebuild take state projections the same way?

## Deletes
`china.census_population`, `SHANGHAI`'s 2020 counts, `CENSUS_URL`, the 2020 count in `districts`; sha's `curve` key
in build_city.py; the 21 old China jobs; the old plan's Tibet test and separate Hefei build. Derived state: each
township's factor, from the CSV at each read (cached per process), nothing stored. Edit time: none. Files:
- `pipeline/china.py#newest_factors#townships#township_population#census_population#SHANGHAI#CENSUS_URL#districts_file#districts#census_jobs#__main__`
- `pipeline/china_totals.csv`, `pipeline/build_city.py#CITIES`, `pipeline/test_china_totals.py#*`
- docs/data-register.md, docs/demand-worldwide.md, docs/zones.md

VERDICT: simplest

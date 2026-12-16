# T-6709 plan: China rebuilt with no cut

Planner p6709, 12-15 ~23:00, read-only: `rebuildq.py status`, `intercity.solve_units`, macau_check, plan counts.

## 1. China's reach

- **Figure we have: none for commuting between zones.** China's census publishes no place of work
  (docs/data-register.md, commute row; T-897), no travel survey covers the country, and T-5548 measured no China
  point (its notes have only the HK/MO cross-border rows; the handoff line "T-5548 measured China" is wrong).
  What exists is distance: the CAUPD-Baidu yearly commute report (location data, about 45 cities' mean one-way
  commute, likely straight-line; Shanghai 9.8 km for 2024) and Shanghai's 7th transport survey (10.2 km a trip),
  both in notes/T-291.md. Only Shanghai's is on disk.
- **Fit board: China is not on it** (fit.json has no CN row), so there is no current figure to draw the straight
  line from. Checklist item 3 below measures it first.
- **Straight-line guess, adapted to a distance target:** with power 1 and no flat end, a zone's mean commute grows
  about in step with the reach. Line through the long-commuter floor (the 1% 50-150 km commuters add about 1 km to
  a mean at any reach) and the guess mean = reach: Shanghai's 9.8 km gives about **9-10 km**. So the first run is
  at 10 km, which is also the default for a country with no figure (notes/no-cut-plan.md).
- **The subset run that decides it:** the Jiangsu unit (Jiangsu's 40 rows plus `sha`, about 120M people) on a
  scratch root, T-6293's way (driver artifacts/trainworld/scratch/t6293/mxbr/work/sweep.py, copied; claim in the
  world pool; neighbours within 150 km held at live factors). Read: between /100, far, trips, and `sha` residents'
  mean commute (straight-line, with and without the 50-150 km tail) against 9.8 km.
  1. First run 10 km. If sha's mean is within 15% of 9.8 km and between sits in the board's 0.6-10 range: 10 km.
  2. Else a second run where the line through (0 km, about 1 km) and the measured point meets 9.8 km; never under
     5 km (her floor). A third only if the second still misses by a lot.
  Each run 20-35 min on one thread (Java 19, Gujarat 31-35, T-6293). Optional (a helper, about 30 min, web): the
  CAUPD table's means and under-5 km shares for Nanjing, Suzhou, Wuxi, Changzhou, Xuzhou (same unit), so the reading
  rests on more than one city.
- Expect about Japan's 10, above India, Indonesia, Mexico, Brazil (all 5); big zones (1M floor) keep between low.

## 2. Held jobs and tasks: in or out

| Job or task | Rows | Call |
|---|---|---|
| t3033-cn-w1, -w2 (T-6052) | wuq, tia: Jinghai (852k) to Tianjin | **In.** Plan edit already applied 12-06 (t3033-cn-plan); wuq and tia sit `planned`. Giver first. |
| t3033-cn-k2-w1, -w2 (T-6052) | ksg, yrk, then pey: Akto, Peyziwat to pey | **In.** REST_MIN_KM2 (200) is landed in osm_units.py. Cutters first, pey second. |
| t1765-cn (T-1765) | 61 county-town zones | **In.** New origins are already in the plan (the 12-07 claim wrote them, then the run faulted on a sim test compile); all 61 sit `planned`. `--origins` no longer exists and isn't needed. |
| 13 t4876-*-cn-* (T-4876, closed) | 19 rows: xia yya kun lpx wuh qaj jga szu chc goe zhu nac lit lnk dgy dns xln ybi yik | **In**, retasked to T-6709. All shipped; airport staff figures come with today's code. |
| t5571-cn-hfe-plan, -ret, -build (T-5571) | fii retired into hef (Feixi, Hefei airport) | **In.** Plan edit and retire run as they are, then hef builds. |
| T-4044 China's newest populations | all 717 | **Out unless she says.** Not started: no 2024 tables on disk, no code (notes/T-4044.md). Folding it turns 86 rebuilt rows into all 717 plus about a day of data and code work. Hers (below). |
| T-4918 islands | none in China | Out: its list (Andamans, Lakshadweep, Con Dao, Noronha, Misu-dong) has no Chinese island. |
| T-1258 medical sites in the countryside | most countryside packs | Out: needs a design (a fallback) first, and would touch most packs. |
| T-6033 tiny exclaves | China's pieces | Out: the rule still lacks the "never in neither zone" design. |
| T-5059 pieces | wuq only | Same row as T-6052. |
| HK and MO rows (T-5548 / T-5549) | hon, mcu | **Check after, no rebuild.** `net_commuting.json`: CN to hon 25,300 workers (2017 survey), CN to mcu about 112,000 (DSEC 2026). Single-pack countries, not re-solved; the Guangdong unit writes those commutes with hon and mcu held fixed (confirm in `--dry`). T-5549's 25% test after the solve; a miss is a CN|MO or CN|HK factor question for T-5549, not this job. |
| Macau in Zhuhai's zone (report 1796956127) | zhu | **Mostly fixed already.** macau_check on today's packs: Zhuhai holds 0.08 km2 of Macau's 35.2 km2; mcu covers 32.8 (2.6 km2 outside it, largest 1.37 km2 near 113.567, 22.200). The report likely saw an older build or the coarse outlines. zhu is rebuilt in wave A anyway: run macau_check after it, and one look at Macau on 8800 after the solve. |

## 3. Jobs to queue

China's 28 solve units (intercity.solve_units, today's registry, 717 packs; hon-hk and mcu-mo are their own units):

| Units | Packs | People | Rebuilt rows |
|---|---|---|---|
| ningxia, hainan, tibet, qinghai | 4, 5, 5, 7 | 7.6, 9.6, 3.3, 6.7M | ningxia 1 (lit), qinghai 1 (hzu); hainan, tibet none |
| chongqing, jilin, gansu, innermongolia, fujian, xinjiang | 13-18 | 25-37M each | 1-6 each |
| shaanxi, heilongjiang, guizhou, liaoning, shanxi | 20-24 | 35-48M | 1-5 each |
| hubei, jiangxi, guangxi, zhejiang, yunnan, anhui | 27-33 | 48-61M | yunnan 10, guangxi 8, others 1-3 |
| sichuan 40, jiangsu 41 (with sha), hunan 41, guangdong 44, jingjinji 49, shandong 53, henan 56 | 40-56 | 70-122M | 1-5 each |

Rows rebuilt: 86 (plus fii retired), in 26 of the 28 solve regions, from 27 province extracts. Every other row
only solves. Givers before takers, so two build waves; one solve for the whole country at the end.

| # | Job | Command | Est. |
|---|---|---|---|
| 0 | (orchestrator) measure, sweep, reach | `fit_board.py measure CN --label "With cut, 12-15"` (plain python); the Jiangsu sweep (section 1); then borders.json `commute_reach_km` "CN": the chosen reach, committed while no job runs (jobs read borders.json mid-run) | 1.5-2 h, beside the queue |
| 1 | t6709-cn-test | `solve T-6709 cga`: Tibet's unit (5 packs, 3.3M; no row rebuilt there, so nothing gated or `planned` rides along): the whole solve path at the reach, small | 30-45 min (mostly the market step over every zone) |
| 2 | t5571-cn-hfe-plan, -ret | as queued; `set ... task "T-6709"`, lift | 5 min |
| 3 | t6709-cn-hef | `build T-6709 hef`: the small build test (today's China build path, one row, Anhui) | 30-40 min |
| 4 | t6709-cn-a | `build T-6709 <83 rows>`: wuq, ksg, yrk, the 61 origin rows, the 19 airport rows | 4-5 h |
| 5 | t6709-cn-b | `build T-6709 tia,pey` (takers) | 45-60 min |
| 6 | t6709-cn-solve | `solve T-6709 CN`: every China unit at the reach, market, drives, fit settle, freeze | 4-6 h |

Wave A's rows (for `rebuildq.py add`): chc,dgy,dns,ery,fag,fni,fsu,gca,goe,goh,gyn,hbc,hnd,hzu,jaw,jga,jgx,jla,jnc,
jua,jut,kei,ksg,kun,lcg,lgg,lgl,lgs,lik,lit,llg,lnk,lpx,lti,mlx,nac,nee,nna,nne,nnh,pah,puh,puj,qaj,roh,sba,sbb,sgd,
sim,sso,szu,til,tyu,wec,wmi,wns,wuh,wuq,xau,xca,xia,xln,xni,xud,xus,xya,yab,yal,ybi,ygx,yik,yit,yrk,yya,yyn,yzn,yzo,
zaj,zhu,zoa,zoh,zox,zug.

- Jobs 2-6 chain with `after` and run back to back: built rows sit gated on their old gravity until job 6, so no
  other job's freeze may fall between 3 and 6. Mexico's and Brazil's 5 km solves go before job 3 or after job 6.
- Then drop the 20 old China jobs (t3033-cn-*, t1765-cn, t4876-*-cn-*, t5571-cn-hfe-build), keeping hfe-plan and
  -ret retasked. `need_gb`: 4 for jobs 3 and 5, 7 for job 4 (CN plus neighbours, as t1765's 7 GB backup).
- **Hours** (6 cores): 11-29's Beijing and Guangzhou rebuild took 2 h 45 min on 4 cores (Guangdong unit, 45 packs,
  891 s; Jingjinji, 50, 1030 s; solve and market 102.5 min; region gates up to 15 min); T-1765 estimated 5 h for 61
  rows with a join; Indonesia's 207-pack re-solve took 62 min on 6 (12-15). About 20 s a member on 4 cores gives
  717 members 2.5-3 h of solves on 6, plus the market. **Total about 10-13 h of queue**, plus 1.5-2 h beside it.
- After job 6: `checks/zone_origins.py` lists no China row over 25 km (T-1765's goal); `checks/split_zones.py --ids
  wuq,tia,ksg,yrk,pey` lists none (T-6052); airport staff near XIY, KMG, WUH, LHW, CGQ, SJW, ZUH, KHN, INC, YNT, DSN,
  YBP, HMI and HFE against notes/T-4876.md's figures; macau_check; T-5549's HK and MO rows.

## 4. Before China's run, and the fit numbers

1. Read each job again: age, task, kind, places against this plan and the plan file (rows `planned` or `shipped` as
   listed above; fii still registered until job 2).
2. `--dry` each command (about 9 min each, mostly listing units): every solve unit is China's (names `*-cn-*`, `sha`'s
   jiangsu); HK, MO, Taiwan, Mongolia, Vietnam, the Koreas and Russia only in `fixed`; hon and mcu fixed beside the
   Guangdong unit. Check Wei (wix) and Linquan (lnq) sit where the plan's `solve_region` puts them (T-985: henan,
   though they lie in Hebei and Anhui).
3. `fit_board.py measure CN --label "With cut, 12-15"` before job 1 (untimed for China; T-6640: could near 7,200 s).

The three numbers, against the default ranges (no census, no region range; China joins no fit_ranges.json region
without her word): trips per person a day 1.93-3.13; share of trips over 10 km 0.22-0.28; commuters between zones
0.6-10 per 100. Expected: between rises (the 0.5 cut goes) then falls back with the reach; far rises a little at
10 km (the shipped curves were fitted to city means with a cut); trips barely move (commute counts are fixed; T-6293
saw none). As expected ships with `fit_board.py yes CN`; a surprise goes to her.

## 5. Risks

- **Disk:** 84 GB free now. The queue keeps MIN_FREE_GB 40 (T-1765's "60 GB floor" text is out of date) beyond each
  job's need_gb; CN backups are 3.6 GB (CN alone) to 7 GB (with neighbours), one per build job, two newest kept; the
  re-solve replaces about 3.6 GB of packs that older freezes still hold. Lowest point about 55-60 GB free. OSM: 27
  province extracts, well under the 15 GB download cap (osm_sweep.KEEP_MAX).
- **Long steps:** job 4's region gates (Hebei's took 15 min twice for one row on 11-29) and job 6's biggest units
  (Henan, Shandong, Jingjinji, about 50 packs, 100M+ each); the hour rule applies to each. A no-cut solve can settle
  slowly (Brazil's subset: 1.3% after 79 steps); the Jiangsu sweep shows China's behaviour first.
- **What parked or stopped China before:** t3033-cn-w1 (12-06) and t1765-cn (12-07) faulted on "sim/ did not compile
  (lib test)" before any build, leaving 63 rows `planned` with their packs still registered. The 11-29 run's
  market_drives failed in fetch_ferries (drive rule kept), and 4 packs were solved at an old seamless factor (the
  list is gone now). T-4364's Guangdong join (11-26) shipped; no China row is parked today (717 plan rows, 717 in
  the registry).

## For Anita

- T-4044 (China's newest populations): fold it in, which means about a day of data and code work first and all
  717 rows rebuilt (about 10-15 h more), or leave it for a later whole-China rebuild? I'd leave it.
- China has no commuting figure between zones. I'd use CAUPD-Baidu's mean commute (Shanghai 9.8 km) to pick the reach,
  and take 10 km if Shanghai reads close to it. (Decided, then acknowledged.)

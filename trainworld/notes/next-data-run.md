# Next world data run: US students (T-315) and medical visits (T-1258)

**Changed 12-29 11:20 (world data):** this run is the US only (T-315, 228 zones, about an hour at 4 cores) plus the airport pass for the five new rows. T-1258's 114 zones in China and North Korea go into notes/big-data-run.md, which solves them again anyway: drop `t1258-med`, and take the medical zones and near7.txt out of cross.txt. If T-791's code hasn't landed by 2027-01-02, run them here after all. The small test in section 6 keeps its medical zones: it proves T-8259.

Planned 2026-12-29, read-only. Scripts and lists: `../artifacts/trainworld/scratch/nextrun/`. "Measured" = from data or a log; "estimate" says so.

**Recommendation: one small code landing first, then run at once, without waiting for T-791. About 1.5-2 h at 4 cores, 1-1.5 h at 6 (estimates).**
Queued as the code stands, it would do 90 of the 342 zones and only count the other 252 as "omitted".

## 1. What each change needs
- **No commute solve.** The solve reads the packs' home and work weights only (`sim/src/bin/joint_gravity.rs`). T-315 replaces school and university arrays (`tier0.py:1740`), T-1258 only `medical_visits` (`enrich_medical.py:289`). Jobs, workers, people and commute flows stay.
- Readers of the changed arrays: trips across zones (`sim/src/demand/cross.rs:173-196`), trips in the game (`everyday.rs:1263-1275`), which cells merge (`merge_cells.py:88,95`, always inside one 2 km square), the pack gate (`pack_gate.py:739-743`).
- So: destinations, `cross_everyday` for whole solve regions, market files and rows of every zone in those regions, `localTrips`, start tiers, fit board, freeze.

## 2. Zones (measured)
- T-315: 228 US plan rows. T-1258: 114 = 89 China + 25 North Korea. No overlap: 342 (`changed342.txt`).
- **Fine (resolution 9) copy present: 1 of 228 US (Kauai), 89 of 89 China, 0 of 25 North Korea.** `light_pass.id_lists` drops the rest. The local backup has no US copies either.
- Trips across zones: 10 US regions (236 zones), 18 Chinese + 1 North Korean (577), and 7 Chinese regions that only have a changed zone as a neighbour (138; medical draws start at the home). With Kauai, 952 zones (`redraw.txt`). Left out: Vietnam and Russia touch 2 and 1 changed Chinese zones over a border counted at 5%; Korea-North Korea and Russia-North Korea are 0.

## 3. Landing needed first: T-8259 (plan: T-8259-plan.md)
1. Universities alone and medical run in place on merged packs with no fine copy, as airports do. Accuracy, measured on 10 US zones that have both: campuses land 58-185 m off on average, 594 m at most.
2. The medical step reads the shipped outline and downloads nothing (`enrich_medical.py:229` rebuilds it today).
3. One small college off the map no longer stops a zone (Kern, Allen, Onslow, Mesa, Williamson counties).
4. A named zone the pass can't do stops it before the first write; market files are made for every zone of the regions redrawn.
5. A college's count is shared over its same-named campuses in the zone, the total unchanged: 485 colleges, 814,000 students moved over 2 km. Miami Dade's Kendall campus gets 7,039, not 0; Dallas's Richland 5,891, not 208.
6. Six college towns pass the gate's 0.08 outings a resident: McLennan 0.121, Broome 0.095, Champaign 0.093, Centre 0.088, Ingham 0.084, Anderson 0.083. Asked of Anita. **Before the run**: if she keeps the real counts, `tools/country/setbuilt.py mco,bmc,cmi,cey,inc,adr university_rate "<her words>"`; if not, nothing, and their students are held at the limit.

## 4. Time (logs: T-8110 on 12-29 at 4 jobs, light passes 11-12 and 11-28)
| Step | Measured | This run, 4 cores | 6 cores |
|---|---|---|---|
| destinations, 342 zones | 5.7-9.4 s a zone | 10 min | 7 |
| trips across zones | all zones 8,099 s | 20-30 min | 15-20 |
| market files + rows | 2,502 s for 4,950 files + 607 s | 18 min (52 if all) | 13 |
| localTrips | 731 s | 12 min | 9 |
| gate, fit, freeze | 38 s for a few zones | 10-15 min, a guess | 8-12 |
| start tiers `--fresh` | 13.7 min | 14 min | 10 |

A US commute solve would add about 1.5 h (98 min on 12-19 at 6 cores). Rebuilding the 228 US zones instead: about 9 core hours, 50 extracts to download (her yes), plus that solve.

## 5. T-791 later
It changes 4,352 zones: all 114 medical ones, none of the 228 US ones (they use published jobs). Its own run redraws China and North Korea anyway, so this run would lose about 20 min of redraw plus those market files. Nothing of the US half's destinations is lost. No reason to wait.
Riders: any of T-8110's eleven airports whose row is in by then (same regions step, but add their zones). Nothing in zone-fixes-by-country.md fits: all are redraws, rebuilds, real networks or names. T-7723 and T-3764 are not ready.

## 6. Small test first (scratch tree, about 20 min, estimate)
- Seattle (sea): students 249,838 -> 111,676. Kern County (ken): no longer stops. McLennan (mco): 43,883 -> 116,576, or 76,894 if held. Miami (mim): Kendall campus 7,039, North 7,793. Dallas (dll): Richland 5,891.
- Xundian (xud): medical trips under 500 m 0.19% -> 17.19%, mean 39.27 -> 3.26 km. Dancheng (dnc): 0.02% -> 5.37%, 21.88 -> 3.74 km (T-1258-plan).
- Phyongsan (phy): no fine copy, 0 hospitals, 10,888 of 14,888 beds spread (4,000 are left for care outside the zone); its outline file unchanged.
- In-place zones: every other array byte-equal. Zones with a fine copy merge again, so compare people, jobs and commute sums per 2 km square.

## 7. Queue entries (after T-8259 lands; `--universities` comes with it)
Put the lists in `trainworld/data/work/nextrun/`: `us228.txt`, `med114.txt`, and `cross.txt` = `changed342.txt` + `near7.txt` (one zone per neighbour region).
```json
{"id":"t315-us","task":"T-315","what":"official student counts in 228 US zones","kind":"rebuild","min":4,"writes":["packs","registry"],"locks":"own","backup":false,"est_min":8,"cmd":["{py}","-I","trainworld/pipeline/world_run.py","step","light_pass","run","--jobs","{cores}","--ids","trainworld/data/work/nextrun/us228.txt","--through","tier0 {id} --universities","--steps","backup,through","--backup","pre-T315-T1258"]}
{"id":"t1258-med","task":"T-1258","what":"medical visits in 89 Chinese and 25 North Korean zones","kind":"rebuild","min":4,"after":["t315-us"],"writes":["packs","registry"],"locks":"own","backup":false,"est_min":5,"cmd":["{py}","-I","trainworld/pipeline/world_run.py","step","light_pass","run","--jobs","{cores}","--ids","trainworld/data/work/nextrun/med114.txt","--through","enrich_medical {id}","--steps","through"]}
{"id":"t1258-join","task":"T-1258","what":"trips across zones, market rows, gate and freeze for 952 zones","kind":"rebuild","min":4,"after":["t1258-med"],"writes":["packs","registry"],"locks":"own","backup":false,"est_min":75,"cmd":["{py}","-I","trainworld/pipeline/world_run.py","step","light_pass","run","--jobs","{cores}","--ids","trainworld/data/work/nextrun/cross.txt","--steps","cross,market,trips,gate,freeze"]}
{"id":"t1258-tiers","task":"T-1258","what":"start difficulty measured again","kind":"rebuild","min":4,"after":["t1258-join"],"writes":["registry"],"est_min":14,"cmd":["{py}","-I","trainworld/pipeline/start_difficulty.py","--fresh","--jobs","{cores}"]}
```
- **Undo copy**: the first job hard-links packs, fine copies, registry and market rows into `data/work/pre-T315-T1258/`. It does not hold `data/built/pairs/` or `start-difficulty.json`: copy those by hand first.
- **Freeze and sync**: the third job freezes; the queue commits the game's JSON files after each job.
- Skip the `load` step and read "new fails" with care: light_pass compares with November packs.

## 8. Checks after
- Unchanged: people, jobs, workers, commute flows, `joint_commutes` files, outlines, the zone list. Fit board: "between" unchanged for the US, China, North Korea; US trips a person about 1% lower (3.168 now, 3.132 real).
- US students in the 223 zones that compute: 15.97M -> 10.35M (sharing over campuses doesn't change it; holding the six towns takes off about 71,000). Nantucket has none: a WARN.
- `freeze.py moved`: no US zone's total should move over 5%. Up to 19 zones in China and North Korea may lose over 20% of trips to other zones.

## 9. What players see, and what to tell Anita
- US, whole zones (estimate): total trips -2.8% (Clallam) to +4.7% (McLennan). At 2 km: 674 of 534,326 squares with 5,000+ trip ends move over 20% (counted before sharing over campuses; count again after the landing).
- Upper bound for trips to other zones, if every medical trip stayed home: Kanggye 51%, Nancheng 36%, Fengcheng and Kusong 35%, Jongju 34%; the largest places are Enshi, Sinan, Sheyang (22-25%).
- Changelog, one item: "US universities now use official student counts, so big state universities get more trips and many small colleges get fewer".

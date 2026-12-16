# How long the rest of the world's no-cut pass takes (helper nocut-est, 12-15)

Scripts and tables: artifacts/trainworld/scratch/nocut-est/ (units2.py -> units2.tsv, parse.py -> solved.tsv,
batches.py -> batches.txt, totals.py). Nothing was run against the data; read only.

## Remaining coverage (units2.tsv; "unit" = solve region key, so a few real units split further by the 50 km gap rule)
China 28 regions, 717 packs, 1412M people. India 22, 781, 1397M. Pakistan+Bangladesh 2, 337, 398M. SE Asia ex Indonesia 10,
385, 386M. US 8, 237, 327M. Middle East+Turkey 11, 237, 291M. Africa and other 9, 235, 289M. South America ex Brazil 10, 199,
208M. Brazil 5, 178, 202M (940k zones). Russia 1, 179, 145M. Mexico 1, 105, 126M. Central Asia+Afghanistan 6, 138, 117M.
Korea/Taiwan/HK/Mongolia 6, 78, 112M. Central America+Caribbean 31, 123, 92M. Non-31 Europe ex Russia 12, 83, 82M.
Canada 1, 52, 37M. Oceania 2, 35, 30M. **Total about 165 units, 4,100 packs, 5,650M people.** Done: Europe 31 (about 508M),
Japan 126M, Indonesia 274M, Bolivia 12M (about 920M).

## Measured solve times (join.group-*.log "solved in N s", 6 cores unless noted)
- Europe 12-14 14:22 (11 units, 3.5 h batch) + 12-15 01:32 (19 units, 1.7 h batch): solves add to about 7,700 s = 2.1 h
  (DE 74 packs 795 s, IT 1156, ES 1392, PL 1177, GB 394, FR 629...). About 15 s per million people, range 6 (GB) to 31 (PL).
  The 20 h estimate in no-cut-plan.md was 4x too high: the whole of Europe took 5.2 h of batches (211 + 100 min), CH+LU 65 min.
- Japan tyo-jp 41 packs 126M: 530-561 s (4 s/M); batches 66 and 61 min. Indonesia 7 units 207 packs: 24-30 min of solves,
  batches 125 and 62 min (Java 65 packs 130-190 s; Sumatra 300-630 s). Bolivia 19 packs 12M: 721-1399 s; batch 62 min.
- Mexico, whole unit gud-mx 105 packs 126M, 10 km default, 12-15 10:15: 1507 s, 146 steps, settled (5.0e-3). (Batch was
  not carried through: only 8 files.)
- Russia mos-ru 173 packs, 12-09/11 (with cut): 1577-2222 s, 95-136 steps.
- Per batch fixed overhead (setup, market step, drives/corridors/realms/outlines/place index, fit board, freeze), from
  timestamps of the Bolivia, CH/LU, Japan and Europe batches: about 50-60 min, of which market 15-22 min; a batch with a
  few hundred packs about 70-80 min.
- Brazil is the outlier: centro-oeste subset (17 packs) 82.5 min on ONE thread unsettled at 79 steps (T-6293); a full
  300-step cap would be several hours there. Guess for all of Brazil: 2-4 h at 6 threads. Rate of one-thread to
  production: Java 19 min vs 2.5 min.

## Rates used
Pure solve: 5 s/M (Japan/Indonesia) to 15 s/M (Europe), 30 s/M worst (PL, ES). Central 10 s/M over 5,650M = **15.7 h**
(7.8 h at 5, 31 h at 20), plus Brazil's slow settling on top (guess, +3 h).

## Totals (machine hours, 6 cores)
- Solves: about 16 h (8-31).
- Batch overhead: about 1 h each; 15 batches (grouped by region) to 40 (near country by country): about 15-40 h, guess 25.
- Held rebuilds folded in: China planner's own figure 10-13 h for its rebuild + solve (T-6709-plan.md; of which solves 2.5-3 h,
  so about 8-10 h on top); India, Pakistan, Cambodia, Saudi, Ukraine, Canada: guess 8-12 h together (63 held jobs, mostly China).
- Reach sweeps: T-6293 cost about 6 core-hours per 5 units (India+Indonesia, 1.8 h wall). If 15-20 countries get their own
  fit at about 6-8 core-hours each, 100-150 core-hours, about 17-25 h of the full machine; if most take the default 10 km
  or a regional reach, a third of that.
- **Sum: about 70 h (range 45-130) = about 3 days (2-5.5) at 6 cores around the clock.**
- Elapsed so far: 12-10 to 12-15 did 920M people in about 5.5 days, but that was gated by planning and her looks. At that
  pace 5,650M is about 5 weeks; machine-bound is 3 days. A realistic calendar sits between: 2-3 weeks if planning
  and her looks overlap the runs.

## Uncertainties
Her per-country look (not machine time); how many countries need their own reach fit; Brazil and China settling; the
fit board runs (Indonesia's fit settle took 80 min once and failed); disk (84 GB free, 40 GB floor); held-job folding counts.

## Long-trip pass (T-5960)
World market-only pass: `light_pass run --steps backup,market,trips,freeze`, measured 2.3 h on 4 cores (market 5,912 s,
local trips 1,955 s, freeze 1 min), no gate. T-5960's values should land (config + 3 pinned tests) before the rest of the
no-cut passes: each country's batch has a market step, so countries solved afterwards pick the new values up themselves
and the world pass only has to cover the 920M already done (Europe, Japan, Indonesia, Bolivia) plus everything else that
was not re-solved. If it waits until the end, it stays one pass of about 2.3 h (4 cores) or 1.5-2 h on 6.

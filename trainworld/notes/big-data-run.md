# The big data run: denser city centers (T-791), with T-6033 and T-1258

World data, 2026-12-29, read-only plan. Code first: `T-791-plan.md`. Scripts and tables: `../artifacts/trainworld/scratch/bigrun/`. "Measured" = from a log or data; everything else is an estimate and says so.

**About 27 hours at 4 cores or 21 at 6 (estimates), in 8 batches of 2 to 5 hours. Each batch ends in a freeze that could be published. No download for T-791 itself.**

## 1. What runs
- 4,352 zones whose jobs come from the proxy, 5.73 billion people. The rule goes in at the start of each unit's solve, inside its stage; then the commute solve, trips across zones, merge, re-gate, market, routed drives, fit board, freeze. No zone is built again from map files, except T-6033's.
- So a batch is an ordinary `world_run.py solve T-791 <countries>` queue job. No new runner.
- Japan, the US, Brazil, Mexico and New Zealand have published job counts and aren't in it.

## 2. Hours
Measured: solves and re-gates of 141 units, 43,150 s for 3,106 zones, at 2 to 6 cores, mostly 3 to 5. India's whole job took 190 minutes at 6 cores, Pakistan's 94 at 6, Europe's 275 at 5, China's 420 at 3 (60 of them lost on routed drives).
Every batch also pays about 1-1.4 hours once for market rows, fit board, outlines, place index and freeze (3,666 to 7,585 s in four logs). So few, large batches.

| Batch, in order | Zones | Solves (h) | All, 4 cores | 6 cores |
|---|---|---|---|---|
| 1. Korea, North Korea, Philippines, Indonesia, East Timor | 363 | 0.6 | 1.8 | 1.5 |
| 2. China, Macau, Taiwan, Mongolia | 739 | 3.2 | 4.8 | 3.8 |
| 3. Europe, with Ukraine, Belarus, Moldova | 578 | 2.6 | 4.0 | 3.2 |
| 4. Vietnam, Thailand, Myanmar, Malaysia, Cambodia, Laos, Brunei | 286 | 0.8 | 2.0 | 1.6 |
| 5. India, Pakistan, Bangladesh, Nepal, Sri Lanka, Bhutan, Afghanistan | 1,185 | 3.0 | 4.5 | 3.6 |
| 6. Russia, the Caucasus, Central Asia | 288 | 1.4 | 2.6 | 2.1 |
| 7. Turkey, Middle East, Africa | 490 | 1.7 | 3.0 | 2.4 |
| 8. Canada, South and Central America, Australia, small islands | 423 | 2.6 | 4.0 | 3.2 |
| **Total** | **4,352** | **15.9** | **26.7** | **21.4** |

- The 6-core column is 0.8 of the 4-core one. Solves gain little from more cores: Spain took 671 s at 4 and 664 s at 5.
- Turkey, Saudi Arabia, India, Pakistan, Canada and Chile have no separate solve times in the logs, so theirs come from the length of their whole jobs or from their size.
- Not in the table: start tiers (`start_difficulty.py --fresh`, 14 minutes) and the riders check (45 minutes at 4 cores) before each publish.
- **The routed-drives change in T-791-plan.md, code item 5, must be in.** Without it add about 8 hours, and batch 2 ends "not done" at the 60-minute limit. Nights at 6 and days at 4: about three days in calendar time if nothing else needs the world cores.

## 3. AWS: no
Anita paused all AWS use on 11-30 until she says otherwise. The account also gets only one virtual core at a time and no cheap spot machines, so it would be slower than her computer. Nothing to cost or ask now.
## 4. Order
- Japan is about 70% of players and isn't touched. Batch 1 is Japan's neighbours and the smallest, so it also proves the run. China follows, then Europe.
- Batches 3 to 8 can swap. If an update is due, publish after whichever batch froze last.

## 5. Stopping part of the way
- Each solve unit (a country or a Chinese or Indian region) is worked out in its own stage and goes live only when its re-gate passes. A stop, fault or crash leaves that unit as it was.
- `world_run.py stop <job>` ends after the current unit; the same job later keeps the units already solved. Longest unit: Russia, about an hour.
- Between batches the game is whole: some countries have the new centers, others not yet. Within a batch, units solved and units waiting mix in the live files, but no freeze is made, so nothing half done can be published.
- Trips over a border between a finished and an unfinished country use the finished one's new jobs and the other's old ones, as after any single-country solve today.
## 6. Undo and disk
- Each queue job makes its own hard-link copy (`backup: true`) and deletes it after a clean end. Before batch 1, also hard-link `data/packs`, `data/built/res9`, `data/built/pairs`, the registry, market rows and `start-difficulty.json` into `data/work/pre-T791/`, and keep it until the last batch is published. Those folders hold 6.8, 4.9 and 1.2 GB. Links cost nothing until a file is replaced: at most about 13 GB in all, plus about 6-10 GB for eight freezes (estimate). Free on C: 105 GB.
- To go back for one country: restore its zones and their solve files from that copy, then market and freeze. T-791's text in the pack says which version a zone has.

## 7. Smallest test first (scratch tree, under an hour)
1. **Moscow, no solve:** the rule on a copy of its pack. Expect the Central Okrug to go from 17.3 to about 22% of the city's jobs; a published study says about 25%. Total jobs and people unchanged; airports at their staff figures.
2. **Istanbul, no solve:** what Istanbul Airport ends at. The replay without the staff step lost 38%.
3. **Quanzhou and Mumbai, no solve:** the largest mapped place at about 1.28% in Quanzhou; Mumbai has no signal cache and no fine copy, so it tests that path.
4. **South Korea, whole solve** (24 zones, 174 s measured): every step in order, the routed drives finding 0 places to route, Korea's fit held or not. Go on only if all four match. If Korea's average commute moves out of its fit range, stop: that is a question about the rule.
- Also before queuing: `solve T-791 ... --dry` for batch 2. I started one and it hadn't answered in 110 seconds, so **the zone lists below are not checked yet**.

## 8. T-6033: borders, coast, reclaimed land
Placeholder: `T-6033-plan.md` didn't exist at 11:07 on 12-29. What this run needs from it:
- Zones by batch. They rebuild before that batch's solve, in the same job (`world_run.py rebuild`), so they add builds and no second solve. Rebuilt zones get T-791's rule from the build itself.
- Its download list. A rebuild reads the country's OSM file, and most were deleted after shipping. **These are the only downloads of the big run.** One list with sizes, asked of Anita once.
- Time: about 1 to 2 minutes a row at 4 at once in the China and India logs, so about 190 zones take 1-2 hours in all (estimate; the count is from TASKS.md).
- A batch doesn't wait for it: a country whose files aren't there runs without its border fixes and gets them later, at the cost of another solve.
## 9. T-1258: do the 114 medical zones here
Yes. All 114 (89 in China, 25 in North Korea) are solved again here, and a solve redraws trips across zones. Doing medical just before saves the smaller run about 20 minutes of redraw and the market files of 18 Chinese regions.
- **The smaller run shrinks to the US:** 228 zones changed, 236 redrawn, about an hour at 4 cores (estimate, was 1.5-2). Drop `t1258-med`, take the medical zones and `near7.txt` out of `cross.txt`, rename the last two jobs.
- `t1258-med` becomes two jobs of a few minutes, straight before batch 1 (North Korea) and batch 2 (China). No freeze may fall between it and its solve.
- The cost: China's medical trips stay wrong until batch 2. If T-791's code is not in within a few days, keep the smaller run as it was planned.

## 10. Queue
One job per batch, each `after` the one before, `"min":4`, `"locks":"own"`, `"backup":true`, `"writes":["packs","registry"]`, command `{py} -I trainworld/pipeline/world_run.py solve T-791 <places> --jobs {cores}`. Batch 1: `KR,KP,PH,ID,TL`. Batch 2: `CN,MO,TW,MN`. `start_difficulty.py --fresh` after batches 2 and 8, or before any publish.
## 11. Checks after each batch
- Every zone asked for is `shipped`, and its jobs text names the rule. Total jobs, people and commuters within 0.1% of before.
- Fit board: no country held that wasn't before. Mean commute by country, before and after.
- `freeze.py moved`: list zones over 20%. Expect few outside the largest cities; look at each one that is under 1M people.
- One big city per batch by its center's share of jobs: Seoul, Beijing, Madrid, Bangkok, Mumbai, Moscow, Istanbul, Buenos Aires. Beijing's two central districts: 10.7 to about 12.9%. Routed drives: a handful at most. Airports at or above their staff figures.
- Before publishing: `tools/release/riders_check.py`. Up to 16% on one line is expected in Seoul, 12% in Moscow.

## 12. What Anita is told
- **Before:** the hours, that Japan doesn't change, that saves keep working but riders on lines into big centers go up and outer lines go down, by up to 16% on one line in Seoul (estimate), and T-6033's download list.
- **After batches 1 and 2, then at the end:** what is in, one city's before and after, and that it is ready to publish. Publishing waits for her word.

VERDICT: simplest

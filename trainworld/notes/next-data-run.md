# Next world data run: US students (T-315) and five airports (T-8110)

**Changed 12-29 12:45 (world data):** T-8259 is on master. Rehearsed on live data without writing or copying: every student and airport step, and the trips across zones. The run is 227 US zones and 5 airport zones, five queue jobs, about 1.5 h at 4 cores. **Before queuing: the scratch-tree test in section 6 has not run, and St Kitts needs one Wikidata question (section 3).**
T-1258's 114 zones in China and North Korea go into notes/big-data-run.md, which solves them again anyway. If T-791's code hasn't landed by 2027-01-02, run them here after all.

Scripts and lists: `../artifacts/trainworld/scratch/nextrun/`. "Measured" = from data, a rehearsal or a log; "estimate" says so.

## 1. What each change needs
- **No commute solve.** The solve reads the packs' home and work weights only (`sim/src/bin/joint_gravity.rs`). T-315 replaces school and university arrays (`tier0.py:1740`), T-1258 only `medical_visits` (`enrich_medical.py:289`). Jobs, workers, people and commute flows stay.
- Readers of the changed arrays: trips across zones (`sim/src/demand/cross.rs:173-196`), trips in the game (`everyday.rs:1263-1275`), which cells merge (`merge_cells.py:88,95`, always inside one 2 km square), the pack gate (`pack_gate.py:739-743`).
- Airport trips are read by the trips across zones too (`cross.rs:122`), so the airport pass goes before that step.
- So: destinations, `cross_everyday` for whole solve regions, market files and rows of every zone in those regions, `localTrips`, start tiers, fit board, freeze.

## 2. Zones (measured)
- T-315: 228 US plan rows, 227 in this run. **Onslow County (onl) is out:** its step stops with "university location coverage below 95%", because two small colleges (James Sprunt, 421 students, and Pamlico, 69) lie off its map. T-8259's rule forgives one. It keeps today's students until that rule changes; left in, it would stop the first job and with it the chain.
- Airports: Zuunmod (zuu, Ulaanbaatar's airport), Basseterre (sgt, St Kitts), Santa Cruz (sac, Viru Viru), Geelong (gte, Avalon), Sunshine Coast (sun). All are shipped plan rows. Four have a fine copy; Basseterre runs in place.
- Fine (resolution 9) copy among the US zones: Kauai only. The other 226 run in place, which T-8259 allows for this step.
- The join redraws 14 regions, 288 zones, and writes 289 market files (Kauai has no neighbours). The gate covers the 232 named zones, not their neighbours.

## 3. What the rehearsal found (each step on the live data in memory, nothing written)
- **US: 227 of 228 pass.** Students 16,123,124 -> 10,442,164. No other value in any pack changes. Seattle 249,838 -> 111,676, Kern 40,628 -> 23,606, McLennan 43,883 -> 116,576, Miami 351,317 -> 188,127, Dallas 439,734 -> 252,403: the same as the builder's copies. Preflight passes for all.
- **Airports: 4 of 5 pass.** Trips a day in the zone: Santa Cruz 0 -> 5,309, Geelong 0 -> 410, Sunshine Coast 1,454 -> 1,963, Zuunmod 0 -> 77. Zuunmod is small because 97% of Ulaanbaatar's airport trips start outside it; the trips across zones place those.
- **Basseterre stops:** no saved Wikidata answer for airports SKB and NEV, and the step may no longer ask by itself. One small query, no file, from `trainworld/pipeline` before queuing: `..\..\venv\Scripts\python.exe -c "import enrich_airports; enrich_airports.fill_wikidata_boardings(['NEV', 'SKB'])"`. Or take `sgt` out of `air5.txt` and `cross.txt`.
- **The queue refuses the old entries.** `rebuildq.py` now takes only build, solve and rebuild after `world_run.py`, so `world_run.py step light_pass` is a bad command. Section 7 calls `light_pass.py` itself; the queue's own check passes, and so do its `plan` and preflight.
- **Start tiers must come before the freeze** (docs/world-run.md "Start tiers"). The old order would have left them out of the frozen game files.
- Medical, for the big run: Xundian under 500 m 0.19% -> 16.81% (expected 17.19%), mean kept distance 39.15 -> 3.26 km (expected 3.26). Phyongsan 29.02% -> 31.44%, 3.02 -> 2.50 km. Same estimate as T-1258's plan, on the arrays the landed step wrote.

## 4. Time at 4 cores
| Job | Minutes | From |
|---|---|---|
| 1 `t315-us` | 17 | steps 5.7-9.4 s a zone (T-8259's copies), then the US fit, 8 min (12-29 log) |
| 2 `t315-air` | 3 | 3 zones took 32 s on 12-29, then four small fits |
| 3 `t315-join` | 50 | trips across zones 14 (measured today: 586 s on one core to find the regions, about 240 s to draw at 2 threads); market 3 for files, up to 10 for rows; local trips 12; fits 9 |
| 4 `t315-tiers` | 14 | 10.4 min of measuring at 3 cores on 12-25 |
| 5 `t315-gate` | 7 | 0.88 s a zone on 11-29, building its program, freeze |

Total about 1.5 h. Only the trips across zones were timed today, on a busy computer; the rest comes from logs.

## 5. T-791 later
It changes none of the 227 US zones (published jobs). It does solve the five airport zones' countries again, which keeps their airport trips.

## 6. Small test first: still to do
A helper may not copy game data (Anita, 12-09), so the scratch tree is a builder's or the orchestrator's to make. Without it these have not run together on changed data: writing the packs, trips across zones, market, local trips, gate.
- Needed, in one folder on C: hard links to `data/packs`, `data/work` (top-level files), `data/built/res9` and `data/built/pairs`, as `solve_stage.make` does; **real copies** of `app/src/game/*.json`, `pipeline/*.json`, `data/work`'s files that aren't per zone, and `data/work/<id>.*` for the tested zones. The audit files are written in place, so a hard link there would change the live file.
- Then with `TW_RUN_ROOT` set to it and `TW_SIM_DIR` to the real `sim/`: the first three jobs' commands on `sea ken mco mim dll` and `sac`, then `--steps gate`. No freeze. Medical: `--through "enrich_medical {id}"` on `xud phy`.
- Expect section 3's figures, and in the gate no new FAIL.

## 7. Queue entries
Copy `us227.txt`, `air5.txt` and `cross.txt` (232) from the scratch folder to `trainworld/data/work/nextrun/`. The entries are also in `queue.json` there, ready for `rebuildq.py add`.
```json
{"id": "t315-us", "task": "T-315", "what": "official student counts in 227 US zones", "kind": "rebuild", "min": 4, "writes": ["packs", "registry"], "locks": "own", "backup": false, "est_min": 17, "cmd": ["{py}", "trainworld/pipeline/light_pass.py", "run", "--jobs", "{cores}", "--batch", "t315-us", "--ids", "trainworld/data/work/nextrun/us227.txt", "--through", "tier0 {id} --universities", "--steps", "backup,through", "--backup", "../undo/T-315"]}
{"id": "t315-air", "task": "T-315", "what": "airport trips in five zones: Zuunmod, Basseterre, Santa Cruz, Geelong, Sunshine Coast", "kind": "rebuild", "min": 4, "after": ["t315-us"], "writes": ["packs", "registry"], "locks": "own", "backup": false, "est_min": 3, "cmd": ["{py}", "trainworld/pipeline/light_pass.py", "run", "--jobs", "{cores}", "--batch", "t315-air", "--ids", "trainworld/data/work/nextrun/air5.txt", "--airports-only", "--steps", "through"]}
{"id": "t315-join", "task": "T-315", "what": "trips across zones, market rows and local trips for the 232 zones and their regions", "kind": "rebuild", "min": 4, "after": ["t315-air"], "writes": ["packs", "registry"], "locks": "own", "backup": false, "est_min": 50, "cmd": ["{py}", "trainworld/pipeline/light_pass.py", "run", "--jobs", "{cores}", "--batch", "t315-join", "--ids", "trainworld/data/work/nextrun/cross.txt", "--steps", "cross,market,trips"]}
{"id": "t315-tiers", "task": "T-315", "what": "start difficulty measured again", "kind": "rebuild", "min": 3, "after": ["t315-join"], "writes": ["registry"], "est_min": 14, "cmd": ["{py}", "-I", "trainworld/pipeline/start_difficulty.py", "--fresh", "--jobs", "{cores}"]}
{"id": "t315-gate", "task": "T-315", "what": "gate for the 232 zones, then the freeze", "kind": "rebuild", "min": 4, "after": ["t315-tiers"], "writes": ["packs", "registry"], "locks": "own", "backup": false, "est_min": 7, "cmd": ["{py}", "trainworld/pipeline/light_pass.py", "run", "--jobs", "{cores}", "--batch", "t315-gate", "--ids", "trainworld/data/work/nextrun/cross.txt", "--steps", "gate,freeze"]}
```
- **Undo copy**: job 1 hard-links packs and fine copies into `data/undo/T-315/` and copies the registry and market rows (`--backup ../undo/T-315` is read from `data/work`).
- **It misses, so copy by hand first** into `data/undo/T-315/more/` (about 77 MB, plain copies): from `data/built/pairs/`, the `.cross_everyday.json` of anm, atl-us-south-atlantic, cic-us-east-north-central, hfd-us-northeast, hoo, hos-us-west-south-central, nal-us-east-south-central, pho-us-mountain, snd-us-pacific, sts-us-west-north-central, lap-bo, mel, ula-mn (sgt-kn has none yet); from `data/work/`, `market_rows.json`, `market_rows.inputs.json`, `wikidata_boardings.v3.json`; from `app/src/game/`, `local-splits.json` and `start-difficulty.json`; and `tools/fitboard/fit.json`. The audit files in `data/work` aren't kept; no player sees them.
- **Fit**: jobs 1 to 3 each end with the fit of the countries they changed. "Fit held" stops the chain until it is settled. None of the five countries is held now.
- Read "new fails" with care: light_pass compares with November packs.

## 8. Checks after
- Unchanged: people, jobs, workers, commute flows, `joint_commutes` files, outlines, the zone list. Fit board: "between" unchanged for the US; US trips a person about 1% lower (3.168 now, 3.132 real).
- US students in the 227 zones: 16.12M -> 10.44M. Nantucket has none: a WARN. Onslow unchanged.
- Airport trips as in section 3.
- `freeze.py moved`: no US zone's total should move over 5%.

## 9. What players see, and what to tell Anita
- US, whole zones (estimate): total trips -2.8% (Clallam) to +4.7% (McLennan). At 2 km: 674 of 534,326 squares with 5,000+ trip ends move over 20% (counted before sharing over campuses; count again after the landing).
- Changelog, one item: "US universities now use official student counts, so big state universities get more trips and many small colleges get fewer".

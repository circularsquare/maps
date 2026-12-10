# T-5779 plan (with T-943, T-968): the register step uses the job's cores

## What the player will see

Nothing in the game changes: the same zone bubbles and Cities tab figures, byte for byte. Joins and market-only
steps finish about 25 minutes sooner, so a country rebuild reaches 8800 and the next publish sooner.

## The simplest model and its invariant

`zone_summary` is a pure function of one pack (its .json and .bin) and the sim's sources; packs are independent.
So the 4,908 packs split into small chunks run as separate `zone_summary.exe` processes, `jobs` at a time, and the
results merge in chunk order. Invariant: **local_trips' result and the bytes it writes (registry `localTrips`,
local-splits.json, key order included) do not depend on `jobs`.** Same rule for market_zones, which already holds
it (its pool is byte-identical to one process, T-2702): register passes the step's cores always, and market_zones'
own rule (`len(ids) > workers`) decides whether to pool. The `>= 100` special case in register.py goes.

Re-reading only changed packs: not planned. It needs a cache (per id: pack hash + simbin.source_sha), derived state
where a wrong skip leaves a stale bubble figure nothing catches, for about 5 more minutes a join after the parallel
change (hashing 4.5 GB takes some back). Revisit if zone_summary passes 10 minutes again.

## Measured (one core, machine busy: 9-12 of 14 cores claimed)

- 150 random packs copied to scratch: 72.2 s, 0.48 s a pack: **37-39 min for all 4,908 on one core**.
- The same 150 in 2 processes: 36.8 s wall (1.96x), slices uneven (36.8 and 23.0 s; one pack, phs, takes 6.5 s),
  so small chunks from a queue balance better than equal slices.
- Peak memory of one zone_summary process: **70 MB** (largest pack, mic 12 MB: 67 MB).
- market_zones `Field()`: 18.7 s a process; 103 zone files over 6 workers took 63 s (20261210-054807).
- Real register steps (market log header to file end): 20261210-092034, 6 ids, 36.6 min; 20261210-132231, 41 ids,
  40.2 min. So zone_summary is about 30 of those minutes, not the review's 15-25.

## Where --jobs reaches register, and every caller

- world_run `step()` (world_run.py:526-531) sets OMP_NUM_THREADS = --jobs (the queue: world_cores 6) for every
  step. Register reads it only for market_zones (register.py:66) and only with 100+ ids; local_trips never.
- `zones.local_trips` callers: register.py:71 (`--trips`: the join's market step, world_run.py:1714, and the
  hand-run docs), light_pass.py:267 (the `trips` step, launched at light_pass.py:171 with no thread env), zones.py:71
  (`zones.py --trips` by hand; docs/adding-a-city-by-hand.md:196, docs/code-map.md:616).
- `register.py --market` callers: world_run.py:1714 (join market step, all ids), :1433 (gate, a chunk of 4-10
  rows), :489 (register_gated). All run under step(), so all get OMP_NUM_THREADS = --jobs.

## Changes by file

- pipeline/zones.py `local_trips(reg, jobs=None)`: `jobs` defaults to OMP_NUM_THREADS (else 1). Build the exe once
  (`simbin.exe(ROOT, "zone_summary")`, which honours TW_SIM_DIR), then chunks of `min(1500, ceil(n / (jobs*4)))`
  names (about 205 for 6 jobs; 1500 stays the command-line cap, T-2695) through a ThreadPoolExecutor(jobs) running
  `subprocess.run([exe, *names], cwd=data/packs, capture_output=True, text=True, check=True)`; `pool.map` keeps
  chunk order, so `trips.update` is in registry order as now. Print one line a chunk done
  (`zone_summary 820/4908 packs, 140 s`): it times the step and keeps the QUIET_S stack dumps away.
  Update the module docstring line 10 ("in chunks over the step's cores").
- pipeline/register.py: read `cores = int(os.environ.get("OMP_NUM_THREADS", "1"))` once; market_zones gets
  `--workers cores` whenever cores > 1 (drop `if len(ids) >= 100`); `zones.local_trips(reg, cores)`. Docstring
  lines 10-11 to match.
- pipeline/light_pass.py:171: `self.step("trips", ..., env=self.threads())`, so its trips use its --jobs.
- No change to world_run.py (its limits are upper bounds), the core claim (the two parts run one after the other
  inside the job's 6) or zone_summary.rs.

## Tests

No standing test. One equivalence check in the worker's scratch: a 200-pack registry subset, `local_trips` at
jobs=1 and jobs=6 with SPLITS pointed at scratch; returned dict and written bytes identical (about 2 min).
market_zones' pool is already byte-identical (T-3244, T-2702).

## Checking the speedup on one real join

The orchestrator times the next queue join's `join.market.log`: header time to the file's last write, against
36.6 min (6 ids) and 40.2 min (41 ids) above. The new per-chunk lines give zone_summary's own minutes; expected
6-8 min at 6 cores on a quiet machine, so the register step lands at about 8-14 min (market rows are 5-7 min of it
when the sim's sources changed since the last market step: the next-largest piece, not in this task). A gate
register with 7-10 rows now prints `N/M zone files, X s`; compare with the 52-102 s chunks before.

## Risk

- Memory: zone_summary 6 x 70 MB, negligible. A gate of 7-10 rows now runs 6 market_zones workers of about 1 GB
  for under a minute (64 GB machine, 31 GB free now); two overlapping gates 12 GB, acceptable.
- Such a gate pays 6 parallel Field loads (19 s) and a Groups per chunk: a small gain, possibly neutral. If a gate
  register gets slower, the threshold comes back as `len(ids) > 2 * cores`, not 100.
- A zone_summary panic fails the step as now (check=True). Lands between queue jobs.

**Estimate**: one agent (Sonnet is enough: the files and the rule are settled here): about 35-45 min including the check.

## Plan check findings, taken into the build (Neon, notes/T-5779-check.md: simplest)

- market_zones' one pool rule is `len(ids) > 2 * workers` from the start (not `> workers`), so a 5-10 row gate chunk stays in one process (no N Field loads, no per-id Groups loads).
- register.py reads the cores once, before `--market` runs: market_zones.pooled() sets OMP_NUM_THREADS to 1 in the parent and never restores it, so local_trips must get the number passed, not read it after.
- local_trips guards an empty id list and an empty OMP_NUM_THREADS (`int(os.environ.get("OMP_NUM_THREADS") or 1)`).
- light_pass.py:171 gets `env=self.threads()` as line 164 does.

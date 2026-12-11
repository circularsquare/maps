# T-4823 t4823-vn: why the market step failed (diagnosis, 12-11)

Run: batch 20261211-115543 (artifacts/trainworld/rebuildq/t4823-vn-20261211-115541.log). The market step's own log,
artifacts/trainworld/world_run/20261211-115543/join.market.log, is two lines: the `register <141 ids> --market --trips`
header (VN's 93 rows plus the joint group's 48 fixed neighbours) and `knd: not in build_city.CITIES`. It failed in 2 s.

- **Premise the run assumed**: every id in the joint group is in the world plan (so in `build_city.CITIES`), since
  `pipeline/register.py` `_main` checks every id it is given against CITIES before it does anything.
- **Observation**: knd (Kandal Stueng, Cambodia) is a fixed neighbour of the can-vn group and is still registered
  (registry.json, data/packs/knd.json), but it left world_plan.json at 05:27 when queue job t5571-kh-plan ran
  (commit 08bb40cd6, "knd retired into phn"). Its follow-up t5571-kh-ret, which unregisters knd and moves its packs,
  is held (05:30 hold: lift with t5571-kh-build, waiting on the res-9 widening). So since 05:27 knd is registered but
  not planned, and any market step whose id list holds knd stops at that check.
- **Cause**: that split state plus an over-strict check. register.py needs a CITIES config only to write a *new*
  registry entry (`entry()`); for an id already registered it only refreshes the box (zone_boxes.box reads the pack's
  boundary file), and market_zones.py and zones.local_trips read packs and the registry, never CITIES.
  The Thailand join at 10:22 did not meet it because knd was not in its group.
- **Not the cause**: T-6175 (sim cache), T-6162 (shared_lock.read_bytes) and T-6161 (overlap check). The step died
  at the id check, before it read a pack or ran a sim binary. register.py's own shared_lock.read_json had succeeded.
- **Nothing half-written**: register.py exits before its only registry write; the lock is released on exit. What
  stands: the joint solve's 471 files are live and VN's rows are registered, but their market packs (e.g.
  hoc.market.json 12:50) come from the per-gate registers and predate the solve (hoc.json 13:50); the drives,
  corridors and freeze did not run. That is stale, not broken, and the market-only run writes over it.

## What next

- `world_run.py join --market-only --from-log artifacts/trainworld/world_run/20261211-115543/join.market.log`
  as it stands **fails again**: market_only only drops ids that are no longer registered, and knd still is.
- **Code fix (preferred)**: pipeline/register.py `_main`, ask for `cid in CITIES` only when `cid not in have`
  (the pack and boundary file check stays for all ids). Then the market-only run from the log ships and freezes all
  141 ids, knd included. This also covers every other join whose group touches a row between its plan edit and its
  unregister, now (Cambodia's neighbours) and later.
- **Without a code fix**: `join --market-only --ids <the log's 141 ids minus knd>`. VN ships and freezes; knd's
  market pack keeps its pre-solve pairs with Vietnamese places until the Cambodia rebuild retires it (small, temporary).
- Either way, this re-run is the first market step on T-6175's sim cache (the trips step's zone_summary goes through
  simbin), so read its log for a simbin error before assuming the freeze.

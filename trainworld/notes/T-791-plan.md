# T-791 plan: more jobs where jobs are already dense

World data, 2026-12-29. Replaces the plan that wasn't built (10 million people threshold). Anita's yes 12-29; full strength is the orchestrator's pick. Evidence: `T-791.md`. The run: `big-data-run.md`. One landing, one builder, pipeline files and one gate limit.
**Measured** = read-only replay of 257 of the 4,352 zones on 12-29, one core (`../artifacts/trainworld/scratch/bigrun/`: `inplace.py`, `inplace.json`, `ana.py`). **Needs a run** marks what isn't measured.

## The rule
**An OpenStreetMap job place counts 1 + D / 10,000, D being the jobs per km2 around it. The OSM part is then scaled back to its share of all jobs.**
- It holds where all of a zone's jobs come from the proxy. That is the existing `capped=True` case, so there is no new flag, size threshold, city list or Moscow exception.
- D is the proxy's own first pass (the three parts before any cap, times the zone's jobs), smoothed by a 2 km Gaussian. The new pack's jobs are never fed back in, so building twice gives the same answer.

## Code
1. **`tier0.job_shares`, capped only:** after the three shares are made and before the cell cap, `s_osm *= f`, then `s_osm` is scaled back to its sum. What the place cap took off stays off. The cell cap (500 x the square root of jobs in thousands) then holds as today: with the factor after the cap, 13 of 285 zones passed 600; before it, none did.
2. **`tier0.jobs_from`** goes through `job_shares` in both cases. Its second copy of the blend is deleted. Uncapped results stay byte-equal.
3. **The jobs source text** says the rule was applied. That text is the only record of which packs have it.
4. **Shipped packs take it at their next solve**, as they take a new work-from-home share (`work_from_home.put_at_share`, called in `world_run.solve_staged` before the snapshot). A sibling call finds the unit's proxy packs whose source text lacks the rule and rewrites them inside the solve's stage. A fault leaves the live packs alone. No new runner.
   - Work the proxy out twice on resolution 9 cells, with and without the factor. Sum both to the pack's own cells. Multiply today's jobs by the ratio and scale to today's total.
   - Then `enrich_airports.airport_staff`; `commute_work` = jobs x (1 - the header's home share); `zone_work` and `zone_col` to match; errand and leisure jobs again by `everyday_fallback` or the country's own source.
   - `everyday_pack` refuses merged packs today (`tier0.py:1012`): it gets the same in-place path T-8259 gave universities. Packs with a fine copy go through `merge_cells`, as `put_at_share` does.
5. **`market_drives.zone_centres` keeps a place's stored zone centres while none has moved 1 km** and the zone count is the same. Today a 1 m move gives a new hash and every place within 400 km is routed again. This rule moves nearly all of them: about 8 hours in all (4-6 s a place in the 12-21 and 12-24 logs), and China alone would pass the step's 60-minute limit, as it did on 12-16. Largest centre move measured: 0.70 km (Ho Chi Minh City); 3 of 257 zones pass 0.5 km. The lie: road detours are measured from a point up to 1 km off.

**Why the ratio, and not the proxy afresh.** My replay without the factor differs from today's pack by a median 0.7% of jobs at 2 km, over 2% in 56 of 257 zones and 8% at most (Verona, Geelong, Lethbridge, Montreal). Airport staff explain little of it. Not the blend: it matches the pack's text. **The cause isn't known.** The ratio moves only what Anita agreed to. A later full rebuild of such a zone will still bring the drift, as it would today.

## The place cap (0.75% of jobs for one mapped place)
- It sits in the signal cache, before the factor. **With the factor, 109 of 257 zones have a place over 0.75%, and 5 over the gate's 1% limit:** Quanzhou 1.28%, Anshan 1.23%, Kanpur 1.09%, Xichang 1.04%, Taizhou 1.04%. At most about 85 zones of 4,352 (the sample leans to big cities).
- Holding each cell at 0.75% didn't help: these five are the same with it, since a large mapped area covers many cells.
- **Choice:** the cap stays on a place's mapped size. `osm_signal_line` reports the share with the factor, so the gate reads the true figure, and `osm_top_place_jobs_share` goes from 1% to 1.5%. What that lets through: a place at 1-1.5% lifted by a dense surrounding. Without the factor none passes 0.75%. An exact cap needs the place list inside `job_shares`, for a difference of at most half a percent of a city's jobs.

## Which zones
- **In: 4,352 zones, 5.73 billion people**, everything whose jobs source starts "tier 0 proxy".
- **Out: 598 zones with published workplace counts.** US 237, Brazil 178, Mexico 105, Japan 41, Germany 11, UK 9, France 7, New Zealand 6, Shanghai, Hong Kong, Singapore, Toronto. The published count already fixes each district, block or address.
- Worth a later look, not in this landing: 20 of those zones where one published unit can be a whole big city, so the proxy alone decides its centre: 11 German, 7 French, Shanghai, Hong Kong. Not measured.
- Guest countries inside a zone (Monaco, Andorra) keep their own uncapped spread.

## Signal caches and OpenStreetMap files
- Signal cache: 2,098 zones have it, 2,254 don't. **All 4,352 still have their OSM job-place list, and every GHSL building tile the 2,254 need is on disk. No download.**
- Without the cache, only the building volumes and job places are worked out again. People come from the pack. No water mask or extract is read. About 1.3 s a zone, 0.8 s with the cache, plus reading the pack.
- 3 zones stopped my replay on a self-crossing outline (Kolkata, Kuwait, one in the UK): `shapely.make_valid` first.
- Optional and not advised: 2,246 of the lists are older and don't mark industrial land, which should count a quarter. Refreshing them means up to 257 OSM files, largest groups India (752 zones), Pakistan (190), Indonesia (116), Germany (62). Sizes are known for 35 files: 10.3 GB; the rest aren't in the logs. They stay as they are until a zone is rebuilt.

## Airports
Airport staff are apart from the proxy: `airport_staff` runs after it, tops the land within 3 km up to the staff figure, and never takes jobs away from an airport that has more. Istanbul Airport's -38% came from a replay without that step. In the run its jobs can fall only as far as its staff figure. **Needs a run:** the final Istanbul figure.

## Tests (`trainworld/pipeline`)
- New `test_job_density.py`: OSM share unchanged by the factor; even density changes nothing; two equal places, the one in the denser area gets more; the cell cap holds after the factor; uncapped `jobs_from` byte-equal to before.
- In-place step on a small merged fixture and one with a fine copy: total jobs, people, `commute_home` and every unrelated array equal; `commute_work` and `zone_work` agree; `read_pack.check` passes; a second run changes nothing; a pack with published jobs is left alone; an airport ends at or above its staff figure.
- `market_drives`: a 900 m move keeps the stored centres, 1,100 m or a new zone count doesn't.
- No existing expected result should change except the gate limit's. If `test_guests.py` or another does, stop and report it.

## Done
`C:/Users/anita/projects/maps/venv/Scripts/python.exe -m unittest discover -s trainworld/pipeline`, `C:/Users/anita/projects/maps/venv/Scripts/python.exe -m ruff check trainworld/pipeline`, `node trainworld/checks/gates.mjs` (all three pass `worker_allowlist.py --tree t791`). No solve, freeze or live pack. Docs: `docs/country-data.md` "Jobs", `docs/world-run.md` on the solve's stage and routed drives.

## What players see
- About 2.3% of the jobs in these zones move to another 2 km square (T-791.md). Median in the replay: 0.6% under 0.5M people, 1.2% at 1-2M, 3.9% over 5M; most 8.9%. Homes and totals stay.
- Lines into centres gain, outer lines lose (estimates, `scratch/t791riders/result.md`): Seoul Airport Railroad +16%, Gimpo Goldline -11%; Moscow's best line +12%, worst -9%. Downtown parking costs a little more.
- Known to get worse: Toronto's fit (18.5 to 20.2% misplaced), though Toronto itself is out; 19 of 94 small test zones by over half a point.
- **Changelog draft** (area demand, added with the first batch): "Big cities have more jobs in the center, so expect more riders on lines into downtown". No in-game string changes.

## Production files
- `trainworld/pipeline/tier0.py#job_shares#jobs_from#osm_signal_line#everyday_pack`, `trainworld/pipeline/world_run.py#solve_staged`, `trainworld/pipeline/market_drives.py#zone_centres`, `trainworld/checks/pack_gate.py#THRESHOLDS`, `trainworld/docs/country-data.md`, `trainworld/docs/world-run.md`

VERDICT: simplest

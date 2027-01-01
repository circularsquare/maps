# T-8246 plan (with T-8228): two small script fixes before the next data runs

World data, 2027-01-01, by reading. Code only: no run, no pack, no download. One builder, one landing. Both take effect zone by zone at the next build or gate (batches 5 to 8).

## T-8246: a pair with no road path drives 1.3 times the straight line, not 1.40
**Today.** `pipeline/routes.py` stores `ROAD_DETOUR` (1.3) for a pair with no road path. The sim multiplies every stored factor by `road_routed_scale` = 1.3 / 1.210 (`sim/src/demand/kernel.rs` `drive_factor`), so these drive at 1.40.
**Rule.** What the pack stores is the routed factor, before the game's scale. A pair with no path stores the factor that comes out at `ROAD_DETOUR` after it: 1.210, written as one named constant beside `ROAD_DETOUR` with that
reason in its comment.
**Where** (each is the value for "no path"): `_near`'s `np.where(den > 0, ..., ROAD_DETOUR)` (about line 802), `drive_tables`' no-road branch and its log line (about 849-852), `_routed`'s `ff` (about 920), and nothing else. **`drive_factors` is deleted**: nothing calls it (git grep, checked twice), so it and its line in docs/demand-runtime.md go, with any helper only it used. Not the straight connectors from a place to its road (`zconn`, `cconn`, `d * ROAD_DETOUR`): those are metres on the ground and get the scale like the rest of the path.
- Finished packs keep 1.3 until their next route build: on disk it can't be told from a real 1.30 (T-7723-plan.md). Mixed packs are fine, 0.1% of near pairs and 1.1% of far ones.
- No sim change.

## T-8228: the water check asks only for water the zone's mask can hold
**Today.** `checks/pack_gate.py` `water_points` tests the 40 largest water polygons 80 m across or more, but a zone with a 50 m mask drops water under `min_width_m` (100 m). Kapit was parked for four 80 m river stretches (T-8162).
**Rule.** A water point counts only when its polygon is at least as wide there as the mask's own `min_width_m` (`header["water"]["min_width_m"]`, missing: as today), and never under `2 x WATER_MIN_RADIUS_M`.
**Where.** In `water_points`, after the two ways of getting the points (the stored file and the live sample), so both follow one filter and stored files need no rewrite. Under 3 points left: the same "skip" as today, naming the width used.
- This loosens a check on purpose, only for water the mask drops by design. List what it lets through: on the `water_points.json` files on disk, how many zones change verdict, by name if under 20. If a zone that failed for a real
  reason would pass now, stop and report.

## What else
- Neither changes a finished zone's state: `gate_record.needs_build` and the gate's hashes read the pack and the row, not these scripts. The builder confirms it.
- Track rule rows: 0. Edit time: none. Derived state: none.
- **What the player will see:** nothing until a zone is rebuilt; then island and far drives without a road are 7% shorter.

## Done when
- A test for each: a pair with no path stores the value that times 1.3 / 1.210 is 1.3 (within the pack's rounding), with and without roads in the pack; a 90 m wide river in a 50 m mask isn't asked for, a 110 m one is. Their comments cite `demand-runtime.md` "Routed walking and driving" and `adding-a-city-by-hand.md` "5. Check each pack".
- `docs/` where the 1.3 or the 80 m is stated says the new rule (`demand-runtime.md` "Routed walking and driving" states the 1.3; then grep `demand-rules.md` M74, `country-data.md`, `world-run.md`, `zones.md`, `adding-a-city-by-hand.md`).
- The pipeline and gate unit tests, ruff and the gates pass.
- T-8228 closes with T-8246.

## Production files
- `trainworld/pipeline/routes.py#_near#drive_tables#_routed#drive_factors`
- `trainworld/checks/pack_gate.py#water_points`

VERDICT: simplest

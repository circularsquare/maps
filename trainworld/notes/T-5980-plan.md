# T-5980 plan: trips under 500 m are left out (commutes and outings)

Her 12-09: "lets make the cut at 500m ... it basically just drops the adjacent bubbles trips". Written against master 84e627bf4. Paths under `trainworld/sim/src/demand/`. Nothing here was run except the allowlist checks.

## Simplest model and invariant
- **Invariant: no trip of any local kind is counted at a straight-line length under `MIN_TRIP_KM` = 0.5, where a trip's length is the one the trip-length graph counts it at.** Dropped trips vanish from every total and denominator (walked and driven too), with no replacement, as the 150 m cut does today.
- One constant, in `lengths.rs` (it owns "a trip's length"). 0.5 km is already an edge of `LEN_EDGES_KM`, so the graph's first two bins are empty exactly.
- **Outings** have a length per sample (cell-centre distance): `everyday::Sampler::draw` compares it to the constant, as it does 150 m now.
- **Commutes** have no per-trip length. The game's only commute length is `LenKernel`'s even spread of a zone pair over its two squares. So the cut is that spread's share under 0.5 km. `LenKernel` gains `kept(hdx, hdy, si, sj)`: the share of a pair's point pairs at 0.5 km or more (own 2 km square about 0.84, the next square about 0.99, two squares apart 1). Its spread entries leave out the bins under the cut, renormalised to the kept share.
- **Why nothing simpler works:** commutes are a balanced gravity. Cutting the decay before balancing (or in the packs) moves the short trips to other pairs instead of dropping them, and needs every pack rebuilt. So the cut runs once at open, after the factors exist. Dropping only the zone's own pair would cut 2 km, not 500 m.

## Changes
- **lengths.rs:** `MIN_TRIP_KM`. `LenKernel::new` skips bins under it, renormalises each entry to its kept share, and stores that share. New `LenKernel::kept`. Module doc: the own pair no longer keeps its 0.52-of-a-side mean.
- **kernel/gravity.rs:** new `Gravity::drop_short(&mut self, z)`. Over each zone's near zones (`Zones::near`, reach `ceil(MIN_TRIP_KM / side)` squares), it adds up each pair's lost trips, `t(i, j) * (1 - kept)`, by home zone and by work zone. Then it multiplies every `ftab` entry by `kept` of its `half_offset`, lowers `total` by the lost trips, and returns the two per-zone lists. `mean_km` stays the solve's figure (diagnostics only).
- **`set_walk_fine`:** a sample cell pair under the cut is skipped, so a near pair's walk share and walk cost come from kept trips only.
  - Keep the two skips apart. A pair across land parts stays as today: no same-part pair means `NO_WALK` and share 0.
  - If same-part pairs exist but all are under the cut (a one-cell or tiny zone's own pair), push no entry for that pair. `fine_at` then returns None, and the pair falls back to the zone-centre `walk_c`. Otherwise its kept own-zone commuters would all turn into drivers (Neon check, item 5).
- **api/readers.rs `commute_walk_bands`** (T-587's check, written by calib): spread each pair's trips over its sample cell pairs at or over the cut only, so calib's walk bands agree.
- **api/setup.rs `DemandApi::new`:** call `zone_trip_factors` right after `city_gravity` (it reads the uncut total), then `drop_short`. Then lower each zone's `home_k` and `work_k` by its lost trips over its homes (jobs): only for a zone with homes (jobs), and never below 0, since pull-capped columns and rounding can make the lost trips exceed the zone's own. All of this comes before `set_walk_fine` and `no_rail_trips`. `city_gravity` stays uncut, so the pack round-trip tests stand.
- **everyday.rs:** `draw` reads `lengths::MIN_TRIP_KM`; update the module doc's "150 m exclusion".

## Readers (grep), one owner each
- **The cut:** everyday.rs:18, :365 (`draw`, owner everyday); new: `LenKernel` (owner lengths), `drop_short` and `set_walk_fine` (owner gravity, called from setup.rs).
- **`ftab`, cut at open (owner `drop_short`):** gravity.rs:336 `t`, :557 `no_rail_by_zone`, :595 `no_rail_by_slot`; readers.rs:64 `len_base_raw`; flows.rs:211 (a selection's far end); mode.rs:541 (the pair loop); trip/tests.rs:196, :493. The balancing (gravity.rs:1185-1273), pack_gravity.rs:128 and joint_gravity.rs:400, :480 run on the uncut table, offline or before the cut.
- **`gr.total` (owner `drop_short`):** api.rs:180; setup.rs:188; solve.rs:50, :82; mode.rs:415; readers.rs:20; bench.rs:194, :295; tests api/tests.rs:1873-1882, islands_tests.rs:29.
- **`home_k`/`work_k` (owner setup.rs after the cut):** api.rs:173-181; flows.rs:159; readers.rs:115, :258; views.rs:61, :197, :213; islands_tests.rs:67.
- **`LenKernel::add` (owner lengths):** readers.rs:77, :82, :90; mode.rs:1390-1395; lengths.rs:286 (test).
- **Unchanged, and not cut:** cross.rs and bin/cross_everyday.rs (offline cross-pack outings, which have no cut today); the joint solve's cross-pack commutes. Both leave a thin strip of short trips across pack lines; the orchestrator gave that to world data. bench.rs:285 calls `city_gravity` without `drop_short`: a kernel speed bench only, left uncut. The trip explorer (trip.rs:981, :1005) still explains any two clicked points.
- **Saves and packs:** saves hold inputs only (SPEC 11). Packs ship the uncut factors and `trips`; the cut is applied at every open, so there is no rebuild. The browser's cached result is keyed by the demand code's hash (`DEMAND_KEY`, app/src/workers/demandCache.ts:30-32), so it misses on the new build. An old result may show as a stand-in until the fresh solve (T-4202), as after any demand change. Nothing beyond a recalculation.

## Deletes
- `everyday::MIN_DISTANCE_M` (replaced by `lengths::MIN_TRIP_KM`).
- "150 m exclusion" wording: demand-sources.md 4.1 (four places), docs/demand.md's index row ("trips below 150 m"), everyday.rs module doc.
- The own-pair "keeps 0.52 of a side" claim: lengths.rs module doc, the spread test's 0.5214 assert, demand-views.md "Trips by length".

## What the player will see
A city has a few percent fewer trips: Tokyo about 70.3M to 67.7M a weekday, on section I's packs. The trips that go are mostly walked, so the transit share goes up a little: Tokyo 22.7% to about 23.6%. Walking's share goes down. A home's bubble loses the outings to its own and the next cells. About one in six commuters who work in their own 2 km square are gone. The trip-length graph starts at 0.5 km. Station and line riders hardly move, because almost nobody rides a train under 500 m. No new text or controls. One changelog item.

## Edit time
Nothing is added per edit or per trip calculation. At open, `drop_short` walks about 9 near zones per zone plus one pass over the decay table, well under a millisecond. `LenKernel` is now built at open instead of at the first commute pass: the same one-off cost per worker. Fewer everyday samples are kept, so a solve does slightly less work.

## Derived state
The cut table, `total`, `home_k` and `work_k` are worked out once in `DemandApi::new` from one source (`LenKernel::kept`). Edits never touch them, so nothing is repaired later. The graph's spread reads the same `kept`, so the counts and the graph can't disagree.

## Production files
- Code: lengths.rs, kernel/gravity.rs, api/setup.rs, api.rs (`zone_trip_factors`), everyday.rs.
- Code also: api/readers.rs (`commute_walk_bands`).
- Tests: lengths.rs, api/tests.rs, everyday/tests.rs.
- Docs: demand-sources.md 4.1; demand.md's index row; demand-kernel.md (the commute section, one paragraph beside "The flat near end"); demand-views.md "Trips by length"; demand-worldwide.md (a new bullet in "Commute flows": the rule; why it may not carry over, since surveys differ on counting short walks; check: a survey's share of trips under 0.5 km); SPEC.md section 4 (one clause after "Homes leave out institutions"); DECISIONS.md (Demand: the rule, the even-spread lie for commutes, the cross-pack strip).
- demand-plain.md and the wiki never stated 150 m: no change.
- Overlap: T-6005 (P3) also edits `draw` in everyday.rs.

## Done command, tests, figures
- **Tests:**
  - lengths.rs's spread test: every entry keeps all 10 trips; no own-pair bins under 0.5 km; `kept(0,0,1,1)` within 0.02 of 0.843 (two even points in a 2 km square); `kept` 1 at two squares apart; `LEN_EDGES_KM` holds `MIN_TRIP_KM`.
  - everyday/tests.rs `cutoff_removes_all_modes_without_replacement_and_keeps_boundary`: its 149/150 m fixtures and its distance assert move to 499/500 m.
  - api/tests.rs:1873's test also asserts that the commute and everyday bins under 0.5 km are 0. This checks the invariant together with the total.
  - Pinned figures that move only because of the cut (synthetic grids with cells 400 m apart lose their neighbour outings) are updated, and the report says so.
- **Done:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand`
  - `node trainworld/checks/gates.mjs --change feature`
  - `tools/changelog.py add` (one item)
  - All allowed for the builder.
- **Figures at landing:** Tokyo's trip total and transit share, by `calib` on `artifacts/trainworld/t3233-realnet/tyo_real.json` with `--pack trainworld/data/packs/tyo.json`, as section I. Read calib's stderr line: total = commute trips + everyday trips; share = (commute rail + everyday rail) / total.
  - Run it on master and on the tree: Japan's packs may have changed since section I. About 80 s each on 2 threads.
  - **The orchestrator runs it** (its call): agent_cargo.py refuses `cargo run` in any worker run (`worker_refusal`). Build with `agent_cargo.py --tree t5980 cargo build --profile agent --features demand --bin calib`.
  - The orchestrator also runs the usual NYC figure diff.

## Estimate
- **Similar finished work:** T-5953, everyday.rs plus docs, +175/-130 lines: about 63 min from launch to landing. T-5984, +52/-52: a 41 min Opus run.
- **This one:** about +150/-35 lines, with the check's fixes: **50-60 min**.
- **Builder: Claude Opus** (the orchestrator's call: demand code, the default). Neon reviews it at "Code written".

VERDICT: simplest

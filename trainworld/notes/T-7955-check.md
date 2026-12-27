VERDICT: simplest

1. One new row field `th` (beside `fh`, mirroring `tx` beside `fx` for abroad) applied in `domestic_factors` / `pairFactors` / `longtrip_fit.py`, computed once in `market_zones.py#domestic_rates`. Folding `th` into `ta` would move trips abroad; putting it on zones is unnecessary since domestic faraway trips are place-to-place. No old model or fallback path is kept beside it.
   rule: Inside a country, faraway trips (from 250 km) favour richer places' resident populations in proportion to regional income^0.7, while every place keeps the same total number of faraway trips and holiday extras, nearby trips, and trips abroad stay unchanged; exceptions: an unlisted place takes its nearest listed neighbour's income in the same country, and a country with none uses 1 (keep: needed so unlisted places and countries still work).

2. edit time ok
   Only adds one float multiply in `domestic_factors` ([intercity.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7790/trainworld/sim/src/demand/intercity.rs#L155-L158)) and `pairFactors` ([marketRule.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t7790/trainworld/app/src/game/marketRule.ts#L475-L482)), plus offline Python pipeline work. Nothing on the edit path, no new loops, no cache skipped.

3. derived state: none
   `th` is static world data in `market-rows.json` copied into `Place` at market build time, never invalidated by player edits. Offline, `domestic_rates` computes `th` and `fh` together in one pass over all rows ([market_zones.py](file:///C:/Users/anita/projects/maps/.tw-trees/t7790/trainworld/pipeline/market_zones.py#L1349)).

4. visible: as asked
   Anita chose A on 12-26 ([T-7600-pairs.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7600-pairs.md#L62)). No UI, strings, or changelog item; only the matching wiki phrase in [between-cities.md](file:///C:/Users/anita/projects/maps/.tw-trees/t7790/trainworld/wiki/between-cities.md#L5).

5. limits: ok
   No fixed speed or memory stop rules; `draws_rows.py` checks 1e-5 numerical agreement ([draws_rows.py](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7600/s2/inventory/draws_rows.py#L5)), no penalty/rule/test limit removed, no track rules touched.

6. gaps: three small fixes needed in the plan before launch:
   - **`Place::default().th` will be `0.0`, not `1.0`**: `Place` derives `Default` ([intercity.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7790/trainworld/sim/src/demand/intercity.rs#L656-L657)) and `build_for` initializes `vec![Place::default(); np]` ([build.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7790/trainworld/sim/src/demand/intercity/build.rs#L121)). When `rows` is `None` (including `world_rows_for` at [build.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7790/trainworld/sim/src/demand/intercity/build.rs#L418-L453) and [build.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7790/trainworld/sim/src/demand/intercity/build.rs#L874-L898)), `pl.th` would stay `0.0` and serialize `th: 0.0` into every row unless initialized to `1.0` (custom `Default` for `Place` or setting `pl.th = 1.` before `match rows`).
   - **Zero-guard in `domestic_rates` and `market_check.py`**: existing tests in [test_market_zones.py](file:///C:/Users/anita/projects/maps/.tw-trees/t7790/trainworld/pipeline/test_market_zones.py#L17-L59) pass rows without `ta` or `hh`; `domestic_rates` must guard `own.sum() > 0` (as [draws_rows.py](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7600/s2/inventory/draws_rows.py#L26) does, yielding `th = 1.0`). In [market_check.py](file:///C:/Users/anita/projects/maps/.tw-trees/t7790/trainworld/checks/market_check.py#L88-L108), treat absent `th` as `1.0`, guard `sum(ta) > 0`, and sum each checked country over all `rows` rather than only the `--only` subset.
   - **Minor caller/doc details**: [t7789.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7790/trainworld/sim/src/demand/intercity/t7789.rs#L55) is a test caller of `domestic_factors` that also needs the `th` argument; the new Rust test beside it should cite `docs/regional.md "Sites, pairs and what is solved"` in its doc comment (matching [t7789.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t7790/trainworld/sim/src/demand/intercity/t7789.rs#L31)). All builder commands in [T-7600-draws.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7600-draws.md#L52) are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L69-L311) and match the "Trip figures, sim" budget row ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L120)); `market_zones.py --rows` is correctly left to the orchestrator.

### Focus checks
- **Every place keeps its trips & nothing abroad moves**: Yes. For any place $i$ in country $c$, $\sum_{j \in c} \text{pop}_i \cdot \text{fh}_i^{\text{after}} \cdot \text{far\_curve}(d_{ij}) \cdot \text{ta}_j \cdot \text{th}_j = \text{pop}_i \cdot \text{fh}_i^{\text{before}} \cdot S_0(i)$ because $\text{fh}_i^{\text{after}} = \text{fh}_i^{\text{before}} S_0(i)/S_1(i)$ and `far_curve(d) = 0` for $d \le 300\text{ km}$ (including $j = i$). `th` is only multiplied when `home == true` in `intercity.rs`, `corridor_file.rs`, `marketRule.ts`, and `longtrip_fit.py`; `ta`, `near`, and abroad paths are untouched.
- **No double counting among `th`, `fh`, `hh`, and T-7933's `makes`**: Each does one job: `makes` (in `fh`) scales departures by origin regional income; `th = (1 - hh) * d / m + hh` scales only the residents' part `(1 - hh) * ta` of domestic arrivals by destination regional income while preserving $\sum_{j \in c} \text{ta}_j \text{th}_j = \sum_{j \in c} \text{ta}_j$; `S0/S1` in `fh` keeps each origin's total fixed; `hh` stays the holiday share of `ta`.
- **Sim, `marketRule.ts`, and Python agree**: Yes — all three compute `pop_i * fh_i * far_curve(km) * ta_j * th_j` for domestic pairs at `km >= near_km` (since `inc_i == inc_j` within a country so `rel = 1`, and `km.max(D1_km)^G` cancels `tail(km)`'s denominator in sim and `marketRule.ts`). Note `longtrip_fit.py` must default `th` to `1.0`, not `col`'s `0.0` ([longtrip_fit.py](file:///C:/Users/anita/projects/maps/.tw-trees/t7790/trainworld/pipeline/longtrip_fit.py#L106)).
- **Places and countries without regional income**: Handled cleanly. Countries with no entries in `place_income.csv` (or all `income == 1`) get `d = 1`, `m = 1`, `th = 1`, `S0 == S1`, `fh` unchanged ([market_zones.py](file:///C:/Users/anita/projects/maps/.tw-trees/t7790/trainworld/pipeline/market_zones.py#L797-L805)); unlisted places in a listed country take their nearest listed domestic neighbour's `income`.
- **Holiday share of arrivals (`hh / th`) for T-7842 and F**: For a whole place (row), `(ta * hh) / (ta * th) = hh / th` is exact and always in `[0, 1]` because `th = (1 - hh) * d / m + hh >= hh`. For **F** (trips abroad), `ta` and `hh` are untouched and abroad never uses `th`, so F is unaffected. **Flag for T-7842**: [T-7842-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7842-plan.md#L12) currently gives open zones `hol faraway x s / ta` (without `/ th`), which will disagree with a closed place's `hh / th` when `th != 1`; dividing a zone's share by `th` can exceed 1 in a hotel-heavy zone of a poorer place (`th < 1`) because `th` scales all zones of a place uniformly ([T-7600-draws.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7600-draws.md#L83)). T-7842 landing 2 should reconcile open-zone vs closed-place holiday shares, but this does not block T-7955.

## Goals

No `{goal:...}` tag on T-7955 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L326)).
goals: none further away

CHECK: PASS WITH FIXES

## Fixes taken into the plan (12-26)

All of them, in `T-7600-draws.md`:
- `Place` starts with `th` 1, set where `build.rs` makes its places.
- `domestic_rates` counts a missing `ta` or `hh` as 0 and gives `th` 1 where a country's residents' draw sums to 0; `market_check.py` and `longtrip_fit.py` take a missing `th` as 1; `market_check.py` sums each country over all its rows, also with `--only`, and passes over one with no `ta`.
- `t7789.rs`'s call of `domestic_factors` is named, and the new Rust test names its docs heading.
- T-7842's holiday share, settled in `T-7842-plan.md`: plain `hh` for open and closed places alike, never divided by `th`, so a place is always the sum of its zones and no share goes over 1.

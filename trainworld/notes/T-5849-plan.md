# T-5849 plan: a pack's trips per resident by distance band and kind, from one native command

Read-only plan, revised after the Neon check (notes/T-5849-check.md). Nothing was run; "(guess)" marks anything I didn't confirm in code.

## Check findings (notes/T-5849-check.md)
All nine hold against the code, and each is fixed below:
- **Each way, not legs.** `zone_row_each` and `zone_place_eachway` give trips each way (`market.rs:666`, `market.rs:431`). Legs are `LEGS_OF_LONG` (2) times that (`selection.rs:6`, `selection.rs:1346-1359`).
- **Closed places' distance.** `gid_xy` gives planar metres in the output frame (`market.rs:611-621`). `pr().km` is the chord on the sphere (`market.rs:20-24`, `market.rs:232`).
- **Closed far ends of market rows.** These rows store a global zone id (`intercity.rs:1076-1083`), so a row whose far end isn't open needs a fallback.
- **Units.** Market outings are legs = 2 × outings on a weekday (`exports.rs:572-576`). `leaving_by` is at `market.rs:498`, not `build.rs`. It counts trips each way, half of them residents' (`intercity/tests.rs:1539-1541`), so the residents' legs are 1.0 × `leaving_by`.
- **The day.** The tool is weekday only. A weekday's load factor is 1, and other days scale by `DAY_RATE` (`days.rs:69-72`).
- **Worker permissions.** Raw `cargo`, `--release`, `--manifest-path` and `>` are all refused to workers (`worker_allowlist.py:18`, `worker_allowlist.py:395-396`; `agent_cargo.py:439-440`).
- **The second world-JSON copy** is `intercity/tests.rs:2122-2131`.
- **Where near places' market files load from** was unstated. It is now stated under "Changes".
- **The fixture** `world_packs()` has four places (`t2216.rs:5`, `t2216.rs:17`).

## Simplest model
- **The sim already bins trips by straight-line length.** There is one set of 58 bins (`sim/src/demand/lengths.rs:17-24`). Every survey edge (2, 5, 10, 20, 50, 100 and 300 km) is a bin edge, and the last bin is 300+. So the tool only adds bins into the eight bands. No new distance rule is needed.
- **Each trip layer bins its own trips for a weekday, with no network.** Local commutes and outings already do; the market needs one new reader:
  - **Local commutes:** `DemandApi::len_base` (`api/readers.rs:17-25`) bins every zone pair and scales the result to `gr.total` commuters. Legs are 2 × commuters: `TO_WORK` and `TO_HOME` each sum to 1 (`api.rs:34-36`).
  - **Local outings by purpose:** `EverydayApi.lens` is filled when the pack opens (`everyday.rs:1177-1195`). Legs are 2 × `totals[k]`, since each `OUTWARD` and `RETURN` row sums to 1 (`everyday.rs:54-75`) and a weekday's load factor is 1. This is the same 2 × that `zone_summary.rs:23` already uses.
  - **Market:** nothing bins it yet. It holds:
    - commute rows: the joint solve's commuters across packs plus the 1% add-back, the pack's own included (`joint_gravity.rs:44-46`);
    - outing rows across zone lines.
    - Both kinds of row are stored by home 6 km zone (`intercity.rs:342-365`, `intercity.rs:1076-1088`).
    - Longer trips come from each 6 km zone's pairs (`zone_row_each`, `market.rs:626`).
- **Whose trip it is: the pack its maker lives in**, as a survey counts trips.
  - Both local layers and the market rows are already stored by home, so all of their legs belong to the home pack.
  - Each longer-trip pair's legs, 2 × each way, are split by the market's own residents' share (`eachway_split`, `place_residents`, `market.rs:373-390`).
  - Departures to places with no zone count as `leaving_by`, half of 2 × each way (`intercity/tests.rs:1539-1541`).
- **Invariant:** for every pack and kind, the band counts add up to that kind's weekday legs made by the pack's residents. Summed over every pack, each leg between two packs is counted exactly once.
  - Local: 2 × `gr.total` for commutes, 2 × `totals[k]` for each purpose.
  - Market rows: 2 × their commuters and outings.
  - Longer trips: 2 × each way × the residents' share.
- **On the edge:** the tool opens the market packs of every place whose centre is within the rule's `near_km` (250 km). The simpler choice, opening only the pack's own market pack, would put each neighbour's far end at its place centre. That would move trips across the 20-50 and 50-100 km edges, which are the bands T-5548 fits.

## Distances, and a zone's trips to itself
- **Commutes** run between 2 km zones (some are 4 km, from T-852).
  - Each pair is spread over the distances between points spread evenly over both squares (`LenKernel`, `lengths.rs:121-168`).
  - A zone's trips to itself average 0.52 of its side: 1.04 km for a 2 km zone, ranging from 0 to 2.8 km. Nearly all fall in 0-2 km.
  - Pairs more than 24 km apart go in at their centres' distance, smoothed over the two nearest bins (`add_at`, `lengths.rs:193-204`). So up to half a bin crosses a band edge, in both directions. I'd keep it, so the tool reads the game's own bins.
- **Outings** run from cell centre to cell centre (`everyday.rs:1281-1284`). An outing inside its own cell counts as 0 km.
- **Market** distances:
  - Between two open 6 km zones: their centres (`zone_km`, `market.rs:210-216`).
  - A closed place: the place pair's centre distance (`pr().km`), which is what the market itself uses for those pairs (`market.rs:426-431`).
  - No longer trip runs inside one 6 km zone: longer trips start at 25 km (`intercity.rs:248-250`).
  - Known inaccuracy: an outing across a pack line between neighbouring 6 km zones counts as about 6 km even when it is 1 km on the ground. The tool prints the market rows' share of outings.

## What the player will see
Nothing. The change is native only: no WASM export, no app change, and no figure moves.

## Changes
- **`sim/src/bin/zone_summary.rs`: a `--bands` mode.** The default output stays exactly as it is.
  - **Opening a pack:** `DemandApi`, then `EverydayApi::beside_with` with the world's attractions, then a market composition.
    - The composition holds the world's rows and the pack's own `.market.json`.
    - It also holds the `.market.json` of each registered pack whose `center` is within the rule's `near_km` of the pack's. These files are all read from the given pack's own folder (one rule, no new flag).
    - The game JSON is read from `TW_GAME_JSON` or `{root}/app/src/game`, as `demand_mem.rs:76-78` does.
  - **Refusals:** a pack whose place holds other packs is refused, naming them (guess: this is rare).
  - **Start check:** every survey edge must be a bin edge, or the tool stops naming the missing one.
- **`api/readers.rs`:** a public `commute_lengths()` that returns 2 × `len_base().trips`. It goes in this impl block, which is not exported to the app.
- **`everyday.rs`:** a public `outing_lengths()`: 2 × each purpose's trips block of `lens`, a weekday. `trip_lengths_kinds_day` is unchanged.
- **`intercity/api.rs` and `market.rs`:** `IntercityApi::place_lengths(place)`, native only, beside `place_trips` (`intercity/api.rs:4-7`). It returns bins for longer trips, commute rows and each purpose's outing rows, plus one unbanded number. For each of the place's zones `a`:
  - **Open zones:** every `on_zone(b, t, res, _)` call from `zone_row_each` adds `LEGS_OF_LONG × t × res` at `zone_km(a, b)`. Lumps (`on_lump`) are ignored, because their pairs already come through `on_zone`.
  - **Closed places** (with zones but not open): `LEGS_OF_LONG × zone_place_eachway(a, j) × place_residents(a, j)` at `pr(a.place, j).km`.
  - **Commute and outing rows** with home zone `a` add 2 × n each:
    - at `zone_km` when the far zone is open (`comp_of_gid[w] != u32::MAX`);
    - otherwise at `pr(a.place, gid_place[w]).km`.
  - **The unbanded number** is `leaving_by[place]` (`market.rs:498`), counted as residents' legs.
- **Folds, one owner each:**
  - The world JSON built from the registry and `market-rows.json` has two copies today: `demand_mem.rs:119-125` and `intercity/tests.rs:2122-2131` (`real_world`'s `build_world`). Both move into one intercity helper that `zone_summary` also calls.
  - The attractions in a pack's frame (`calib.rs:90-98`) move into one helper used by `calib` and `zone_summary`. `demand_mem`'s own copy (`demand_mem.rs:94-112`, a 400 km box first) is named for the code health review.
- **Docs:** `docs/code-map.md:187`.

## Readers, each with its one owner (found by search)
- **The bins, `LEN_EDGES_KM` and `N_LEN`** (owner: `lengths.rs`): `api.rs:24`, `views.rs:140`, `everyday.rs:9`, `kernel/mode.rs:229, 589`, and the app's hand copy `tripLengths.ts:131` (an existing copy; unchanged).
- **`len_base`** (owner: `readers.rs`; `refresh_walk` clears it, `readers.rs:191`): `views.rs:141`, plus the new accessor.
- **`EverydayApi.lens`** (owner: `add_totals`): `everyday.rs:2763, 2789`, plus the new accessor.
- **Residents' split** (owner: `market.rs:373-390`): `selection.rs:1191, 1346-1359`, plus `place_lengths`.
- **The zone walk** (owner: `zone_row_each`): its existing callers, plus `place_lengths`.
- **`zone_summary`'s output** (default output unchanged): `pipeline/zones.py:54` and `checks/t2213_packs_load.py:40-44`. T-5779 (P3, after 12-14) will also edit this file and should rebase onto this change.
- **The world-JSON helper's callers:**
  - `demand_mem`, which `agent_cargo.py figures` runs (`agent_cargo.py:1570`). The landing's NYC figure diff should show no change.
  - `real_world`, used by `t2216.rs:5` and other intercity tests.
- **Not covered:**
  - A dry joint solve's commutes. A dry solve writes no market pack, only `--report` (`joint_gravity.rs:924-929`). Default: a `--far-km` trial's bands go in `joint_gravity`'s report as their own task, filed only if T-5548's M0 needs a fit.
  - Weekends. The rows are a weekday. For a survey averaged over seven days, the world side multiplies each kind by (5 + Saturday + Sunday) / 7 from `DAY_RATE` (`days.rs:69-72`). Distances don't change by day.

## Edit time and derived state
- **Edit time:** nothing is added to the game's edit path. These are offline reads, with no WASM export.
- **Derived state:** none. Everything is computed from the packs at each run, and nothing is stored.

## Done command
The orchestrator runs this at landing, from the maps root (the worker can't: raw `cargo`, `--release`, `--manifest-path` and `>` are refused to workers):
```
$env:CARGO_TARGET_DIR='trainworld/data/work/target'; cargo run --release --features demand --manifest-path trainworld/sim/Cargo.toml --bin zone_summary -- --bands trainworld/data/packs/tyo.json trainworld/data/packs/gnm.json trainworld/data/packs/yns.json > artifacts/trainworld/scratch/t5849/jp-bands.csv
```
- The three packs are an example sample: Tokyo as the big metro, Gunma as the mid city, Yamanashi as the rural pack. The world-data orchestrator picks the real sample.
- **Output:** one CSV row per pack, kind, part and band, with columns `pack,place,country,residents,kind,part,band,trips,per_resident`.
  - `kind`: commute, the seven outing purposes (`everyday.rs:42`), or long.
  - `part`: local or market.
  - `band`: 0-2, 2-5, 5-10, 10-20, 20-50, 50-100, 100-300, 300+, or unknown (only for long trips to places with no zone).
  - stderr prints each kind's total beside the layer's own total.
- **Check against a known total:** run the default mode on tyo. Its stderr line "N commuters in the pack" should equal half the summed trips of `kind=commute, part=local`, to rounding.

## Tests (the worker runs `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand`)
- **`api/tests.rs`** (`small()` fixture): the commute bins add up to 2 × `gr.total`.
- **`everyday/tests.rs`** (the fixture at `everyday/tests.rs:1149`): each purpose's bins add up to 2 × `totals[k]`, with no network.
- **`intercity/tests.rs`**, on `world_packs()` (four places, the island rows of `t2216.rs:16-36`):
  - Each block adds up to its own total: commute and outing rows at 2 × n, and the unbanded number equal to `leaving_by`.
  - With every place open, the longer legs that the residents of places i and j make together equal their corridor's both-way trips `trips_at` (`market.rs:578`). (Guess: they are equal when every place is open. If the `min_trips` cut makes them differ, the test compares against the walk's own sum and says so.)

## Files, budget, size
- **Files the build changes:**
  - `sim/src/bin/zone_summary.rs`, `sim/src/bin/demand_mem.rs`, `sim/src/bin/calib.rs`
  - `sim/src/demand/api/readers.rs`, `sim/src/demand/everyday.rs`
  - `sim/src/demand/intercity/api.rs`, `sim/src/demand/intercity/market.rs`
  - `sim/src/demand/api/tests.rs`, `sim/src/demand/everyday/tests.rs`, `sim/src/demand/intercity/tests.rs`
  - `docs/code-map.md`
- **Budget row:** "Trip figures, sim". Rust tests only and no figure diff in the tree. The orchestrator's landing NYC diff runs beside the landing and should show 0, since the figures don't change.
- **Size:** Opus, one worker, about 75 minutes (under 150, so no split).
  - Nearest finished work in `notes/agent-tokens.jsonl`: Opus "Trip figures, sim" runs on the borders line took 16 and 30 minutes, and T-4721's market change took 52.
  - I didn't run `agent_tokens.py stats`; the orchestrator should confirm the estimate with it.
- **Tooling freeze (to 12-14):** this adds a measuring command for a demand task, as T-5548's L1 did. That is the orchestrator's call; the task was filed P1 knowing the freeze.

No call here is Anita's. Defaults I picked:
- Trips count for the pack their maker lives in.
- Figures are for a weekday.
- Attractions and airport visitor ends are counted (under 1% of trips; New York has about 280,000 attraction visits a day).
- The near places' market packs are opened, from the given pack's folder.
- Packs that share a place are refused.

Plan: PASS
VERDICT: simplest (on the edge: opening the near places' market packs, which keeps the 20-50 and 50-100 km bands right)
edit time ok
derived state: none
visible: as asked (nothing)
gaps: how often a place holds several packs (guess: rare, refused if so); whether walk legs equal `trips_at` with every place open (the test settles it); dry-solve bands not covered (filed only if M0 needs them)

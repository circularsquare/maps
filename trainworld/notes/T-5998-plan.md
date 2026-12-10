# T-5998 plan: trips leaving the country are split by destination country

Written 12-09 against master 079f62eae, read only. Paths are under `trainworld/`. Nothing here was run.

## Simplest model and invariant
- **What elsewhere is today.** A place's `leaving_by` (market.rs `corridors_of`) is its row's `dep` (every long-trip
  departure the rule sends over the whole world field) minus `to_places` (its trips with every place that has a row),
  floored at 0. `dep` is `sum over zones of g*ng + t*nt`, where `zone_ng`/`zone_nt` are the zone file's normalisers:
  sums over every world-field cell (market_zones.py `Field.normalisers`). Each field cell has a country.
- **Invariant:** a place's elsewhere trips to country c are `r_c = dep_c - to_c`, where `dep_c` is the part of its
  departures whose normaliser terms lie in c's field cells, and `to_c` is its `to_places` trips with places in c.
  - `elsewhere_c = max(0, r_c)`; domestic is the place's own country, international the rest.
  - `unknown = (the game's elsewhere) - sum of elsewhere_c`. It is 0 when no `r_c` is negative and the row is current;
    otherwise it is exactly the negative `r_c` (zoned places in c draw more than the field sends to c) plus any row
    staleness, and both are printed by name.
- **Stored once:** the per-country parts come from the same `Field.normalisers` sum the zone file stores, and are
  refused at read when, zone by zone, `g * sum(ng parts) + t * sum(nt parts)` differs from the zone's stored
  departures (`Zone.dep`) by more than 1e-6 relative (twice the 7-digit rounding of `zone_ng` and of the parts).
  Nothing is repaired; a refusal names the command that makes it current.
- **Why nothing simpler works:**
  - Carrying the country in market rows (world data's first call) or zone files puts about 250 countries x 4,892
    places (or x 619 zones for Tokyo alone) into files every player downloads: market-rows.json is 14 MB today, and
    only the survey compare reads the split. So the parts live in data/work, written on demand for the packs compared.
  - Python alone has the field but not the market's trips to zoned places (`to_c`); Rust alone has the trips but not
    the field. So Python writes per-zone parts and Rust combines them with its own `g`, `t` and trips.
  - Shares by place centre or by population would be the guessing world data ruled out (12-09).
- **No market-row rebuild.** World data's step is running the new script on the compared packs (below).

## Changes (code: one landing, main orchestrator)
- **pipeline/market_zones.py**
  - `Field.normalisers(lon, lat, country, inc_o, by_country=False)`: with `by_country`, also return the ground and tail
    terms summed by field country (`np.bincount` on the `c` array over `len(wf.countries)`). `ng`, `nt` are computed
    exactly as now, so zone files stay byte for byte.
  - New `zone_centres(cid, reg, F)`: the part of `build` that finds the pack's country, income, frame, sites, zone
    keys and zone centres (lon, lat). `build` calls it; nothing else in `build` changes.
- **pipeline/country_parts.py** (new): `country_parts.py <id ...> [--out DIR]`, default `data/work/country_parts`.
  Per pack, `zone_centres`, then `normalisers(by_country=True)` per zone. Writes `<id>.json`: `zone`, `countries`
  (iso2 of `wf.countries`), `ng` and `nt` per zone in zone-file order as `[country index, value]` pairs, values at
  7 significant digits (as `zone_ng`), exact zeros left out. No check of its own: trip_bands' read is the one check.
  No registry lock (it writes nothing the registry lock guards).
- **sim/src/demand/intercity/market.rs**: move `corridor_table`'s `known` (the rule's trips across a moved border, else
  the corridor's) into `Market::known_trips(prep, i, j)` (i <= j, as the loop calls it). `corridor_table` calls it.
- **sim/src/demand/intercity/api.rs**
  - `CountryParts` (Deserialize: `countries`, `ng`, `nt`) and `ElsewhereSplit` (`home`, `by_country` as
    `max(0, r_c) * lw` largest first, `short` as the negative `r_c * lw`, `unknown`, and `zones_dep` beside `row_dep`
    for the explanation).
  - `IntercityApi::place_elsewhere_split(place, day, &CountryParts) -> Result<ElsewhereSplit, String>`:
    - Err when the part count differs from the place's zone span (`place_spans`), or a zone fails the 1e-6 check
      above; the message names the place and `python pipeline/country_parts.py <id>`, and
      `python pipeline/market_zones.py <id>` when the zone file is older than its sources.
    - `dep_c = sum over zones of g*ng_c + t*nt_c`; `to_c` sums `known_trips` over places with rows by
      `m.countries[places[q].country]`, the place's own pair counted twice, as `corridor_table` counts it; `lw` as
      `place_trip_bands` (:122).
    - `unknown = lw * leaving_by[place] - sum of by_country`, so the three parts add up to `place_trip_bands().elsewhere`.
  - `place_trip_bands` and `PlaceTripBands` are unchanged; the api.rs:87 and :178 doc lines point to the new function.
- **sim/src/bin/trip_bands.rs**
  - `--country-parts DIR`: reads `<DIR>/<id>.json` per pack; a missing file or an Err exits 1 with its message.
  - `PackCounts.elsewhere: f64` becomes `elsewhere: [f64; 2]` (by `SCOPES`), `elsewhere_unknown: f64` and
    `elsewhere_by: BTreeMap<String, f64>`. Without the flag, all of it is `elsewhere_unknown`, as today's single line.
  - `unbanded`: each scope's view adds its own elsewhere to long and total; both adds the two scopes and the unknown.
  - JSON: each view's `totals_per_resident.elsewhere` is its scope's (both: the whole); both also gets
    `elsewhere_unknown`; each pack gets `elsewhere_by_country`. CSV: one elsewhere row per scope plus `unknown`.
    Table: an `elsewhere` line in every view, `unknown` in both. The stderr line adds row dep, zones' dep and `short`.
  - `add_from` sums all three.
- **pipeline/survey_targets.py `compare`**: a row whose band is every distance (edges[0] to the open top: the abroad
  rows) adds its scope's elsewhere to the game figure. A banded row prints its scope's elsewhere as `no band`. Every
  row prints `no country` (both's `elsewhere_unknown`) with its size, and its share of the game figure. The docstring
  drops "no destination country".

## Readers, from a search
- **`PackCounts.elsewhere`** (owner trip_bands.rs): trip_bands.rs:67-68, :89, :101-107, :121, :140-142, :157, :168-169, :186-187.
- **`PlaceTripBands.elsewhere`** (owner api.rs `place_trip_bands`): api.rs:163, :178-179; trip_bands.rs:89; intercity/tests.rs:2964-2965.
- **`leaving_by`** (owner market.rs `corridors_of`, unchanged; the split sums to it): market.rs:498-500;
  corridor_file.rs:189, :195, :209, :248, :265, :283-284, :377; exports.rs:821-823 (the game's `elsewhere(q)`, read at
  app/src/workers/demandWorkerMarket.ts:161); selection.rs:356; mem.rs:51; t4199.rs:41, :55; t4632.rs:54, :130, :134,
  :191; intercity/tests.rs:1533-1541, :2964; api.rs:163.
- **`known` in `corridor_table`** (owner market.rs): market.rs:557-562 only.
- **`dep`** (owner build.rs): build.rs:254, :402, :457, :883; market.rs:498; selection.rs:378, :658.
- **trip_bands JSON `elsewhere`** (owner trip_bands.rs `to_json`): survey_targets.py:85-102; test_survey_targets.py:15-27, :80-82.
- **`Field.normalisers`** (owner market_zones.py): market_zones.py:253 (def), :556 (the only call).
- **`build`** (owner market_zones.py): market_zones.py:827 (`build_one`) only.
- **Docs:** docs/code-map.md:188 (trip_bands), :589 (survey_targets); docs/data-register.md:351.

## Deletes
```
trip_bands.rs   PackCounts.elsewhere as one f64, and its CSV row "long,elsewhere,unknown,none"
survey_targets  compare's single "unknown ... elsewhere" line from both's total
api.rs          the doc text "Elsewhere has no destination, so no scope" (:87) and "no scope" (:178)
market.rs       the inline `known` in corridor_table (moved to known_trips)
```

## What the player will see
Nothing. The game's trips, its download and its loading are unchanged; only the trip counter, the survey compare and a
new pipeline script change. No player text, no changelog item.

## Edit time and derived state
- **Edit time ok.** No game path gains work: `known_trips` is the same arithmetic `corridor_table` does today, and
  `place_elsewhere_split` is O(places) per compared place, in the tool only.
- **Derived state:** the parts files in data/work/country_parts, derived from the world field and each pack's zone
  centres. Kept honest by trip_bands' per-zone check against `Zone.dep`, which refuses; never repaired, never in the game.

## Production files
- sim/src/demand/intercity/api.rs, market.rs, tests.rs; sim/src/bin/trip_bands.rs
- pipeline/market_zones.py, pipeline/country_parts.py (new), pipeline/survey_targets.py, pipeline/test_survey_targets.py
- docs/code-map.md (trip_bands and survey_targets lines, country_parts.py added), docs/data-register.md:351 (one clause)
- notes/T-5998.md

## Tests and done command
- **intercity/tests.rs, new `elsewhere_split_by_country`** (fixture: `world_packs()`, `rows_json`, `composition`, as
  `place_trip_bands_counts_commutes_everyday_and_long_trips` at :2933). The test first asserts its place's `leaving_by`
  is above 0; if no `world_packs` place has that, `air_packs(false)` place 2 does (:1528-1534). Parts per zone made
  from its `zone_ng`/`zone_nt` (zpack :674-675) split over AA, BB and a country CC with no place.
  It must show:
  - with every `r_c` positive, `unknown` is 0 to 1e-9 relative (dep_c sums to dep, to_c to `to_places`);
  - CC's elsewhere is exactly `lw * sum of g*ng_CC + t*nt_CC` (no place, so no `to_CC`);
  - with AA's parts cut so `r_AA` is negative, AA is in `short`, its elsewhere is 0, and `unknown` equals `r_AA * lw`;
  - parts scaled by 1.01 in one zone give the Err naming the place.
- **t4199 and t4632** (leaving_by to the bit) pass unchanged: `known_trips` moved nothing.
- **test_survey_targets.py:** the fixture gets per-scope `elsewhere` and both's `elsewhere_unknown`; it must show an
  abroad row's game figure including international elsewhere, a banded row's `no band` line, and the `no country`
  line. The 12-line count changes to whatever the new lines make.
- Done (worker; a new pipeline script that writes is not a worker form, so nothing real is run):
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py cargo build --features demand --bin trip_bands`
  - `venv/Scripts/python.exe -m unittest trainworld/pipeline/test_survey_targets.py trainworld/pipeline/test_market_tourism.py`
  - `venv/Scripts/python.exe -m py_compile trainworld/pipeline/country_parts.py trainworld/pipeline/market_zones.py`
  - `node trainworld/checks/gates.mjs --change tooling`
- Budget: "Trip figures, sim" without `--full`, no figure diff (no game figure moves).

## Step for world data (after the landing; not code)
Run after Japan's in-flight join, so its zone files are current. No market-row rebuild unless step 2 refuses.
1. `python pipeline/country_parts.py <Japan's 41 ids>`, then France's packs.
2. `trip_bands --json --day average --country-parts data/work/country_parts <ids>`. A pack refused as older than its
   sources: `python pipeline/market_zones.py <ids>` (its usual zone and row rebuild), then step 1 again for those.
3. `python pipeline/survey_targets.py compare <json> --country JP --scope domestic`, `--scope international`; FR `both`.
   Record domestic, international and unknown elsewhere in notes/T-5998.md. Stop rule: the unknown line beside T-5975's
   5.2% (Japan) and 16.4% (France); any `short` country is named there with its size.

## Estimate and builder
- Similar landings: T-5975 62 min (+158/-131), T-5976 45 min (+155/-148), T-5849 72 min (+622) (launches.jsonl:494,
  :573, :581; landings.jsonl:320, :394, :400).
- About 280 lines across Rust and Python: **75-90 min**. If it runs long, split at the parts file: the Python script
  and `normalisers` first, the Rust read and compare second.
- **Builder: Claude Opus.** Not tooling alone: it adds a sim API and a pipeline step whose wrong answer would be quiet
  (a mis-signed residual reads as plausible).

VERDICT: simplest
edit time ok
derived state: the data/work parts files, checked against stored zone departures at read, never repaired
visible: nothing
gaps: banding elsewhere by distance is not done (a residual by band mixes place-centre and zone distances); the NTTO
by-destination rows still need trip_bands split by destination for banded trips too (T-5960's US work)

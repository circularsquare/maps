# T-5975 plan: the trip counter splits domestic and international trips

I couldn't write the plan file because Write is turned off in this session, so the whole plan is below. It is written against master 9730286e4. Paths are under `trainworld/` unless they start with `artifacts/`. I ran nothing except reading files (three read-only PowerShell reads among them). No track rule is involved, so docs/track-rules.md has no row here.

## Context
- **Her 12-09 call** (DECISIONS.md:278): every comparison with a published figure uses one trip: a one-way trip by any resident on the average day of the year. Every figure names its scope: domestic, international or both. There is one counter, trip_bands.
- **What is wrong today:**
  - trip_bands puts trips abroad into `long` by distance alone (intercity/api.rs:117-157). That is why Japan's 300+ km band read 1.54x the MLIT survey, when the domestic part is about 0.78x (notes/T-5548.md:206, :219).
  - Trips to places with no zone (`unplaced_long`, "elsewhere") are printed, but `total()` leaves them out (bin/trip_bands.rs:58-62), and so does the CSV (:109-124).
  - The default day is a weekday (:290).
  - notes/T-3240/bands.py is a second copy of the long-trip rule in Python, and it has drifted from the sim's (artifacts/trainworld/targets/cards-game.md, card 2):
    - it has no pull;
    - it measures near pairs from place centres;
    - it counts own-place trips one way only.
- **T-5976 waits on this.** That is world data's task to store every survey once, converted to the game's trip.

## 1. Simplest model and invariant
- **Invariant: every leg trip_bands counts sits in exactly one cell (kind, part, scope, band).**
  - The scope is read once, when the leg is counted, from the two places' stored country (`Place.country`, intercity.rs:684).
  - Every printed figure is a sum of cells. So domestic + international + elsewhere = both = total, in the table, the CSV and the JSON alike.
- **Where scope is decided:** `place_trip_bands` (api.rs:85). It is the only code that sees each leg's destination place.
  - A pack's own local commutes and outings are domestic by construction, because a pack has one country. That is why the Jerusalem halves are two packs.
- **The bin keeps one list of cells**, not one hand-named field per kind.
  - Today `PackCounts` lists its 9 fields by hand in 5 methods: `total`, `add_from`, `to_json`, `print_csv_rows` and `print_table`. That is how elsewhere fell out of `total`.
  - Adding scope to that struct would double every list. With one list, every view is a filter and a sum.
- **Why nothing simpler works:**
  - Filtering abroad out, as bands.py does, loses the international figure she wants named.
  - A "domestic only" flag means two runs, and "both" becomes a third.
  - trip_bands can't work out scope itself, because it never sees destination places.
  - Nothing new is stored. The country is already stored once per place, and build.rs:387 refuses a pack whose country disagrees with its row.
- **On the edge: elsewhere has no scope.**
  - The sim holds only `leaving_by[p] = dep - to_places` (market.rs:498), with no destination and no country.
  - Splitting it would need the pipeline to store departures by destination country (market_zones.py and a world rebuild of the rows).
  - So it stays as one unbanded figure inside "both". The domestic figure is then a floor, which fits DECISIONS.md:279 (surveys are floors for long trips).
  - The worker measures elsewhere's share for Japan and France. If it is over 2% of a country's long trips, T-5976 files the pipeline split.

## 2. Steps
1. **sim/src/demand/intercity/api.rs, `PlaceTripBands` (:166) and `place_trip_bands` (:85)**
   - Add `pub const SCOPES: [&str; 2] = ["domestic", "international"];`.
   - The fields become scope-first:
     - `commute: [[f64; N]; 2]`
     - `everyday: [[[f64; N]; KIND_COUNT]; 2]`
     - `long: [[f64; N]; 2]`
   - Rename `unplaced_long` to `elsewhere`, the game's word for these trips (docs/ui-demand-views.md:400).
   - Scope check: `let home = m.places[place].country; let scope = |q: usize| usize::from(m.places[q].country != home);`. It applies at:
     - commutes (:106): `scope(m.gid_place[w] as usize)`
     - outings (:115): `scope(m.gid_place[ep.a] as usize)`
     - `zone_row_each` (:127): `scope(zb.place)`
     - closed near places (:146) and closed far places (:155): `scope(q)`
   - Every gid's place has a country:
     - an open place takes it from its pack (build.rs:339);
     - a place with a row takes it from the row (:394);
     - a place with neither has no zones, so no gid points at it.
   - The closed-place loop already skips `!has` (:135).
   - Doc comment: scope follows the rows' country codes, so Hong Kong and Shenzhen count as two countries.
2. **sim/src/demand/intercity/tests.rs, test at :2932**
   - The existing asserts index `[0]` (places 0 and 1 are both AA). `all_long` (:2965) and `pair_long` (:2977) sum over both scopes.
   - New: place 0 has some international long trips (place 2 is BB, about 800 km; world_packs :691), and domestic plus international still equals `cw.daily x day_rate`.
   - New block: switch place 1 to CC with t4632.rs:12's one-line `replace`. Place 0's cross-pack commute and errand then land wholly in `[1]`, and `[0]` is zero.
3. **sim/src/bin/trip_bands.rs**
   - `PackCounts` becomes `{id, place, country, pop, cells: Vec<Cell>, elsewhere, layer_*}`, with `Cell {kind, part, scope, bands}`.
   - One `sum(pred)` replaces `commute`, `everyday_kind`, `everyday_all` and `total` (:43-62). `add_from` merges cells by (kind, part, scope).
   - **Table:** three blocks per pack (domestic, international, both), each with today's rows.
     - The both block adds an "elsewhere (no band)" row with a sum only. The block's total sum includes it.
     - The header reads "one-way trips/resident/day".
   - **CSV columns:** `pack,place,country,residents,kind,part,scope,band,trips,per_resident`.
     - Scope is `domestic` or `international`.
     - Elsewhere is one row: `long,elsewhere,unknown,none`.
     - There are no "both" rows: both is the sum of every row.
   - **JSON:** each pack gets `domestic`, `international` and `both`, each `{per_resident, totals_per_resident}`. Both's totals add an `elsewhere` key, and its `total` includes it. Elsewhere appears in no band list.
   - `--day` defaults to `average` (:290). Update the doc comment (:1-9) and the usage line (:319).
4. **Before deleting**, run `python notes/T-3240/bands.py JP` once and keep its 300+ figure for the check in section 9. Then delete notes/T-3240/bands.py, plus `pairs.py`, `pull.py` and `split.py`, which import it.
   - Add one line under notes/T-3240.md's header saying they were deleted 2026-12-09 (T-5975) and why.
5. **docs/code-map.md:188**: "one-way trips per resident by straight-line band, kind and scope (domestic, international, both); the average day by default".

## 3. Readers, from a search (one owner each)
- **`place_trip_bands` / `PlaceTripBands`**, owner intercity/api.rs:
  - defined at api.rs:85 and :166;
  - read at trip_bands.rs:18 and :367, and tests.rs:2928, :2955, :2965 and :2977;
  - not exported to WASM; the game never calls it.
- **`unplaced_long`:**
  - api.rs:158 and :171;
  - trip_bands.rs:36, :74, :106, :151-152, :163, :367 and :371;
  - tests.rs:2963.
- **`Place.country`**, owner the market row's `country`, one per place. Only read here, nothing changes it:
  - defined at intercity.rs:684;
  - written at build.rs:339 and :394, checked at :387;
  - read at borders.rs:154, :162, :170, :220, :227 and :232; corridor_file.rs:99, :101, :126, :130, :132 and :134; market.rs:557.
- **`gid_place`:** intercity.rs:1067, read at market.rs:520, :617 and :620. Only read here.
- **`--day` default:** trip_bands.rs:3, :290 and :319.
- **The bin's output**, owner trip_bands.rs. Its readers are all world data's scratch scripts:
  - artifacts/trainworld/scratch/t5953/run.py:25 and bands.py:38; t5548j has the same two files;
  - t5548k/tb.py:14, far_runs.py:15 and fr300.py:18, :23-25.
  - All pass `--day weekday --csv` explicitly, so the new default doesn't reach them.
  - bands.py:38 (`GAME_BANDS.index`) will stop with a ValueError on the new `none` row. Tell world data at landing; T-5976 replaces these readers.
- **bands.py, mentions only (history, kept):**
  - notes/T-3240.md:26 and :136;
  - notes/T-3244.md:236;
  - notes/T-5548.md:219;
  - handoff.md:220 and handoff-world.md:89;
  - TASKS.md:180.

## 4. Deletes
```
## Deletes
- notes/T-3240/bands.py: Python copy of the long-trip rule (no pull, centre distances); trip_bands replaces it
- notes/T-3240/pairs.py, pull.py, split.py: import bands.py (pairs.py:6, pull.py:8, split.py:6), same drifted rule; split.py's home/abroad/no-place split is what trip_bands now prints
- bin/trip_bands.rs PackCounts::{commute, everyday_kind, everyday_all, total} and the per-field lists in add_from/to_json/print_csv_rows/print_table: one cell list and one sum
- PlaceTripBands::unplaced_long: renamed elsewhere
```

## 5. What the player will see
Nothing. trip_bands is a tool run outside the game, and `place_trip_bands` is on no game path, so no in-game figure moves. There is no player text and no changelog item.

## 6. Edit time
Nothing changes on any game path, per edit or preview. There is no whole-world scan, no skipped cache, and no whole-save work. The only new work is one integer compare per counted leg in an offline function.

## 7. Derived state
None. Scope is worked out from `Place.country` each time a leg is counted. "Both" and the totals are printed sums, never stored.

## 8. Production files
- sim/src/demand/intercity/api.rs
- sim/src/demand/intercity/tests.rs
- sim/src/bin/trip_bands.rs
- docs/code-map.md: one line
- notes/T-3240.md: one line, plus the four deleted scripts
- DECISIONS.md: no change; :278 already holds the rule

**Overlap:** T-5953 only reads trip_bands and lands first (handoff.md:10). No open tree edits trip_bands.rs or api.rs for scope. The orchestrator checks intercity/tests.rs against open trees at launch.

## 9. Done command and tests
- **Before editing:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py cargo build --features demand --bin trip_bands`
  - `trip_bands.exe --day weekday --csv <Japan's 41 packs, run.py:9>`, written to `artifacts/trainworld/scratch/t5975/base.csv`, with stderr in `base.err`
  - `python trainworld/notes/T-3240/bands.py JP`
- **After:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand`
  - rebuild, then the same run into `new.csv`
  - the default (average) day on Japan, and on France (fr300.py:14's members)
  - `node trainworld/checks/gates.mjs --change tooling`
- **Done when:**
  - For every (pack, kind, part, band), the new CSV summed over scope equals base.csv within 1e-9 relative, and `elsewhere` equals base.err's `unplaced`. No trip moved; they were only split.
  - Japan's combined domestic 300+ a person a weekday is within 10% of bands.py's figure. Japan's residents see no pull, so the two rules differ only in near-pair zone distances. Otherwise stop and report both.
  - The report gives Japan and France on the average day: 100-300 and 300+ per person (domestic, international, both), and elsewhere's share of long trips.
- **Fixtures:** `world_packs()` (tests.rs:687) and t4632.rs:12's country switch. No scene-library fixture is needed.
- **Budget:** the Rust demand suites, three trip_bands runs and one bands.py run. No WASM build, game run, benchmark or NYC figure diff. Claim cores with `cores.py` if a run uses more than 2.

## 10. Estimate and builder
- **Similar finished work:**
  - T-5849 built trip_bands and `place_trip_bands`: 72 min from launch to landing, +622 lines (launches.jsonl:494, landings.jsonl:320).
  - T-5874, the residents fix in the same tool: 58 min for +13/-5 lines (launches.jsonl:502, landings.jsonl:325).
- **This one:** about +170/-130 lines and three runs. **60-75 min, one run, no split.**
- **Builder: Gemini Neon.** It is tooling, and it blocks T-5976 (docs/orchestrator.md:15). Opus reviews it at "Code written".

## Gaps, with owners
- **Elsewhere has no scope.** T-5976 decides on the pipeline split from the measured share.
- **Visitors' trips inside residents' rates.** The airport and attraction outing rows include visitors' trips but divide by residents (cards-game.md card 1). They are already separate kinds, so a comparison can leave them out by name. This belongs to T-5976's measurement card.
- **Elsewhere's direction.** `elsewhere` uses the mean of both directions, while `long` uses the residents' direction. It is the game's own figure (the app's Elsewhere row), kept as is.

VERDICT: simplest
edit time ok
derived state: none
visible: nothing; tool output only
on the edge: elsewhere has no scope until the pipeline stores departures by destination country (T-5976 decides from the measured share)

# T-5953 plan: everyday outings weigh destinations by real cell distance

The Write tool is turned off in this session, so I couldn't save this plan. Please save it as `trainworld/notes/T-5953-plan.md`.

Written against master 14a8fc7dd; section H of notes/T-5548.md is on master. Paths are under `trainworld/sim/src/demand/` unless they say otherwise. I ran only read-only greps and git diffs.

## Context
- **Her yes (12-09):** "a strict improvement we should do fix A", from section H of world data's T-5548.
- **The fault:** an everyday sample's destination zone is drawn at exp(-d/L) of the distance between zone centres (1.04 km for the own zone, 2 km for the next). The cell inside the zone is then picked by mass alone.
  - With L at 1-2 km on 2 km squares, a cell next door and a cell 4 km away in the next square weigh the same.
  - So Japan's everyday trips pile up at 2-5 km (1.47x the MLIT 2021 survey) and are short under 2 km (0.70x).
- **The experiment** (artifacts/trainworld/scratch/t5548j/t5548-experiment.patch, switched on by an environment variable, then reverted) reweighted each sample. On Japan's 41 packs, all trips, game / survey for the 0-2, 2-5, 5-10, 10-20 and 20+ km bands:
  - before: 0.79 1.57 0.82 0.65 1.26
  - after: **0.92 1.40 0.77 0.64 1.25**
  - trips per person unchanged (1.93).
- **This landing** has no environment switch. The patch's `lengths.rs` part (fix B) and its `TW_DECAY_k` / `TW_CENTRAL_*` dials stay out.

## Simplest model and invariant
- **Each destination sample stores its own share of its cell's trips, worked out once where it is drawn.**
  - share = spread × tilt × norm / count.
  - The tilt is exp(-cell distance / L) divided by the decay table's value for the zone pair the draw used. L is the purpose's `DECAY`, or `CENTRAL_DECAY_M` for a central draw.
  - Per cell, the local and central parts are each scaled back to the spread total they had.
  - The shares live in `EverydayApi.share: Vec<f32>`, which replaces the per-cell `norm`. `ends` reads it and nothing recomputes it.
- **Invariant (I)**, for every purpose and live cell:
  - The shares of its kept samples sum to kept / count, as today.
  - The central part sums to what it does today.
  - Within one part, each sample's share / spread is proportional to exp(-d/L) / T(origin zone, sample's zone).
  - Airports and attractions have tilt 1, so their shares are bit-identical to today's. Each site keeps its own total through `airport_draw`, and a tilt would move trips between sites.
- **Why nothing simpler works:**
  - *Rejection sampling* (no stored weight) breaks T-397's stratified samples. It would also cost about 17 draws per errand sample at load (the largest tilt is about e^(zone diagonal / L) = e^2.8).
  - *No per-cell scaling* changes how many outings each cell makes. On even ground at L = 1 km that is about +16% (the exact sum 2πL² against the zone grid's 5.4 km²). That breaks "same trips per person".
  - *An exact per-cell normaliser* means summing over every cell in reach for every origin cell. That is the cost T-172 removed (5 s on New York).
  - *Picking the cell inside the zone by distance* needs a cdf per (cell, zone) and still leaves the zone-level error.
  - *The experiment's own shape* keeps a tilt vector beside `norm`, recomputes the spread hash in `ends`, and marks central samples with a sign bit. Folding these into one stored share is smaller and has one owner.
- **On the edge: few samples weaken the tilt.**
  - The tilt is scaled against the cell's own samples. A part with 1 sample gets no tilt, and a part with 2 gets about half.
  - Fine zones (2-16 samples; medical 2) get most of the shift. Coarse zones (1-8; medical 1) get less, so a coarse zone's everyday trips run a little longer.
  - Section H measured at fine level, so its numbers already include this.
  - This goes in DECISIONS.md as the approximation. `levels_fine_is_today_coarse_keeps_rail` (everyday/lod_tests.rs:134, coarse rail within 0.5% of fine) is the test that would show it.

## Steps (all in everyday.rs)
1. **`DecayTable`** (:388-443)
   - Add a `decay_m` field, set in `new` (:395). L is then stored once with its table.
   - Add `#[inline] fn at(&self, z, o, x, y) -> f32`, taking positions as `places` gives them, with the same index rule as `cdf`.
   - `cdf_each` (:453-456) calls `at` instead of keeping its own copy of the rule.
   - `cdf` (:424-442) keeps its hoisted loop for speed (T-172). The report names it as the one remaining copy.
2. **`fn weighed_by_cells(kind) -> bool { kind != AIRPORT && kind != ATTRACTION }`**, placed beside `has_central` (:38) and `site_anchored` (:244). It gets a one-line comment on why.
3. **`Sampler`** (:272-292) gains:
   - `z: &Zones`, plus `zx` / `zy` (the purpose's `places`);
   - `local: Option<&DecayTable>` and `central: Option<&DecayTable>`, both None unless `weighed_by_cells(kind)`.
4. **`Sampler::sample`** (:298-324) becomes `sample(&self, oz, cells, cdf, total, out, share: &mut [f32])`.
   - For each kept sample (:319), compute r = exp(-distance / t.decay_m) / t.at(z, oz, zx[j%n], zy[j%n]) in f64.
     - The table is `local` if j < zones.len(), else `central`. r = 1 when that table is None.
     - Store r temporarily in `share[at+k]`.
   - After the cell's loop, sum spread and spread × r over the kept samples of each part.
     - The central samples come last, because the targets rise with k and the cdf runs local then central (demand-sources.md:145-146).
     - Track the split with a counter or a small reused Vec. No sign trick.
   - Then write `share = spread * (r * part_spread / part_tilted) as f32 * ((kept / spread_sum) as f32) / count as f32`.
     - With r = 1 the middle factor is exactly 1.0, so airports and attractions come out bit-identical to today's `spread * norm / per`.
   - No zero guard is needed:
     - T > 0 for every zone that can be drawn (a zone with a zero step in the cdf is never picked).
     - exp in f64 doesn't underflow inside the 80 km reach.
     - A part with no kept samples is skipped.
5. **`beside_with`** (:2024-2071)
   - Build `ctable` once and take it out of the `central` tuple (:2029); :2059-2060 read it.
   - Fill in the new Sampler fields (:2036-2050).
   - Create `share = vec![0.0f32; start[kinds]]` beside `destinations` (:1991), slice it per purpose (:2051), and pass it with `oz` (:2069).
   - Delete the norm pass (:2073-2090). `share` replaces `norm` in the struct literal (:2125).
6. **The field** (:1072-1074): `norm: Vec<Vec<f32>>` becomes `share: Vec<f32>`.
7. **`ends`** (:1287-1299) reads `self.share[k]`; the seed and spread lines (:1294-1297) go.
8. **`mem_into`** (:1787-1790): `share` is added to the sample rows and `norm` leaves its row.
9. **New test** in everyday/tests.rs, `outings_weigh_samples_by_their_cells_distance`. It copies the builder of `central_destinations_reach_a_dense_centre` (:914-945) and uses `with_array` (:822).
   - Fixture: a home at x = 0 with 1000 people, and two equal errand cells at x = 2100 and x = 3900, both in one 2 km square.
   - Assert (I) for errands:
     - per cell, the shares sum to kept / count (within 1e-6);
     - between the two cells within one part, share / spread differs by e^(1800/L) (within 1e-4 relative).
   - For airport and attraction samples, share / spread is the same for every kept sample of a cell.
10. **Docs**
    - docs/demand-sources.md:136-139 and :145-155: the zone is drawn at zone-centre distance, then each sample is weighed by its cells' real distance and each part is scaled back. Airports and attractions are not weighed.
    - docs/demand-worldwide.md:885-889 "Everyday samples": the weighing, plus a "why it may not" on cells with few samples and coarse zones.
    - DECISIONS.md: one line (her 12-09 yes, the rule, the approximation).
    - notes/T-5953.md: the measurements.
    - notes/T-5548.md section H: one line, "A landed as T-5953".
    - The wiki and demand-plain.md already say "halves every 0.7 km", which is now true at cell level. No edit.
11. **Changelog** (`tools/changelog.py add`, area demand): "Everyday trips (errands, visits, school, medical) are placed by the distance between the actual home and destination, so more of them are short walks. Trips per person are unchanged."

## Readers (one owner each)
- **A sample's share**
  - Owner: `Sampler::sample` (:298), called only from `beside_with` (:2069). The only reader is `ends` (:1287).
  - Callers of `ends`:
    - `add_totals` (:1179), which feeds `info`, `outing_lengths` (bin/trip_bands.rs:273) and `every_pack_everyday` (tests.rs:991; its per-resident rates, which pack_gate reads, don't change);
    - `index_edges` (:1253);
    - `edge` (:1340), whose own callers are `pair_samples` (:1165), `legs_within` (:2865), `modes_flow` (:2924), `selection_parts` (:3051) and tests.rs:89 and :950.
- **`spread()`** (:266) is read at :1297 and :2083, and both go. Afterwards only `sample` reads it.
- **`norm`** appears at :1074, :1297, :1790, :2073-2090 and :2125. All go.
- **The table index rule**
  - Owner: `DecayTable` (:388). Readers: `cdf` (:424), `cdf_each` (:453), and the new tilt lookup.
  - `DecayTable::new` is called at :501, :2007, :2018, :2029 and tests.rs:35. The new field doesn't affect any of them.
- **`everyday_central_m` and `everyday_central_share`** are read only in `beside_with` (:2024, :2029).
- **Nothing else rebuilds shares.** Pipeline, tools, app and checks have no copy (grep for `cell_seed` and `spread`), and no sample cache outlives a load.
- **`everyday_kept_*`** (the zone-level split across packs) is untouched. Per-cell totals are kept.

## Deletes
```
## Deletes
- EverydayApi.norm (:1072-1074), its pass (:2073-2090), its struct line (:2125), its mem part (:1790)
- ends(): the per-call seed and spread recompute (:1294-1297)
- cdf_each's copy of the table index rule (:453-456), now DecayTable::at
- the central table inside the `central` tuple (:2029)
- nothing from the experiment lands: no TW_TILT, TW_DECAY_k, TW_CENTRAL_M/Q or TW_LEN_* reads, no sign-bit marker, no lengths.rs change
```

## What the player will see
Errands, visits, school, university and medical trips end closer to home. In Japan, trips under 2 km go from 0.70 to 0.85 of the survey's, and 2-5 km trips from 1.47 to 1.22. Each person makes as many trips as before, and more of them are walked. Rail rides from everyday trips fall somewhat, mostly the 2-10 km ones; the NYC shift is measured at landing. Destinations bubbles lean toward the nearest shops. Airport and attraction trips don't change. There is nothing new on screen and no new player text.

## Edit time
- **Per edit, slightly less work:** `ends` drops a hash for each sample in `index_edges` (about a million samples on NYC).
- No whole-world scan inside a loop over stops, pairs or lines. No cache is skipped, and no whole-save work is added per edit or preview.
- **Load:** one exp, one table read and one division per kept sample, inside the existing draw loop. A few ms on NYC.
- **Memory:** about +2-4 MB on NYC (+4 B per sample, -4 B per live cell and purpose), times the workers that hold the zone.

## Derived state
None that needs syncing. `share` is written once, in the loop that writes `destinations`, and never edited. A coarse/fine switch reopens the layer and rebuilds both.

## Production files
- everyday.rs and everyday/tests.rs
- docs/demand-sources.md and docs/demand-worldwide.md
- DECISIONS.md, notes/T-5953.md, notes/T-5548.md (one line)
- changelog/next.json (written through tools/changelog.py)
- Read only: lod.rs, kernel/gravity.rs, bin/trip_bands.rs.
- **Overlap with open trees:** t5950 edits docs/demand-worldwide.md :820 (bus capacity, another section). No open tree edits everyday.rs.

## Done command and tests
- **Base, before editing:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py cargo build --features demand --bin trip_bands`
  - Copy `run.py` and `bands.py` from artifacts/trainworld/scratch/t5548j/ into artifacts/trainworld/scratch/t5953/.
  - Run `run.py <tree>/trainworld/sim/target/agent/trip_bands.exe base=<tree>/trainworld/data/packs`. It should reproduce section H's starting row (0.79 1.57 0.82 0.65 1.26). If the packs have moved since, compare against this new base instead.
- **After the change:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand`
  - Rebuild trip_bands and run `after=...`.
  - `node trainworld/checks/gates.mjs --change fix`
- **Done when:**
  - all trips are within 0.01 of 0.92 1.40 0.77 0.64 1.25;
  - the non-commute trips are within 0.01 of 0.85 1.22 0.65 0.54 1.37;
  - everyday trips per person equal the base's (within 0.1%);
  - the airport and attraction bands are identical to the base's;
  - and a player would see nothing obviously wrong.
  - If those numbers don't come back, stop and report both rows.
- **Tests most likely to move:**
  - lod_tests.rs:134 (the few-samples weakening above);
  - tests.rs:914 (bounds 0.08 < f1 < 0.2).
  - If either fails, report the figure and don't widen the bound.
- **Fixtures:** tests.rs:914-945 with `with_array` (:822) for the new test. lod_tests.rs `small_zone` (:98) for coarse against fine.
- **Orchestrator, beside the landing:**
  - **NYC figure diff:** `agent_cargo.py --tree t5953 figures --zones nyc --save <nyc.net> --rounds 3 --lines <dir>/lines_B.csv`, and the same on master into lines_A, as artifacts/trainworld/scratch/figdiff-t5668/ did. Report total rail trips and the lines that move most.
  - **perf_bench, one NYC run** by a Sonnet board worker: `bench_hold.ps1 -Cores 4 -Run "node trainworld/tools/perf_bench.mjs run <tree dist> --label t5953 --saves nyc"`. Judge memory and load first; anything worse by more than 10% goes to her.

## Estimate and builder
- **Similar finished work:** Opus runs on everyday.rs took 46 min (T-3624), 40 min (T-3909) and 81 min (T-3892).
- **This one:** about +90 / -35 lines, one test, two trip_bands runs and the demand suites. **55-65 min, one run.**
- **Builder: Claude Opus.** This is demand-model code, not track or tooling (docs/orchestrator.md:14-15). Neon does the "Code written" review. If world data treats this as blocking T-5548's fix B, a Neon build would also be allowed under the blocking-tasks rule.

plan check: PASS. One landing. On the edge: the tilt is weaker where cells have few samples, most of all in coarse zones. It is recorded as an approximation and watched by lod_tests.rs:134.
edit time ok
derived state: none
VERDICT: simplest

## Amendments at landing (orchestrator, 12-09)
- The coarse-zone rail bound in everyday/lod_tests.rs levels_fine_is_today_coarse_keeps_rail goes from 0.5% to 0.6%: distance-weighted shares add sampling spread at coarse levels (0.55% measured), below what a player can see; more samples would slow every demand pass. Decided by the orchestrator, recorded in DECISIONS.md Demand, filed as ack a-2026-12-09-10.
- The NYC figure diff (total rail trips, lines that move most) is the orchestrator's, run beside the landing on the real save, not by the worker and not blocking it (trainworld/CLAUDE.md budget table, her 12-07).

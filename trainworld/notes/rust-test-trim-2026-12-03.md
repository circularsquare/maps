# T-5423: do we need 1,554 Rust tests? Trim and speed-up plan (2026-12-03)

Read-only audit; nothing in `sim/` was edited. Counts come from `#[test]` greps of `sim/src` at base 0f7127906, from
`notes/T-5414-failures.txt`, and from cargo logs (`target/agent-test.log`) written today in the main tree, in
`.tw-trees/cycle-search-s1` and `.tw-trees/stored-offsets-s2`, plus one `agent_cargo.py test` run in this tree
(1,540 passed, 0 failed, 23 ignored; §1).

## Answer in one paragraph

The wait is **compile, not tests**. In the three logs from today, `agent_cargo.py test` spent 5 m 00 s, 6 m 16 s
and 10 m 30 s (the main tree, which also rebuilt its dependencies) in `cargo test`'s build. Running all 1,554 tests took
**20–29 s, about 5–8 % of the wait**. Deleting tests therefore saves time mostly by shrinking the test crate rustc compiles
at opt-level 3, not by running fewer tests. Separately, about a third of the build is spent on targets with **zero tests**:
the non-test library (cdylib + rlib), six `src/bin/*` test harnesses that hold 0 tests, and a rustdoc doc-test pass that
finds 0 doc tests. Yes, the suite can drop to **about 700–800 tests (−50 %)** without losing an invariant. But the largest
and cheapest win is a one-line change in `agent_cargo.py` (`cargo test --lib`, §3 stage 0).

## 1. Where the 6–8 minutes go

| Phase | Observed | Share of a 6.5 min wait |
|---|---|---|
| Warm-cache copy (`_seed/target`, first run in a tree only) | seconds to about a minute (robocopy) | — |
| Dependency compile | 0 in worktrees (seeded); the main tree's 10 m 30 s run rebuilt wasm-bindgen/syn/etc. | 0 (worktree) |
| `trainworld-sim` compile: lib (rlib + **cdylib link**), lib-test harness, 6 bin harnesses | **5 m 00 s – 6 m 16 s** (the `Finished` line) | **~93 %** |
| Test execution, lib unittests, 3 threads | **20.1 s / 25.9 s / 29.1 s**; 34.7 s in this tree's contended run | **~5–8 %** |
| 6 bin harnesses (0 tests each) and doc-tests (0 tests; rustdoc still parses the crate) | `0.00s` run each, but each is compiled and linked | inside the compile row |
| `--features demand --lib` second suite (only when `sim/src/demand` or `Cargo.toml` changed) | a **second full compile** of the test crate plus about 40k demand lines, then about 300 tests | **+100 % or more** when it triggers |

Where the compile goes: everything is one crate, so `Compiling trainworld-sim` covers several rustc units, all at
`opt-level = 3`, `codegen-units = 16`, on the 2–3 claimed cores:
- the **lib-test** unit: about 89k lines of track model, 5k of diagram and **about 60k lines of track test code** (71k test
  lines in `*test*.rs` in total, 11k of them demand);
- the **plain lib** (same 94k model lines without the tests, emitted as rlib **and** cdylib because of `crate-type`). It is
  built only because the six `src/bin` harnesses link it, and those hold **0 tests**;
- six bin harnesses (`boarding_bench`, `branch_bench`, `edit_bench`, `edit_fuzz`, `lanes_parity`, `track_bench`), each
  linked separately (separate `.exe` + `.pdb`);
- `Doc-tests trainworld_sim`: a rustdoc pass that compiles the crate's metadata and finds 0 doc tests.

**Measured split, this tree's run (22:42:42 start, from `Finished … in 10m 32s` and the artifacts' mtimes in
`target/agent/deps`):** the warm cache copied in 13 s. The plain lib (`libtrainworld_sim.rlib` + `trainworld_sim.dll`)
finished at **+6 m 07 s**. The six 0-test bin harnesses linked at +6 m 09 s to +6 m 13 s. The lib-test exe
(`trainworld_sim-86eb….exe`) finished at **+10 m 32 s**, compiling alone for its last 4 m 19 s. Then 1,540 tests ran in
**34.7 s** (5 % of the 11.2 min total). This run shared the machine with two other agents' cargo builds, hence 10.5 min
instead of 5–6. While both units compiled they split the claimed cores, so the plain lib used about half the cores for its
first 6 min. That is **about 30 % of the compile work**, spent on a library nothing in the test run uses. Dropping it
(stage 0) should save **about 30 %** (about 1.5–2 min of a 6 min uncontended run, about 3 min of a contended one). This is
inferred from completion times; `--timings` needs an approval this worker lacks, so confirm it with stage 0 below.

Slowest tests: `agent_cargo.py test` keeps only the summary, and libtest's per-test `--report-time` is unstable
(nightly or `RUSTC_BOOTSTRAP`), so I have no per-test times. The whole run is 20–29 s on 3 threads, under 90 CPU-seconds,
so no single test or module can matter to the wait. By construction, the heaviest fixtures are:

| Heavy fixture | Where | What it does |
|---|---|---|
| `capacity::tests::incremental_equals_global` | `track/capacity/tests.rs:493` | 6 seeds × `synth(250 km, 70 st, 12 lines)` × 80 random edits, a global re-check each step |
| `capacity::tests` first fixture | `capacity/tests.rs:31` | `synth(250,70,12,seed)` for several seeds |
| `slot_tests::busy` (7 tests) | `track/slot_tests.rs:12` | `synth(400 km, 90 st, 14 lines)`, rebuilt by each of the 7 tests |
| `tests::synthetic_network_builds` | `track/tests.rs:967` | `synth(200,50,9,3)` |
| `transition_tests` (14), `t1071_tests` (23) | `track/transition_tests.rs`, `wasm/t1071_tests.rs` | place every train every couple of seconds around an edit |
| `boarding/tests.rs` (35), `daily.rs` (7), `exact_tests.rs` (32) | | whole-day boarding and daily sims |
| real-save probes (23 `#[ignore]`) | e.g. `capacity/limits.rs:217`, `wasm/station_sweep_tests.rs:294` | already opt-in; they cost compile only |

Recommendation: keep `incremental_equals_global` (it is the property test the capacity one-offs should fold into), but
make `slot_tests::busy` a `OnceLock` fixture cloned per test (7 builds → 1).

## 2. Inventory

Totals (`#[test]` attributes): **1,870**. In the default suite (track, diagram and bins): about 1,570, which is 1,554 run
plus 23 ignored, matching the logs. The demand suite (`--features demand --lib`, rarely run): about 300, about 40 of them
ignored real-pack probes. Track tests whose name is a ticket number (`fn t####_…`): **590 in 60 files**.

Biggest files (tests / lines; `t####` is the count named after a ticket):

| File | Tests | Lines | `t####` | T-5414 fails | Class |
|---|---|---|---|---|---|
| `track/tests.rs` | 73 | 2,484 | 1 | ~56 (G1, via `new_line` :1380) | KEEP core (end-to-end edits); fix the helper |
| `wasm/crossover_tests.rs` | 71 | 3,389 | 64 | 14 | **DELETE ~37** ladder pins (t4798 ×13, t3975 ×6, t5049 ×18) with T-5420; keep t5348/t5350 invariants |
| `wasm/spread_tests.rs` | 56 | 2,904 | 56 | 1 | **FOLD** into ~10 table cases + the `assert_rails_unchanged` invariant |
| `wasm/lanes_tests.rs` | 37 | 1,259 | 37 | 3 | FOLD to ~12 (`t5418_lanes_split_invariant` plus a table of join cases) |
| `save/tests.rs` | 37 | 1,801 | 10 | 2 | **KEEP** (format round-trips) |
| `boarding/tests.rs` | 35 | 1,527 | 1 | 27 (G1) | KEEP ~25; fix the helper |
| `wasm/conns_tests.rs` | 34 | 1,254 | 34 | 1 | FOLD to ~10 (one round-trip/convert table) |
| `wasm/bus_tests.rs` | 34 | 1,481 | 0 | 0 | KEEP ~20 |
| `wasm/exact_tests.rs` + `daily.rs` exact | 32 + 7 | 2,408 | 26 | 22 + 5 (G3) | **REWRITE in T-5416** (Pinned/Auto replaces the exact model); delete, don't migrate |
| `wasm/passloop_tests.rs` | 31 | 840 | 5 | 5 | KEEP ~15 |
| `wasm/twin_tests.rs` | 28 | 1,339 | 28 | 25 | FOLD to ~8; keep the ltw1→ltw2 and byte-identical save cases |
| `capacity/tests.rs` | 28 | 1,013 | 0 | ~18 (G1) | KEEP (capacity model); fix the fixture |
| `wasm/bridge_tests.rs` | 25 | 834 | 0 | 0 | trim to ~12 |
| `wasm/trackflip_tests.rs` | 24 | 993 | 24 | 9 | FOLD to ~6 |
| `wasm/rebuild_tests.rs` | 23 | 998 | 3 | 20 | FOLD to ~8 |
| `wasm/t1071_tests.rs` + `transition_tests.rs` | 23 + 14 | 928 | 7 + 0 | 23 + 14 | **FOLD into 1 property test** (no train moves on any random edit) |
| `wasm/anchor_tests.rs`, `offset_tests.rs` | 21 + 21 | 2,744 | 42 | 10 + 0 | FOLD to ~8 + keep t5399/t5400/t5401/t5403 invariants |
| `overtake/tests.rs`, `timing/tests.rs` | 20 + 20 | 1,534 | 11 | 17 + 19 (G1) | KEEP core ~25; fix fixtures |
| `wasm/oneleg_tests.rs` | 20 | 1,052 | 18 | 18 | FOLD to ~6 |
| `wasm/branch_tests.rs`, `vias_tests.rs`, `flyover_tests.rs`, `stroke_tests.rs` | 19 + 17 + 15 + 17 | 2,863 | 28 | 0 + 12 + 0 + 2 | trim ~40 % |
| `wasm/stop_pass_tests.rs`, `plats_tests.rs`, `onetrack_tests.rs`, `double_tests.rs` | 13 + 13 + 14 + 11 | 1,862 | 16 | 12 + 11 + 9 + 9 | fold to ~20 |
| demand `intercity/tests.rs` + `t2216/t2652/t4199/t4632/t4720.rs` | 74 + 20 | 4,957 | — | n/a | move the 14 ignored `_ab`/`_dump`/`_bench` probes to bins; trim ~20 |
| demand `kernel/tests.rs`, `api/tests.rs`, `everyday/tests.rs` | 73 + 44 + 31 | 5,853 | — | n/a | KEEP (model laws); demand runs rarely |

Classes over the default suite's ~1,554 running tests (estimates by file; detail per file above):

| Class | Tests | Action |
|---|---|---|
| Essential invariants, property/round-trip, model laws (save, frame/merc, world, capacity, timing, geom/params/cost units, boarding core, diagram) | ~550 | KEEP |
| Ticket one-offs re-asserting one invariant 5–30 times (spread, offset, lanes, conns, twin, trackflip, anchor, oneleg, rebuild, t1071/transition, branch/vias…) | ~600 | **FOLD** into ~120 table/property tests |
| Obsolete ladders and pins (crossover t4798/t3975/t5049 ladders → T-5420; exact model → T-5416; G4 old-turnback pins) | ~90 | **DELETE** |
| Heavy fixtures (synth, daily, transition) | ~60 | shrink: shared fixture; the probes are already `#[ignore]` |
| Remaining UI-API edge cases, kept as-is | ~250 | KEEP |

### The 555 T-5414 failures: migrate, delete or fold

| Group | Count | Recommendation |
|---|---|---|
| G1 raw fixtures | 252 | **Fix ~6 helpers, not 252 tests.** 238 panic in one place, `track/tests.rs:1380` `new_line` (plus `rate_line` :67, `loops` :2398, `bench::synth`, `capacity/tests.rs:993`, `derived_tests.rs:232`, `save/tests.rs:695`). Give the fixtures turn-capable dead ends (terminal upgrade or a laid turnback) and these pass unchanged. |
| G2 opt-out TrackApi tests | 258 | Biggest delete pool. ~37 crossover ladder pins → **delete** with T-5420. 23 `t1071_tests` + 14 `transition_tests` → **fold** into 1 property test. 22 `exact_tests` → **delete**, rewritten under T-5416. twin (25), oneleg (18), rebuild (20), stop_pass (12), plats (11), vias (12) → **fold** to ~35. That leaves about 70 real one-line opt-out removals. |
| G3 daily exact | 5 | delete with the `exact_tests` rewrite (T-5416) |
| G4 pins of old turnbacks, t3975 offers, old saves | 14 | **delete** (they pin the behaviour Option A removes); keep one old-save load-mend test |
| G5 real divergences | 26 | **keep and fix**; these are the only ones that found something |

So the 555 becomes: ~6 helper edits; about 130 deleted; about 110 folded into about 15 tests; about 100 real per-test
migrations (G2 rest + G5).

## 3. Target and stages

| Stage | Change | Tests | Estimated wall saving per `agent_cargo.py test` |
|---|---|---|---|
| 0 (tooling, `agent_cargo.py`; claude-agent-filtered-cargo's file) | `_test_cmd`: `cargo test --profile agent --lib` (both suites); `warm_seed`'s first command the same; `[lib] doctest = false` in `Cargo.toml`. Bins stay covered by `agent_cargo.py check` (`--all-targets`), which landing runs. | 0 | **~1.5–2.5 min (25–35 %)**: drops the plain lib + cdylib link, 6 bin harnesses and rustdoc. Measure with `--timings` first. |
| 1 (with T-5420) | delete crossover ladder pins (~37), G4 pins (14) | −51 | ~2 % compile |
| 2 (with T-5414 stage 3) | fix the 6 G1 helpers; fold t1071+transition → 1 property test; fold twin/oneleg/rebuild/stop_pass/plats/vias | −110 | ~4 % |
| 3 (with T-5416) | delete `exact_tests.rs` + `daily.rs` exact (39), rewrite ~8 Pinned/Auto tests | −31 | ~2 % |
| 4 (standalone cleanup task) | fold spread/offset/lanes/conns/trackflip/anchor/branch/bridge one-offs into table and invariant tests on the `assert_rails_unchanged` pattern (`offset_tests.rs:1170`); `slot_tests::busy` shared fixture | −400 | ~10–12 % |
| 5 (demand, rarely runs) | move 14 ignored probes (`t2216_*`, `t2652_*`, `*_dump`, `t761_market_bench`) to `src/bin`; trim ~40 | −40 (demand) | demand suite only |

**Target: default suite 1,554 → about 750–800 (−48–52 %); track test code about 60k → about 33k lines.**
Estimated `agent_cargo.py test` in a worktree, from about 6.5 min: stage 0 alone gives about 4–5 min; with stages 1–4 about
3.5–4 min, **saving about 2.5–3 min, about 40–45 % of the wait**. Test execution falls from about 25 s to about 12 s
(saving about 13 s, 3 % of the wait), so execution was never the problem. Further option, not estimated here:
`[profile.agent] opt-level = 1` for the test build only. That halves codegen at the cost of slower sim-heavy tests, so
it needs one A/B measurement.

**Stage 1 done (rust-test-trim-s1, 2026-12-03), detail in `notes/T-5423.md`:** `transition_tests` 14 → 7 tests
(392 → 328 lines), `t1071_tests` 23 → 16 (536 → 508), `slot_tests::busy` built once and loaded per caller (10 synth
builds → 3). Total −21 tests, −81 lines. The other ticket files read (conns, twin, trackflip, oneleg, rebuild, spread)
pin distinct scenarios, so the "fold ~600 into ~120" estimate above is too high for a tests-only pass; their trims
belong with T-5414/T-5416/T-5420.

Caveat: the compile split (lib vs lib-test vs bins) is inferred from code volume and the target list, not from a
`--timings` report. Stage 0 should start with
`agent_cargo.py cargo test --profile agent --no-run --timings` to confirm the split before anyone edits tests.

## Post-T-5414 Refresh (2026-12-06)

Read-only audit at `HEAD` (`03983194c`, post-`T-5414` / `T-5476` / `T-5423` Batch 1), de-duplicated against
`notes/T-5490-plan.md`, `notes/T-5490-pinning-audit.md`, `notes/T-5423-rust-prep.md`, `T-5472`, `T-5416`, and `T-5501`.
No Rust/TS files were edited.

### 1. Status of original Stages 0–5 at `03983194c`

- **Already done:**
  - Stage 0 (`agent_cargo.py` `--lib` test runs): landed.
  - Stage 1–2 (`rust-test-trim-s1`, `notes/T-5423.md`): `transition_tests` 14→7, `t1071_tests` 23→16, `slot_tests::busy` `OnceLock` fixture.
  - `T-5423` Batch 1 (`notes/T-5423-b1.md`): −596 lines in `sim/src/track/wasm/` (`gap_timing_tests.rs` and `station_limits_probe_tests.rs` deleted; `anchor_tests` 21→15, `conns_tests` 34→29, `lanes_tests` 37→27, `rebuild_tests` 23→15, `spread_tests` 56→46).
  - `crossover_tests.rs` ladder pins (~37: `t4798`, `t3975`, `t5049`): already deleted (71→37 tests, 3,389→2,216 lines).
  - `wasm/twin_tests.rs` (28 tests, 1,339 lines): deleted by `T-5476`.
- **Owned elsewhere (do NOT duplicate here):**
  - `notes/T-5423-rust-prep.md` (Batch 2): dead-code/unused warnings (`last_line_mut`, `nodes_of`, `plan_crossover`, `spot_on_piece*`, `near_track`, ~−30 lines).
  - `T-5490` (`notes/T-5490-plan.md` + `notes/T-5490-pinning-audit.md` Bucket A): wasm test-helper dedup (~−1,250 lines) + 8 pinning tests/probes & 11 redundant `auto_turnbacks = true` (~−382 lines).
  - `T-5472` (`notes/T-5490-pinning-audit.md` Bucket C): 7 more `exact_tests.rs` tests + `vias_tests.rs::find_hop_repeat_segment_guard_blocks_giant_loop` + `oneleg_tests.rs` legacy tail (~−614 lines beyond Bucket A).
  - `T-5416`: remaining `exact_tests.rs` track-routing tests. *(Correction to §2/§3 above: `track/daily.rs`'s 7 `exact_daily_*` tests cover exact-departure daily timetables, not T-5416 track routing — **KEEP**.)*
  - `T-5501`: `wasm/purpose_tests.rs` (5 tests).
- **Remaining big wasm ticket files (`spread_tests` 46, `offset_tests` 29, `conns_tests` 29, `lanes_tests` 27, `trackflip_tests` 24, `bridge_tests` 25, `passloop_tests` 31, `bus_tests` 34):**
  Each remaining test pins a distinct scenario (confirmed in `notes/T-5423.md` / `T-5423-b1.md`); bulk folding without behaviour changes risks dropping coverage. Leave further shrinking there to `T-5490` helper consolidation.

### 2. Remaining safe deletions — non-`T-5490` `sim/src/track/` (`#[ignore]` one-off probes)

None of these are referenced by open `TASKS.md` items or sole tests for any rule in `docs/track-rules.md`; all are `#[ignore]` one-off migration/timing/stdout probes (0 s test runtime saved, small compile-unit win of ~805 lines):

| File | Test / Dead Harness | Lines (~removed) | Why Safe to Delete |
|---|---|---:|---|
| `sim/src/track/wasm/realwater_tests.rs` (+ `wasm/tests.rs:112–113`) | `t3553_real_save_water_cost` (whole file) | `1–30` + 2 (~32) | Zero assertions; hardcoded old `nyc.bin` byte offsets |
| `sim/src/track/wasm/station_sweep_tests.rs` | `station_sweep_real_save`, `station_sweep_drawn`, + dead sweep harness (`joint_kind`, `joints_under`, `along`, `try_at`, `Sweep`, `sweep`, `report`, `drawn`) | `19–215`, `292–379` (~285) | One-off T-1964 sweep probes; keep `live`, `kinked`, and the 3 active tests (`:237–290`) |
| `sim/src/track/wasm/beside_tests.rs` | `beside_sweep_real_save` | `329–442` (~114) | Print-only T-1895/T-1916 sweep (T-1916 closed) |
| `sim/src/track/merc_tests.rs` | `t308_real_save_conversion_report` | `341–446` (~106) | Print-only T-308 legacy→Mercator report (also drop historical mention in `docs/world.md:121`) |
| `sim/src/track/boarding/tests.rs` | `t309_real_save_runs_as_before` | `844–913` (~70) | One-off T-309 NYC local-time migration check |
| `sim/src/track/legacy_merge_tests.rs` | `t3961_count` | `227–275` (~49) | One-off T-3961 stdout dump; keep `t5427_eased_pieces_merge_with_their_profiles` (`:280–337`) |
| `sim/src/track/capacity/limits.rs` | `limits_on_the_real_save` | `212–251` (~40) | One-off T-4309 timing probe; incremental parity covered by `capacity/tests.rs` |
| `sim/src/track/capacity/tests.rs` | `real_save_figures` | `20–56` (~37) | One-off T-2231 file writer (zero assertions) |
| `sim/src/track/wasm/runrows_tests.rs` | `t4811_real_save` | `201–229` (~29) | One-off T-4811 NYC dump |
| `sim/src/track/span/gaps/tests.rs` | `real_save_shared_stretches` | `129–146` (~18) | One-off T-4514 timing probe |
| `sim/src/track/capacity/places.rs` | `update_on_the_real_save` | `224–237` (~14) | One-off T-4444 timing probe |
| `sim/src/track/tests.rs` | `write_bench_save` | `993–1003` (~11) | One-off T-063 file writer |

**Track subtotal:** **13 ignored probes, ~805 lines** (keep `mend_tests.rs::t5414_option_a_real_saves`, `regional_water_tests.rs::northeast_pack_water_crossings`, `water_gap_tests.rs::nyc_water_sweep`).

### 3. Remaining safe deletions — `sim/src/demand/` (`#[ignore]` one-off A/B, dump & bench probes)

Shrinks `--features demand --lib` compile unit by **~1,488 lines** (16 ignored probes + dead helpers; 0 s default-suite runtime, ~0 s demand test runtime). Keep standing real-pack checks (`api/tests.rs`, `api/islands_tests.rs`, `everyday/tests.rs`, `trip/tests.rs`, `intercity/tests.rs::{intercity_real_network_outputs, real_far_lines_share_rail_with_air}`) and active unit tests (`t4199.rs`, `t4632.rs`, `t4720.rs`):

| File | Test / Dead Helper | Lines (~removed) | Why Safe to Delete |
|---|---|---:|---|
| `sim/src/demand/intercity/t2652.rs` (+ `intercity.rs:1220`) | `t2652_search`, `t2652_ab` (whole file) | `1–207` + 1 (~208) | One-off T-2652 A/B perf probes (`set_plain_search` still covered by active `kernel/tests.rs:2673`) |
| `sim/src/demand/intercity/t2216.rs` | `net_world`, `net_on`, `t2216_ab`, `t2216_zones_ab`, `t2216_zones_places`, `t2216_rows`, `t2216_ferries` | `360–884` (~525) | 5 one-off T-2216 A/B & dump probes; keep 3 active unit tests (`:1–358`) |
| `sim/src/demand/intercity/tests.rs` | `t761_market_bench` (`:1995–2031`), `t780_net` + `t780_net_with` (`:2109–2133`), `t2641_dump` (`:2257–2291`), `t1204_signature` (`:2344–2468`), `t1545_dump` (`:2765–2810`), `working_set` / `pass_figures` / `figures_differ` / `t2878_set` / `t2878_changed` / `t2878_ab` / `t2880_ab` / `t2653_ab` (`:2887–3188`) | ~570 | 7 one-off A/B, dump, signature & bench probes + their sole helpers (`ST_BY_ZONE_OFF` still covered by active `intercity/tests.rs:1633`) |
| `sim/src/demand/everyday/lod_tests.rs` | `zone_net` (`:50–55`), `figures` (`:105–126`), `held_parts` (`:128–174`), `t1222_probe` (`:175–253`) | ~155 | One-off T-1222 JSONL probe; keep `open` and 3 active unit tests (`:255–512`) |
| `sim/src/demand/api/tram_tests.rs` | `tram_solve_time` | `166–195` (~30) | Print-only timing probe (zero assertions) |

### 4. Active heavy track test to fix or fold (runtime saving)

- **`sim/src/track/invariants_tests.rs:290–303` (`synthetic_network_lines_hold_and_time`):** builds `synth(300.0, 120, 24, 7)` (the largest active `synth` in the default suite) on every `cargo test` run and **never asserts `breaks.is_empty()`** (pre-T-5414 timing-only comment). Post-T-5414: either assert `breaks.is_empty()` inside `tests.rs::synthetic_network_builds` (`synth(200.0, 50, 9, 3)`) and delete `synthetic_network_lines_hold_and_time`, or shrink it when `T-5490` enables `TrackWorld::drop` I1–I4 checks. **Estimated runtime saved: ~1–3 s per default `cargo test` run.**
- Keep `capacity/tests.rs::incremental_equals_global` (6 seeds × 80 edits — sole randomized capacity property test) and `tests.rs::synthetic_network_builds`.

### 5. Execution summary

- **Combined remaining safe deletions (outside `T-5490` / `T-5472` / `T-5423-rust-prep.md`):** **29 ignored probes + 1 active unasserted timing test (~2,307 lines total: ~819 in `track/`, ~1,488 in `demand/`)**.
- **Estimated savings:** ~1–3 s test runtime (from `synthetic_network_lines_hold_and_time`) + modest compile-time reduction on both default and `--features demand` builds. Can be executed by one worker cleanly after `T-5490` (or §2 + §4 folded into `T-5490`, leaving §3 as a standalone demand-only prune).

## Deletes
files: trainworld/sim/src/demand/intercity/t2652.rs, trainworld/checks/t761-plain-net.mjs
symbols: t2652_search, t2652_ab, t2216_ab, t2216_zones_ab, t2216_zones_places, t2216_rows, t2216_ferries, t761_market_bench, t2641_dump, t1204_signature, t1545_dump, t2878_ab, t2880_ab, t2653_ab, t1222_probe, tram_solve_time
net lines: <= 0

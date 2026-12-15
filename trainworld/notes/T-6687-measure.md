# T-6687 measurements (Rust test run time), 2026-12-15, tree b6687

All via `agent_cargo.py`. Profile `agent`. Tree started with a warm Rust cache copied in (18 s, hard-linked to the seed), so "cold" is cold for this tree's code only: the crate itself was fully recompiled (7m26s for the test binary), dependencies were not rebuilt (the crate has only wasm-bindgen as a normal dependency).

## 1. `test --full`, first run (duration_s 651.1 for the test step, per agent-cargo-runs.jsonl)
Before the test step, `--full` runs three compile checks:
- cargo check --all-targets: 1m35s
- cargo check --all-targets --features demand: 1m59s
- cargo check --lib --bins --no-default-features --features demand: 11 s
- subtotal about 3m46s (226 s), compile only
Test step: compile 7m26s (446 s) + run 204.5 s (3m25s) = 651 s.
Total wall about 877 s = 14.6 min: compile about 672 s (11.2 min) + run 205 s (3.4 min). Compile is 77%.
Run: 2117 passed, 48 ignored, one binary (lib unittests). The demand tests did not run ("skipping --features demand tests"); `--demand` would add them.

## 2. Same again, nothing changed
agent_cargo.py did not run anything: "the full Rust tests ... already passed on this sim/: not run again". About 0 s. (A cached pass keyed on the sim/ contents, so a no-change rerun is free; the warm cost of a full run was not measurable this way.)

## 3. Blank line in track/runs.rs `open_ends`, then `test t5674_resplit_invariant_across_leg_flips`
duration_s 271.6 for the test step: compile about 271 s (test binary), run 0.05 s (1 test).
Plus the three checks before it: 22.9 s + 45.0 s + 0.2 s = about 68 s (compile, incremental).
Total about 340 s = 5.7 min: compile 5.7 min, run under 1 s. Compile is over 99%.
Edit reverted by hand (same text back; git status clean).

## 4. Slowest tests
The log prints no per-test times. Tests flagged "running for over 60 seconds" in the full run (only these two):
- track::wasm::tests::oneleg_tests::t3651_passing_tracks_click_order_never_matters
- track::wasm::tests::plats_tests::t5280_long_line_stop_tiers_and_platform_reach_match
Exact seconds are unknown (cargo only prints the warning at 60 s; the whole run was 204.5 s on parallel threads, so these two are likely the tail). A top-10 with seconds needs `-- --report-time` (unstable, needs nightly) or running with `--test-threads=1` and timing each; not done, no other spellings allowed.
Test binaries: 1 (the lib's unit tests; 2165 tests). The integration/bin targets have no tests that ran.
Tests that load a real save (grep of `.save` paths in sim/src, test fns, rough): about 27: mend_tests.rs about 16, plats_tests.rs 4, scan_tests.rs 2, one each in merc_tests, capacity/tests (real_save_figures), span/gaps/tests (real_save_shared_stretches), cycle_price_tests, load_timing_tests. Many read files from artifacts/ scratch and return early if absent (not checked per test). Several use T-007-real-nyc.save, the heaviest kind.

## 5. Profile settings
sim/Cargo.toml `[profile.agent]` (used by agent_cargo.py test): inherits release; opt-level 1, debug 0, codegen-units 16, lto "off", incremental true. (release: opt-level 3, lto true; T-5738 notes opt-level 0 makes the track suite over 5x slower to run.)
sim/.cargo/config.toml only sets wasm32 rustflags (simd128); nothing for the native test build.
Crates: 1 package (trainworld-sim), lib crate-type cdylib + rlib, 20 bins. Only the lib's test binary matters for tests. Test build is compiled at least 3 times per `--full` (check x3 profiles of features) plus once for the test binary.

## Read
Compile dominates: the one-line edit costs 5.7 min of which the run is 0.05 s; the full suite is 77% compile. The 204 s suite run is the minor part. Levers: (a) the single 2165-test binary of a very large crate is built with codegen-units 16 incremental at opt-level 1: the test binary link/codegen took 270-446 s; (b) `--full` builds the crate three times for `check` before the test build (about 226 s, 26% of a full run) with all-targets; (c) splitting test code out of the big lib is not possible without a workspace restructure.

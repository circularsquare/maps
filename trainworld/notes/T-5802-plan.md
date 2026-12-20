# T-5802 plan: every Rust test in sim/ runs (with T-5792: a covering pass ends a spinning streak)

**Call made mid-build, 12-20 09:42 (orchestrator, answering t5802's question 1):** Option 1: fold its assertions into tram_rows_hold_annitas_prices, keeping every assert, so the gate passes with no track-rules.md change. Name the fold in your report. Question: "gates.mjs --change tooling refused the moved test trainworld/sim/src/track/params.rs tram_helpers_match_track_spec as a new track test not named in docs/track-rules.md (no row covers TrackKind real-line import helpers, and the plan check says no track rule rows added or rewritten). Options: (1) fold its 10 assertions into existing params.rs test tram_rows_hold_annitas_prices so gates.mjs passes without touching track-rules.md, (2) keep tram_helpers_match_track_spec as its own test and leave the gate override to landing. I would pick (1) so gates.mjs is green with no override while every assert"

Planner p5802, 12-20, against master a99ec170e. Tooling task: no player text, no track rule touched. Nothing here was run
(no cargo for the planner). Differs from the task's wording only in method: the tests move into the lib, rather than
agent_cargo.py learning to run bins (why below).

## Do the 12 bin tests pass today?
- Very likely, all 12, from reading the code; not run.
  - joint_gravity (11): the two end-to-end `solve` tests match today's `commute_reach` and `line_factor` (cross.rs:352-363:
    a country with a reach gets factor 1.0 and curve (1, reach, 0); a fixed pack keeps its own curve and factor).
    The seamless tests match `region_index` / `load_seamless` (joint_gravity.rs:1689-1721), the taper tests match
    `taper_enabled` / `TaperTable::build` (:1533, :1595-1668: taper_km 0 builds 0 pairs, and `get` gives 0.0), and the
    border-slice test compares two runs of the same `joint_balance::balance`, so T-7110's Anderson change can't split them.
  - realsave (1): Tram platform max 80 m / 20 m cars = 4, turnaround 120 s; Regular 400 m, 180 s (params.rs:143-147, :483-488).
  - They compile today: `check` builds `--all-targets`, which includes bins' test targets (agent_cargo.py:90).
- The Anderson tests the task mentions already run: T-7110 moved them into lib `demand::joint_balance` (notes/T-7110.md).
- For a definite answer before launch, the orchestrator (not a worker; worker_refusal allows `cargo test` only with
  `--no-run`, agent_cargo.py:465) can run: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py cargo test --features demand --bin joint_gravity --bin realsave` (a few minutes).

## Simplest model and invariant
- **Invariant: tests live only in the lib. A file in sim/src/bin/ holds `main` and the code only it uses, never a
  `#[test]`; `agent_cargo.py check` and `test` refuse one, naming the file and the fix.**
- This is already agent_cargo's model (the T-5423 comment at `_test_cmd`) and the way T-5539 (`demand::border_slice`) and
  T-7110 (`demand::joint_balance`) took code out of joint_gravity.rs so its tests would run. Bins kept getting tests
  anyway (T-4053, T-5539, T-4680, T-5548's far_km): nothing stopped them. The check is that missing piece.
- Once the code is in the lib, the existing machinery covers it with no new logic: the module filters of a changed run
  (`changed_test_filters`), the demand suite trigger (`DEMAND_PATHS` holds src/demand), and the landing's `--full`.
- **Why `--bins` is not simpler.** Adding `--bins` (or a list of `--bin X`) to `_test_cmd` alone still leaves the tests unrun
  for exactly the changes that touch them:
  - A landing that changes only joint_gravity.rs runs the track suite alone (src/bin is not in `DEMAND_PATHS`), where
    a demand bin can't even build.
  - A worker's changed run can't name a bin's tests: they are `tests::<fn>` with no crate prefix, so any filter also
    hits most lib tests. Today a changed bin file runs nothing (test_agent_cargo.py:191-192).
  - Every run links 6 (track) to 19 (demand) zero-test bin harnesses, the cost T-5423 removed.
  - Fixing these needs per-target filters and a second suite trigger in agent_cargo: a second model beside "tests
    live in the lib". The quick version (`--bin joint_gravity --bin realsave` in the demand suite) is about 15 min, but it
    is a hand list and has the first two holes.
- **T-5792 (folded in).** Its goal: no spinning alert or rerun count from failures a later passing run already fixed.
  Invariant: **a passing run ends the streak of every filter whose tests it ran.**
  - A full pass covers all. A changed-modules pass covers its module filters. A named pass covers a key when each
    of the key's filter words contains one of the pass's filter words. A pass with `--skip`, `--exact` or `--ignored`
    covers only its own key, since each narrows the tests run (`--include-ignored`, `--nocapture`, `--show-output` don't).
  - The task's first idea ("count only since the latest resume") needs resumes in the log, which it doesn't have, and
    it would also wipe a real streak at every resume.

## Changes
- **sim/src/demand/joint_solve.rs (new, native only)**:
  - everything in bin/joint_gravity.rs except `main` and its `//!` header moves here unchanged, with
    `trainworld_sim::` paths written `crate::`. That is `solve` (now `pub`), `Pk`, `Grid`, `par_blocks`, `par_map`,
    `Sparse`, `Scratch`, `par_flows`, `keep_pairs`, the taper items, `region_index`, `load_seamless`, the consts and
    `mod tests`.
  - No logic edits. The output strings that name `bin/joint_gravity.rs` (:995 here, pack.rs:451) stay as they are:
    they are written into data, and the program keeps its name.
- **sim/src/demand/mod.rs**: `#[cfg(not(target_arch = "wasm32"))] pub mod joint_solve;` beside `joint_balance`, with a
  one-line doc. The doc comments at :30 and :39, border_slice.rs:3 and joint_balance.rs:1 name `joint_solve`.
- **sim/src/bin/joint_gravity.rs**: keeps its `//!` usage header and a `main` that calls `joint_solve::solve`.
- **sim/src/track/params.rs**: realsave's three helpers become `TrackKind` methods beside `spec`:
  - `edge_kind_for(hsr, tram)` -> `TrackKind::of_real_line`
  - `trace_params(kind)` -> `trace_radii`
  - `line_params(kind, cars)` -> `line_params`

  The test `tram_helpers_match_track_spec` moves into a `#[cfg(test)] mod tests` there, with the same asserts through
  the new names.
- **sim/src/bin/realsave.rs**: the three helpers and `mod tests` go; its callers (:159-160, :345, :374-376) call the methods.
- **tools/agent_cargo.py**
  - New `bin_tests(sim=None)`: the .rs files anywhere under src/bin/ (recursive, so nested bin modules count) that
    contain `#[test]` or `#[cfg(test)]`; `[]` when src/bin/ doesn't exist (test_agent_cargo.py's `_run_main` and
    `test_check_first_and_unclaimed` point `SIM` at an empty temp folder).
  - `compile_check` calls it first, before the stamp shortcut. If any are found, it prints "<files>: tests live only in
    the lib; move the tested code into a lib module (as demand/joint_balance.rs) and its tests with it" and returns 2.
    `check` and `test` both pass through `compile_check`.
  - The comment at `_test_cmd` is rewritten as the invariant. `changed_test_filters`' bin-path comment becomes "bins
    hold no tests (compile_check refuses one)".
  - The docstring lines 5-10 drop nothing; they add one line on the refusal.
  - `log_run` gets `covers=None`: the run's name filters, from `test_plan`'s harness without flags. `[]` means the whole
    suite. A run with `--skip`, `--exact` or `--ignored` logs `covers=None`. Records with `covers` None or missing cover
    only their own key, except "(full)" with none of those three flags.
  - `streaks` closes key k at a passing entry that covers k (rule above), instead of only at a pass of k itself. The
    other closers (another worker run, older than the window) are unchanged.
  - `_run` passes `covers` at :1648.
- **docs/code-map.md** :157: a line for `joint_solve.rs` (the joint commute solve that `bin/joint_gravity.rs` runs, native only).
- **notes/T-6656-plan.md** :49-51, :99, :125: T-6694's Rust part now edits demand/joint_solve.rs (`solve`, `load_seamless`,
  `region_index`, the two seamless tests), not bin/joint_gravity.rs#main.

## Readers, from a search
| Thing | Readers | Owner |
|---|---|---|
| `solve` | joint_gravity.rs:93 (`main`), :1209, :1249 (tests) | demand::joint_solve |
| taper, seamless, Grid, par_* items | joint_gravity.rs only (`solve` and tests) | demand::joint_solve |
| `edge_kind_for`, `trace_params`, `line_params` | realsave.rs:159, :160, :345, :374-376, tests :822-833 | track::params (TrackKind) |
| `compile_check` | agent_cargo.py:1603, :1605; mocked in test_worker_allowlist.py:738 and test_agent_cargo.py's main tests | agent_cargo |
| `_test_cmd` | agent_cargo.py:1632; test_agent_cargo.py:99-110 | agent_cargo |
| `changed_test_filters` (bin paths) | agent_cargo.py:958; test_agent_cargo.py:191-192, :221 | agent_cargo |
| `streaks` | agent_cargo.py:1096 (`rerun_gate`); gemini_agent.py:692 (`pump_spinning`); test_worker_allowlist.py:708, :776-777 | agent_cargo |
| `log_run` | agent_cargo.py:1578, :1648; test_builder.py:386; test_gemini_agent.py:735; test_worker_allowlist.py:686, :701 | agent_cargo |
| path `bin/joint_gravity.rs` in docs | code-map.md:157; demand-kernel.md:92, demand-market.md:74, demand-worldwide.md:1456, intercity.py:1, market_zones.py:412 (these name the program, which stays: unchanged) | — |

## Deletes
- bin/joint_gravity.rs: everything but `main` and the header (moved, not rewritten).
- bin/realsave.rs: `edge_kind_for`, `trace_params`, `line_params`, `mod tests` (moved).
- agent_cargo.py: the T-5423 claim that the bin tests run with the demand suite (`_test_cmd` comment), and the
  "bins have no lib tests" comment in `changed_test_filters`.

## What the player will see
Nothing. This changes how agents' test runs pick tests, and moves code without changing it.

## Not asked for
- None to build. An idea: the other 17 bins are pipeline programs with no tests; the refusal keeps it that way, so the
  next test written for one (as T-5548 wanted for far_km) lands in the lib from the start.

## Edit time and derived state
- **Edit time:** none: no game code path changes. Build time: the lib's demand test build gains about 1,650 lines that
  the bin no longer holds, so a few seconds at most. Report the landing's `--full` compile_s and run_s beside master's
  12-19 run in sim/target/agent-cargo-runs.jsonl (336 s and 137 s). No threshold.
- **Derived state:** none. The runs log gains one field (`covers`), written once per run and read by `streaks`.

## Production files
- trainworld/sim/src/demand/joint_solve.rs#*
- trainworld/sim/src/demand/mod.rs#joint_solve
- trainworld/sim/src/demand/border_slice.rs (line-3 doc only), trainworld/sim/src/demand/joint_balance.rs (line-1 doc only)
- trainworld/sim/src/bin/joint_gravity.rs#main
- trainworld/sim/src/bin/realsave.rs#edge_kind_for#trace_params#line_params#tests#main
- trainworld/sim/src/track/params.rs#TrackKind#tests
- trainworld/tools/agent_cargo.py#bin_tests#compile_check#_test_cmd#changed_test_filters#log_run#streaks#_run
- trainworld/tools/test_agent_cargo.py#test_bin_tests_refused
- trainworld/tools/test_worker_allowlist.py#test_a_covering_pass_ends_the_streak
- trainworld/docs/code-map.md, trainworld/notes/T-6656-plan.md

## Done command and tests
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py check`: compiles the bins (CHECKS' third build has `--bins`)
  and passes the new refusal.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`: the changed filters pick `demand::joint_solve::` and
  `track::params::` (plus the edit-table tests that any track/ file adds). Its summary must show the 11 and the 1 moved tests passing.
- **Stop rule:** a moved test that fails is stopped and reported with what it expected and got. The move changes no
  logic, so it failed on master too. Never change its expected result.
- `venv/Scripts/python.exe -I -m unittest trainworld/tools/test_agent_cargo.py trainworld/tools/test_worker_allowlist.py trainworld/tools/test_gemini_agent.py trainworld/tools/test_builder.py`
- `node trainworld/checks/gates.mjs --change refactor`
- New unit tests (fixtures copy the temp-dir setups at test_agent_cargo.py:194-213 and test_worker_allowlist.py:686-708):
  - `test_bin_tests_refused`: a temp sim whose src/bin/x.rs has a `#[test]` makes `compile_check` return 2 and print x.rs
    with "lib", before any cargo call. The same for a nested src/bin/x/y.rs. Without one, or with no src/bin/ at all,
    it goes on to cargo as before.
  - `test_a_covering_pass_ends_the_streak`: `foo::bar` failing 3 times, then each of these passing:
    - "(full)": streak gone
    - "(changed)" covering `foo::`: gone
    - "(changed)" covering `baz::`: still 3
    - named `foo`: gone
    - named `foo --skip x`: still 3
    - named `foo --exact`: still 3
    - `--ignored` with no names: still 3 (it must not log `covers=[]`)
  - Also check that a pass of `foo::bar::baz` leaves key `foo` at 3.
- Budget: "Trip figures, sim" without `--full` and without the figure diff, since no figure can move (pure move). No
  benchmarks, no game checks.

## Builder, estimate, overlap
- **One landing, Gemini Neon** (most of the diff is sim/; the tooling part is small). Not 20 minutes or less.
- **About 45 min:**
  - the move and the realsave helpers, about 15;
  - agent_cargo and its two tests, about 15;
  - the changed-suite Rust run, which builds both suites, 8-10.

  For scale, T-7110 extracted `joint_balance` from the same file at +379/-274 lines. This is +1,750/-1,700, nearly all of it moved.
- **Overlap:** T-6694 (P3, about 20 min) deletes the seamless code from joint_gravity.rs. Either order works.
  - If T-6694 lands first, this move carries less code.
  - If this lands first, T-6694 edits demand/joint_solve.rs: its plan lines are updated above.
  - Check at launch for any open tree with joint_gravity.rs or realsave.rs edits (world-data trees); git's rename detection
    carries them across the move, but launch after they land if one is mid-build.
- A 15-minute alternative exists (add `--bin joint_gravity --bin realsave` to the demand suite, Astra), with the holes
  listed above.

VERDICT: simplest
edit time ok
derived state: none (one log field)
visible: nothing

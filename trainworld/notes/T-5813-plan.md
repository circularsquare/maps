I couldn't save the plan file (Write is turned off in this session), so the whole revised plan is below. It replaces `trainworld/notes/T-5813-plan.md` as it stands.

# T-5813 plan: count whole-world scans per edit on the real NYC save

**Why:** edit time keeps regressing the same way: a function that scans the whole world ends up inside a loop over stops, stop pairs or lines. The latest case was T-5669 (bcd1678e1), fixed by T-5803. On NYC, "order changed" went from 0.73 to 19-21 s and "drop an end stop" from 0.57 to 36-48 s. edit_bench catches this, but it costs 20-25 minutes plus a WASM build per landing. A native test that counts scans catches it in seconds. It gives the same number on every run, so it needs no core hold, and it names the scan that blew up.

**Builds on master after T-5814 lands** (tree .tw-trees/t5814). T-5814 makes `complex_of` a one-line call over `complexes()`. It also passes a lazy `ComplexesOnce` down through `line_stretch_with_back`, `part_back`, `way_group`, `build_line` and the stand-in calls. After it lands, every complex scan is a `complexes()` call, and that is the only complex scan this task counts.

## 1. Simplest model and invariant
One test-only counter and one test file, nothing else.
- `#[cfg(test)] pub(crate) mod scans` inside track/mod.rs, about 15 lines:
  - an enum `Scan`, one variant per counted function;
  - a thread-local `[Cell<u32>; N]`;
  - `note(Scan)`, which adds 1;
  - `take()`, which returns the counts and zeroes them.
- Each counted function gets one `#[cfg(test)] crate::track::scans::note(Scan::X);` line where it does its scan. None of it exists outside tests, so release and WASM builds are unchanged.
- It replaces the existing `COMPLEX_CALLS` counter, so the crate keeps one counter, not two.

**Invariant:** on the real NYC save, each phase (order edit, undo, drop an end stop, full service build) runs each counted scan no more often than its stored budget, and that budget does not grow with stops, pairs or lines.
- **Count the work, not the call.** `spread_all` counts only a rebuild after a cache miss, so a dropped cache (the T-5278 kind of regression) also shows.
- **Thread-local**, because cargo runs tests in parallel and other tests also call `complexes()`. Track code starts no threads. The order-edit phase also asserts that `Complexes` is above 0, so if the count ever moved to another thread the test fails instead of passing.
- **On the edge:** a wall-time check alone would have caught T-5669 (27-80x slower). The counts are still worth their few lines: the same number on every run, they catch a scan that is cheap on NYC but blows up on a bigger save, and the failure names the scan.

## 2. Writers and readers (master at e428c1eeb; T-5814's shifts noted)
**Writers**, one `note` each:
- complexes.rs:128 `complexes`. Its increment is at :130 today and at :135 after T-5814. `complex_of` (complexes.rs:212) gets no note: after T-5814 it calls `complexes()`, so a note there would count every call twice.
- net/paths.rs:585 `any_one_way` and net/paths.rs:1027 `route_hops_t`. T-5814 moves paths.rs lines a little, so find these by name.
- net/spread.rs:1583 `spread_all`. The note goes at the rebuild after the cache check (:1587).
- net/costs.rs:249 `total_and_built_cost` and net/cycle.rs:902 `route_cycle`.

**Removed:** complexes.rs:46-59 (`COMPLEX_CALLS`, `complex_calls_reset`, `complex_calls`) and its increments at :130 and :214. T-5814 already removes :214.

**Readers:**
- tests.rs:227-249 `partly_built_line_stretch_scans_complexes_once`, which after T-5814 also builds a second partly built line. It moves to the new counter: `scans::take()` replaces `complex_calls_reset()`, and `take()[Scan::Complexes]` replaces `complex_calls()`. Its two asserts stay at 1.
- The new test `edit_scans_real_nyc` in wasm/scan_tests.rs, registered under `#[cfg(test)]` in wasm/mod.rs.

**Path the test drives:**
- The test calls wasm/lines.rs:209 `order_fault`, lines.rs:85 `order_stops`, lines.rs:263 `drop_stop` and wasm/edits.rs:1107 `undo`.
- An edit goes from lines.rs:1093 `commit_stop_edit` to service/build.rs:581 `update_scoped`, then :308 `build_line`, then net/paths.rs:374 `line_stretch_with_back` and :450 `part_back`. That last one is where T-5669's scan sat.
- service/build.rs:852 `update_all` also runs on load, so the test zeroes the counts after loading.

## 3. The test
New file wasm/scan_tests.rs with the test `edit_scans_real_nyc`, not ignored. Copy the fixture from `t5414_option_a_real_saves` (wasm/mend_tests.rs:384-413), without `#[ignore]` and with no skip on a missing save.
1. Load `T-007-real-nyc.save` with `load_real` (mend_tests.rs:332, made `pub(super)`) and `.expect()`. The save is tracked in git, so every tree has it, and a missing save fails the test.
   - Pick the line the way edit_bench does (edit_bench.mjs:270: the rail line with the most stops, lowest id on a tie). Assert it is line 2 with 49 stops, so a changed save fails loudly instead of testing something else.
2. `take()`. Do the order edit as edit_bench.mjs:620-622 does: swap stops 24 and 25 (n >> 1, edit_bench.mjs:288), then call `order_fault` and `order_stops`. Assert it returned 0 and the stops changed. Check counts and time.
3. `undo`. Assert line 2's stops match the original. Check.
4. `drop_stop(2, 0)` (edit_bench.mjs:624). Assert it returned 0. Check. Then `a.w.svc.update_all(&a.w.net)`. Check.

Each run prints every phase's counts and seconds (`--nocapture`).

**Budgets:**
- One table of (phase, scan, max) in the test, set from the first passing run on master after T-5814. Each max is that count times 2, and at least the count plus 10.
- A wall-time backstop per phase: 5x that run's time, at least 10 s, because the suite runs tests in parallel on a busy machine.
- A breach names the phase, scan, count and budget, and ends: "a whole-world scan now runs in a loop over stops, pairs or lines: find the loop".

**When a legit change moves a count** (one rule): the change that makes a row fail on purpose resets that row by the same rule (new count times 2, at least plus 10). Its landing report gives the scan, the old and new count, and why the extra scans are real work and not a loop. Nothing else edits the table. A count that drops needs no change.

**Proving the test catches a regression** (no old commit or extra tree needed):
1. Once the test passes, the worker puts one `let _ = self.complexes(|_| true);` inside the per-start loop over stops in `line_stretch_with_back`, the loop where T-5669's scan sat.
2. It runs the test by name and shows it fails on the order-edit phase, naming `Complexes`.
3. It removes the line and reruns to a pass.
4. Both outputs go in notes/T-5813.md. Since the failure is on purpose, it writes "Before rerun 1" there first, as agent_cargo.py's rerun rule asks.

If the order phase still passes with the line in, the test does not reach that loop on NYC. The worker says so instead of landing.

## 4. What the player will see
Nothing. This is a test only. The counter and its `note` lines are compiled only into tests, so the game, saves, routes and trip figures do not change. No changelog item and no strings.

## 5. Files touched
- Production code: track/mod.rs gets the `scans` module, and complexes.rs, paths.rs, spread.rs, costs.rs and cycle.rs get one test-only line each.
- Tests: tests.rs and the new wasm/scan_tests.rs.
- No routes or trip figures move, so no figure diff, perf_bench or edit_bench is needed.

## 6. What it would still miss
- **Outside native Rust:** page and TypeScript work, worker messages, garbage collection, costs that only exist in WASM, calculating trips.
- **What the page calls after an edit:** the marker refresh's `loop_offers` (wasm/lines.rs:41), the stop-list refresh, and hover and preview trials (the T-5278 kind).
- **Network shapes NYC lacks:** shared track and interlining, one-way platforms (`way_group` never runs on NYC), ferries. A Tallinn phase (T-5531) could add shared track later.
- **Work nobody counts:** a new whole-world function with no `note`, or a counted per-line function whose own cost grows. Only the time backstop sees these.
- **When it runs:** a worker's quick test run covers only the modules it changed. A paths.rs change meets this test at the landing's full run, unless the worker runs it by name.

## 7. Minutes, run time, order
- **About 40 minutes of one agent**, in one sitting once T-5814 lands. The closest finished tasks are T-4309 (44.7 min) and T-4444 (39.8 min), both native real-NYC tests.
- **Run time:** not measured. I expect load 3-8 s plus 1-4 s for the phases, so about 5-12 s added to every landing's full run. The worker reports the measured time, and says so before landing if it is over 30 s.
- **Order:** land right after T-5814, before T-5674 and T-5807, which both reach complexes from autofill.
- **Model:** Sonnet. The calls that would fail quietly are settled here: where the counter sits after T-5814, how tight a budget is, and how a budget changes.
- **Done command:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test edit_scans_real_nyc -- --nocapture` passes; the proof run fails and then passes as in section 3; `partly_built_line_stretch_scans_complexes_once` passes; then the full suite.
- **Blast radius:** tests only. Two risks: a wall-time flake under heavy load (hence the 10 s floor), and a later change to Anita's NYC save failing the line-2 asserts, loudly.

1. VERDICT: simplest
- One ~15-line `#[cfg(test)] mod scans` in track/mod.rs replaces `COMPLEX_CALLS`, plus one test file. There is no scans.rs, no caller tracking, and no proof run at an old commit. Only `complexes()` is counted, so T-5814's one-line `complex_of` is not counted twice.

2. edit time ok
- All counter state and `note` lines are test-only, so release and WASM builds are unchanged. A landing's full run pays about 5-12 s, unmeasured until the worker reports it.

3. derived state: none
- The counter is test-only and zeroed per phase by `take()`. The budget table is set once from a run and changed only by the one rule in section 3.

4. visible: nothing (test only)
- Players see nothing. No changelog item and no strings.

5. gaps: closed
- Line numbers are master's at e428c1eeb, with T-5814's shifts noted. Section 3 has the budget-update rule, a proof run a worker can do in its own tree, and the move of the existing test. Only the run time stays unmeasured until the first run.

VERDICT: PASS - counter test as above; build on master after T-5814 lands.

# T-5813 plan: count whole-world scans per edit on the real NYC save

I couldn't save this to the plan file (no Write tool in this session), so the whole plan is here.

**Why:** edit time keeps regressing the same way. A function that scans the whole world ends up inside a loop over stops, stop pairs or lines. The latest case is T-5803, caused by T-5669 (bcd1678e1): on NYC, "order changed" went from 0.73 to 19-21 s and "drop an end stop" from 0.57 to 36-48 s. edit_bench catches this, but it costs 20-25 minutes plus a WASM build per landing.

## 1. Simplest model and invariant
The model is a test-only counter: one thread-local array, one `note(Scan::X)` line where each whole-world function actually does its scan, and one test that reads it.

**Invariant:** on the real NYC save, each of four phases (order edit, undo, drop an end stop, full service build) runs each counted scan no more often than its stored budget, and that budget does not grow with stops, pairs or lines.

- **Count the work, not the call.** `spread_all` counts only a rebuild after a cache miss (spread.rs:1587), so a dropped cache (the T-5278 kind of regression) also shows.
- **Thread-local, not global atomics** like service/check.rs:29. Cargo runs tests in parallel and other tests also call `complex_of`. Track code starts no threads (no rayon or thread spawns in sim/src/track), so one thread sees all the work.
- **The failure names the caller.** Each counted function gets `#[cfg_attr(test, track_caller)]`, so a breach reads like "complex_of 41,000 in order edit, budget 100; 40,990 from net/paths.rs:421".
- **On the edge:** wall time alone would have caught T-5669 (27-80× slower) with no production edits. The counters are still worth it:
  - they give the same number on every run, so no core hold is needed;
  - they catch a scan that is cheap on NYC but blows up on her Asia save;
  - they name the line to fix.

## 2. Readers and writers (from grep)
**Writers:** one `note` in each function below. It exists only under `cfg(test)` and is an empty inline stub otherwise.
- complexes.rs:177 `complex_of` and complexes.rs:95 `complexes`
- net/paths.rs:553 `any_one_way` and paths.rs:995 `route_hops_t`
- net/spread.rs:1583 `spread_all` (the note goes at the rebuild, :1587)
- net/costs.rs:249 `total_and_built_cost`
- net/cycle.rs:902 `route_cycle` (the cycle router's search)
- New file track/scans.rs: the enum, the thread-local, `note`, and `take()` (returns the counts and zeroes them).

**Reader:** only the new test.

**Path the test drives:**
- wasm/lines.rs:209 `order_fault`, :85 `order_stops`, :263 `drop_stop`, and wasm/edits.rs:1107 `undo`.
- wasm/lines.rs:1093 `commit_stop_edit` → world/history.rs:1257 `update_scoped` → service/build.rs:320 `build_line` → net/paths.rs:358 `line_stretch` (pair loop :382-387) → :414 `part_back` → :421 `complex_of`.
- service/build.rs:851 `update_all`. Load also runs it (load.rs:96); the test zeroes the counts after load.

**Callers in game code that feed the counts:**
- `complex_of`: paths.rs:421, perdir.rs:135, wasm/lines.rs:629
- `any_one_way`: paths.rs:539, wasm/lines.rs:1124 and :1135
- `total_and_built_cost`: history.rs:275, :288, :1033, :1047
- `route_cycle`: cycle.rs:180 and :186, plus 10 sites in wasm/
- `spread_all`: 13 sites, all cached, so only rebuilds count

## 3. Production files; routes and trip figures
- The five files above each get one `note` line and one `cfg_attr`; track/mod.rs registers scans.rs. All of it is compiled out of release and WASM.
- **No routes or trip figures move.** No figure diff, perf_bench or edit_bench is needed.

**The test:** new file wasm/scan_tests.rs, test `edit_scans_real_nyc`, not ignored.
1. Load `T-007-real-nyc.save` (tracked in git, 75 KB) with `load_real` (mend_tests.rs:332, made `pub(crate)`) and `.expect()`, so a missing save fails.
   - Assert line 2 has 49 stops. That is edit_bench's pick on this save (edit_bench.mjs:270), so a changed save fails loudly instead of testing something else.
2. `take()` to zero the counts. Order edit, the way edit_bench.mjs:636 does it: swap stops 24 and 25, call `order_fault` then `order_stops`.
   - Assert it returned 0 and the stops changed. Check counts and time.
3. `undo`. Assert line 2's stops match the original. Check.
4. `drop_stop(2, 0)` (edit_bench.mjs:638). Assert it returned 0. Check. Then `a.w.svc.update_all(&a.w.net)`. Check.

**Budgets:**
- One fixed table of (phase, scan, max) in the test. Each max is the fixed build's count ×2, and at least the count +10.
- Wall-time backstop per phase: 5× the fixed build's time, at least 10 s, because the suite runs tests in parallel on a busy machine.
- A breach message names the phase, scan, count, budget and the top 3 calling lines. It ends: "a whole-world scan now runs in a per-stop, pair or line loop: find the loop; raising a budget needs a reason in the report".

## 4. Minutes
The closest finished tasks are T-4309 (44.7 min) and T-4444 (39.8 min), both native real-NYC tests run by Sonnet. This one adds 7 counter lines and a proof run.

**About 50 minutes of one agent:** about 40 now and 10-15 after T-5814 lands. That is one task in two sittings, well under the 150-minute split line.

## 5. Proving it would have caught T-5669 (no bisect build)
Master today (b08e733d6) still has T-5669's `part_back` and neither the T-5803 nor the T-5814 fix, so the regression is still live.

1. The worker writes the test in a tree from current master and runs it once by name, before T-5814 lands.
2. Expected result: it fails on the order-edit phase with `complex_of` in the tens of thousands, most of them from paths.rs:421.
3. `git log -L421,421:trainworld/sim/src/track/net/paths.rs` (read-only) shows that bcd1678e1 added that line. The counts go in notes/T-5813.md.
4. Because the failure is on purpose, the worker writes "Before rerun 1" in notes/T-5813.md first, as agent_cargo.py's rerun rule requires.

This needs no WASM build, no old commit, and nothing in the orchestrator's session.

**After T-5814 lands:**
1. Rebase.
2. Move the `complex_of` note into T-5814's table rebuild, since a lookup isn't a scan (the `complexes` count may already cover it).
3. Rerun, set the budgets from that run, land.

## Run time
Not measured. On the fixed build at the agent profile (opt-level 1) I expect load 3-8 s and the four phases 1-4 s together, so **about 5-12 s added to every landing's full test run**. The failing proof run on master stops at the first phase, about 20-30 s. If the fixed run takes over 30 s, the worker says so before landing.

## 6. What it would still miss
- **Outside native Rust:** page and TypeScript work, worker messages, garbage collection, WASM-only costs, calculating trips.
- **What the page calls after an edit:** the marker refresh's `loop_offers` (wasm/lines.rs:41, about 15 ms on line 2), the stop-list refresh, and hover and preview trials (the T-5278 kind). These are not covered until added.
- **Network shapes NYC lacks:** shared track and interlining, one-way platforms (`way_group` at perdir.rs:135 never runs on NYC), ferries. A Tallinn phase (T-5531) could add shared track later.
- **Uncounted cost:** a new whole-world function nobody gave a `note`, or a counted per-line function whose own cost grows. Only the time backstop sees these.
- **Timing:** a worker's quick test run covers only the modules it changed (agent_cargo.py:810). A paths.rs change meets this test at landing's full run, unless the worker runs it by name.

## 7. Edit time check
Production gets only `cfg(test)` lines: no new work per stop, pair or line, no cache or gate skipped, and no whole-save work per edit or preview. Each landing's suite takes about 10 s longer. **edit time ok**

## Answers
- **Done command:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test edit_scans_real_nyc -- --nocapture`. It must fail at the order edit on b08e733d6 naming paths.rs:421, then pass on master after T-5814. Then the landing's full run.
- **Blast radius:** test only. Five game files get one compiled-out line each; WASM and release builds are unchanged. Two risks:
  - a wall-time flake under heavy load (hence the 10 s floor);
  - a later change to Anita's NYC save fails the line-2 asserts, loudly.
- **Fixture to copy:** `t5414_option_a_real_saves` at mend_tests.rs:384-413 (load, timing, printed lines), without `#[ignore]` and with no skip on a missing save. Counter shape from service/check.rs:24-29, made thread-local.
- **Order:** start now beside T-5814 and take the failing proof run before T-5814 lands. Land right after T-5814 (and T-5803 if that lands separately), before T-5674 and T-5807, which both reach `complex_of` from autofill.
- **Model:** Opus. Two calls here fail quietly if wrong: where the counter belongs once T-5814 changes `complex_of`, and how tight each budget is. A budget that is too loose passes forever.

VERDICT: PASS - counter test as briefed; take the proof run on current master now, land after T-5814.


## Simplicity check (Neon 12-08, artifacts/trainworld/review/t5813-simplicity-2026-12-08.md): simpler, taken into this plan
- One ~15-line #[cfg(test)] mod scans in track/mod.rs (an array of Cell<u32> counters, one per whole-world function) replaces COMPLEX_CALLS; no track/scans.rs, no track_caller or caller-site tracking. Gate the call-site increments with #[cfg(test)] so nothing exists outside tests.
- Proof run: T-5803's fix is on master, so prove the test on a tree at bcd1678e1 (T-5669, before the fix): it must fail there on the order edit. A board worker runs it.
- edit time ok.

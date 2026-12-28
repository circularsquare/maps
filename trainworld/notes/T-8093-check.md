VERDICT: simplest

1. **Simplicity:** Reuses the existing content-addressed `sim/` hash in [master_tests.py](file:///C:/Users/anita/projects/maps/trainworld/tools/master_tests.py#L23-L40) and uses GitHub's own run list as the daily counter (no second counter or note-passing protocol).
   - rule: A `sim/` passes the full Rust tests when a complete run of that exact `sim/` passes locally or on GitHub, capped at 10 GitHub runs per New York day; exceptions: none (a `tw/` branch editing the workflow file itself is a platform limit, not an exception).

2. **Edit time:** edit time ok
   - Tooling/CI and one unit test ([stroke_direct_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stroke_direct_tests.rs#L272-L308)); no runtime or edit-path code changes.

3. **Derived state:** derived state: none
   - `master-tests.json` is already keyed by immutable `sim/` git tree hash ([master_tests.py](file:///C:/Users/anita/projects/maps/trainworld/tools/master_tests.py#L31-L40)); the daily count is queried directly from GitHub.

4. **Visible extras:** visible: as asked
   - No player-visible changes.

5. **Limits & stop rules:** limits: ok
   - Stop rule ([T-8093-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8093-plan.md#L66)) compares against a local full run on free cores (45 min is the workflow's own job timeout). Step 1 replaces 1 test with 1 test on R6 ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L48)); no rule wording changes.

6. **Gaps:** gaps: the following must be fixed in the plan before launch:
   - **Missing 5th pack (`osa`):** Step 3 ([T-8093-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8093-plan.md#L41)) downloads only `tyo`, `gnm`, `suo`, `mtn`, missing `osa` required by [tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/tests.rs#L2418) (`have_packs(root, &["tyo", "gnm", "osa"])`). With `TW_DATA_REQUIRED=1`, every GitHub run will fail.
   - **Missing `docs/track-rules.md` update:** Step 1 deletes `t7617_her_helsinki_strokes`, which is listed in row R6 of [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L48). Add `trainworld/docs/track-rules.md` to swap in `t7617_strokes_at_an_angle_hold_trains_to_their_labels` so `checks/track-rules.mjs` passes.
   - **Partial pass (`compile_check()` skipped):** Locally `agent_cargo.py test --full` runs `compile_check()` ([agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L98), [agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L1530-L1534)) checking all binaries, default-without-demand, and `--no-default-features --features demand`, whereas the workflow only runs `cargo test --profile agent --features demand --lib`. Early exit at [agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L1490-L1492) would skip `compile_check()`. Fix: run those three `cargo check` commands in the workflow too (or run local `compile_check()` before accepting `from_github`).
   - **Exact `sim/` & workflow integrity in `from_github`:**
     - `gh run list` must pass `--workflow sim-tests.yml` and require `status == "completed"` and `conclusion == "success"`.
     - Verify `headSha:.github/workflows/sim-tests.yml` equals `master:.github/workflows/sim-tests.yml` (otherwise a `tw/` branch that weakens the workflow on the same `sim/` would count as a pass for `master`).
     - Catch `CalledProcessError` per `headSha` in `_sim` in case a GitHub run's commit is not in the local git object store.
   - **Daily limit bypasses (pagination & midnight):**
     - *Pagination:* GitHub's runs API returns newest-first (default 30/page, max 100). If a burst of pushes queues >30 (or >100) runs while run #11 waits, run #11 falls off page 1 and `count(run_number <= mine)` returns `0 <= 10`, letting it through. Fix: request `per_page=100` and fail if `total_count > len(workflow_runs)` or if `my_run_number` is absent.
     - *Midnight clock:* A run created at `23:59:58` NY time whose runner boots at `00:00:03` will query the new day and see 0 runs if it uses wall-clock `now`. Fix: compute NY midnight (`TZ=America/New_York`, DST-aware, converted to UTC `Z`) from this run's own `created_at` (from `/actions/runs/${GITHUB_RUN_ID}`).
     - *Rate limit:* Authenticate the limit-step API call with `GITHUB_TOKEN` (`permissions: { contents: read, actions: read }`) so shared runner IPs don't hit the 60/hr unauthenticated limit.
   - **Public-repo safety:** Triggering only on `push` to `tw/**` with read-only permissions and no secrets blocks stranger PRs/forks. Add explicitly: never interpolate `${{ github.ref* }}` or `${{ github.event.* }}` into `run:` shell scripts (use `env:` / built-in `GITHUB_*` vars to prevent branch-name command injection), validate the `tw-data` URL starts with `https://data.anita.garden/trainworld/`, and use `curl -fsSL`.
   - **Missing cache step:** Stop rule ([T-8093-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8093-plan.md#L66)) references a warm cache, but Step 3 omits a Rust cache step.
   - **Caller & worker-allowlist mismatches:**
     - [test_agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_agent_cargo.py#L218) mocks `master_tests.passed` and `record` but not `from_github`; it must mock `from_github` or unit tests will shell out to `gh`.
     - [master-tests.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib/master-tests.mjs#L27-L42) currently doesn't check `masterTests().state === 'green'` before running; it must check before pushing `tw/master-tests` (and catch push failure so [chain.test.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/chain.test.mjs#L24-L47), which has no `origin` remote, still passes).
     - Workers cannot run `git push` ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L94)), `gh`, or `from_github` (`worker_run()`), and `agent-tree.mjs finish`/`rebase` refuse files outside `trainworld/` ([agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L791), [agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L905)). Mark landing `.github/workflows/sim-tests.yml` and running the two live `tw/` push checks as orchestrator steps.

## Goals

- T-8093 has no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L658-L660).
- goals: none further away

CHECK: PASS WITH FIXES

---

## T-5887 phrases check ([T-5887-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5887-plan.md#L53-L149))

- **"{line}, which way?" (lines 113–117):** All five are natural, idiomatic, avoid article/gender mismatches cleanly, and match their given English meanings:
  - Spanish `{line}, ¿por dónde?` ("Line 2, which way?") — natural, correct punctuation.
  - Portuguese `{line}, é por onde?` ("Line 2, which way is it?") — natural in both BR and PT.
  - French `{line}, c'est par où ?` ("Line 2, which way is it?") — idiomatic, correct space before `?`.
  - German `{line}, wo lang?` ("Line 2, which way?") — natural spoken German.
  - Italian `{line}, da che parte?` ("Line 2, which way?") — idiomatic.
- **Korean** (lines 59, 85, 109, 132): All natural and accurate (`여보세요?`, `안녕하세요`, `{line} 어디예요?` cleanly avoids particle agreement, `도착!`, `벌써?`, `드디어`, `사람 많다…`).
- **Arabic** (lines 74, 98, 145): All natural and accurate (`ألو؟`, `صباح الخير` / `مرحبا` / `مساء الخير`, `وصلنا!`, `أخيرًا`, `زحمة`; omitting "where is a line" and "that was quick" is fine).
- **Thai** (lines 76, 100, 123, 147): All natural, gender-neutral, and accurate (`ฮัลโหล?`, `สวัสดี`, `{line} อยู่ไหน?`, `ถึงแล้ว!`, `เร็วจัง`, `คนเยอะจัง`).
- **Vietnamese** (lines 77, 101, 124, 148): All natural and accurate (`a lô?`, `xin chào`, `{line} ở đâu?`, `đến rồi!`, `nhanh quá`, `đông quá`).

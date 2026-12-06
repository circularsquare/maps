# Orchestrator handoff, trainworld

Orchestrator: session 308ef185-ab4b-4ea4-aa14-6395ede7332f, name gemini-orch, active since 2026-12-06 03:39 UTC (winding down for Anita's computer restart)
Updated: 2026-12-06 04:20 UTC. Master at `3e14c6dda` + bookkeeping commit (`T-5502` tail, `T-5503` filed, `T-5270` 10-save prelim perf-ledger); `8800` at `f1705462` (needs rebuild after next game-code landing). Watchdog **ENABLED** (`T-5308`).

## Immediate first steps after restart
1. **Check/resume the 3 active worktrees (do not start duplicate trees):**
   - **Lane 1 (`T-5476`, `.tw-trees/t5476-delete-twins`):** Rust twin deletion done (1,578 tests pass, 5 files `git rm`'d); `t5476-ts-finish` was cleaning the last 11 TS files + verifying `deletes.mjs`/typecheck/NYC. Once green -> **Opus adversarial saves review** (`claude_audit.py --tree t5476-delete-twins --model opus --account 2`) -> land `--change delete --deletes trainworld/notes/T-5476.md` -> rebuild `8800` -> launch **`T-5414`** Opus pass (apply `notes/T-5414-rulings.md`!).
   - **Lane 2 (`T-5494` S2, `.tw-trees/t5494-s2-worker-alongside`):** `t5494-s2-fix` (Opus) was fixing the 6 bugs from `artifacts/trainworld/gemini/t5494-s2-review.md` (`clockWorked.ts`, `demandFeed.ts`, `clockClient.ts`, `clockPost.ts`). Once done -> Neon R2 re-review -> land `--change refactor` -> launch **`T-5494` Stage 3** (Anita approved 700 ms edit gap!).
   - **Lane 3 (`T-5503`, `.tw-trees/worker-gitrm-retries`):** Sonnet implemented guarded `git rm` (`git_rm_guard.py`) + `--review` + post-landing retry reset (21 tests pass); `t5503-wire-landings` was aligning `run_history.py` with `landings.mjs` schema (`task` vs `tasks`) + mixed-case Windows guard tests. Verify + land `--change tooling` before `T-5490`/`T-5472`.
2. **`T-5270` preliminary `perf_bench` DONE across all 10 `*-converted.save` files at `f1705462` (0 errors, in `notes/perf-ledger.jsonl`):**
   - Big memory wins vs `v0.4.7`: NYC tabPeak `1994` vs `2410 MB`, Tokyo `2234` vs `2866 MB`, Belgrade `3421` vs `5383 MB`; `railTripsPerDay` stable.
   - Flagged >10% wall-time increases vs `v0.4.7`: `firstMap` (NYC `19.1s` vs `7.4s`, Tokyo `23.0s` vs `6.9s`, Asia `35.3s`) and `trips` (NYC `93.2s` vs `65.3s`, Tokyo `130.3s` vs `92.8s`, Belgrade `1133.9s` vs `816.8s`) — investigate/file under `T-5270`, and run the cancelled `fps_bench.mjs` comparison (`v0471` vs `t3373` on NYC/Belgrade/Asia) after restart.
3. **Restart background services after reboot:** `venv\Scripts\python.exe serve.py` (`8800`), `reserve_cores.ps1 -All -Loop 30`, and `board/watch.py --session <id>`.
4. **`T-5414` rulings locked by Anita (2026-12-05, full trace in `notes/T-5414-rulings.md`):**
   - **Q1:** Y-split 2-platform single-track end -> define validity by actual reachability (fix `loops.rs` one-way dead-end stubs).
   - **Q2:** 25.6 tph Regular limit -> already live, fine.
   - **Q3:** 17–18 s split-vs-anchor gap -> **not acceptable**; trace & fix underlying straight/curved split-vs-anchor bug (`t4036_rerouted`, `t4036_picks`, `t3961_chain`).
   - **Q4:** Express vs local 300 s vs 120 s -> fine.

## Next (3-lane parallel runway)

### Lane 1 — Track core (strictly 1 writer; deletion wave now UNBLOCKED!)
- **Running (`t5476-delete-twins`, Gemini Neon `--timeout 90`, launched ~03:31 UTC in outgoing tab):**
  - **Anita approved `T-5476` jumping ahead of `T-5414`!** Deletes hidden parallel-track twin-line backend (`shares.rs`, `wasm/shares.rs`, `wasm/twin_tests.rs`, `onetrack_tests::a_twin_serves_the_same_way`, ~62 symbols, ~-3.4k lines, `deletes.mjs`-verified in `notes/T-5476.md`) while keeping old `LTW1`/`LTW2` twin saves loadable as plain lines without bumping `TW_SAVE_LEVEL`.
  - **Before landing `T-5476`:** Run **Opus adversarial saves review** (`claude_audit.py --tree t5476-delete-twins --model opus --account 2`, touches save decode!), verify `node trainworld/checks/deletes.mjs trainworld/notes/T-5476.md` passes, then land with **`--change delete --deletes trainworld/notes/T-5476.md`**, archive `T-5476`, and rebuild `8800`.
- **Paused on audit (`T-5414`, `.tw-trees/strict-cycle-option-a`, 98 modified files, 19 runs / ~11+ h, 47+ commits behind master):**
  - **DO NOT launch another blind pass!** Read `notes/T-5414-test-audit.md` (`VERDICT: FAIL`) before touching it.
  - Current state: does **not** compile (`net/paths.rs:947,962` calls nonexistent `bare_turn_end`); `cycle.rs:679` edit is unsound; last full suite was 145 failures (no full run since).
  - Once `T-5476` lands (which deletes `T-5414`'s twin conflicts & share-mending axis!) AND Anita answers Q1–Q4 above: launch an **Opus** pass (with `--diagnosis`) to revert `paths.rs`/`cycle.rs:679`, apply proper `t5199` fix, rebase onto post-`T-5476` master, bump **`OLD_CYCLES = 73` / level 74** (CRITICAL: master's `T-5474` took level 73!), tighten ALL rejected 1A test weakenings (`fleet_tests.rs:285` early return, `oneleg_tests.rs:324 >= 1`, `exact_tests.rs:127` hand drift, `buildings.rs:221 >=`, `onetrack_tests.rs:109,160`, `saves.rs:220` non-`NoWayBack`, tolerance widenings), run full `agent_cargo.py test` + NYC (109/109) & Tallinn mend verify, Opus review, land (`--change feature` or `--change refactor`), and archive `T-5414`.
- **Queued after `T-5476` + `T-5414` (all `deletes.mjs` gate notes ALREADY landed on master in `345f40ea8` + `193a191fe`!):**
  1. **`T-5490`** (`notes/T-5490-plan.md`, test helper dedup across 84 files -> `wasm/tests/util.rs`, ~-1.25k; run strictly after `T-5476` + `T-5414`).
  2. **`T-5472`** integration tree (`<= 3 days`, served beside `8800`, 1 writer in Track core): Stages 1–3 (`notes/T-5472-s1..s3.md`, 90 symbols verified, ~-2.6k..-3.15k).
  3. **`T-5484`** (`notes/T-5484.md`, Anita-approved Option A preserving `LOS1` + drop 300 m stand-in, >= -800L) → flip `checks/track-rules.mjs` to `--enforce`.
  4. **`T-5486`** (`notes/T-5486.md`, keep detour/crossover offer + `R30` blueprints in `net/propose.rs`) + **`T-5475` S1** (`notes/T-5475.md`, sim dry-run + NYC click-to-word timing) → **`T-5475` S2** (`notes/T-5475-s2.md`, `editGuess.ts` trim).
  5. **Track bug/cleanup tail after `T-5414`:** **`T-5496`** Rust half (`links.rs`/`oneway.rs`, warn-and-allow + fail-closed approved), **`T-5442`** Remove track R1 (`delete_station_track` `run_answered`, no cash refusal approved), **`T-5498`** P5 (`route_search.rs`), **`T-5499`** P19–20, **`T-5501`** Rust half (retire dead `track_open`/purpose code keeping save decode), **`T-5423`** Rust Batches 2–3, last `map/ -> ui/` import (`ui/trackPrice.ts` + `snapshot.rs:664`), and follow-up UX task for `Add a track` laying turnbacks when doubling built single track.

### Lane 2 — App / Workers / UI (1–2 non-overlapping writers)
- **Running (`t5494-s2-neon-review`, Gemini Neon adversarial review in outgoing tab -> `artifacts/trainworld/gemini/t5494-s2-review.md`):**
  - Reviewing `t5494-s2-worker-alongside` (`T-5494` Stage 2, Opus): clock worker runs income/points/shares/upkeep/goals alongside page in DEV builds (shipped game unchanged; NYC load 0 diff across 8 replies, edit 0 per-line diff / one `2.3e-4` total diff, edit gap 695.5 ms / ~11 game min at top speed).
  - On `PASS`: land Stage 2 with `--change refactor` (note `tasks.py left T-5494` title/context from `r-2df053be`), then once Anita confirms the 695 ms edit gap is OK, launch **`T-5494` Stage 3** (switch money/points/stars to clock worker, delete most of `clockFeeds.ts`, investigate the `2.3e-4` edit total diff, verify cash within `1e-5` on NYC).
- **Queued next in `Up next` (`UPNEXT_MIN = 2`):**
  - **`T-5495` Slice 1 ONLY** (Anita approved 12-05 after `T-5494`; Slices 2–4 dropped): typed clock-worker message class table + exhaustive Node test, zero timing change (`notes/T-5495-fable-review.md`).
  - **Held / deferred:** `T-5464` (`lineBands.ts`) held until after core cleanup (`a-2026-12-05-2`); `T-5382` Stages 3–5 (opt-in ghosting) deferred until after core cleanup; `save/upgrade/` refactor skipped before v0.5 (`a-2026-12-05-1`).

### Lane 3 — Checks / Benches / Specs (1–2)
- **Next (`Up next`):** **`T-5270`** preliminary v0.5 `perf_bench`/`fps_bench` comparison on `10 *-converted.save` in `artifacts/trainworld/perfbench/saves/` (use `bench_hold.ps1 -Cores 4`, note `artifacts/trainworld/perfbench/dist/t3373` is built at `f1705462`).
- **Completed this session:** `settings-matrix` 8/8 PASS; `T-4463` archived (pinned NYC `edit_bench` baseline written, 59 lines, stop click 431/387 ms, built remove track 979 ms, construct blueprints 543 ms); `T-3373` archived (pinned NYC + `asianita-day568-converted` `perf_bench` passed 0 errors, logged in `DECISIONS.md`); `T-5382` S1 NYC GPU pan verify landed (`-293 MB` total, `-120 MB` GPU); `T-5493` archived (`load-invariants` nyc+tokyo 0 twice/0 missing).

## Landed this session (2026-12-06 01:39–03:38 UTC)
- `431c65051` `T-5499` P21 (`c380`, selection bar & track panel close at confirm)
- `daa021758` `T-5423` Checks Wave 4 (all remaining `t4077+` and `checks/lib/` verified active)
- `cf9c891d6` + `9bfc4978e` `T-5493` Pass 4 + Option (a) (`T-5493` archived)
- `71c837213` `T-5442` Stage 0 (`edit_bench` `constructAll`/`deleteTracks`) + Construct extra-quote cut
- `609f40fdf` + `9cf401e23` `T-5500` context-burn fixes (`T-5500` archived; moved 24 unused cloud skills from `C:\Users\anita\.agents\skills\` to `skills-disabled\`)
- `345f40ea8` + `193a191fe` `deletes.mjs`-verified gate notes for `T-5476`, `T-5490`, `T-5484`, `T-5486`, `T-5475` S1–S2
- `9b8f226cd` `T-5382` Stage 1 NYC GPU pan-drop verification (`-293 MB` total, `-120 MB` GPU)
- `326468a85` `T-5496` `app/` + `reads.mjs` warnings slice (`c381`; string `remove.checkFailed` approved by Anita)
- `f1705462c` `T-5501` `app/` slice (deleted dead `trackPurpose.ts`, Hydrogen 64 s, `-14 dec / -1 flag / -1 case`)
- `5b9ff142a` `T-5494` Stage 1 (pure worker-safe money/points/region modules, `0 dec`, Neon R2 PASS)
- `654ce1b15` Bookkeeping (`T-4463` & `T-3373` archived, 3-lane runway, 1-failure diagnosis, Anita 12-05 decisions)
- `d7dd4b35f` `T-5502` orchestration guardrails (`T-5502` archived; required `--change`, `MIN_AGENTS = 2`, `UPNEXT_MIN = 2`, `HANDOFF_LINES = 240`, 3-run/2h `--diagnosis` circuit-breaker, cumulative tree health, 30-line reports + `ASK ANITA` lift, `Track parts` & `Lines/Decisions +/-` plots)

## Her words (2026-12-05 — all logged in `DECISIONS.md`)
- **All old saves stay loadable** (no version floor); skip `save/upgrade/` refactor before v0.5.
- **Orchestration guardrails (`T-5502`):** Required `--change` on `finish`; `MIN_AGENTS = 2`, `UPNEXT_MIN = 2`, `HANDOFF_LINES = 240`; 3-run/2h `--diagnosis` retry circuit-breaker (notify Anita, no explicit OK lock); 10–30 line subagent & worker reports (`reports.py show` 30 lines); drop `"move fast"` wording everywhere; **keep build/orchestration tooling inside overall project plots** (plus separate `sim/track` & gross +/- views); **repeat any unanswered items needing Anita in every message until she replies** (Antigravity hides/collapses some messages).
- **Major-design review rule:** Consult Fable on direct architecture questions & major designs; if Fable designed it, Carbon reviews (`--model gemini-4-carbon-high --effort high`).
- **Scope & product calls:** `T-5496` warn-and-allow + fail-closed; `T-5442` Remove track allows negative cash like Delete while Construct keeps checking cash; `T-5494` all 4 yes (pending Stage 2 edit-gap confirmation); `T-5495` Slice 1 only after `T-5494`; `T-5493` Option (a) done; `T-5464` held after core cleanup; `T-5501` retire dead `setTrackPurpose` keeping save decode; `T-5484` Option A + drop 300 m stand-in; `T-5486` keep detour/crossover offers & `R30` strictly downstream; Google sign-in checked OK (`signIn` true, `googleClientId` non-empty).
- **Awaiting Anita (unlogged, do not re-nag unless relevant):** `lge4343` twfeedback (`FiguresStopped.tsx` banner).

## Only a person knows
- **Antigravity Job Object traps:** NEVER use `gemini_agent.py start` from Antigravity (child dies on exit) — always `gemini_agent.py run ...` with `WaitMsBeforeAsync: 500`. `serve.py` (`8800`) and `reserve_cores.ps1` are running from an earlier tab (`8800` HTTP 200); if `8800` ever drops, start `venv\Scripts\python.exe serve.py` with `IsDaemon: true`.
- **Outgoing tab's 3 active background jobs:** `t5476-delete-twins` (`T-5476` Neon, writes `reports.py`), `t5494-s2-neon-review` (`T-5494` S2 Neon review -> `artifacts/trainworld/gemini/t5494-s2-review.md`), and `linecounts.py backfill-gross` (`task-728`, updates `trainworld/notes/line-counts.jsonl`). Adopt their outputs when they finish.
- **Uncommitted on purpose:** `TODO.md` (hers), `notes/asks-log.jsonl`, `notes/board-live.json`, `notes/orch-messages.jsonl`, `changelog/roadmap.json`, `.claude/settings.json`, `app/src/game/{market-rows,registry,zone-aliases,zone-names}.json`, `pipeline/{world_plan,borders}.json`. Keep Spain backup `pre-T4659/20261130-032912`.
- **Parked post-0.5 trees:** `_seed`, `busmerge-subzones`, `checks-slim-s2`, `diagram-water-cache`, `mode-filtering-fixes`, `ofm-tile-style-cache`; `doubleup` is stale non-worktree dir.

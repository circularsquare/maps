# Orchestrator handoff, trainworld

Orchestrator: session b5dd4d6e-35e8-436b-990a-f8e5f9d67ac3, name gemini-orch, active since 2026-12-06 01:39 UTC
Updated: 2026-12-06 03:00 UTC. Master at `9b8f226cd`; `8800` at `9cf401e2` (current game code; last 3 commits are notes/checks); `v0.4.7.2` (`1270443ae`, data `2026-11-25`) published, live-verified 12/12, synced to `master` & `trainsworld-export` (`T-5470` archived). Diary: `notes/handoff-log.md`. Current knobs: `docs/orchestrator.md` "Current settings". Watchdog **ENABLED** (`T-5308`).

## Next (3-lane parallel runway)
- **Lane 1 — Track core (strictly 1 writer):**
  - *Running:* **`T-5414`** (`strict-cycle-option-a-p11`, Neon `--timeout 90`, 74 min in, down to ~2 fails in `plats_tests.rs`). **Hard gate:** if `p11` does not hit 0 fail + NYC/Tallinn verify, STOP blind retries, diagnose every remaining failure, and alert Anita before relaunching. At 0 fail: rebase onto `master`, verify `T-007-real-nyc.save` (109/109) + `tallinn-repro-day77.save`, Opus adversarial review, update `docs/track-rules.md` `E7` link -> `capacity::terminal_stub_rails`, **land & archive `T-5414`**.
  - *Next (`deletes.mjs`-ready):* **`T-5476`** (`notes/T-5476.md`, ~-3.4k) → **`T-5490`** (`notes/T-5490-plan.md`, ~-1.25k; run strictly after `T-5476`, 8-file overlap) → **`T-5472`** integration tree (`notes/T-5472-s1..s3.md`, ~-2.6k..-3.15k) → **`T-5484`** (`notes/T-5484.md`, Option A + drop 300 m stand-in, >= -800L) → flip `track-rules.mjs --enforce` → **`T-5486`** (`notes/T-5486.md`) + **`T-5475` S1** (`notes/T-5475.md`) → **`T-5475` S2** (`notes/T-5475-s2.md`).
  - *Track bug/cleanup tail after `T-5414`:* **`T-5496`** Rust half (`links.rs`/`oneway.rs`, warn-and-allow approved) → **`T-5442`** Remove track R1 (`run_answered`, no cash refusal approved), **`T-5498`** P5 (`route_search.rs`), **`T-5499`** P19–20, **`T-5501`** (retire dead track-purpose), **`T-5423`** Rust Batches 2–3, last `map/ -> ui/` import (`ui/trackPrice.ts` + `snapshot.rs:664`).
- **Lane 2 — App / Workers / UI (1–2 non-overlapping writers):**
  - *Running:* **`T-5496`** `app/` + `checks/lib/reads.mjs` warnings slice (`t5496-remove-warnings-app`, Neon).
  - *Ready next:* **`T-5494`** Stage 1 (`t5494-worker-money`, **Neon R2 PASS**) — run 30 s `t2787-line-money.mjs` right after `edit_bench` ends, land Stage 1, immediately launch **`T-5494` Stage 2** (worker alongside + edit-gap measure) → **Stage 3** (switch + delete `clockFeeds.ts`).
  - *After:* **`T-5475` S2** (`editGuess.ts` trim after S1 timings); `T-5464` (`lineBands.ts`) held until after core cleanup; `T-5495` awaits Anita's Slice 1 call.
- **Lane 3 — Checks / Benches / Specs (1–2):**
  - *Running:* Pinned NYC **`edit_bench`** (`bench_hold.ps1` on `:6158`) to close **`T-4463`** and record **`T-5442`** Stage 0 baseline.
  - *Next:* **`T-3373`** (`perf_bench` NYC + all-China via `bench_hold.ps1` + `DECISIONS.md` to close P1) → **`T-5270`** preliminary v0.5 `perf_bench`/`fps_bench` on `10 *-converted.save`.
- **Awaiting Anita's replies (0 in `asks.json`; do not re-nag):** `T-5495` (`notes/T-5495-fable-review.md`, Slice 1 only?); `lge4343` twfeedback (`FiguresStopped.tsx` banner); move 24 unused cloud skill folders out of `~/.agents/skills/` (`T-5500`).
- **Landed this session:** `T-5499` P21 (`431c65051`, `c380`), `T-5423` Wave 4 (`daa021758`), `T-5493` archived (`cf9c891d6` + `9bfc4978e`), `T-5442` S0+Construct (`71c837213`), `T-5500` archived (`609f40fdf` + `9cf401e23`), `T-5476`/`T-5490`/`T-5484`/`T-5486`/`T-5475` `deletes.mjs` gate notes (`345f40ea8` + `193a191fe`), `T-5382` S1 NYC GPU pan verify (`9b8f226cd`, -293 MB total / -120 MB GPU), `settings-matrix` 8/8 PASS.

## Her words
- **Major-design review rule (12-05):** Automatically consult **Fable** on direct architecture questions AND have **Fable** review every major design before presenting to Anita (with Fable's verdict + open questions); if Fable designed it, have **Carbon** review (`--model gemini-4-carbon-high --effort high`).
- **LOC vs tangled code (12-05):** Don't delete self-contained features just to chase LOC; target coupled/tangled code and dead/duplicated glue. Always flag suspicions of sideways churn or pull Fable in early.
- **Models & floor (12-05, Gemini quota reset):** `MIN_AGENTS = 3, TARGET_AGENTS = 5` (always `tasks.py launch` + `board/build.py` so `twboard` matches!). Opus default impl/specs; Neon fast impl + all player text/changelog; Opus<->Neon adversarial review; Hydrogen (`gemini-4-hydrogen-medium`) went 4/4 (22-90s) on trivial edits. Balance ~50/50 Claude + Gemini.
- **Scope calls (12-05):** Keep `lineBands.ts`/`corridors.ts`/`bandSweep.ts` untouched; keep pre-rework save loading in-game behind `save/upgrade/`; `T-5484` Option A + drop 300 m stand-in; `T-5486` keep detour/crossover offers & `R30` blueprints strictly downstream; widen `T-5475` to dry-run + click-to-word + trim `editGuess.ts`.

## Only a person knows
- **Antigravity Job Object traps:** NEVER use `gemini_agent.py start` from Antigravity (child dies on command exit) — always `gemini_agent.py run ...` with `WaitMsBeforeAsync: 500`. `serve.py` (`8800`) is running as a daemon inside the outgoing tab (`task-5474`); if that tab closes, start `venv\Scripts\python.exe serve.py` with `IsDaemon: true`.
- **Outgoing tab's 2 active workers:** `strict-cycle-option-a-p10` (`T-5414` Neon, writes `reports.py`) and `t5442-speed-design` (`T-5442` Opus, writes `trainworld/notes/T-5442-design.md`) are still running inside the outgoing tab; adopt their outputs when they land.
- **Uncommitted on purpose:** `TODO.md` (hers), `notes/asks-log.jsonl`, `notes/board-live.json`, `notes/orch-messages.jsonl`, `changelog/roadmap.json`, `.claude/settings.json`, `app/src/game/{market-rows,registry,zone-aliases,zone-names}.json`, `pipeline/{world_plan,borders}.json`. Keep Spain backup `pre-T4659/20261130-032912`.
- **Parked post-0.5 trees:** `_seed`, `busmerge-subzones`, `checks-slim-s2`, `diagram-water-cache`, `mode-filtering-fixes`, `ofm-tile-style-cache`; `doubleup` is stale non-worktree dir.

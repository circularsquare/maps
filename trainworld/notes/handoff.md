# Orchestrator handoff, trainworld

Orchestrator: session 23939a83-4c29-4e2a-89ba-2e5025d3afcf, name gemini-orch, active since 2026-12-06 00:09 UTC
Updated: 2026-12-06 00:24 UTC. Master at `3618b00a7` (`LEVEL 72` `LRS1`); `v0.4.7.2` (`1270443ae`, data `2026-11-25`) published, live-verified 12/12, synced to `master` & `trainsworld-export` (`T-5470` archived). Diary: `notes/handoff-log.md`. Current knobs (`MIN_AGENTS = 3, TARGET_AGENTS = 5`, model split, `8800` policy): `docs/orchestrator.md` "Current settings". Watchdog **ENABLED** (`T-5308`).

## Next
1. **Immediate in-flight items:**
   - **Rebuild `8800`** via `snap8800.py` (`sim-demand-api-split` WASM rebuild finished `00:21 UTC` on `3618b00a7`; includes `app-deadcode-cleanup`, `map-dead-exports-m1`, `app-map-ui-layer-fix`, `demand-host-collapse`, `clock-state-owned`, `t5414-ui-noturn`, `sim-demand-api-split`), then run `load-invariants.mjs` (`T-5493`).
   - **`T-5494` design (`notes/T-5494-design-v2.md`, Opus PASS):** `fable-review-t5494-r2` running for Fable sign-off before presenting to Anita.
   - **Pre-rework save boundary design (`notes/save-upgrade-boundary-design.md`, `notes/save-upgrade-boundary-fable-review.md`):** Fable returned `FAIL`; ask `a-2026-12-05-1` filed for Anita (old-save floor + timing after `T-5476`/`T-5472`/`T-5484`).
   - **`T-5414` (`strict-cycle-option-a-p9`, Neon running):** When report lands in `reports.py`, check remaining failures. At 0 fail: rebase onto `master`, verify `T-007-real-nyc.save` (109/109) + `tallinn-repro-day77.save`, run Opus adversarial review, update `docs/track-rules.md` `E7` link -> `capacity::terminal_stub_rails`, **land & archive `T-5414`**.
   - **Active non-colliding lanes:** `line-view-tram-split` (`T-5464`, Opus, Map/geometry); `aux-near-screen` (`T-5382` Stage 1, Neon, App/workers); launching `T-5425` (Piccadilly Line `claude_play.py`).
2. **Core deletion wave immediately after `T-5414` lands (~40k v0.5 target, `notes/bloat-ceiling-audit-2026-12-05.md`):**
   - **`T-5476`** (Stage 8 twin-line deletion, `notes/T-5476.md`, ~-3.4k) + **`T-5490`** (`notes/T-5490-plan.md`, test helper dedup across 84 files, ~-1.25k; check file overlap / run `T-5476` first).
   - **`T-5472`** integration tree (`<= 3 days`, served beside `8800`, 1 writer in Track core): Stages 1-3 (`notes/T-5472-s1..s3.md`, all 90 symbols `deletes.mjs`-verified, ~-2.6k..-3.15k).
   - **`T-5484`** (Stage 4 one closed stop list — **approved**: drop 300 m stand-in + Option A preserving live `LOS1` one-way stops, `notes/T-5484-design.md`, >= -800 lines), then flip `checks/track-rules.mjs` to `--enforce`.
   - **`T-5475`** (widened: sim dry-run previews + measure click-to-word + trim `editGuess.ts`) and **`T-5486`** (keep detour/crossover offer + `R30` blueprints in strict one-way downstream flow `net/propose.rs`; `notes/T-5475-T-5486-specs.md`).
3. **Awaiting Anita's replies (already asked — do not re-nag):**
   - `T-5495` (`notes/T-5495-design.md` + `notes/T-5495-fable-review.md`): OK to narrow to **Slice 1 only** (typed class table + exhaustive test, timing identical) per Fable's review? Start immediately on yes.
   - `lge4343` twfeedback (`FiguresStopped.tsx` banner overlapping elevation bar): file a small P2/P3 UI task?
4. **Small cleanups when convenient:** Hide already-shipped `v0.4.7.2` items in `master`'s `changelog/next.json` (keep items with extra unreleased `master` work like `T-4808`/`T-5382`); finish last `map/ -> ui/` import (`ui/trackPrice.ts` -> `game/` + `sim/src/track/wasm/snapshot.rs:664`) after `T-5414`; run `check_resources.py` (last 12-03).

## Her words
- **Major-design review rule (12-05):** Automatically consult **Fable** on direct architecture questions AND have **Fable** review every major design before presenting to Anita (with Fable's verdict + open questions); if Fable designed it, have **Carbon** review (`--model gemini-4-carbon-high --effort high`).
- **LOC vs tangled code (12-05):** Don't delete self-contained features just to chase LOC; target coupled/tangled code and dead/duplicated glue. Always flag suspicions of sideways churn or pull Fable in early.
- **Models & floor (12-05, Gemini quota reset):** `MIN_AGENTS = 3, TARGET_AGENTS = 5` (always `tasks.py launch` + `board/build.py` so `twboard` matches!). Opus default impl/specs; Neon fast impl + all player text/changelog; Opus<->Neon adversarial review; Hydrogen (`gemini-4-hydrogen-medium`) went 4/4 (22-90s) on trivial edits. Balance ~50/50 Claude + Gemini.
- **Scope calls (12-05):** Keep `lineBands.ts`/`corridors.ts`/`bandSweep.ts` untouched; keep pre-rework save loading in-game behind `save/upgrade/`; `T-5484` Option A + drop 300 m stand-in; `T-5486` keep detour/crossover offers & `R30` blueprints strictly downstream; widen `T-5475` to dry-run + click-to-word + trim `editGuess.ts`.

## Only a person knows
- **Antigravity Job Object traps:** NEVER use `gemini_agent.py start` from Antigravity (child dies on command exit) — always `gemini_agent.py run ...` with `WaitMsBeforeAsync: 500`. `serve.py` (`8800`) is running as a daemon inside the outgoing tab (`task-5474`); if that tab closes, start `venv\Scripts\python.exe serve.py` with `IsDaemon: true`.
- **Outgoing tab's 2 active workers:** `strict-cycle-option-a-p9` (`T-5414` Neon, writes `reports.py` inbox) and `save-upgrade-design` (`claude_audit.py` Opus, writes `trainworld/notes/save-upgrade-boundary-design.md`) are still running inside the outgoing tab; adopt their outputs when they land.
- **Uncommitted on purpose:** `TODO.md` (hers), `notes/asks-log.jsonl`, `notes/board-live.json`, `notes/orch-messages.jsonl`, `changelog/roadmap.json`, `.claude/settings.json`, `app/src/game/{market-rows,registry,zone-aliases,zone-names}.json`, `pipeline/{world_plan,borders}.json`. Keep Spain backup `pre-T4659/20261130-032912`.
- **Parked post-0.5 trees:** `_seed`, `busmerge-subzones`, `checks-slim-s2`, `diagram-water-cache`, `mode-filtering-fixes`, `ofm-tile-style-cache`; `doubleup` is stale non-worktree dir.

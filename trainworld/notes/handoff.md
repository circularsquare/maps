# Orchestrator handoff, trainworld

Orchestrator: session b5dd4d6e-35e8-436b-990a-f8e5f9d67ac3, name gemini-orch, active since 2026-12-06 01:39 UTC
Updated: 2026-12-06 02:20 UTC. Master at `609f40fdf` (+ T-5500 hooks/skills commit); `8800` rebuilding for `71c837213` (`T-5442` Stage 0 + Construct cut); `v0.4.7.2` (`1270443ae`, data `2026-11-25`) published, live-verified 12/12, synced to `master` & `trainsworld-export` (`T-5470` archived). Diary: `notes/handoff-log.md`. Current knobs (`MIN_AGENTS = 3, TARGET_AGENTS = 5`, model split, `8800` policy): `docs/orchestrator.md` "Current settings". Watchdog **ENABLED** (`T-5308`).

## Next
1. **Immediate in-flight items (3 active across lanes):**
   - **`T-5414` (`strict-cycle-option-a-p11`, Neon `--timeout 90`):** Running Rust build/tests (`p10` reached `1,550 pass / 22 fail` + applied Batch 5). At 0 fail: rebase onto `master`, verify `T-007-real-nyc.save` (109/109) + `tallinn-repro-day77.save`, run Opus adversarial review, update `docs/track-rules.md` `E7` link -> `capacity::terminal_stub_rails`, **land & archive `T-5414`**.
   - **`T-5476` & `T-5490` spec prep (`t5476-t5490-deletes-prep`, Neon):** Notes-only `deletes.mjs`-compliant `## Deletes` formatting + file-overlap check so `T-5476`/`T-5490` launch right after `T-5414`.
   - **`T-5484`, `T-5475` & `T-5486` spec prep (`t5484-t5475-spec-prep`, Opus):** Notes-only `deletes.mjs`-compliant `## Deletes` specs + overlap resolution for the post-`T-5472` wave.
   - **Landed this session:** `T-5499` P21 (`431c65051`, `c380`, `P19/P20` `{after:T-5414}`), `T-5423` Checks Wave 4 (`daa021758`, all remaining checks active), `T-5493` Pass 4 (`cf9c891d6`, no bare-to-full on player load; waits only on `a-2026-12-05-4`), `T-5442` Stage 0 + Construct quote cut (`71c837213`, Remove track R1 waits on `T-5414` + `T-5496`, Carbon review `notes/T-5442-T-5496-carbon-review.md`), `T-5500` context-burn fixes (`609f40fdf` + hooks/skills; Anita to move 24 unused cloud skill folders in `~/.agents/skills/`).
   - **Landed lanes awaiting bench (`T-5270`, `T-3373`, `T-4463`, `T-5442`):** Run `bench_hold.ps1` benchmarks once `T-5414` heavy Rust work finishes (`10 *-converted.save` ready in `artifacts/trainworld/perfbench/saves/`).
2. **Core deletion wave immediately after `T-5414` lands (~40k v0.5 target, `notes/bloat-ceiling-audit-2026-12-05.md`):**
   - **`T-5476`** (Stage 8 twin-line deletion, `notes/T-5476.md`, ~-3.4k) + **`T-5490`** (`notes/T-5490-plan.md`, test helper dedup across 84 files, ~-1.25k; check file overlap / run `T-5476` first).
   - **`T-5472`** integration tree (`<= 3 days`, served beside `8800`, 1 writer in Track core): Stages 1-3 (`notes/T-5472-s1..s3.md`, all 90 symbols `deletes.mjs`-verified, ~-2.6k..-3.15k).
   - **`T-5484`** (Stage 4 one closed stop list — **approved**: drop 300 m stand-in + Option A preserving live `LOS1` one-way stops, `notes/T-5484-design.md`, >= -800 lines), then flip `checks/track-rules.mjs` to `--enforce`.
   - **`T-5475`** (widened: sim dry-run previews + measure click-to-word + trim `editGuess.ts`) and **`T-5486`** (keep detour/crossover offer + `R30` blueprints in strict one-way downstream flow `net/propose.rs`; `notes/T-5475-T-5486-specs.md`).
3. **Awaiting Anita's replies (do not re-nag):**
   - Already asked: `T-5495` (`notes/T-5495-fable-review.md`, Slice 1 only?); `lge4343` twfeedback (`FiguresStopped.tsx` banner).
   - Logged in `asks.json`: `a-2026-12-05-1` (`save-upgrade-boundary` old-save floor + timing), `a-2026-12-05-2` (`T-5464` lift `lineBands.ts` hold?), `a-2026-12-05-3` (`T-5494` design 4 calls, Fable YES), `a-2026-12-05-4` (`T-5493` `T-484` `.json x3` option `(a)`).
4. **Small cleanups when convenient:** Finish last `map/ -> ui/` import (`ui/trackPrice.ts` -> `game/` + `sim/src/track/wasm/snapshot.rs:664`) after `T-5414`. (`v0.4.7.2` items in `changelog/next.json` hidden; `check_resources.py` ran `2026-12-06 00:13 UTC`.)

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

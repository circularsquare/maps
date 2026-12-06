# Orchestrator handoff, trainworld

Orchestrator: session 23939a83-4c29-4e2a-89ba-2e5025d3afcf, name gemini-orch, active since 2026-12-06 00:09 UTC
Previous: session 23939a83-4c29-4e2a-89ba-2e5025d3afcf, name gemini-orch, handing over 2026-12-06 01:36 UTC
Updated: 2026-12-06 01:36 UTC. Master at `b8ca3c1a7`; `8800` at `7a572ce6` (needs rebuild for `c390619ad` + `b8ca3c1a7`); `v0.4.7.2` (`1270443ae`, data `2026-11-25`) published, live-verified 12/12, synced to `master` & `trainsworld-export` (`T-5470` archived). Diary: `notes/handoff-log.md`. Current knobs (`MIN_AGENTS = 3, TARGET_AGENTS = 5`, model split, `8800` policy): `docs/orchestrator.md` "Current settings". Watchdog **ENABLED** (`T-5308`).

## Next
1. **Immediate in-flight items:**
   - **Rebuild `8800`** at `b8ca3c1a7` (`snap8800.py b8ca3c1a7 20261130-031151 --broken-packs`) for `c390619ad` (`T-5498` P17 + `c379`) + `b8ca3c1a7` (`T-4463` `t2766-stopwait` check).
   - **`T-5414` (`strict-cycle-option-a-p10`, Neon running in outgoing tab):** Last check `1,550 passed / 22 failed` (`agent-test.log`), writes `reports.py` inbox. At 0 fail: rebase onto `master`, verify `T-007-real-nyc.save` (109/109) + `tallinn-repro-day77.save`, run Opus adversarial review, update `docs/track-rules.md` `E7` link -> `capacity::terminal_stub_rails`, **land & archive `T-5414`**.
   - **Handed-off designs & landed lanes:** `t4463-stopwait` (`T-4463` check landed `b8ca3c1a7`, orchestrator `edit_bench` remains), `t5497-track-only-pick` (`T-5497` archived `4159bd2a2`), `t5498-broken-stops` (P17 landed `c390619ad`, `c379` added, P5 `{after:T-5414}` in `route_search.rs`). `t5496-delete-warning-design` finished (`notes/T-5496-design.md`, FAIL: `remove.ts:148-150` drops effect-0 lost-stop warnings & `read_status` misses `ToolNotes.tsx`). Running Opus design in outgoing tab: `t5442-speed-design` -> `notes/T-5442-design.md`.
   - **Ready brief (`notes/brief-t5499-undo-ui.md`):** Unlaunched `app/`-only brief for `T-5499` `P18/P21/P22` post-undo/delete UI staleness (`P19`/`P20` `{after:T-5414}`). Also check with Anita whether `setTrackPurpose` (`trackPurpose.ts`, orphaned since `T-5457`) should be retired or wired.
   - **Benchmarks (`T-5270`, `T-3373`, `T-4463`):** Run via orchestrator `bench_hold.ps1` once heavy trees finish (`10 *-converted.save` ready in `artifacts/trainworld/perfbench/saves/`).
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

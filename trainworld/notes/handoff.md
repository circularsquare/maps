# Orchestrator handoff, trainworld

Orchestrator: session 4c7f0310-8844-4642-a908-78fe90d91696, name gemini-orch, started 2026-12-01 03:14 UTC (Antigravity)
Updated: 2026-12-01 03:37 UTC. 4c7f0310 took over cleanly after df5e580f finished task-710; landed bare-track-zoom-width (098c0437d T-5130 repeat, c132 reworded) and split-zones-stage8 (5ebe708c5 T-3373 S8); rebuilding 8800 next.
diary notes/handoff-log.md. Her time UTC-5. Core cap 12 since 12-01 02:33 UTC (her word: "could we lower core cap to 12? untili i revert").

## Next
1. Rebuild `8800` at current master (`5ebe708c5` + bookkeeping commit; 18 commits ahead of `905cf088`, adding `T-3780` station timetables, `T-4142` calc frame pacing, `T-3979` S1+2a tapering islands, `T-4860` switchbacks, `T-5125`, `T-5129`, `T-5130`, `T-5117`, `T-5118`, `T-4715`, `T-3373` S7+S8) and launch `T-3373` Stage 9 (default-on).
2. Active Gemini workers (5 running, adopted from `df5e580f`; reports drop in `notes/agent-reports/`): `station-ghost-align` (`T-5126`, repeat), `dead-end-island-spread` (`T-5127`, repeat), `exact-stops-rules` (`T-5122`), `remove-segments` (`T-5123`), `quad-side-double-lag` (`T-5128`).
3. Next wave as active trees land:
   - `T-4865` tip tweak (`"Space between parallel tracks, center to center."` -> `"Space between parallel tracks."` in `en.json`), `T-5124` (hover bundle station lag — after `T-5126`), `T-3979` Stage 2b (Draw platform button + polygon gesture + i18n + NYC probe), `T-5110` Stage 2 (`wasm/draw.rs` split), `T-5121` Stage 1 (`picking & smooth-S fix` + arbitrarily tight manual crossovers), `T-5049` (folded `T-5120` + `T-4863` tail tracks/far-side fallback + X scissors for Terminal) -> `T-5054` (app auto-build on exit Edit stops + track numbers), `T-5002`, `T-5113`, `T-5066` (`added-plat-blueprint` rebase + fix2 + Opus saves audit, frees 8.8 GB), `T-3972` (`passing-real` rebase + `passing.rs:278`, frees 11.2 GB), `T-5041`, `T-4864` M1.
4. Antigravity orchestrator rules: target 2.5–5 h/session; delegate reading/triage/diffs to `research` (`flash`); never poll `manage_task`; use `gemini_agent.py run` (never `start`) with `WaitMsBeforeAsync: 500`, `NotificationTimeoutSeconds: 5400`, `BypassSandbox: true`; use `--account 1` for `claude_audit.py`; NEVER put `; | & < >` in unsandboxed commands. `reserve_cores.ps1 -All -Loop 30` is running; Claude watchdog is `Disabled`. Note each Rust worktree is ~8–9 GB (keep `C:` >= 60 GB free).
5. Saves & strings: master at 59 (`T-5044`). `shonei-server` (49/body 7) + `TestTwSaveCheckFollowsTheGame` need updating at next daytime deploy (ask her). All `T-5118`, `T-3780`, and `T-4865` strings acked except dropping `, center to center` from `T-4865` spacing tip. Open asks: 0.
6. Rebuild queue: `160 jobs, all well formed`; `rebuildq.py` UTF-8 fixed (`T-5051`), `world_run` sim freeze fixed (`T-5050`), `T-5058` census 1M metros landed. Runner STOPPED (`STOP` file). Waiting on Anita: Bangladesh `fed -> com` hold lift, Russia `t3033-ru-*` as-is vs *kutan* rule, `T-5059` 5 dry-runs + 5 judgment calls. Keep Spain backup `pre-T4659/20261130-032912`.

## Her words
- 12-01 ~02:17-02:33 UTC: Core cap lowered to `12` until she reverts. Playtest `905cf088` filed as `T-5123`..`T-5130` (3 repeats in `notes/repeats.md`: `T-5126` ghost box/arrows align, `T-5127` dead-end double island spread, `T-5130` bare double vs quad zoom width & thin Level/Speed/Profit). Text acked (`T-5118`, `T-4865`) except drop `"center to center"` from track spacing tip.
- 12-01 ~00:58-01:28 UTC: Approved `T-3780` (both totals rows, bus/ferry via per-mode toggles, 2-col complex, skip BusStopInspector, 7 strings ok). Answered all 5 design sets (`T-4860`, `T-4864` + `Ctrl+Z`, `T-3979`, `T-5120` + X scissors for Terminal + blueprint w/ notice + tail tracks & far-side crossover fallback promoted into 0.5, `T-5121` + no auto-crossover when drawing single off double / Edit stops only + grade-junction X icon on crossed tracks + arbitrarily tight manual crossovers by curvature while auto keeps high speed).
- 12-01 ~00:00-00:28 UTC: orchestrator target 2.5-5 h/session; track/exact-stops calls (`T-5119`..`T-5122`, `DECISIONS.md`).
- 11-30 ~23:20-23:35 UTC: `T-3373` promoted to P1 ("ideally by 0.5"); filed `T-5115`/`T-5116`.
- 11-29 ~22:10-22:35 UTC: single track is the only real unit (`notes/track-single-unit.md`); all track config goes in 0.5.

## Only a person knows
- Undoing a redrawn country: `notes/T-4364.md` ("The job": `restore.py T4364<cc> pre`).
- Uncommitted, not ours (11-23 checks reorganisation): SPEC.md "What is covered", docs/code-tour.md, docs/interface.md, checks/old moves, checks/INDEX.md, tools/checks_index.py: patch dance when landing over them.
- Uncommitted on purpose: TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, changelog/roadmap.json, maps .claude/settings.json, notes/T-3397.md, tools/ops/archive_bad_saves.py, notes/T-4214.md stage A section, app/src/game/{market-rows,registry,zone-aliases,zone-names}.json (world_run/register), pipeline/{world_plan,borders}.json.
- Trees kept: `_seed`. Hook file edits (`.claude/hooks`, `.agents/hooks`) land by hand in the main tree.

# Orchestrator handoff, trainworld

Orchestrator: session 4c7f0310-8844-4642-a908-78fe90d91696, name gemini-orch, started 2026-12-01 03:14 UTC (Antigravity)
Updated: 2026-12-01 06:30 UTC. 4c7f0310 landed 17+ commits (T-5130 closed, T-3373 S8+S9 default-on, T-5127, T-5126, T-5124 85-92% faster track hover, T-5128, T-5123, T-5122, T-5114, T-5131, T-5132, T-5133 boot-smoke/hover-probe/Vite cache fix, T-5135 _seed auto-warm/claude_audit JSON filter, T-5136 84% faster Rust tests, T-4816, T-3979 S2b + T-3859 closed, T-3456 spec+S1); rebuilding 8800 at 2a0a74013 + bookkeeping.
diary notes/handoff-log.md. Her time UTC-5. Core cap 14 since 12-01 04:46 UTC (her word: "can raise core cap back to 14").

## Next
1. Rebuild `8800` at current master (`2a0a74013` + bookkeeping commit); finish landing `edit-click-stand-flip` (`T-4442` S5, `task-816`) and `quad-shares-app` (`T-5002`, rebased `262ef838f` — needs `agent_cargo.py test` after `service.rs` rebase + land -> unblocks `T-5003`).
2. Active Gemini workers (5 running): `split-draw-rs` (`T-5110` S2), `auto-crossovers-sim2` (`T-5049`), `keep-track-conns` (`T-4914`), `crowding-upgrades-ui` (`T-3456` S2), `stretched-headway-overtake` (`T-5039`).
3. Next wave as active trees land:
   - `T-3456` Stage 3 (aligned upgrade matrix + Build/Remove all with Shift+click, right after S2 lands), `T-5054` (app auto-build crossovers on exit Edit stops, after `T-5049`), `T-5003` (after `T-5002`), `T-5041`, `T-5121` S1, `T-5113`, `T-4864` M1, `T-4941`, `T-4932`, `T-4977`.
   - Benchmarks to run on master via `bench_hold.ps1`: `T-3373` Stage 9 (1 NYC + 1 all-China `perf_bench`, Auto + picked cores, then add `DECISIONS.md` entry from `notes/T-3373.md` and close `T-3373`) and `T-4442` Stage 5 (`edit_bench` clickrun on `asianita-day568` + add `DECISIONS.md` entry from `notes/T-4442.md`).
   - Old worktrees (targets cleaned to save 20.7 GB): `added-plat-blueprint` (`T-5066`, rebase + fix2 + Opus saves audit) and `passing-real` (`T-3972`, rebase + `passing.rs:278` — unblocks `T-5105`, `T-5107`, `T-5108`, `T-4796`, `T-4858`).
4. Antigravity orchestrator rules: target 2.5–5 h/session; delegate reading/triage/diffs to `research` (`flash`); never poll `manage_task`; use `gemini_agent.py run` (never `start`) with `WaitMsBeforeAsync: 500`, `NotificationTimeoutSeconds: 5400`, `BypassSandbox: true`; use `--account 1` for `claude_audit.py`; NEVER put `; | & < >` in unsandboxed commands. `reserve_cores.ps1 -All -Loop 30` is running; Claude watchdog is `Disabled`. Keep `C:` >= 60 GB free.
5. Saves & strings: master at 59 (`T-5044`). `shonei-server` (49/body 7) + `TestTwSaveCheckFollowsTheGame` need updating at next daytime deploy (ask her). New strings awaiting Anita's text ack: `T-5123` (`toolBar.deleteAllTracks`/`deleteOneTrack`), `T-5122` (`stopMarkers.platformTrack`, `tools.exactPlatHint`), `T-5131` (`stationTimetable.depCount`, `stationInspector.scheduledMode`), `T-3979` (`toolBar.drawPlatform`, `stationDraw.*`). Open asks: 0.
6. Rebuild queue: `160 jobs, all well formed`; runner STOPPED (`STOP` file). Waiting on Anita: Bangladesh `fed -> com` hold lift, Russia `t3033-ru-*` as-is vs *kutan* rule, `T-5059` 5 dry-runs + 5 judgment calls. Keep Spain backup `pre-T4659/20261130-032912`.

## Her words
- 12-01 ~04:17-05:13 UTC: Core cap back to `14` (went to bed; "start next orch whenever u need to"). Standing P1 rule in `DECISIONS.md`: nontrivial workflow speedups are highest prio (`T-5133`, `T-5135`, `T-5136`). Spec'd `Line crowding and upgrades` (`T-3456`, folding `T-3694`/`T-4852`/`T-2198`, all modes, `Current` default, waiting riders, Build/Remove all + `Shift+click`, fine to build without waiting). Confirmed `T-5130` fixed (closed), approved `T-5132` Drive/Walk bus wording cleanup, filed `T-5131` timetable polish and `T-5134` [P3] semantic bridge/player MCP. Broadened `T-5124` to shared track hover lag (landed!).
- 12-01 ~00:58-01:28 UTC: Approved `T-3780`, `T-4860`, `T-4864` + `Ctrl+Z`, `T-3979`, `T-5120` + X scissors for Terminal + tail tracks/far-side fallback in 0.5, `T-5121`.
- 11-29 ~22:10-22:35 UTC: single track is the only real unit (`notes/track-single-unit.md`); all track config goes in 0.5.

## Only a person knows
- Undoing a redrawn country: `notes/T-4364.md` ("The job": `restore.py T4364<cc> pre`).
- Uncommitted, not ours (11-23 checks reorganisation): SPEC.md "What is covered", docs/code-tour.md, docs/interface.md, checks/old moves, checks/INDEX.md, tools/checks_index.py: patch dance when landing over them.
- Uncommitted on purpose: TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, changelog/roadmap.json, maps .claude/settings.json, notes/T-3397.md, tools/ops/archive_bad_saves.py, notes/T-4214.md stage A section, app/src/game/{market-rows,registry,zone-aliases,zone-names}.json (world_run/register), pipeline/{world_plan,borders}.json.
- Trees kept: `_seed`. Hook file edits (`.claude/hooks`, `.agents/hooks`) land by hand in the main tree.

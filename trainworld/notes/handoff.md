# Orchestrator handoff, trainworld

Orchestrator: session de4f2dd3-4384-436d-a873-ab8d603be5a5, name gemini-orch, started 2026-12-03 21:47 UTC
Updated: 2026-12-03 21:54 UTC. Master at `d5a4d305a` (`LEVEL 70` `LTE1`; `T-5410` landed); `8800` rebuilding to `d5a4d305a` (was `7c866291`). (`T-5214` done in `shonei-server` uncommitted/undeployed; `trainworld_savecheck.go` needs `twSaveLevel = 70` + `LTE1` at next deploy.)
diary notes/handoff-log.md. Her time UTC-5. Core cap 14. Agent floor 3 (`MIN_AGENTS = 3`, lowered 12-03 afternoon). `reserve_cores.ps1` + `watch.py` + `serve.py` active; Windows watchdog **ENABLED** (`T-5308`). `C:` free 99.2 GB (`check_resources.py` ran `2026-12-03 21:20 UTC`). Tallinn repro at `artifacts/trainworld/tallinn-repro.save`.

## Next
1. **CRITICAL — Anita's standing calls from 12-03 afternoon (preserve verbatim!):**
   - **Model switch (16:40):** Running low on Gemini quota — default to **Claude Opus (`claude_agent.py --account 2`)** for most workload, and **Neon-audit (`gemini_audit.py`) any Claude code work** before landing!
   - **Plain-English pathfinding report FIRST (`T-5410`, Opus running now):** Anita hit 6 basic failures on `8800` (`tallinn-repro.save` red Line 4 huge loop; wide double >10 m refusing island station `anita-wide-double-station.jpg`; exact add-1-stop adding multiple stops; adding 1 stop breaking a line; Line 16 refusing stop after deleting/re-adding crossover `anita-line16-no-crossover.jpg`; pink line running with 0 crossovers `anita-pink-no-crossovers.jpg`). **Deliver `trainworld/research/train-pathfinding-explained.md` to Anita as soon as Opus finishes, and HOLD starting new band-aid track patches until she reads it and agrees on simplifying the core pathfinding/crossover model!**
   - **Red Line 4 (`tallinn-repro.save`) already diagnosed in WASM:** `is_crossover_host` (`crossovers.rs:437-446`) only matches single-piece hosts (blind to Anita's 2/3/5-piece split crossovers `e=338/392/396` 117-126 m from Bastioni käigud), `turnback_needs_from` (`crossovers.rs:2048`) skips node termini when `e_in != e_out`, and stubs stay one-way with `turn_end=false`. Neither `T-5348`, `T-5357`, nor `T-5407` fixes this yet!
   - **Claude playtesting RETIRED (`T-5153` closed):** Anita retired `T-5153` — do NOT start new scripted playtest sweeps. Verify future track changes against messy real networks (`tallinn-repro.save` + destructive delete/re-add sequences).
   - **Automated 2,000-line gate (`T-5411`, Opus running now):** `crossovers.rs` is 5,271 lines (`route.rs` 2,930). `T-5411` adds an automated landing gate in `agent-tree.mjs` signaling to simplify/refactor (not just split) when a non-test source file grows past 2,000 lines. **Run Neon audit (`gemini_audit.py`) on `T-5411` before landing!**
   - **Track rule precedence (`notes/track-rule-precedence.md`):** Approved by Anita (`DECISIONS.md` 12-03); keep front and center, change only cautiously with her approval.
2. **Adopt 3 active workers + 1 finished worker + 1 running check (once `task-897` `T-5409` WASM clears):**
   - `pathfinding-explained-report` (`T-5410`, Opus `--account 2`, read-only report -> `trainworld/research/train-pathfinding-explained.md`; present directly to Anita when done!).
   - `source-line-limit-check` (`T-5411`, Opus `--account 2`, `agent-tree.mjs` 2,000-line gate -> Neon-audit via `gemini_audit.py` before landing!).
   - `turnback-cost-ranking-resolve` (`T-5357`, Neon — 1-file `crossover_tests.rs` rebase resolve; ask/confirm with Anita whether to land `T-5357` and `T-5407` now or hold until after `T-5410` report).
   - Finished report `r-86db6908`: `exact-stop-recovery-ux` (`T-5407`, Neon, `1525/0` pass + live Tallinn B1 verified; adds string `lineInspector.brokenNoRoute`: `"No route between these stops"` — awaiting Anita's word on landing vs holding; also `r-73fd92c4` `T-5409` landed in `98d1f9d7b`, add optional changelog item & mark read once `task-897` exits).
   - Running check: `settings-matrix.mjs` (`task-890`, >19 min — inspect result when done).
   - Commit main-tree bookkeeping once `task-897` clears: `trainworld/DECISIONS.md`, `trainworld/docs/orchestrator.md`, `trainworld/TASKS.md`, `trainworld/ARCHIVE.md`, `trainworld/notes/handoff.md`.
3. **Queued after pathfinding redesign/fixes (NO publish/deploy until Anita says go):**
   - `T-5211` Pass 2b (quick final i18n check after new strings land; Pass 2a `7843979fd` is clean `3639/3639`), `T-5270` (`perf_bench`/`edit_bench`/FPS on `bench_hold.ps1` once code freezes), `smoke.mjs`, v0.5 changelog Neon pass, 0.4.7.2 hotfix prep (`notes/T-5217.md`), `shonei-server` `twSaveLevel = 70` + `LTE1`.
   - Post-0.5 / filed: `T-5382` (`{after:0.5 publish}`), `T-5402` [P3] (OpenFreeMap tile/style load), `T-5405` [P4] (Friday-Saturday weekends). Also `T-5266` removed from `Up next` per Anita.
4. **Saves, strings & asks:** Master `LEVEL = 70` (`LTE1`; Anita notified on `7c866291`). Open asks: `0` (M4 exact-stops toggle crossover cost asked in chat; `T-5407` new string `"No route between these stops"` pending landing). Open repeats awaiting Anita's 8800 nod: `T-5126`, `T-5127`, `T-5203`, `T-5265`, `T-5278`, `T-5348`, `T-5349`, `T-5401`.

## Only a person knows
- Undoing a redrawn country: `notes/T-4364.md` (`restore.py T4364<cc> pre`). Keep Spain backup `pre-T4659/20261130-032912`.
- Uncommitted, not ours (11-23 checks reorganisation): SPEC.md "What is covered", docs/code-tour.md, docs/interface.md, checks/old moves, checks/INDEX.md, tools/checks_index.py: patch dance when landing over them.
- Uncommitted on purpose: TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, changelog/roadmap.json, maps .claude/settings.json, notes/T-3397.md, tools/ops/archive_bad_saves.py, notes/T-4214.md stage A section, app/src/game/{market-rows,registry,zone-aliases,zone-names}.json (world_run/register), pipeline/{world_plan,borders}.json.
- Trees kept: `_seed`, `busmerge-subzones` (`T-3993`, parked), `checks-slim-s2` (`T-3457`, parked). Hook edits land by hand in the main tree.

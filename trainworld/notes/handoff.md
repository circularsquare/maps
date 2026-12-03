# Orchestrator handoff, trainworld

Orchestrator: session de4f2dd3-4384-436d-a873-ab8d603be5a5, name gemini-orch, started 2026-12-03 21:47 UTC
Updated: 2026-12-03 23:22 UTC. Master at `24e42c2e2` (`LEVEL 70` `LTE1`; landed `T-5407`, `T-5413`, `T-5410`, `T-1864`, `T-5411`, `T-5412`); `8800` rebuilding to master (was `d5a4d305`). (`T-5214` done in `shonei-server` uncommitted/undeployed; `trainworld_savecheck.go` needs `twSaveLevel = 70` + `LTE1` at next deploy.)
diary notes/handoff-log.md. Her time UTC-5. Current knobs (floor, scope, model split): `docs/orchestrator.md` "Current settings". `reserve_cores.ps1` + `watch.py` + `serve.py` active; Windows watchdog **ENABLED** (`T-5308`). `C:` free 99.2 GB (`check_resources.py` ran `2026-12-03 21:20 UTC`). Tallinn repro at `artifacts/trainworld/tallinn-repro.save`.

## Next
1. **CRITICAL — Anita's standing calls from 12-03 afternoon (preserve verbatim!):**
   - **Strict v0.5 scope (17:14):** ONLY work on **track rework and exact stops** before v0.5. Do NOT start side items she mentions (`T-5402`, `T-2498`, `T-5257`, `T-4153` parked/unlanded; `Up next` cleared to v0.5 track work only).
   - **Model switch (16:40):** Default to **Claude Opus (`claude_agent.py --account 2`)** for most work, and **Neon-audit (`gemini_audit.py`, added to `_ORCH_ALLOW_RE` per Anita) any Claude code work** before landing.
   - **Pathfinding redesign (`T-5410` approved 17:29–17:30, recorded in `DECISIONS.md`):** Follow Section 3 order (`T-5413` -> `T-5414` [2 stages: auto_crossovers test default, then `check_route_back` full cycle] -> `T-5415` [unified costed cycle search, drop fixed 600 s penalties, manual crossover auto-two-way stretch, split-track continuity] -> `T-5416` [sole internal exact-stop model] -> `T-5417` [re-derive & break report] -> `T-5418` [unified corridor rule + Option B terminus-stop reversal through adjacent crossovers, yielded to us for elegance]).
   - **Universal split-track invariant (17:29):** Continuous track must behave identically whether split into segments/nodes or one piece (stations, crossovers, turnbacks, routing).
   - **Claude playtesting RETIRED (`T-5153` closed); 2,000-line gate (`T-5411`) landed (`f1d834c37`); Track rule precedence (`notes/track-rule-precedence.md`) front and center.**
2. **Active / immediate:**
   - `auto-crossovers-test-default` (`T-5414` Stage 1, Opus): flipping `auto_crossovers` default on in Rust tests (`wasm.rs:373`), then Stage 2 (`check_route_back` full cycle).
   - `T-5407` (`cc8705cda`, `c364`, adds `"No route between these stops"`) and `T-5413` (`24e42c2e2`, wide-double island station up to 20 m) both landed & archived (`T-5357` closed as superseded by `T-5415`).
   - Proposed parallel v0.5 track agents awaiting Anita's go: `T-5415` upfront design & deletion plan (`notes/T-5415.md` + Neon design review) and real-save Tallinn track invariant check (`checks/`).
   - `trainworld/research/process-retrospective-2026-12-03.md` written & applied (`Current settings` in `docs/orchestrator.md`, floor `1` / `UPNEXT_MIN = 0`, 2-round fix/review cap, quality-first note in `CLAUDE.md`).
3. **Queued after pathfinding redesign/fixes (NO publish/deploy until Anita says go):**
   - `T-5211` Pass 2b (final i18n check after new strings land), `T-5270` (`perf_bench`/`edit_bench`/FPS on `bench_hold.ps1` once code freezes), `smoke.mjs`, `checks/lib.mjs` `buildLine` `constructAll`-after-`addLine` (caused `settings-matrix` `lines: 0`), v0.5 changelog Neon pass, 0.4.7.2 hotfix prep (`notes/T-5217.md`), `shonei-server` `twSaveLevel = 70` + `LTE1`.
   - Parked post-0.5 trees (unlanded, off master): `ofm-tile-style-cache` (`T-5402`), `diagram-water-cache` (`T-2498`), `mode-filtering-fixes` (`T-5257`), plus `busmerge-subzones` (`T-3993`), `checks-slim-s2` (`T-3457`).
4. **Saves, strings & asks:** Master `LEVEL = 70` (`LTE1`; Anita notified on `7c866291`). Open asks: `0`. Open repeats awaiting Anita's 8800 nod: `T-5126`, `T-5127`, `T-5203`, `T-5265`, `T-5278`, `T-5348`, `T-5349`, `T-5401`.

## Only a person knows
- Undoing a redrawn country: `notes/T-4364.md` (`restore.py T4364<cc> pre`). Keep Spain backup `pre-T4659/20261130-032912`.
- Uncommitted, not ours (11-23 checks reorganisation): SPEC.md "What is covered", docs/code-tour.md, docs/interface.md, checks/old moves, checks/INDEX.md, tools/checks_index.py: patch dance when landing over them.
- Uncommitted on purpose: TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, changelog/roadmap.json, maps .claude/settings.json, notes/T-3397.md, tools/ops/archive_bad_saves.py, notes/T-4214.md stage A section, app/src/game/{market-rows,registry,zone-aliases,zone-names}.json (world_run/register), pipeline/{world_plan,borders}.json.
- Trees kept: `_seed`, `busmerge-subzones` (`T-3993`, parked), `checks-slim-s2` (`T-3457`, parked). Hook edits land by hand in the main tree.

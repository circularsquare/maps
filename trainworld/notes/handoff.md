# Orchestrator handoff, trainworld

Orchestrator: session 15932fa4-b8ec-46a5-95fc-4be6c170fd1a, name gemini-orch, started 2026-12-03 17:36 UTC
Updated: 2026-12-03 21:04 UTC. Master at `12e78b5f5` (`LEVEL 70` `LTE1`; 17 commits landed this session: `T-5265` R2+R3, `T-5398`, `T-5349` S2, `T-5217`, `T-5401`, `T-5395`, `T-5393`, `T-5390`, `T-5400`, `T-5348`, `T-5404`, `T-5403`, `T-5394`, `T-5399`, `T-5406`, `T-5408`); `8800` at `ddd6bf94`, rebuilding to `12e78b5f5`+bookkeeping. (`T-5214` done in `shonei-server` uncommitted/undeployed; `trainworld_savecheck.go` needs `twSaveLevel = 70` + `LTE1` at next deploy.)
diary notes/handoff-log.md. Her time UTC-5. Core cap 14. Agent floor 4 (`MIN_AGENTS = 4`). `reserve_cores.ps1` + `watch.py` + `serve.py` active; Windows watchdog **ENABLED** (`T-5308` landed — leave enabled!). `C:` free ~79 GB. Tallinn repro at `artifacts/trainworld/tallinn-repro.save` (`trainsworld-helsinki-day-50.save`).

## Next
1. **Goal tonight (Anita 12-03):** Get **v0.5 beta ready tonight**, focusing on **track rework + exact stops + train pathfinding polish** (NO publish/deploy until Anita says go).
   - **Rule Precedence APPROVED (Anita 12-03 12:51):** Recorded in `DECISIONS.md`, `CLAUDE.md`, `docs/orchestrator.md` — keep `notes/track-rule-precedence.md` front and center for all track work and change it only cautiously with her approval.
   - **Opus IRL Playtest Round 2 DONE (`artifacts/trainworld/claude-play/t5153-irl-r2.md`):** Verified clean on `T-5401`/`T-5348`/`T-5350`/`T-5390`/`T-5398`/`T-5349` (Tallinn loop clean). Fixed B2 (`T-5408`) + M1 (`T-5265` R3); B1 (`T-5407`) + M2/M3/M5 (`T-5409`) running now; M4 (exact-stops toggle spending crossover cost immediately) asked to Anita in chat.
2. **Last 3 active track-rework workers (once these land, run Opus IRL Round 3 `T-5153`!):**
   - `turnback-cost-ranking` (`T-5357`, Neon `--timeout 120`, `--invariant` — unify `crossovers.rs` turnback ranking via Fable's `turn_candidates` so shorter existing crossovers beat new far-side ones).
   - `exact-stop-recovery-ux` (`T-5407`, Neon `--timeout 120`, `--invariant` — Playtest B1 on `tallinn-repro.save` Line 4: wrong `Track is gone` alert, broken exact-line recovery, Ctrl+Z during Edit stops, banner stop count).
   - `delete-warning-and-hover-polish` (`T-5409`, Neon `--timeout 120`, `--invariant` — Playtest M2/M3/M5: crossover delete pre-warning, plain-track hover wording, lingering red stop ring).
3. **Queued after those 3 land (NO publish/deploy until Anita says go):**
   - **Opus IRL Playtest Round 3 (`T-5153`, `claude_play.py --account 2`):** verify B1 (`T-5407`), B2 (`T-5408`), M1 (`T-5265` R3), M2/M3/M5 (`T-5409`), and `T-5357` on rebuilt `8800`.
   - **Release prep once code freezes:** `T-5211` Pass 2 (all 16 locales + `stationDraw.*` + remove unused `schedule.waitingDemand`), `T-5270` (`convert_legacy_saves.mjs` + `perf_bench`/`edit_bench`/FPS on `bench_hold.ps1`), `smoke.mjs`, `settings-matrix.mjs`, `check_resources.py`, v0.5 changelog Neon pass (`T-5213`/`T-5217`), 0.4.7.2 hotfix prep (`notes/T-5217.md`), `shonei-server` `twSaveLevel = 70` + `LTE1`.
   - **Post-0.5 / filed:** `T-5382` (aggressive distant memory shedding, `{after:0.5 publish}`), `T-5402` [P3] (reduce OpenFreeMap tile/style load), `T-5405` [P4] (Friday-Saturday weekend schedules).
4. **Saves, strings & asks:** Master `LEVEL = 70` (`LTE1`; warn Anita on `8800` rebuild + copy/paste 4-track split mid-taper test tip). Open asks: `0` (M4 exact-stops crossover cost asked in chat). Open repeats awaiting Anita's 8800 nod: `T-5126`, `T-5127`, `T-5203`, `T-5265`, `T-5278`, `T-5348`, `T-5349`, `T-5401`.

## Only a person knows
- Undoing a redrawn country: `notes/T-4364.md` (`restore.py T4364<cc> pre`). Keep Spain backup `pre-T4659/20261130-032912`.
- Uncommitted, not ours (11-23 checks reorganisation): SPEC.md "What is covered", docs/code-tour.md, docs/interface.md, checks/old moves, checks/INDEX.md, tools/checks_index.py: patch dance when landing over them.
- Uncommitted on purpose: TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, changelog/roadmap.json, maps .claude/settings.json, notes/T-3397.md, tools/ops/archive_bad_saves.py, notes/T-4214.md stage A section, app/src/game/{market-rows,registry,zone-aliases,zone-names}.json (world_run/register), pipeline/{world_plan,borders}.json.
- Trees kept: `_seed`, `busmerge-subzones` (`T-3993`, parked), `checks-slim-s2` (`T-3457`, parked). Hook edits land by hand in the main tree.

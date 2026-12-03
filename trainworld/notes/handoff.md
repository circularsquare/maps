# Orchestrator handoff, trainworld

Orchestrator: session 15932fa4-b8ec-46a5-95fc-4be6c170fd1a, name gemini-orch, started 2026-12-03 17:36 UTC
Updated: 2026-12-03 17:46 UTC. Master at `1178c872b` (`LEVEL 69` `LXS2`; landed `T-5265` R2 `dba714133`, `T-5398` `1178c872b`); `8800` rebuilding from `37e5638d`. (`T-5214` done in `shonei-server` uncommitted/undeployed.)
diary notes/handoff-log.md. Her time UTC-5. Core cap 14. Agent floor 4 (`MIN_AGENTS = 4`). `reserve_cores.ps1` + `watch.py` + `serve.py` active; Windows watchdog **ENABLED** (`T-5308` landed — leave enabled!). `C:` free ~79 GB. Tallinn repro copied to `artifacts/trainworld/tallinn-repro.save` (`trainsworld-helsinki-day-50.save`).

## Next
1. **Goal tonight (Anita 12-03 11:47, heading out for a few hours):** Get **v0.5 beta ready tonight**, focusing 100% on **track rework + exact stops + train pathfinding polish** (NO publish/deploy until Anita says go; no side tasks!).
   - **Rule Precedence (Fable consult DONE):** Read `trainworld/notes/track-rule-precedence.md`! Strict order: `1. explicit player act > 2. existing rails/routes staying put > 3. cheapest automatic choice > 4. looks`. Feed Fable's exact findings into upcoming briefs (`T-5400`, `T-5399`, `T-5394`, `T-5357`, and any follow-ups on `T-5401`/`T-5349`/`T-5348`).
   - **Gemini server choppiness (Anita 12-03 12:11):** Keep **track rework & exact stops / station order on Neon** (`--timeout 120` so drops don't cut runs off); use **Opus** (`claude_agent.py --account 2`, locked down via `T-5362`/`T-5387`) for map visuals/UI/audits/playtests.
2. **Immediate landings & rebuild 8800:**
   - **Landed:** `line-mode-track-thickness` (`T-5265` R2, `--left T-5265` awaiting Anita 8800 nod), `medium-zoom-loop-ribbons` (`T-5398`, `c351`); rebuilding `8800`.
   - **Landing next:** `beta-save-delete-isolation` (`T-5217` — `agent_cargo.py test --demand` running; `--left T-5217` for 0.4.7.2 hotfix).
   - **6 active workers:**
     - `nearby-xo-turnback-fix` (`T-5348`, Neon — fixing 2 failing regression tests in `crossover_tests.rs:3127` & `exact_tests.rs:1704`)
     - `exact-stops-and-delete-ux` (`T-5390`, Neon — 2-stop exact ordering, delete line warning, hover tag overlap)
     - `save-roundtrip-invariants` (`T-5395`, Neon — Opus Audit B `LEVEL 69` save invariants; run Opus saves review `claude_audit.py --tree save-roundtrip-invariants --account 2` before landing!)
     - `immutable-existing-rails` (`T-5401`, Neon `--timeout 120`, `--invariant` — never move existing rails + standing test suite)
     - `line-continuity-stage2` (`T-5349` S2, Neon `--timeout 120`, `--invariant` — crossover singles + mid-station gaps + geometric continuity check)
     - `exact-stop-side-and-loop` (`T-5393`, Neon `--timeout 120`, `--invariant` — Opus Audit A #1/#2/#3/#5)
3. **Queued P1 track-rework / exact-stops (`Up next` order — all use `--invariant` + Fable's `notes/track-rule-precedence.md`!):**
   - **`T-5400`** (Neon `--timeout 120`, after `T-5401`): keep track drawing anchored on clicked loose end (`route_shift_of` all-or-nothing collapse + open-ground `-shift` displacement; root cause already verified!).
   - **`T-5399`** (Neon `--timeout 120`, after `T-5401`): align track spacing taper when connecting spread double to spread double (`t5399-spread-to-spread-double.png`).
   - **`T-5394`** (Neon `--timeout 120`, after `T-5348`/`T-5393`): plan exact-mode crossovers per run from `exact_stops` matching `build_pending_line` (Audit A #4).
   - **`T-5357`** (Neon `--timeout 120`, after `T-5348`): unify `crossovers.rs` turnback ranking via Fable's single cost-ranked `turn_candidates` so existing shorter crossovers beat new far-side crossovers.
4. **Playtest Round 2 & v0.5 beta release prep (NO publish/deploy until Anita says go):**
   - **Claude Opus IRL Playtesting Round 2 (`T-5153`, `claude_play.py --account 2`, now locked down via `T-5387`!):** run on rebuilt `8800` once `T-5348`, `T-5401`, `T-5349` S2, `T-5393`, `T-5265`, `T-5398` land.
   - **Release prep:** `T-5211` Pass 2 (all 16 locales + `stationDraw.*` cleanup), `T-5270` (`convert_legacy_saves.mjs` + `perf_bench`/`edit_bench`/FPS on `bench_hold.ps1` once code freezes), `smoke.mjs`, `settings-matrix.mjs`, `check_resources.py`, v0.5 changelog Neon pass (`T-5213`/`T-5217`), and 0.4.7.2 hotfix prep (`notes/T-5217.md` L21-55).
   - **Post-0.5 high priority (`{after:0.5 publish}`):** `T-5382` (aggressive distant-from-focus memory shedding; `DECISIONS.md` 12-03).
5. **Saves, strings & asks:** Master `LEVEL = 69` (`LXS2`). Open asks: `0`. Two tiny Fable confirmations relayed to Anita in chat (Area 1 exceptions: station spread/move/delete; Area 2: Terminal always builds scissors). Open repeats awaiting Anita's 8800 nod: `T-5126`, `T-5127`, `T-5203`, `T-5265`, `T-5278`, `T-5348`, `T-5349`, `T-5401`. Also note `SessionStart` hook quirk: `SessionStart` injected `...57b42d8b29cd` while Antigravity's real `conversationId` in `PreToolUse`/artifacts was `4aee38c7-9776-413e-9945-57e377d0ad11` — always claim the `Conversation ID` from `<user_information>`!

## Only a person knows
- Undoing a redrawn country: `notes/T-4364.md` (`restore.py T4364<cc> pre`). Keep Spain backup `pre-T4659/20261130-032912`.
- Uncommitted, not ours (11-23 checks reorganisation): SPEC.md "What is covered", docs/code-tour.md, docs/interface.md, checks/old moves, checks/INDEX.md, tools/checks_index.py: patch dance when landing over them.
- Uncommitted on purpose: TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, changelog/roadmap.json, maps .claude/settings.json, notes/T-3397.md, tools/ops/archive_bad_saves.py, notes/T-4214.md stage A section, app/src/game/{market-rows,registry,zone-aliases,zone-names}.json (world_run/register), pipeline/{world_plan,borders}.json.
- Trees kept: `_seed`, `busmerge-subzones` (`T-3993`, parked), `checks-slim-s2` (`T-3457`, parked). Hook edits land by hand in the main tree.

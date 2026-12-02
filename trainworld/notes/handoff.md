# Orchestrator handoff, trainworld

Orchestrator: session 9ba7935d-00a8-4d4e-acaf-bd53a5f3ad9f, name gemini-orch, started 2026-12-02 21:43 UTC
Updated: 2026-12-02 21:57 UTC. Master at `dc463c3de` (`T-5259`, `LEVEL 68` `LPF2`); `8800` at `cf54b9c8c`. (`T-5214` done in `shonei-server` uncommitted/undeployed.)
diary notes/handoff-log.md. Her time UTC-5. Core cap 14. Agent floor 4 (`MIN_AGENTS = 4`). `reserve_cores.ps1` + `serve.py` active; `watch.py` in `35484cdc` (exits once you claim `handoff.md`).

## Next
1. **In-flight & ready to inspect**:
   - Wait for `task-1079` (WASM rebuild `pid 31324` + cleanup for `T-5237`, `T-5246`, `T-5227`, `T-5230`) & `task-1102` (`T-5259` platforms wording) to finish -> run one clean master `agent_cargo.py test` check (the 4-tree batch used `--skip-checks` due to stale pre-`T-5229` stamps) -> rebuild `8800`.
   - `outer-single-platform` (`T-5254`, Neon) just finished (`exit 0`) -> inspect report (`reports.py list`) & land once `task-1079`/`task-1102` clear.
   - Adopt 3 running workers: `fulton-terminal-pooling` (`T-5228` Opus), `legacy-redraw-once` (`T-5258` Hydrogen), `flat-junction-marks-placing-fix` (`T-5245` Hydrogen).
   - **Exact-stops refactor (`T-5244` / `T-5263`)**: Carbon second-opinion review of Fable's review (`artifacts/trainworld/claude-reviews/fable-exact-stops-review.md`) is running (`task-1134` -> `artifacts/trainworld/gemini/carbon-exact-stops-review.md`). **Hold** `notes/brief-exact-stops-stage1.md` until Carbon finishes; share Carbon's findings with Anita, then start the agreed stages (including explicit per-run stop list in save).
   - Launch `T-5223` (`notes/brief-schedule-sound-alerts-opus.md` on `.tw-trees/schedule-sound-alerts`, Opus finish pass — feature done, only synthetic `packed` test in `gap_pass_tests.rs:417-434` left).
2. **Queued P1 playtest / track rework** (Neon for track rework; Hydrogen for easy UI/wording; Opus for reviews/playtests/non-track UI):
   - Track & station rework: `T-5253` (station placement ghost unification — rectangles + faint gray platforms, no flip), `T-5255` (red failure ghost matches selected shape/track), `T-5260` (manual crossover right next to station), `T-5261` (single-segment tail-track merge + never teleport placed blueprints), `T-5262` (systematic line jump detector/fix), `T-5249` (allow removing platform with stopping lines), `T-5232` (3-track beside/over 2-track), `T-5235` (zoomed-out crossover line breaks), `T-5238` (sweep3 UI polish), `T-5240` (track-rework check), `T-5234` (`{after:T-5223}`).
   - Design note first for Anita: `T-5166` [P2] (joined facing side-platforms -> trapezoidal island platform + 0-min cross-platform transfer, included in 0.5).
   - Bookkeeping & cleanup: commit main-tree bookkeeping (`TASKS.md`, `DECISIONS.md`, `ARCHIVE.md`, `changelog/next.json`, `.agents/hooks/orchestrator_agy.py`, `notes/`); cleanup `.tw-trees/checks-slim-s2` (`T-3457` `r-e6e97f27`), `docs/track-and-service.md` `T-5121` S4 note, `T-5170.md` r2, `notes/track-rework-status-report.md`.
3. **0.5 Opt-in Beta (`T-5213`, NO publish/deploy until Anita says go)**:
   - `T-5214` (`shonei-server` DONE uncommitted), `T-5215` + `T-5243` (app LANDED), `T-5216` (deploy script LANDED).
   - `T-5217` (`0.4.7.2` opt-in banner, `notes/brief-beta-opt-in-banner.md`): ready to run locally — **NO publish/deploy**.
4. **Model routing & Antigravity ops (`DECISIONS.md` 12-02)**:
   - **Neon** (`gemini-4-neon-medium`) for most remaining track rework; **Hydrogen** (`gemini-4-hydrogen-medium`) for easy well-scoped tasks; **Opus** (`claude_agent.py` / `claude_audit.py` / `claude_play.py`, ALWAYS `--account 2`) for adversarial reviews, occasional MCP playtests, and non-track UI/design. Never `--effort low` with `-medium` Gemini models.
   - Always pass `--brief <path>` (no inline punctuation) to `claude_*`/`gemini_audit.py`; never `; | & < > \` $(` in unsandboxed commands; never invoke `.tw-trees/<tree>/.../agent_cargo.py` directly from orchestrator; `agent-tree.mjs finish` needs `BypassSandbox: true`; batch `sim/` trees into ONE `--and` finish round.
   - Start `watch.py --session <id>`. Target 2.5–5 h/session (~500k tokens -> `next_gemini_orch.py trainworld`).
5. **Saves, strings & asks**: Master `LEVEL = 68` (`LPF2`). Open asks: `0`. Share new strings with Anita (`T-5259` platforms wording once landed, `T-5237` refusal tags, `T-5224` timetable Hide/Show all). Open repeats on `8800`: `T-5126`, `T-5127`, `T-5203`, `T-5244` (repeat of `T-5199`, in `notes/repeats.md`).
6. **Held / post-track-rework (v0.5 feature freeze)**:
   - Post-track-rework: `T-5153` sweep, `T-5211` full text/translation sweep, `bench_hold.ps1`, `smoke.mjs`, `settings-matrix.mjs`.
   - Post-0.5 P3: `T-5212` (CJK fonts), `T-5218` (cross-border fare proration). Staged rebuilds: `t3375-ua-plan` + `t3375-kyi` (`STOP` present); keep Spain backup `pre-T4659/20261130-032912`.

## Her words (12-02)
- 12-02 20:24–21:38 UTC: Exact-stops: approved Fable plan + explicit per-run stop list in save + Carbon reviews Fable first; never auto-add/auto-remove stops; platform visited at most once per route unless added via "Add a stop after"; stop removal always works (investigate why it thought no route existed). Keep **Neon** on most track rework, Opus for reviews/playtesting. Auto-flyover only 2-from-2 (outer-pair parting off by default). Show `X`/`Y` junctions while placing track or on active lines. Hide "Choose modes" gear for v0.5. Allow removing platform with stopping lines. Station ghosts: plain rectangles + faint gray platforms, no flicker, red failure ghost matches selected shape/track, outer 1-platform needs no spreading. 0-min cross-platform island transfer + `T-5166` joined facing side-platforms -> trapezoidal island in 0.5 (design note first). Manual crossover always fits right next to station; never redraw/teleport placed blueprints when drawing new track; "platforms" instead of "tracks" in station bar; legacy redraw offered once per save.
- 12-02 18:14 UTC: Big playtest batch (`notes/playtest-2026-12-02-pm.md`). Placed tracks (built or blueprint) never move when adding/deleting track; only station platform auto-spacing moves tracks.
- 12-02 16:31–16:48 UTC: Ship 0.5 as opt-in beta at `/trainsworld/beta/` (**no deploy/publish until she says ready**).

## Only a person knows
- Undoing a redrawn country: `notes/T-4364.md` (`restore.py T4364<cc> pre`).
- Uncommitted, not ours (11-23 checks reorganisation): SPEC.md "What is covered", docs/code-tour.md, docs/interface.md, checks/old moves, checks/INDEX.md, tools/checks_index.py: patch dance when landing over them.
- Uncommitted on purpose: TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, changelog/roadmap.json, maps .claude/settings.json, notes/T-3397.md, tools/ops/archive_bad_saves.py, notes/T-4214.md stage A section, app/src/game/{market-rows,registry,zone-aliases,zone-names}.json (world_run/register), pipeline/{world_plan,borders}.json.
- Trees kept: `_seed`, `busmerge-subzones` (`T-3993`, parked). Hook file edits (`.claude/hooks`, `.agents/hooks`) land by hand in the main tree.

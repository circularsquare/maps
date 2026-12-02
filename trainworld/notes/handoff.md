# Orchestrator handoff, trainworld

Orchestrator: wound down cleanly for Anita's PC restart 2026-12-02 14:36 UTC (was session d53ed1c4-dce1-4ab0-8698-2208866ed946, gemini-orch; ZERO running agents, ZERO mid-flight landings, watch.py & reserve_cores.ps1 stopped — ready for takeover after reboot)
Updated: 2026-12-02 14:36 UTC. Master at `127b9f8e5` (`LEVEL 68` `LPF2`; landed 14 commits this session: `T-5121` S3+S4, `T-5105`, `T-5063`, `T-4910`, `T-4039`, `T-5173`, `T-5108`, `T-5184`, `T-5185`, `T-5189`+`T-5190`, `T-5192`, `T-5191`, `T-5153` Gemini Sweep 2 notes). `8800` rebuilt & current at `127b9f8e5`!
diary notes/handoff-log.md. Her time UTC-5. Core cap 14. Agent floor 3 (`MIN_AGENTS = 3`, her 12-01). `T-5180` landed. **HOLD `reserve_cores.ps1` OFF** after restart (Anita 12-02 14:33Z wants to test whether system feels snappier without core pinning; ask if she also wants `win_pin.py`/`cores.mjs` disabled).

## Next
1. **Post-reboot immediate actions**:
   - **Check `agy` model list first!** Around `08:40 UTC` `agy` began rejecting `--model "gemini-4-neon-medium"` (`invalid model selection`), which caused `T-5194`/`T-5195` to exit immediately and `T-5005-fix`/`T-5193` to hit error loops until 90m timeout. Pick a valid `agy` model (or update `gemini_agent.py` default) before spawning Gemini workers.
   - **Resume 2 preserved worktrees (0 running on board now)**:
     - `.tw-trees/shares-on-drop-twins` (`T-5005`): WIP commit `1eaa00569` (full Stage 6 work) + 7 uncommitted fix edits for Opus saves review `FAIL` (`artifacts/trainworld/claude-reviews/shares-on-drop-twins.md`: `LTW1` twin conversion rejected `LPF2` picks at `decode.rs:1107`). Last errors before `agy` model failure: `E0599` (no `clone` on `Network` in test) and 15 stale locale keys in `i18n.mjs`. Resume on this tree -> pass `agent_cargo.py test` + `i18n.mjs` -> re-run Opus saves review (`--account 2`) -> `git rm twin.rs wasm/twin.rs` -> add Option C `DECISIONS.md` entry -> land & close `T-5005` + `T-4986`.
     - `.tw-trees/oneway-branch-msg` (`T-5193`): 9 edited files; `agent_cargo.py test` (`tw-sim-tested=True`) and `agent_cargo.py wasm` ALREADY PASSED; stalled mid-browser probe (`check_t5193.js`). Resume on this tree to finish NYC probe + `tsc`, then land.
   - **Next queue** (`Up next`: `T-5194`, `T-5195`, `T-4830`, `T-5196`, `T-3457`, `T-4042`, `T-3375`, `T-3033`):
     - Start **`T-5194`** [P1] (`T-5185` multi-track end rejoin attaches both legs to same slot; brief ready at `notes/brief-slot-rejoin-join-slot.md`) and **`T-5195`** [P2] (`Pick platforms` hover promises unreachable add; brief ready at `notes/brief-pick-hover-reachability.md`), then `T-5196` [P3] and `T-4830` [P1] (once `T-5005` lands).
     - Orchestrator cleanup still waiting: `.tw-trees/checks-slim-s2` (`T-3457` `r-e6e97f27`), `docs/track-and-service.md` short `T-5121` S4 note, `T-5170.md` r2 (`decode.rs:986` nit + NYC `edit_bench`), `shonei-server/trainworld_savecheck.go` (`LEVEL 66/67/68`: `LTW2`, `LSS1`, `LPF2`), refresh `notes/track-rework-status-report.md`.
2. **Fable Architecture Roadmap (approved 12-01 by Anita; all 5 calls in `DECISIONS.md`)**:
   - **Geometry (`track-rework-geometry-arch.md`)**: `T-5168`, `T-5171`, `T-5172`, `T-5185` DONE -> follow-up `T-5194` queued.
   - **Spread / Crossovers / Removal (`track-rework-spread-crossovers-arch.md`)**: `T-5169`, `T-5164`, `T-5170`, `T-5173`, `T-5121` S3+S4 DONE.
   - **Line shares (`T-4986`) & flat platforms (`T-5041`)**: `T-5003`, `T-5004` DONE -> `T-5005` tree ready to resume; `T-5041`, `T-5062`, `T-5063`, `T-5184`, `T-5191` DONE; `T-5153` Claude + Gemini Sweep 2 done (`T-5189..T-5192` landed); then `T-4830` closure audit.
3. **Queued / held (v0.5 feature freeze active)**:
   - Once track rework settles: `bench_hold.ps1` `perf_bench` + `edit_bench` (includes `T-3373`, `T-4151`, `T-4442`, `T-4463`, `Cores: Auto`), `smoke.mjs`, `settings-matrix.mjs`.
   - Parked: `busmerge-subzones` (`T-3993`, `sim/target` cleared), `shonei-server` `T-4332` (waits Anita OK for deploy + `LEVEL`), `.tw-trees/_seed/target` trim (>10 GB, refresh once >60 GB free).
4. **Antigravity rules & ops notes**:
   - Target 2.5–5 h/session (cycle ~500k via `next_gemini_orch.py trainworld`); delegate edits to workers; use `research` (`flash`, NOT `flash_lite`) for triage.
   - **Messaging Anita**: plain English to `twboard` via `tell.py send`. NEVER run `restart_serve.py`; after reboot start `venv\Scripts\python.exe serve.py` (`IsDaemon: true, BypassSandbox: true`) so `8800` is up, plus `watch.py --session <id>`. Keep `reserve_cores.ps1` OFF until Anita says otherwise. `--account 2` ALWAYS for `claude_audit.py` / `claude_play.py`; no `; | & < > \` $(` in unsandboxed commands.
5. **Saves, strings & asks**: Master at `LEVEL = 68` (`T-4910` `LPF2`). Open ask: `T-5186` (`{waits:Anita}`, default 4-track `W,W,E,E` vs `W,E,W,E` + 2-track `Island` on 4 tracks). New strings awaiting Anita text ack: prior 12-01 list + `T-3413`, `T-5158`, `T-5174`, `T-5054` (8 keys, `c254`), `T-5182` (`c255`), `T-5140` (`c259`), `T-5164` (`c258`), `T-5055` (`c262`), `T-4897` (`c266`), `T-5185` (`tools.oppositeWay`, `c272`), `T-5189`/`T-5190` (`stopMarkers.platformMove`, `c273`). Merged `T-5121` changelog (`reword c210`, `hide c271`). Open repeats on `8800`: `T-5126`, `T-5127` (verify on `8800` at `127b9f8e5`).
6. **Rebuild queue**: `t3375-ua-plan` + `t3375-kyi` staged (`STOP` file present); waiting on Anita: Bangladesh `fed -> com`, Russia `t3033-ru-*`, `T-5059` 5 dry-runs + 5 calls. Keep Spain backup `pre-T4659/20261130-032912`.

## Her words
- 12-02 ~00:00–00:47 UTC: Surrendered PC overnight (~14h) to push track rework hard; playtesting tomorrow morning. Approved `T-5180` (trim redundant Rust `--features demand`/WASM builds — LANDED `fcff2d7f7`). Approved skipping manual "Always hold locals here" toggle (`DECISIONS.md`). Keeping `cores.py cap = 14`. OK to run `rebuildq.py` if track rework runs light. Wants full load-time + memory benchmarks across real saves once track rework finishes. Liked passive 2-day model-routing tracking (`notes/model-routing-stats-2026-12-01.md`) and excited local MCP playtesting is live.
- 12-01 ~20:42–23:05 UTC: **v0.5 feature freeze** — track rework, testing, and explicit 0.5 asks only (`DECISIONS.md`). `MIN_AGENTS = 3`. All 5 Fable calls approved: stations are ONLY things that spread tracks; S-curves are just track (branches/crossovers anywhere via true rail pos + min-radius); Delete `Ctrl` = one track only (`Shift` stays no-confirm); platform track removal keeps 4 m stub; store station spreads in v0.5 saves.
- 11-29 ~22:10–22:35 UTC: single track is the only real unit (`notes/track-single-unit.md`); all track config goes in 0.5.

## Only a person knows
- Undoing a redrawn country: `notes/T-4364.md` (`restore.py T4364<cc> pre`).
- Uncommitted, not ours (11-23 checks reorganisation): SPEC.md "What is covered", docs/code-tour.md, docs/interface.md, checks/old moves, checks/INDEX.md, tools/checks_index.py: patch dance when landing over them.
- Uncommitted on purpose: TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, changelog/roadmap.json, maps .claude/settings.json, notes/T-3397.md, tools/ops/archive_bad_saves.py, notes/T-4214.md stage A section, app/src/game/{market-rows,registry,zone-aliases,zone-names}.json (world_run/register), pipeline/{world_plan,borders}.json.
- Trees kept: `_seed`. Hook file edits (`.claude/hooks`, `.agents/hooks`) land by hand in the main tree.

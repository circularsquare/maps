# Orchestrator handoff, trainworld

Orchestrator: session fbd52169-207d-4ddf-a9d6-83d740b7b9b7, name gemini-orch
Previous: session fbd52169-207d-4ddf-a9d6-83d740b7b9b7, name gemini-orch
Updated: 2026-12-07 01:33 UTC (20:33 local). **Ready for Claude Opus `/takeover trainworld`** (Anita 12-06 20:32: switching back to Opus orchestrator). Master at `bf36849a7` (`landing.lock` free; **1 mid-flight WASM rebuild/tree cleanup** `task-653` for `T-5540` `bf36849a7` — hold off on `8800` rebuild / `sim/` landings until `Previous:` clears or `task-653` pid 21612 finishes!); `8800` at `512ca4db` (HTTP 200; 13 commits behind master — swap `8800` once `T-5540` WASM finishes using `--live --broken-packs` if `rebuildq` still owns `data/packs`). Diary: `notes/handoff-log.md`. Current knobs: `docs/orchestrator.md` "Current settings" (Opus default for coding; Neon only for blocking tasks, player text/changelog, Claude reviews). Watchdog **ENABLED** (`T-5308`).

## Immediate first steps for incoming Claude Opus orchestrator
1. **Claim board & check mid-flight `task-653`:** Run `/takeover trainworld` normally (claims `Orchestrator:`, updates `tasks.py set --orchestrator`, starts `board/watch.py` — outgoing `watch.py` stops automatically). Outgoing Antigravity tab `fbd52169` stays open until `task-653` (`T-5540` WASM rebuild + worktree removal + `T-5540` archive), `task-673` (`t5544-keep-rails-stationary`), and `track-core-lane-fable.md` finish; outgoing Gemini will clear `Previous:` once `task-653` finishes.
2. **Swap `8800` to `bf36849a7` (or newer) once `task-653` finishes:** Gives Anita `T-5536` (headway `end_wait`), `T-5540` (`I0` stub-turn fix), `T-5541` (no double-click 5 m alert), `T-5542` (All/One track toggle + Ctrl/Shift single-track select), and `T-4451` Cut TS-3 (`newLines` fast-patch). Note `snap8800.py bf36849a7` without flags failed with 82 pack mismatches while `rebuildq` owns `data/packs` — pass a matching freeze or `--live --broken-packs`.
3. **Adopt running Opus worker `t5544-keep-rails-stationary` (`T-5544`, started 20:30 local, tree `t5544-keep-rails-stationary`):**
   - Implementing Fable's `PASS` blueprint (`artifacts/trainworld/claude-reviews/t5544-fable-plan.md`): preserve `TrackRec::off` & `TrackEase` across all 4 Rust sites (`wasm/rebuild.rs` <= 2000L, `loops.rs`, `passing.rs`, `wasm/flyover.rs`) + `app/src/game/oneTrack.ts:68-70` (strict `I3`, no `R3` exception).
   - Report will land in `notes/agent-reports/`. When done: check tests + Gemini Neon adversarial review (optional/per `orchestrator-ref.md`) → land closing `T-5544` → swap `8800` again so both `I0` and `I3 (preview)` are live.
4. **Act on Fable's `track-core-lane-fable.md` consultation (just launched at 20:33 local):**
   - Anita asked: "how should we change the '1 track core writer' rule to be more reasonable? consult a fable". Check `artifacts/trainworld/claude-reviews/track-core-lane-fable.md` and apply/confirm with Anita.
5. **Resume `T-5490` after `T-5544` lands, then `T-5472` → `T-5484` → `T-5537` / `T-5543`:**
   - `.tw-trees/t5490-i14-helpers` is parked at Stop Rule #8 (`1,439/153`; `T-5540` + `T-5544` eliminate Causes #1 and #2, 18 tests).
   - `T-5472` S2 open points are settled in `artifacts/trainworld/claude-reviews/t5472-s2-open-points-fable.md` (`check_route_with` fold, net line gates `S1 -150`, `S2 -350`, `S3a -130`, union `-480`).
6. **1 open ask in `asks.json`:** `a-2026-12-06-24` (`T-5423` — deleting 16 unused leftover demand diagnostic tests; Anita asked why it had 6+ runs — explained it was a catch-all bucket of 17 small waves, awaiting her OK). **0 pending strings** (`T-5541` & `T-5542` acknowledged "text fine").

## Key landings this session (`10878133b -> bf36849a7`, 6 commits)
- `bf36849a7` **`T-5540`** (Opus-finished: cleared `Network::stubs` before `compile_piece` + live `leg_len` in `stubturn.rs`, `junction_detail` `svc_live` gate, defensive run-1 `lines_touched_with` + `debug_assert!`; `1,597/0` + `t5531` PASS; WASM rebuild finishing in `task-653`).
- `a4e5fb958` **`T-4053` Part B Step 2** (populated initial `pipeline/net_commuting.json` with verified `FR->lum` 108,016 & `CN->hon` 25,300, Python `4/4` + Rust `1,879/0` validation tests, WASM rebuilt; left: web-fetch remaining published counts BE/DE->LU, CH cantons, CN->MO + post-`rebuildq` re-solve).
- `06f563315` **`worker-supervision-guards`** (Fable-designed, Opus-built: `agent_cargo.py` per-tree run log + 3-soft/6-hard rerun cap, `watch.py` `spinning:` signal, unified `worker_allowlist.py` shared by Gemini & Claude, `brief.py` self-stop + `orchestrator-ref.md` 5 nontrivial "Before go" questions; `133/134` tools + `10/10` board + `ruff` PASS).
- `d0bfa3853` **`twboard-self-heal`** (auto-release finished Gemini/Claude workers on exit, retire stale same-tree rows on `tasks.py launch`, derive live `master` + PID-checked agents in `board/build.py` with fast refresh, exclude `launches.jsonl` `review: true` from `run_history.py`; `10/10` board + `ruff` PASS).
- `7c423fe48` **`task-tree-graphic`** (reusable live generator `trainworld/tools/task_tree.py` -> `artifacts/trainworld/review/task-trees.png` & `.svg`, redraw anytime in ~4 s).
- `21e992698` **`T-5539`** (border-commuter slice `border_slice.rs`, `joint_gravity --net-commuting`, `seam_record.py` hub+feeder staleness, `borders.py` `slice_named` pruning; Opus review FAIL fixed & verified `1,878/0` + `11/11` `joint_gravity` + `3/3` `test_border_slice`, WASM rebuilt, `T-5539` archived).
- `679f22622` **`T-4451` Cut TS-3** (Opus: `MapPatch.newLines` full-row patch + `addLine` `rowsFirst`, NYC `checkPatched` 0 errors; left: Cut RS-1 `A5-Rust`).

## Her words (2026-12-06 evening — recorded in `DECISIONS.md` / `CLAUDE.md` / `orchestrator-ref.md`)
- **Model split (`orchestrator.md`):** Use **Claude Opus** for most coding tasks; use **Gemini Neon** only for blocking critical-path tasks, player-facing text/changelog, and reviews of Claude work.
- **Worker supervision (`DECISIONS.md`):** Approved Fable's 3 checks now (3-soft/6-hard `agent_cargo` rerun cap + `spinning:` alert, unified allowlist incl. `pipeline/test_*.py` offline tests while keeping data/world-build pipeline scripts denied, brief self-stop + 5 nontrivial pre-flight questions).
- **Plain-English zero-context asks (`CLAUDE.md`, `orchestrator-ref.md`, `DECISIONS.md`):** Whenever listing asks or things needing Anita, assume zero prior context and write in plain English (no section numbers like `§3`, Rust attributes like `#[ignore]`, or raw folder globs without plain-English explanation).
- **Agent naming (`orchestrator-ref.md`, `DECISIONS.md`):** Never name follow-up agents `*-finish` — number them (`-r2`, `-r3`) when there is no better descriptive name.
- **Player text:** `T-5541` and `T-5542` strings acknowledged ("text fine").

## Only a person knows
- **Persistent external processes (do NOT kill):** `serve.py` (`8800`), `reserve_cores.ps1`, and `rebuildq.py run` (C: recovered to `65.2 GB` free so `rebuildq` resumed cleanly: ran `rq-t4823-vn-plan`, `rq-t4686-au-replan`, currently `rq-t4686-au-retire`). Once `rebuildq` clears, run pinned 4c `perf_bench`/`edit_bench` for `T-5504`, `T-4442`, `T-5442`, plus `T-4053` census fitting & combined re-solve.
- **Pre-existing minor test nit:** `trainworld/tools/test_allow_fewer.py:56` still asserts `TARGET_AGENTS == 5` (knob is `3`).
- **Uncommitted on purpose:** `TODO.md` (hers), `notes/asks-log.jsonl`, `notes/board-live.json`, `notes/orch-messages.jsonl`, `changelog/roadmap.json`, `.claude/settings.json`, `app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json`, `pipeline/{world_plan,borders}.json`, `notes/T-4214.md`.
- **Parked trees:** `t5490-i14-helpers` (Step 1 paused at Stop Rule #8 pending `T-5544`), plus post-0.5 `busmerge-subzones`, `diagram-water-cache`, `mode-filtering-fixes`, `ofm-tile-style-cache`.

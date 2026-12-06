# Orchestrator handoff, trainworld

Orchestrator: session 4d8ecf2d-6c05-46f1-b797-ca0d61dd651c, name gemini-orch
Updated: 2026-12-06 20:34 UTC (15:34 local). Master at `af82e09ff` (86 landings in 2026-12-06 UTC; `t4053-a0-seams-bugs` landed `bd0112e81`, `T-5524` rules pruning completed & archived, `t5472-t5484-fable-notes` landed `af82e09ff` + `T-5537` filed); `8800` at `f2d21621` (HTTP 200; swap to full stable point once `t5496-t5442-t4358-batch` lands). Diary: `notes/handoff-log.md`. Current knobs: `docs/orchestrator.md` "Current settings" (`CYCLE_AT = 450_000`). Watchdog **ENABLED** (`T-5308`).

## Current round (in flight)
1. **Track core (Slot 1 — FINAL stable-point batch):** `t5496-t5442-t4358-batch` (Gemini Neon, `--game nyc`) running on Fable's `PASS` plan (`t5496-fable-plan.md`). When done: run Claude Opus adversarial review (`claude_audit.py --tree t5496-t5442-t4358-batch --model opus --effort high`), land with `--change feature --max-branches 10` (closing `T-5496` & `T-4358`, `--left T-5442` for timed NYC `edit_bench`), then run `snap8800.py <master>` to deliver the complete stable point on `8800`.
2. **Borders & seams (`T-4053` Part B Step 1):** `t4053-b1-border-table` (Claude Opus) running read-only data & validation table (zero solves, writing `notes/T-4053.md` & `docs/data-register.md`). Next: Fable (Opus) designs true net in-commuting from those numbers + Part A A1–A3.
3. **Shinkansen timing (`T-5536`):** `t5536-shinkansen-trace` (Claude Opus) investigating the 3 shifted `sim/src/timing/tests.rs` cases (`(11,12)`, `30/10`, `24/10`) from `T-5525` Opus review.
4. **External `rebuildq`:** Running `t4656-kw-w2` (`brm`), with `t4656-qa` queued next. Once `rebuildq` clears: check already-`built` `mad`/`bar` (Spain), `UZ`, `PH`, run pinned 4c `perf_bench`/`edit_bench` for `T-5504`, `T-4442`, `T-5442`, and do one combined Europe/Japan/China re-solve for `T-4053`.
5. **Open points before launching `T-5472` Stage 2/3b (`notes/T-5472.md`):** check S2/S3a line gates after symbol moves, settle `check_route_back` fold vs delete, and decide whether to drop load-time `straighten_legs` (`saves.rs:151`). Note: `T-5498` (branch stop insert order) now waits on `T-5537` (Stage 3b, `{after:T-5484}`) — tell Anita this bug waits until `T-5537`.

## Playtest scoreboard (Anita 12-06 step-back)
- Waiting fixes (`T-5126`, `T-5127`, `T-5265`, `T-5278`, `T-5348`, `T-5349`, `T-5401`, `T-5443`): **0 of 8 confirmed fixed by Anita yet** (swap `8800` right after `t5496-t5442-t4358-batch` lands so she has the complete stable point).

## Next (`LINES.md` split live: `track-rework` / `track-simplify` / `releases`)
### Track core (strictly 1 writer; **Fable Opus plan -> Gemini Neon code -> Claude Opus adversarial review**)
1. **Finish stable point:** `t5496-t5442-t4358-batch` (`T-5496` + `T-5442` R1 + `T-4358`) -> swap `8800`.
2. **`T-5490` (`t5490-i14-helpers`):** Neon executes `notes/T-5490-i14-plan.md` + `notes/T-5490-plan.md` (all 6 Fable corrections already folded in!) + `notes/T-5490-pinning-audit.md` -> Opus review -> land.
3. **`T-5472` on ONE warm integration tree (no intermediate WASM rebuilds):**
   - S1 + S2 (`t5472-fable-plan.md` + `t5472-s3b-fable-design.md` Section 0) -> Opus review + NYC figure diff + realsave + `edit_bench` -> land S1+S2.
   - S3a (`notes/T-5472-s3a.md`, `<= -1700` net) -> Opus review + `edit_bench` -> land S3a.
   - S3b (`t5472-s3b-fable-design.md`, `stop_tiers` NYC probe + `t3021-loopback.mjs` + `T-5498`) -> Opus review -> land S3b.
4. **`T-5484` on ONE warm tree (`t5484-fable-plan.md`):** C1 behavior (`<= -250`) -> C2 storage (`<= -700`, Option A index-aligned resolver + fixed-point re-split) -> Opus review -> land.
5. **Parallel disjoint tail:** `T-5532` (6-site `TrackRemap`, `notes/T-5532-prep.md`) + `T-5486` (`notes/T-5486.md`) + `T-5475` S1/S2 (`notes/T-5475.md`) + `T-5501` (`notes/T-5501-prep.md`) + `T-5464` + `T-5499` + `T-5529` + `T-5536` (`[P2]` Shinkansen passing-timing follow-up from `T-5525` Opus review).

### Parallel non-Track-core work
- **`T-4053` (Domestic seams + general country-border fitting — Anita 12-06 approved):**
  - Step A0 (`t4053-a0-seams-bugs`): READY TO LAND now.
  - Part B Step 1 (border data/validation table in `notes/T-4053.md`) + Part A A1–A3 (smooth near-border domestic commute taper, refit Japan, leave US/NYC untouched) + Fable design for true net in-commuting (Luxembourg/Geneva/Basel/Brussels/Milan; fixes HK/Macau/SG) + separate open-land long-trip factor (sea stays `0.5`).
  - One combined re-solve of Europe, Japan, and China after `rebuildq` clears; rest of world with next rebuild.
- **Parked / post-`rebuildq`:** `T-5504`/`T-4442`/`T-5442` pinned 4c `perf_bench`/`edit_bench`; `T-1992` cold `zone_outlines.py`; `T-5059` remaining 9 `state.pkl` lookups; `T-5520` (`shonei-server` currently has uncommitted `T-5214` edits); `T-5270` final post-freeze pass; hold `/trainsworld/beta/` until core simplification is done.

## Key landings this session (`a7d2cef99 -> 27cf19ad1`, 36 commits)
- `27cf19ad1` **`T-5525` + `T-5526` + `T-5511`** (first Neon Track-core batch, Claude Opus `PASS`, WASM rebuilt, `1,591/0` Rust tests, NYC/Tallinn 0 breaks, `decisions 0 (+4/-4)`; filed `T-5536` for 3 shifted Shinkansen timing cases).
- `74dba94c6` **`T-5535` + `T-5527` + `T-5528`** (FIFO handover, shared-terminal scissors `slow_ahead`, 2-station nudge; WASM rebuilt, `1,587/0`).
- `533aa6533` **`T-5531` + `T-5533`** (R4 `mend_one`, multi-track lead keying, legacy load I2 stop settling; WASM rebuilt; NYC/Tallinn 0 breaks; `8800` swapped at `f2d21621`).
- `3288b21a8` **`T-4352`** (`holdLimitMs`/`EPOCH_OVERDUE_S`/`dropSupersededKept`, Sonnet `PASS`).
- `a41a90b98` & `c86a87cde` **`T-4451` TS-1 & TS-2** (fast click `mapPatch` for Passageway/Delete/Break/Construct, Sonnet `PASS`).
- `2b1db9fa3` **`T-4442` Priority 1** (incremental `touchedRows` + `prev.row.bus` reuse, Sonnet `PASS`).
- `ced133bb4` **`T-5449`** (Crowding Panel passing-tracks state, pure `upgradeRules.ts`, Sonnet `PASS`).
- `e5ed9ba57` + 11 prep notes (`T-5490-plan.md`, `T-5472-s3a.md`, `T-5472.md`, `T-5484-prep.md`, `T-5486.md`, `T-5475.md`, `T-5532-prep.md`, `T-5501-prep.md`, `T-5423`, `T-5496.md`, `T-5526.md`, `T-5535.md`), plus 6 Fable Opus blueprints saved under `artifacts/trainworld/claude-reviews/`.
- `15ba2a9cb` Folded bookkeeping (`LINES.md` split, `DECISIONS.md` trimmed to 0 `tasks.py check` problems).

## Her words (2026-12-06 afternoon — recorded in `DECISIONS.md`)
- **Track-core workflow:** Use **Gemini Neon** for ALL Track-core coding, backed by **Fable (Opus) planning beforehand** and **Claude Opus adversarial review before landing**; batch small Track fixes, keep warm trees across multi-stage migrations, parallelize disjoint work, hold `/trainsworld/beta/` until core simplification is done.
- **Borders & domestic seams (`T-4053`):** Approved smooth near-border domestic commute taper (refit Japan, leave US/NYC untouched), true net in-commuting for job-magnet hubs (Luxembourg/Geneva/Basel/Brussels/Milan), separate open-land long-trip factor (sea stays `0.5`), and rollout order (A0 + Step 1 now -> Europe/Japan/China combined re-solve after `rebuildq` -> rest of world next rebuild).
- **Workflow:** Lowered `CYCLE_AT` in `.agents/hooks/orchestrator_agy.py` to `450_000` (avoid hitting Antigravity's ~524k autocompact wall); staying away from `/swarm` for now; do NOT repeat unanswered asks every message (track quietly in `asks.json`, summarize on request); always pass `--review` on `tasks.py launch` for read-only runs; no new orchestration tools while Track core runs; keep 2,000-line gate strict.

## Only a person knows
- **Persistent external processes (do NOT kill):** `serve.py` (`8800`), `reserve_cores.ps1`, and `rebuildq.py run` (running `t4656-kw-w2` `brm` -> `t4656-qa`). No active agent subprocesses belong to outgoing tab `cefcf48e`.
- **Uncommitted on purpose:** `TODO.md` (hers), `notes/asks-log.jsonl`, `notes/board-live.json`, `notes/orch-messages.jsonl`, `changelog/roadmap.json`, `.claude/settings.json`, `app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json`, `pipeline/{world_plan,borders}.json`, `notes/T-4214.md`. Keep Spain backup `pre-T4659/20261130-032912`.
- **Parked post-0.5 trees:** `busmerge-subzones`, `diagram-water-cache`, `mode-filtering-fixes`, `ofm-tile-style-cache`.
- **Ready trees on disk:** `t4053-a0-seams-bugs` (READY TO LAND), `t5496-t5442-t4358-batch` (fresh tree from `27cf19ad1`, ready to launch `gemini_agent.py run`).

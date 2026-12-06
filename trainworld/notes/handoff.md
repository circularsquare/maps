# Orchestrator handoff, trainworld

Orchestrator: session cefcf48e-8f42-4289-bf91-562fe326519c, name gemini-orch
Previous: session cefcf48e-8f42-4289-bf91-562fe326519c, name gemini-orch
Updated: 2026-12-06 20:21 UTC (15:21 local). Master at `27cf19ad1` (83 landings in 2026-12-06 UTC; gross decisions `+617/-725` net `-108`, gross lines `+4,478/-4,065` net `+413`; `landing.lock` free, WASM rebuilt, **0 mid-flight landings**); `8800` at `f2d21621` (HTTP 200; Anita's red `I5` banner is GONE; 8 commits behind master — swap to full stable point once `t5496-t5442-t4358-batch` lands). Diary: `notes/handoff-log.md`. Current knobs: `docs/orchestrator.md` "Current settings" (`CYCLE_AT` lowered to **`450_000`** in `.agents/hooks/orchestrator_agy.py` per Anita 12-06 15:20). Watchdog **ENABLED** (`T-5308`).

## Immediate first steps for incoming successor
1. **Claim board accurately (IMPORTANT — verify exact UUID!):** Copy your **verbatim** `conversationId` from `SessionStart` into `Orchestrator:` above (do NOT typo it — `cefcf48e` missed its `PreInvocation` context hooks because of a UUID mismatch), clear `Previous:` (all landings from `cefcf48e` are already finished and `landing.lock` is free), run `venv\Scripts\python.exe trainworld/tools/tasks.py set --orchestrator "<id> (gemini-orch)"`, and start `board/watch.py --session <id>`.
2. **Land `.tw-trees/t4053-a0-seams-bugs` RIGHT NOW (`T-4053` Step A0 — pure code bug fixes, zero solves, READY TO LAND):**
   - Verified: `1,587/0` default + `1,859/0` demand Rust tests (`tw-sim-tested` stamped), `joint_gravity` bin tests `4/4` PASS (`seamless_accepts_pack_and_region_keys`, `seamless_preserves_f64_precision`), `test_seams.py` `6/6` OK, `ruff` pass, `line-limit` ok, `decisions +8`, `case-comments +1`, Claude Sonnet audit `VERDICT: PASS`.
   - Land with:
     `node trainworld/checks/agent-tree.mjs finish t4053-a0-seams-bugs "Fix joint_gravity f64 seamless precision, cross::border dedup, and multi-region seams.py keying (T-4053 Step A0)." --left T-4053 "Step A0 code bugs fixed (joint_gravity f64 seamless precision + region keys + cross::border dedup, seam_record 1e-6 tolerance, seams.py multi-region keying; 4/4 bin tests, 6/6 test_seams, Sonnet audit PASS). Next: Part B Step 1 data table + Part A A1-A3 (note: region-key pairs invisible to seam_record.py/join --reseam)." --change fix --branches-why "Covers 3 distinct Fable Step A0 bugs across Rust/Python (f64 seamless precision, multi-region seams.py keying, cross::border dedup); verified PASS by Claude Sonnet audit."`
   - Note: touches `sim/src/bin/joint_gravity.rs` so `finish` triggers a WASM check/rebuild.
3. **Launch Slot 1 (Track core — FINAL stable-point batch!) via `gemini_agent.py run` (NEVER `start`!):**
   - Tree `.tw-trees/t5496-t5442-t4358-batch` (branched from `27cf19ad1`) and brief `trainworld/notes/brief-t5496-t5442-t4358-batch.md` are **already on disk** (backed by Fable's `VERDICT: PASS` `artifacts/trainworld/claude-reviews/t5496-fable-plan.md`).
   - Run `tasks.py launch` (needs `--diagnosis` citing the 4 prior 0.4h read-only prep runs) + `gemini_agent.py run t5496-t5442-t4358-batch --brief trainworld/notes/brief-t5496-t5442-t4358-batch.md --task T-5496,T-5442,T-4358 --tree t5496-t5442-t4358-batch --model gemini-4-neon-medium --timeout 75` as an Antigravity background task (`WaitMsBeforeAsync: 500`, `NotificationTimeoutSeconds: 5400`).
   - Then run **Claude Opus adversarial review** (`claude_audit.py --tree t5496-t5442-t4358-batch --model opus --effort high`), and land with `--change feature --max-branches 10` (closing `T-5496` & `T-4358`, `--left T-5442` only for final timed NYC `edit_bench`).
   - **Once `t5496-t5442-t4358-batch` lands:** Run `snap8800.py <master>` (check `trainworld/data/frozen/` first to see if `t4656-kw-w2` produced a fresh freeze so we can drop `--broken-packs`!) to deliver the **complete stable point on `8800`** for Anita's playtest scoreboard!
4. **Launch Slot 2 + Slot 3 (floor 2 / target 3, zero Track-core collision):**
   - **`T-4053` Part B Step 1 (borders/seams data & validation table, zero solves):** Anita decided to skip `/swarm` for now, so run Step 1 in our normal pipeline! Read-only data/validation pass writing `trainworld/notes/T-4053.md` covering Europe (Luxembourg, Geneva, Basel, Brussels, Milan, Schengen corridors), Japan, China/HK/Macau/SG, and global border pairs per `artifacts/trainworld/claude-reviews/t4053-borders-and-seams-fable-plan.md`. Right after Step 1 produces job-vs-worker numbers, run Fable (Opus) to design true net in-commuting!
   - **`t5472-t5484-fable-notes` (quick docs pass):** Fold Fable's `artifacts/trainworld/claude-reviews/t5472-s3b-fable-design.md` Section 0 corrections (especially balloon routing before deleting `fallback_route`!) + `t5484-fable-plan.md` corrections into `notes/T-5472-s1..s3a.md`, `notes/T-5472-s3b.md`, and `notes/T-5484-*.md`, and file the `T-5472` Stage 3b follow-up task cleanly in `TASKS.md`.
5. **Check `rebuildq` & `T-5524`:**
   - External `rebuildq.py run` is running `t4656-kw-w2` (`brm` — was at `register.py brm --market` / gate at 15:11 local, nearly done!), with `t4656-qa` queued next. (`T-5534` verified live on `t4656-kw` wave 1!) Once `rebuildq` freezes cleanly, check how to finish the already-`built` `mad`/`bar` (Spain), `UZ`, and `PH` rows, and run pinned 4c `perf_bench`/`edit_bench` for `T-5504`, `T-4442`, `T-5442`.
   - Apply `T-5524` (`trainworld/notes/T-5524-answers.md` — 47 deletions + K1–K11 + no-repeat-asks + `--review`) when convenient.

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

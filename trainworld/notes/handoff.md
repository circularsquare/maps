# Orchestrator handoff, trainworld

Orchestrator: session df5e580f-1508-4642-9ca7-1fcb8acc8516, name gemini-orch, took over 2026-12-01 00:32 UTC
Updated: 2026-12-01 01:43 UTC. Landed T-2854, T-4876, T-4142 diag, T-3780 design, T-3373 S6, T-5059 audit, T-5109 S3 (closed), T-5115 (c184), T-5121 design, T-5120 design (closed/folded), T-5119 (c185), T-5089 (c186). All 6 open asks answered by Anita (0 open).
diary notes/handoff-log.md. Her time UTC-5. Core cap 14 since 11-30 03:03 UTC (her word: "ok, lets raise core cap to 14").

## Next
1. Rebuilding `8800` right after committing bookkeeping on `0eb527c59` (40+ commits ahead of `b1000630`). Share today's `check_resources.py` flags when `8800` is up (`SOON` biggest account 45.8/128 MB, `HIGH` Resend 73/100, `OVER` R2 storage 14.9/10 GB, `HIGH` R2 Class A 608k/1M).
2. Landing batch next: `split-zones-stage7` (`T-3373` S7), `add-track-preserve-shift` (`T-5117`), `route-ramp-crossings` (`T-5118`), `tram-stagger-stop` (`T-4715`).
3. Active workers (5): `station-timetables` (`T-3780`), `split-wasm-lines` (`T-5111` S2), `fix-frames-during-calc` (`T-4142`), `switchback-stations` (`T-4860`), `tapering-platforms` (`T-3979`).
4. Next wave once current batch lands:
   - `T-3373` Stage 8 (copies/re-dealing between solves), `T-4865` tip tweak (`"Space between parallel tracks."` — drop `, center to center`), `T-5121` Stage 1 (`picking & smooth-S fix`, arbitrarily tight manual crossovers), `T-5049` (folded `T-5120` + `T-4863` tail tracks/far-side fallback + X scissors for Terminal), `T-5054` (app auto-build on exit Edit stops + track numbers), `T-5066` (`added-plat-blueprint` rebase + fix2 + Opus saves review), `T-3972` (`passing-real` rebase + `passing.rs:278`), `T-5041`, `T-5002`, `T-5113`, `T-5122`, `T-4864` M1.
5. Saves & strings: master at 59 (`T-5044`). `shonei-server` (49/body 7) + `TestTwSaveCheckFollowsTheGame` need updating at next daytime deploy (ask her). All `T-5118` and `T-4865` strings acknowledged except shortening `"Space between parallel tracks, center to center."` -> `"Space between parallel tracks."`.
6. Rebuild queue: `160 jobs, all well formed` (`t4876-seo` ready, `t1933-us` held; `spk` uses `japan.census_jobs` so skipped). Runner STOPPED (`STOP` file). Waiting on Anita: Bangladesh `fed -> com` hold lift, Russia `t3033-ru-*` as-is vs *kutan* rule, `T-5059` 5 dry-runs + 5 judgment calls. Keep Spain backup `pre-T4659/20261130-032912`.

## Her words
- 12-01 ~00:58-01:35 UTC: Approved `T-3780` (both totals rows, bus/ferry via per-mode visibility toggles, 2-col complex, skip BusStopInspector, 7 strings ok). Answered all 5 design sets (`T-4860`, `T-4864` + `Ctrl+Z`, `T-3979`, `T-5120` + X scissors for Terminal + blueprint w/ notice + tail tracks & far-side crossover fallback promoted into 0.5, `T-5121` + no auto-crossover when drawing single off double / Edit stops only + grade-junction X icon on crossed tracks + arbitrarily tight manual crossovers by curvature while auto keeps high speed). Acked `T-5118`/`T-4865` strings except drop `"center to center"` from track spacing tip.
- 12-01 ~00:00-00:28 UTC: orchestrator target 2.5-5 h/session; track/exact-stops calls (`T-5119`..`T-5122`, `DECISIONS.md`).
- 11-30 ~23:20-23:35 UTC: `T-3373` promoted to P1 ("ideally by 0.5"); filed `T-5115`/`T-5116`; Zerokrush weekend-only left as-is.
- 11-30 ~20:28-21:32 UTC: approved track code org plan (`research/track-code-organization-2026-11-30.md`); `--account 1` for `claude_audit.py`; automatic `next_gemini_orch.py` at ~500k; zonediff Feni Sadar->Cumilla, Khasavyurt exclaves.
- 11-29 ~22:10-22:35 UTC: single track is the only real unit (`notes/track-single-unit.md`); all track config goes in 0.5.

## Only a person knows
- Undoing a redrawn country: `notes/T-4364.md` ("The job": `restore.py T4364<cc> pre`).
- Uncommitted, not ours (11-23 checks reorganisation): SPEC.md "What is covered", docs/code-tour.md, docs/interface.md, checks/old moves, checks/INDEX.md, tools/checks_index.py: patch dance when landing over them.
- Uncommitted on purpose: TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, changelog/roadmap.json, maps .claude/settings.json, notes/T-3397.md, tools/ops/archive_bad_saves.py, notes/T-4214.md stage A section, app/src/game/{market-rows,registry,zone-aliases,zone-names}.json (world_run/register), pipeline/{world_plan,borders}.json.
- Trees kept: `_seed`. Hook file edits (`.claude/hooks`, `.agents/hooks`) land by hand in the main tree.

# Orchestrator handoff, trainworld

Orchestrator: 67ff3f67-d9eb-44a6-81e5-7cf726ad5d8f (gemini-orch), took over 2026-12-01 15:17 UTC
Updated: 2026-12-01 15:25 UTC. Took over from `aecbe797`; landed `T-5144` (`crowding-panel-polish`, `666ef203b`). `8800` rebuilding from `d6e096ce` -> latest (`T-5141`, `T-5142`, `T-879`, `T-2247`, `T-5143`, `T-5139`, `T-5144`).
diary notes/handoff-log.md. Her time UTC-5. Core cap 14 (keep at 14; she is out for much of today, lighter remote control).

## Next
1. **Ready / reviewing (`track rework` #1 priority)**:
   - `auto-crossovers-sim` (`T-5049` P1 crossovers — `r-e22c3b82` fixed all 6 findings; running Opus `--account 2` re-review `auto-crossovers-sim-saves3.md` -> LAND to unblock `T-5054`, `T-5052`, `T-5121` S3, `T-5140`, `T-5003`!).
   - `passing-real` (`T-3972`, `r-485d1ba4` fixed Findings 1, 2, 4 + `!passing` shader bug; Opus Saves & Money PASSED): `task-898` panicked only on missing `FILE` after `--lines` after already printing byte-identical NYC baseline (`rail trips 13734956.0139`); confirming `T-3972` ready to LAND (unblocks `T-4796`, `T-5063`, `T-5146`).
   - `intercity-skim-cache` (`T-3256`, `r-6ddf9377` finished: 1,559 tests + `play.mjs` NYC passed) — run NYC `perf_bench` via `bench_hold.ps1` + LAND.
2. **Claude Opus Ultra is signed into `--account 2`** (`--account 1` hit weekly limit until Dec 3 1pm ET — **always pass `--account 2`** to `claude_audit.py`). Note: for committed/rebased trees (`agent-tree.mjs rebase` commits WIP), generate the diff via `git diff --output=artifacts/trainworld/claude-reviews/<name>.patch <sha>~1..<sha>` and pass `--diff <patch> --cwd .tw-trees/<name>` (since `--tree` runs `git diff HEAD`).
3. **Active workers (5 running — launch `T-5146` after `T-5066`/`T-3972` land, plus P1/Unblocked queue)**:
   - `added-plat-blueprint-fix3` (`T-5066` P1 — fixing ONLY `keep_faces` in `net/stations.rs:27-31`; Opus Saves & Money PASSED -> land on test pass!).
   - `branch-off-double-fix` (`T-5145` P1 — single track branching off outer double track breaks continuous double).
   - `extension-ghost-offset` (`T-5147` P1 — `draw.rs:432` `route_join_out` double-offset).
   - `ways-from-tracks` (`T-4980` — last readers of ways from connections).
   - `exact-daily-trains-fix2` (`T-5116` — fixing 4 non-save/non-money findings from `exact-daily-trains-saves2.md`; Opus Saves & Money PASSED -> land on test pass!).
4. **Ready / queued work**:
   - `passing-real` (`T-3972`, `r-485d1ba4` fixed Findings 1, 2, 4 + `!passing` shader bug; Opus Saves & Money PASSED): `task-898` (`agent_cargo.py figures --zones nyc --save ...\scratch\passing-nyc.json --rounds 3 --lines`) running in `aecbe797` — check `C:\Users\anita\.gemini\antigravity\brain\aecbe797-d988-4dc0-8e0b-6bce80d9217d\.system_generated\tasks\task-898.log` (or re-run) -> LAND `T-3972` (unblocks `T-4796`, `T-5063`, `T-5146`).
   - `T-5146` [P1] (`#1` in `Up next` — removal ghost uses rendered `EdgeEntry` polylines from `network.ts:3171`): launch right after `T-5066` / `T-3972` land.
   - `busmerge-subzones` (`T-3993`): **HELD** — cut Belgrade single-solve `periodMs` 41% (`1927.6s -> 1134.3s`, rail `+1.37%` vs v0.4.7; Belgrade doubled to `2319.6s` only because of `T-5142`, now fixed!), Tokyo wall `122.8s` vs 11-29 master `100.7s` (`rail -0.07%`). Re-bench cleanly post-`T-5142` and report exact ridership shifts to Anita before landing.
   - `checks-slim-s2` (`T-3457` S2, `r-1580cf48`): needs 3 `git rm`s + `.claude/settings.json` cleanup + `smoke.mjs` on master.
   - Master benchmarks still pending via `bench_hold.ps1`: `T-3373` S9, `T-4442` S5, `T-4463`, `T-4310`, `T-2762`, plus full `smoke.mjs` & `settings-matrix.mjs` sweep after track-rework batch lands.
   - `shonei-server` `T-4332` ready & uncommitted in `c:\Users\anita\projects\shonei-server`; waits on Anita's OK for deploy (+ `save.rs` `LEVEL`).
5. **Antigravity rules**: target 2.5–5 h/session; delegate reading/diffs to `research` (`flash`/`flash_lite`); never poll `manage_task`; `gemini_agent.py run` (`WaitMsBeforeAsync: 500`, `NotificationTimeoutSeconds: 5400`, `BypassSandbox: true`); `--account 2` for `claude_audit.py`; no `; | & < > \` $(` in unsandboxed commands (even inside quotes!). `reserve_cores.ps1` running; Claude watchdog `Disabled`.
6. **Saves, strings & asks**: Master at level 61 (`LBO2` `T-4333`); `T-5049`, `T-5066`, `T-5116` pending. Open asks: `0`. New strings awaiting Anita's text ack: `T-5123`, `T-5122`, `T-5131`, `T-3979`, `T-3456` S2+S3, `T-4864` M1+M3, `T-4915`, `T-3865`, `T-3398` (`it`/`pl`/`ar`), `T-4333`, `T-5143` (`exactStops.addWaypoint`/`addWaypointHint`), `T-5139` (`"Show line bullets"`), `T-5144` (`crowdingPanel.buildAllAsk` upkeep sentence), and `T-5116` (4 new strings once landed). Screenshot `artifacts/trainworld/review/t5144-crowding-after.png` ready for Anita. Open repeats on `8800`: `T-5126`, `T-5127`.
7. **Rebuild queue**: `t3375-ua-plan` + `t3375-kyi` staged; runner STOPPED (`STOP` file). Waiting on Anita: Bangladesh `fed -> com`, Russia `t3033-ru-*`, `T-5059` 5 dry-runs + 5 calls. Keep Spain backup `pre-T4659/20261130-032912`.

## Her words
- 12-01 ~13:19–14:43 UTC: Heading out for much of today (lighter remote control); keep **track rework #1 priority on bottlenecks**, spare slots on smaller wins (rough 0.5 publish target ~2–3 days, non-binding). No new languages after `pl`/`ar` unless she asks (`DECISIONS.md`). `T-3413` save lineage approved discreetly (tooltips only, no card badge, no uncredited-copy report dialog). `T-3850` friends/messages held past v0.5 (add display-name search when enabled, opt-in off default, general policy: keep reporting quietly implemented; filed `T-5138` shared-edit saves with owner-wins lock). `T-1444` rival mode deferred to P4. Always use **line bullets** (never bare line names) in UI (`DECISIONS.md`). `T-5140` (after crossovers): keep unassigned track directions flexible with `2n` green buttons, small gray line symbols + arrow on occupied platforms with opposite bubble grayed out. Filed `T-5143` Exact stops row buttons, `T-5144` crowding panel compact redesign (+ Opus UI critique), `T-5145`/`T-5146`/`T-5147` track geometry/ghost fixes, `T-5139` schematic terminal bullets. Moved `T-3247` to `{L:world-rebuild}`. Report exact `T-3993` ridership shifts before landing.
- 12-01 ~04:17–05:13 UTC: Core cap `14`; standing P1 rule for nontrivial workflow speedups (`DECISIONS.md`).
- 11-29 ~22:10–22:35 UTC: single track is the only real unit (`notes/track-single-unit.md`); all track config goes in 0.5.

## Only a person knows
- Undoing a redrawn country: `notes/T-4364.md` ("The job": `restore.py T4364<cc> pre`).
- Uncommitted, not ours (11-23 checks reorganisation): SPEC.md "What is covered", docs/code-tour.md, docs/interface.md, checks/old moves, checks/INDEX.md, tools/checks_index.py: patch dance when landing over them.
- Uncommitted on purpose: TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, changelog/roadmap.json, maps .claude/settings.json, notes/T-3397.md, tools/ops/archive_bad_saves.py, notes/T-4214.md stage A section, app/src/game/{market-rows,registry,zone-aliases,zone-names}.json (world_run/register), pipeline/{world_plan,borders}.json.
- Trees kept: `_seed`. Hook file edits (`.claude/hooks`, `.agents/hooks`) land by hand in the main tree.

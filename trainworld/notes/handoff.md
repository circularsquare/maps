# Orchestrator handoff, trainworld

Orchestrator: session aecbe797-d988-4dc0-8e0b-6bce80d9217d, name gemini-orch, started 2026-12-01 12:24 UTC (Antigravity)
Updated: 2026-12-01 12:39 UTC. 4c7470f1 finished task-885 (`board-disembark-only` T-4333 -> `18deddb9d`, `c225`, WASM rebuilt, tree removed, T-4333 archived) and cleared Previous: (22 commits landed up to `18deddb9d`). `task-899` (`rival-mode-design`) and `task-895` (`diagram-sheet-test`) also exited 0 — adopt/read their reports. 8800 STILL at `18a82f9d`; C: `77.8 GB free`.
diary notes/handoff-log.md. Her time UTC-5. Core cap 14 since 12-01 04:46 UTC (her word: "can raise core cap back to 14").

## Next
1. **Unblock immediately (`Previous:` cleared; `T-4333` landed at `18deddb9d`)**:
   - Commit uncommitted master bookkeeping (`TASKS.md`, `ARCHIVE.md`, `changelog/next.json`, `handoff.md`), add `{waits:Anita}` + `Need from Anita:` for `T-3413` (`d8fa177bb`) and `T-3850` (`b19f2103d`) in `TASKS.md`, ensure `T-3682` (`eb3ed8d9a`, `notes/T-3682.md`) is recorded in `DECISIONS.md`, and rebuild `8800` via `snap8800.py` (`18a82f9d` -> latest).
2. **Active / recently completed work** (`4c7470f1` started 7 workers; `rival-mode-design` & `diagram-sheet-test` exited 0; adopt remaining 5 via `reports.py` and `gemini_agent.py list`):
   - `busmerge-subzones` (`T-3993`, `sim/src/demand/{busmerge.rs,kernel/subzones.rs,kernel/mode.rs}`).
   - `tokyo-osaka-real` (`T-3483`, Tokyo-Osaka both real networks measurement).
   - `new-express-estimate` (`T-1760`, `sim/src/demand/intercity/`, `demandWorker*.ts`).
   - `split-demand-client` (`T-2374`, moves-only split of `demandClient.ts`; unblocks `T-3458`, `T-3875`).
   - `diagram-sheet-test` (`T-2589`, in tree `diagram-sheet-speed` — exited 0; verify `tw-sim-tested` refreshed).
   - `big-city-load-measure` (`T-3256`, Berlin/Osaka/Moscow vs London load-to-playable).
   - `rival-mode-design` (`T-1444`, design doc `notes/T-1444.md` — exited 0).
3. **Ready queued trees & follow-ups**:
   - `overlay-cull-design` (`T-1763`, `r-39b6ac10` done, `notes/T-1763.md` only) -> land on master.
   - `diagram-sheet-speed` (`T-2589`) -> land once `tw-sim-tested` verified (unblocks `T-2498`).
   - `auto-crossovers-sim` (`T-5049`, `r-d906bed4` done) -> `T-4333` has landed, so rebase onto `master` + Opus saves audit; unblocks `T-5054`, `T-4932`, `T-4977`, `T-5121` S3, `T-5003`.
   - `added-plat-blueprint` (`T-5066`, `r-cdec06f3` done) -> rebase onto `master` per `notes/T-5066.md` + `T-5024` `platpic.rs` checklist + Opus saves audit.
   - `passing-real` (`T-3972`, `r-386842c1`) -> rebase + `passing.rs:278` + `test`/`figures`/`wasm`/`check`; unblocks `T-5105/T-5107/T-5108/T-4796/T-4858`.
   - Master benchmarks via `bench_hold.ps1` once cores calm: `T-3373` S9 (NYC + all-China `perf_bench`, Auto + picked cores), `T-4442` S5 (`edit_bench` clickrun on `asianita-day568`), `T-4463` (NYC `edit_bench` after `ab36091f9`), `T-4310` (`perf_bench`/`t9gksxmu` memory after `4688d5f72`), `T-2762` (NA vs NYC `clicks.mjs` after `00d7c16f2`). Also open follow-ups: `T-5053` (`TR --replan` w/ `T-4562`), `T-5121` S3–S4, `T-3457` S2. Note `T-2714` & `T-1876` hit Gemini worker Python/network allowlist (0 edits; trees removed).
4. `shonei-server` `T-4332` changes are ready & uncommitted in `c:\Users\anita\projects\shonei-server` (`go test -skip TestTwSaveCheckFollowsTheGame` ok; `10/10` `TestTw*` ok); keep uncommitted or commit locally, wait on Anita's OK for deploy (+ `save.rs` `LEVEL` / `TestTwSaveCheckFollowsTheGame` update).
5. Antigravity rules: target 2.5–5 h/session; delegate reading/diffs to `research` (`flash`); never poll `manage_task`; `gemini_agent.py run` (`WaitMsBeforeAsync: 500`, `NotificationTimeoutSeconds: 5400`, `BypassSandbox: true`); `--account 1` for `claude_audit.py`; no `; | & < >` in unsandboxed commands. `reserve_cores.ps1` running; Claude watchdog `Disabled`.
6. Saves & strings: master landed `T-4333` (`LBO2`, `18deddb9d`); `T-5066`, `T-5049` pending. New strings awaiting Anita's text ack: `T-5123`, `T-5122`, `T-5131`, `T-3979`, `T-3456` S2+S3, `T-4864` M1 (`issues.passageTooLong`: `"A passage reaches at most {distance}."` + 1000 m vs 400 m `PASSAGE_MAX_M`) + M3, `T-4915` (`trainMove.movedEarlier`/`movedLater`), `T-3865` (`help.qLimitedExpress`/`aLimitedExpress`), `T-3398` (`LANG_NAMES.it`/`COUNTRY_NAMES.PS.it`, plus `pl` & `ar` [no native read yet]). Open asks: 2 (`a-2026-12-01-1` `T-3413` save lineage design, `a-2026-12-01-2` `T-3850` friends & messages design). Open repeats on `8800`: `T-5126`, `T-5127`.
7. Rebuild queue: `t3375-ua-plan` + `t3375-kyi` staged; runner STOPPED (`STOP` file). Waiting on Anita: Bangladesh `fed -> com`, Russia `t3033-ru-*`, `T-5059` 5 dry-runs + 5 calls. Keep Spain backup `pre-T4659/20261130-032912`.

## Her words
- 12-01 ~13:19 UTC: No new languages after `pl`/`ar` unless she asks (`DECISIONS.md`). `T-3413` save lineage approved discreetly (tooltips only, no card display, no uncredited-copy report dialog). `T-3850` friends/messages deferred past v0.5 (design approved + display-name search when enabled + opt-in off default + general policy: keep reporting quietly implemented, not in-your-face); add follow-up shared-edit saves with friends (owner-wins lock, kick prompt). `T-1444` rival mode deferred to P4. Main priority stays track rework.
- 12-01 ~04:17-05:13 UTC: Core cap back to `14` (went to bed; "start next orch whenever u need to"). Standing P1 rule in `DECISIONS.md`: nontrivial workflow speedups are highest prio (`T-5133`, `T-5135`, `T-5136`). Spec'd `Line crowding and upgrades` (`T-3456`, folding `T-3694`/`T-4852`/`T-2198`, all modes, `Current` default, waiting riders, Build/Remove all + `Shift+click`, fine to build without waiting). Confirmed `T-5130` fixed (closed), approved `T-5132` Drive/Walk bus wording cleanup, filed `T-5131` timetable polish and `T-5134` [P3] semantic bridge/player MCP. Broadened `T-5124` to shared track hover lag (landed!).
- 12-01 ~00:58-01:28 UTC: Approved `T-3780`, `T-4860`, `T-4864` + `Ctrl+Z`, `T-3979`, `T-5120` + X scissors for Terminal + tail tracks/far-side fallback in 0.5, `T-5121`.
- 11-29 ~22:10-22:35 UTC: single track is the only real unit (`notes/track-single-unit.md`); all track config goes in 0.5.

## Only a person knows
- Undoing a redrawn country: `notes/T-4364.md` ("The job": `restore.py T4364<cc> pre`).
- Uncommitted, not ours (11-23 checks reorganisation): SPEC.md "What is covered", docs/code-tour.md, docs/interface.md, checks/old moves, checks/INDEX.md, tools/checks_index.py: patch dance when landing over them.
- Uncommitted on purpose: TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, changelog/roadmap.json, maps .claude/settings.json, notes/T-3397.md, tools/ops/archive_bad_saves.py, notes/T-4214.md stage A section, app/src/game/{market-rows,registry,zone-aliases,zone-names}.json (world_run/register), pipeline/{world_plan,borders}.json.
- Trees kept: `_seed`. Hook file edits (`.claude/hooks`, `.agents/hooks`) land by hand in the main tree.

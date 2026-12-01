# Orchestrator handoff, trainworld

Orchestrator: Gemini orchestrator (Antigravity), session 90edd893-e0cc-4c53-9553-3d14b274751a, name gemini-orch, took over 2026-12-01 17:47 UTC
Updated: 2026-12-01 20:20 UTC. Master at `944dd4701` (landed `T-2200`, `T-5150`, `T-4984`, `T-4480`..`T-4482`/`T-4334`, `T-1763` S3, `T-5151`, `T-4998`, `T-5152`, `T-4153` S13, `T-5154`, `T-3972`, `T-5153` S1 notes, `T-2879`, `T-4045`, `T-5155`). `8800` rebuilding to `944dd4701`+.
diary notes/handoff-log.md. Her time UTC-5. Core cap 14 (Anita back home 20:18 UTC after ~54 min internet outage).

## Next
1. **In flight (`track rework` + `T-3556`/`T-5153` P1)**:
   - `T-5049` (`auto-crossovers-sim-fix7`, restarted post-outage): rebased onto `693aadca1` (`T-3972` + `T-5116`), resolving `protocolEdits.ts` + fixing `line_water_run_counts_unbroken_water_at_any_level` part 3 -> LAND (unblocks `T-5054`, `T-5052`, `T-5121` S3, `T-5140`, `T-5003`, `T-5148`, `T-4863`, `T-5156`).
   - `T-4932` (`loop-saved-links`): passed 1,590 Rust tests + rebased cleanly onto `a710f6721`; in Claude Opus saves review (`task-744`) -> LAND on PASS.
   - `T-3413` (`save-lineage-fix2`, restarted post-outage): fixing Claude Opus saves review findings (preserve `copy` header for latch inbox; don't latch Copy-here pastes as unranked) -> re-review with Opus -> LAND.
   - `T-4977` (`loop-lengthen-platform2`), `T-5157` (`tip-sentinel-refusal-join2`), `T-5158` (`silent-knock-refusals`), `T-5159` (`platform-drag-and-ghost`): running.
2. **Queued / held**:
   - Launch next: `T-4796`, `T-4858`, `T-5160`, `T-5041`, `T-5156` (post-`T-5049`), `T-5153` Claude + post-`T-5049` playtest sweeps.
   - `checks-slim-s2` (`T-3457` S2, unread `r-1580cf48`): 3 `git rm`s + `.claude/settings.json` cleanup + `smoke.mjs` on master.
   - `busmerge-subzones` (`T-3993`): HELD — re-bench cleanly post-`T-5142` and report exact ridership shifts to Anita before landing.
   - Master `bench_hold.ps1`: `T-3256`, `T-3373` S9, `T-4442` S5, `T-4463`, `T-4310`, `T-2762`, plus `smoke.mjs` & `settings-matrix.mjs` after track rework.
   - `shonei-server` `T-4332` ready & uncommitted in `c:\Users\anita\projects\shonei-server` (waits Anita OK for deploy + `save.rs` `LEVEL`).
3. **Antigravity rules**: target 2.5–5 h/session; start `board/watch.py --session <id>`; `research` (`flash`/`flash_lite`) for reading/diffs; never poll `manage_task`; `gemini_agent.py run` (`WaitMsBeforeAsync: 500`, `NotificationTimeoutSeconds: 5400`, `BypassSandbox: true`); `--account 2` ALWAYS for `claude_audit.py` (`--account 1` limited until Dec 3 1pm ET; use `--diff <patch> --cwd .tw-trees/<name>` for committed trees); no `; | & < > \` $(` in unsandboxed commands (even in quotes!). `reserve_cores.ps1` running; Claude watchdog Disabled.
4. **Saves, strings & asks**: Master at `LEVEL = 63` (`T-5116`); `T-5049` moves to `LEVEL = 64` once rebased. Open asks (`5`): `a-2026-12-01-4` (`T-5144`), `a-2026-12-01-5` (`T-3744`), `a-2026-12-01-6` (`T-4345`), `a-2026-12-01-7` (`T-2589`), `a-2026-12-01-8` (`claude_play.py` allowlist). New strings awaiting Anita text ack: `T-5123`, `T-5122`, `T-5131`, `T-3979`, `T-3456` S2+S3, `T-4864` M1+M3, `T-4915`, `T-3865`, `T-3398` (`it`/`pl`/`ar`), `T-4333`, `T-5143`, `T-5139`, `T-5144`, `T-3947`, `T-2586`, `T-2150`, `T-5116`, `T-2200`, `T-4984`, `T-4480`, `T-4482` (+ `T-3413` on landing). Screenshots ready: `artifacts/trainworld/review/{t5144-crowding-after,t4480-mode-gear}.png`. Open repeats on `8800`: `T-5126`, `T-5127`.
5. **Rebuild queue**: `t3375-ua-plan` + `t3375-kyi` staged; no run active. Waiting on Anita: Bangladesh `fed -> com`, Russia `t3033-ru-*`, `T-5059` 5 dry-runs + 5 calls. Keep Spain backup `pre-T4659/20261130-032912`.

## Her words
- 12-01 ~18:13–18:16 UTC: Approved promoting `T-3556` agent playtesting + local MCP to P1 before 0.5 (`T-5151` tools, `T-5152` local MCP, `T-5153` Gemini + Claude track playtest sweeps; hosted MCP stays P4).
- 12-01 ~13:19–14:43 UTC: Heading out for much of today (lighter remote control); keep **track rework #1 priority on bottlenecks**, spare slots on smaller wins (rough 0.5 publish target ~2–3 days, non-binding). No new languages after `pl`/`ar` unless she asks (`DECISIONS.md`). `T-3413` save lineage approved discreetly (tooltips only, no card badge, no uncredited-copy report dialog). `T-3850` friends/messages held past v0.5 (add display-name search when enabled, opt-in off default, general policy: keep reporting quietly implemented; filed `T-5138` shared-edit saves with owner-wins lock). `T-1444` rival mode deferred to P4. Always use **line bullets** (never bare line names) in UI (`DECISIONS.md`). `T-5140` (after crossovers): keep unassigned track directions flexible with `2n` green buttons, small gray line symbols + arrow on occupied platforms with opposite bubble grayed out. Filed `T-5143` Exact stops row buttons, `T-5144` crowding panel compact redesign (+ Opus UI critique), `T-5145`/`T-5146`/`T-5147` track geometry/ghost fixes, `T-5139` schematic terminal bullets. Moved `T-3247` to `{L:world-rebuild}`. Report exact `T-3993` ridership shifts before landing.
- 12-01 ~04:17–05:13 UTC: Core cap `14`; standing P1 rule for nontrivial workflow speedups (`DECISIONS.md`).
- 11-29 ~22:10–22:35 UTC: single track is the only real unit (`notes/track-single-unit.md`); all track config goes in 0.5.

## Only a person knows
- Undoing a redrawn country: `notes/T-4364.md` ("The job": `restore.py T4364<cc> pre`).
- Uncommitted, not ours (11-23 checks reorganisation): SPEC.md "What is covered", docs/code-tour.md, docs/interface.md, checks/old moves, checks/INDEX.md, tools/checks_index.py: patch dance when landing over them.
- Uncommitted on purpose: TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, changelog/roadmap.json, maps .claude/settings.json, notes/T-3397.md, tools/ops/archive_bad_saves.py, notes/T-4214.md stage A section, app/src/game/{market-rows,registry,zone-aliases,zone-names}.json (world_run/register), pipeline/{world_plan,borders}.json.
- Trees kept: `_seed`. Hook file edits (`.claude/hooks`, `.agents/hooks`) land by hand in the main tree.

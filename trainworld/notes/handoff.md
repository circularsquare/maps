# Orchestrator handoff, trainworld

Orchestrator: session 8b13b35c-2a5d-433f-8464-48f309e1d61b, name trainworld orchestrator 2 (was "standby: trainworld A"), account 1, since 2026-12-11 02:10
Updated: 2026-12-11 04:40

## Next (what is true now; rewritten in place, history is in git)
Running, one line per worker (stage), 04:40 (she is asleep); each sim worker stops at "Code written" for an Opus review (claude_audit.py --tree), then resume with the findings path:
- t6128 (Neon, T-6128 a set stop must stand where its route stands; step 1 confirms T-6111 as the cause by bisect, stop rules in its plan): started 04:35.
- t6126 (Neon, T-6126 broken-loop reason strings, app only; strings to list to her at landing): started 04:35.
- t5834 (Neon, T-5834 L1: a line stores its dropped crossover spots; the click is T-6127 after it; ack a-2026-12-11-9): started 04:36.
- t6114 (Neon, T-6114 one end picker, folds in T-6113; built straight from master, see the note at its brief's end): started 04:36.
- Landed this session: T-6107, T-6110, T-6111 (left open for t6013's crossover preview rail move; c513), T-6120 (c514; NYC diff: no change), T-6115 (c515), T-6094 (c516), T-6122 (c517; rest T-6128), T-6080 B + T-6108 L2 (507c85742, c518; DECISIONS entry). Pushed 04:34. Strings to list to her: T-6111's toolNotes.linkLoadNotice "Some lines changed track without a crossover, and no crossover fit there, so they stopped running."
- Up next: T-6070, T-6119 (both planned). Waiting on her: T-6124 (R62 wording, a-2026-12-11-5), T-6123 (speed call, a-2026-12-11-4; no plan check yet). Open acks: a-2026-12-11-6 (T-6122), -9 (T-5834).
- Owed: a NYC figure diff for T-6122 and T-6080 B (both can move routes): artifacts/trainworld/scratch/fd6120/run.sh is the pattern.
- Repeat friction: Neon workers' write_file to artifacts/trainworld/scratch/<agent>/ is refused (t6110, t6126, t6127 tonight), though CLAUDE.md says workers write repro scripts there; workaround: a temp script at the tree root, deleted before the report. Needs a read-only diagnosis of which guard refuses it, then the permission via "Worker permissions".
- Repeat friction: planners' "Ask Anita: none/nothing new" lines block finish until filed and answered (3 times tonight); a candidate check fix once the tooling freeze ends (12-14).
- Open asks: a-2026-12-11-1, -4, -5, -6, -9.
- Leftovers: ui-building.md noLoopEnd wording (:453, :1333) to "No track leads around from here to close a loop"; protocolState.ts F_MEMBER comment (T-6112 finding 5); track rules R54/R45 kept old wording (unclear in code), R53 omits the return-run preference (review S10).
- Landed tonight: T-6117 (040808f9e), T-6116 (17b70901c), T-6102 (0fc65441d), T-6081 (e286160bd), T-6080 A (522372a2e), T-5881 L1 (4eb978108); orchestrator 20 earlier: T-5687, T-6092, T-6104, T-6109, T-5862, T-6112. Track rules reworded e27744c64 (80 rows, targets T-6120..T-6124). Changelog items added by hand: c509 (T-6081), c511 (T-5881). Strings to list to her: T-6080's three (toolBar.trackWays "Track directions"; toolBar.trackWayRow "Track {num}, runs the way you draw / runs back toward the start / runs both ways"; trackPicture.makeAuto "Shift-right-click to make automatic"; Neon kept all three), T-6102's noLoopEnd.
- Her 12-11 order: core track model first (docs/orchestrator.md "Core track model first").
- t5779: world data's. Standbys: only B (local_47f434e1-154d-4c30-9403-14d3034ef7fa); start a second at her next turn (`next_orchestrator.py trainworld --standby`).

Overnight plan, in order (track lane: 3 at most):
1. Land t6118, t6111, t6107 as they finish (t6111 before t6107).
2. Then T-6080 landing B (needs t6111 landed), T-6115; plan T-6120, T-6122, T-6123, T-6124 with Opus planners and Neon checks, keeping Up next at 2+.
3. Once landings are quiet: the owed Sonnet bench builder (item 3 below), plus T-6116's perf_bench NYC (12 bytes per track segment).
4. Before she wakes: rebuild 8800 with everything landed so she can playtest loop close, the arrows, quad rejoin, line order, far-zoom width, the capacity fix and the ghost X marks.

1. **8800 rebuilt at 63322ce25** (T-6082 and T-6067 in), save level 13: a save made there may not load if T-6082 is reverted. What she'll look for: white stop candidates (T-5683), loop stop order (T-6073), turnback flicker (T-6088, her check closes it), line slots (T-6077), the Bastioni switch at node 419 (T-6098), stations on blueprint (T-6099), the station notices (T-6067), the click wording. If stop candidates are still grey, or the exact-mode arrows' grey doesn't match what a click does, file a task (her 12-10: cheap, not exact) and ask for her save.
2. **Up next:** T-6107 (structural: LineSvc field; starts when a track slot frees, three track stages at most), T-6070 (structural: Network field; shares save.rs/store.rs with t5862, so after T-5862 lands; builder looks for her island end in docs/test-scenes.md "Her saves" first). Then T-6110 after T-6107, T-6108 after T-6080, T-6069 (Direction view: needs a design and her look), T-6094 re-check on her save. Beside track: the owed bench builder once landings are quiet. T-5885 (below) not urgent. T-5548 is world data's (demand fit).
3. **Owed:** one Sonnet bench builder (bench_hold): edit_bench + perf_bench NYC for T-6076, T-6079, T-6077, T-6078, T-5683; older: T-5971, T-5854, T-5875 edit_bench, T-5854 and T-5958 perf_bench. Note from T-6108's plan: perf_bench's NYC save is below body level 14, so once T-6108 lands every bench load pays its one-time load step.
6. **0.5 timing:** she expects 0.5 within days; my read to her (12-10 22:00) was 3-5 days: about 13 open track tasks not after 0.5, plus her playtest of the direction rework, plus release prep.
4. Since T-6103, finish and reports.py read refuse while a report's Ask Anita line is unfiled: file it, then asks.py answer.
5. Trees made before 18:00 may lack the `test:ts` script (T-6097).

## From the questions tab
(Her read-only questions tab writes her decisions here, one line each; the orchestrator acts on each at its next wakeup and deletes it.)

## From world data
Hand-overs from the world-data orchestrator (8800 or WASM rebuild needed, a sim/ or app/ change, a board answer to pass back); delete a line once acted on.
- 12-10 17:55 world data orch 17: T-5885 is an app/ change, so yours. Fix (Opus review artifacts/trainworld/t5885/opus-review.md,
  finding 1): replace Vite's `/noritetsu` proxy to 8800 in app/vite.config.ts with a configureServer middleware serving
  `<maps>/noritetsu/dist` (HEAD/GET/206 like serve.py). Neon's Playwright-route handler is a start: artifacts/trainworld/t5885/diff.patch,
  with findings 2-7. Not urgent (8800 restarts outside any session since T-6084). World data's t5885 tree is already gone.

## Only a person knows
- In the app (her 22:34 "ok all moved over"): Monitor and background commands work; a held cross-session message drops after 5 min, so keep sessions in one permission mode; never tick the app's Worktree box (trees only via agent-tree.mjs); the terminal `claude` must stay on PATH for claude_agent.py workers.
- Bench and measuring briefs: never tell a worker to run `reports.py show` (orchestrator-only; tree_guard refuses it). Twice on 12-08 (t5837b, t5835b) a bench worker stopped on it; brief only the commands it runs.
- Leftover worktrees with a data JUNCTION inside (never delete recursively; T-5804 cases): artifacts/trainworld/scratch/figdiff-t5668/A and B. A worktree entry for C:\Users\anita\AppData\Local\Temp\claude\s\996424601333\scratchpad\before remains though its folder is gone (`git worktree prune` clears it).
- gemini_agent.py stop loses the run's conversation: resume then fails ("no conversation"), so a spinning Gemini worker gets a new run on the same tree (counts as a try) with the diagnosis in its brief (12-08, t5777). Prefer letting a spinning run end on its own report when the diagnosis can wait.
- Persistent processes, don't kill: `serve.py` (8800), `rebuildq.py run`.
- Agent-tool subagents run with the orchestrator's permissions (can `git apply`, rebase); claude_agent.py workers rebase their own tree (T-5551).
- Agents keep adding task ids in code comments; landing's branch-delta gate catches it; a one-line fix via a small subagent.
- Uncommitted on purpose: `TODO.md` (hers), `notes/asks-log.jsonl`, `notes/board-live.json`, `notes/orch-messages.jsonl`, `changelog/roadmap.json`, `.claude/settings.json`, `app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json`, `pipeline/{world_plan,borders}.json`, `notes/T-4214.md`.

# Orchestrator handoff, trainworld

Orchestrator: session 632e99da-0d2b-44cb-b48c-d42807d3102f, name trainworld orchestrator 22 (was "standby: trainworld B"), account 1, since 2026-12-10 22:34
Updated: 2026-12-11 02:35

## Next (what is true now; rewritten in place, history is in git)
Running, one line per worker (stage), 02:15 (she is asleep; overnight plan below):
- T-6118 landed d8fb6539c (c512). NYC figure diff running (artifacts/trainworld/scratch/fd6118/run.sh; done.txt when finished; compare lines_before.csv and lines_after.csv: lines on singles every train uses one way go up, double-only lines shouldn't move). Tell her the odd old number: settle.rs clamp_auto clamps whenever a line asks no more than its limit and counts trains back to back, so a headway line under its limit can lose a train (notes/T-6118-diagnosis.md 2).
- t6111 (Neon, T-6111 ghost crossing links, core): building design round 3 (top of notes/T-6111-plan.md, committed). Told 02:15 to stop rerunning t5121_s4 (spinning). Lands before t6107 (both change clockClient.ts and exact_tests.rs t4897; t6107 told). Landing B of T-6080 waits for it (bundle_ways.rs, save.rs). String to list to her: toolNotes.linkLoadNotice "Some lines changed track without a crossover, and no crossover fit there, so they stopped running." Code-written review was done; its fixes came from design rounds, so write any further call atop the plan BEFORE resuming (the close check reads master's plan; that refused T-5881 and T-6118 tonight).
- t6107 (Neon, T-6107 delete the dead part-built line model, core): review PASS, finished (report r-5f119a27, unread): land it now (`agent-tree.mjs finish t6107 ... --change delete`); t6111 then rebases over it (both change clockClient.ts ClockClient and exact_tests.rs t4897; t6107 was told t6111 lands first, so tell t6111 instead). T-6110 after it.
- Background jobs of orchestrator 22: the NYC figure diff for T-6118 (`sh artifacts/trainworld/scratch/fd6118/run.sh`, makes trees fd6118a/fd6118b and removes them; done.txt when finished; the successor reads lines_before.csv vs lines_after.csv and tells her the lines that move most). Helper plan-t6120-t6123 (Opus subagent in orchestrator 22's tab) writes notes/T-6120-plan.md and T-6123-plan.md; orchestrator 22 forwards its report.
- Tree t6115 made with brief (artifacts/trainworld/scratch/orchestrator/brief-t6115.md); launch refused: t6111 holds ends.rs opened_spreads. Launch it right after t6111 lands, beside T-6080 landing B.
- plan-t6120-t6123 (Opus helper, 02:30) -> notes/T-6120-plan.md and T-6123-plan.md; then Neon checks.
- Up next: T-6080 (landing B: copy when laid + T-6108 L2, ~95 min Neon, her yes on -31; after t6111 lands), T-6115 (P1), T-6070 after T-6115. Plans still needed: T-6120, T-6122, T-6123, T-6124 (her rules answers 12-11), T-6113.
- T-6119 plan done (notes/T-6119-plan.md, committed; after T-6080 landing B); ack a-2026-12-11-1 is her only open ask.
- Leftovers: ui-building.md noLoopEnd wording (:453, :1333) to "No track leads around from here to close a loop"; protocolState.ts F_MEMBER comment (T-6112 finding 5); track rules R54/R45 kept old wording (unclear in code), R53 omits the return-run preference (review S10).
- Landed tonight: T-6117 (040808f9e), T-6116 (17b70901c), T-6102 (0fc65441d), T-6081 (e286160bd), T-6080 A (522372a2e), T-5881 L1 (4eb978108); orchestrator 20 earlier: T-5687, T-6092, T-6104, T-6109, T-5862, T-6112. Track rules reworded e27744c64 (80 rows, targets T-6120..T-6124). Changelog items added by hand: c509 (T-6081), c511 (T-5881). Strings to list to her: T-6080's three (toolBar.trackWays "Track directions"; toolBar.trackWayRow "Track {num}, runs the way you draw / runs back toward the start / runs both ways"; trackPicture.makeAuto "Shift-right-click to make automatic"; Neon kept all three), T-6102's noLoopEnd.
- Her 12-11 order: core track model first (docs/orchestrator.md "Core track model first").
- t5779: world data's. Standbys: B (local_47f434e1), and local_226b93f5 (started 23:30).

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

# Orchestrator handoff, trainworld

Orchestrator: session 632e99da-0d2b-44cb-b48c-d42807d3102f, name trainworld orchestrator 22 (was "standby: trainworld B"), account 1, since 2026-12-10 22:34
Updated: 2026-12-10 23:00

## Next (what is true now; rewritten in place, history is in git)
Running, one line per worker (stage), 23:45:
- t6080 (Neon, T-6080 landing A of notes/T-6080-redo.md: arrows UI, set_route_ways, station-tool and exact-flip fixes, quad split; copy-when-laid out to notes/T-6080-copy.patch for landing B). Told to take back its route.rs bundle_ends/end_target_offs/single_track_pick edits (t6081 owns them) and lands before t6112 (protocolState.ts). Opus review of landing A before landing. Landing B (copy + T-6108 L2) waits on ask a-2026-12-10-31.
- t6081 (Neon, T-6081 L2 quad rejoin): building the design round at the top of notes/T-6081-plan.md; crossover singles are never ends to pair; test that placed doubles' rails stay put. Opus review before landing.
- t6102 (Neon, T-6102 loop close): Opus Code-written review PASS (finding 2: a test premise; finding 1 on the edge); resumed 22:45 with the findings and the noLoopEnd string ("No track leads around from here to close a loop"). List the string to her at landing.
- T-6119 filed 22:44 (her answer to -32: only the arrows set a track; an exact-stop click's direction stays automatic), after T-6080; track-rules D5 rewritten with target T-6119. Needs a plan.
- T-6117 landed 040808f9e (c506), Neon review PASS. A second copy of the pair rule sits in app/src/diagram/layout.ts#order: for the code health review.
- T-6116 plan in (notes/T-6116-plan.md, ~85 min Opus, look call TRACK_SPREAD_PX in rendererParts.ts, sheet artifacts/trainworld/review/t6116-sheet.png; adds 12 bytes per track segment posted, one perf_bench NYC run asked). Neon plan check running -> notes/T-6116-check.md. Launch overlap: t6081 trackSnap.ts (pickNodeTrack vs pointerJoin), t6080 preview tools.
- T-6112 landed 232ebc5d8 (orchestrator 20). Its finding 5 (the protocolState.ts F_MEMBER comment) waits for T-6080 to land: then one small fix.
- T-6118 (Neon, ~40 min, plan checked) is track lane (sim/src/track throat.rs, capacity.rs): starts at the first free track slot, ahead of the rest of Up next (P1, her rule).
- T-6117 plan in (notes/T-6117-plan.md, ~60 min, Opus builder: lineBands reads each line's outbound way; uncommitted); Neon check PASS WITH FIXES (notes/T-6117-check.md), the three fixes folded into the plan's "Places that change"; in Up next. T-6117 (app map drawing) and T-6118 (capacity) aren't track-lane work: launch both (Opus, Neon) once the plans are committed. Day-105 save in scratch/t6117/fetched, listed. T-6118 plan in (notes/T-6118-plan.md, ~40 min Neon, uncommitted); Neon plan check passed (notes/T-6118-check.md, all four verdicts clean); in Up next; launch once the plan is committed (held for orchestrator 20's landing). Her day-106 save copied to scratch/t6118/fetched and listed in test-scenes.md.
- Up next (planned, checked): T-5881 (one Rail, ~80 min), T-6107, T-6115 (per-track carry-on, any count), T-6111 (no hidden track switches; ack a-2026-12-10-30). T-6070 after T-6115. T-6116 after T-6112. T-6113, T-6114 after T-5881.
- Open asks: a-2026-12-10-24 (copy rule ack), -30 (T-6111 ack), -31 (T-6080 landing B). -32 answered (T-6119).
- Landed tonight by orchestrator 20: T-5687, T-6092, T-6104, T-6109, T-5862. Closed: T-5537, T-5900 (no hotfix; tree t5900 kept until 0.5 ships). T-5489 someday.
- t5779, t5933: world data's (t5933's report r-11d34eb5 passed to it).
- Standbys 22:34: only one trainworld standby left (B, local_47f434e1, shows needs_input); start an A replacement on her next turn.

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

# Orchestrator handoff, trainworld

Orchestrator: session 2c3c74f6-d625-46e5-92eb-b613b6ed806d, name trainworld orchestrator 16, account 1, since 2026-12-11 16:40
Updated: 2026-12-11 16:40

## Next (what is true now; rewritten in place, history is in git)
Neon workers can't write in their scratch folder (T-6136): scripts go in their notes under '## check script' and the orchestrator copies them with `venv\Scripts\python.exe artifacts/trainworld/scratch/orchestrator/extract_block.py .tw-trees/<t>/trainworld/notes/T-x.md "## check script" artifacts/trainworld/scratch/<t>/<file>`. Since T-6194 (landed 92821d2c9, live-checked 16:26), `gemini_agent.py say` reaches a running Neon worker within seconds of its current tool call ending, same conversation.

Running at 16:45 (orchestrator 14's session holds the t6180 tw-builder; a builder ends with the session that started it):
1. **T-6150** landed 10e6d3849 (changelog c541; DECISIONS T-4913 line amended, uncommitted). Owed: NYC figure diff (artifacts/trainworld/scratch/fd6170/run.sh pattern).
- **T-6179** (Opus tw-builder t6179 in orchestrator 16's session, tree t6179, started 17:00, brief t6179b-brief.md). 17:40 code written: day-324 load 370 -> 159 s natively (passing tracks laid in one batch); resumed to fix one refused station and lines 2, 11, 26 breaking (master's don't), then full tests. Then: Neon Code-written review, land, and file the rest (37 s reload after the mend, 19 s first derive) as a new task.
- T-6183 landed (c544). T-6191 landed. T-6181 landed.
- **T-6189+T-6188** (Neon t6189, tree t6189, started 17:53): one landing.
- **Load bars, her 12-11 ~18:30:** the set-once countdown (T-6184 card rule, T-6191, T-6196) is not what she wanted: "i just wanted to simplify because it seems like we had lots of different counting methods. what we had before was already recomputing best estimate from measured progress, right? so we should be able to just bring stuff back. i just think what we had before of like showing 'a few seconds left' cuz the first 50% moved fast was wrong." An Opus helper is writing notes/load-bars-explained.md (before vs now per bar, exactly; the smallest path back to one measured-progress estimate with steps weighted by real time; revert vs fix forward). Show her that, in exact plain words, before anything builds. T-6196 will not land.
- **T-6196** built, Neon review PASS (artifacts/trainworld/gemini/t6196-review.md), but HELD, do not land: her 12-11 ~18:20 "we're not just blindly counting? i dont really like almost done i think we should just show our best estimate of remaining time... i didn't realize we were just counting down". Ask filed (live estimate from progress vs countdown); T-6184/T-6191's set-once countdown may need a design round. T-6199 (beta translations + changelog pass, filed) waits on en.json: t6196 and t5900 hold it (release t5900 from the board once v0.4.7.3 is committed on tw/t5900).
- **The beta waits for the load-bar fix** (her 12-11 ~18:35: "would rather wait probably").
- **T-6198**: she deleted the two stray files in t5900 (18:35). Next: commit on tw/t5900 (explicit paths), release WASM, `TW_LINK_PACKS=1` vite build, smoke, dry run per notes/beta-release-plan.md; v0.4.7.3 can publish before the beta (its button stays hidden until beta.json is active), on her yes. Hover now "Saves are kept separate from v0.4.x."; start-menu link added (one shared BetaTry component).
- **T-6198** live v0.4.7.3 built (tree t5900, uncommitted; report notes/T-6198.md in the tree): tram fixes, isBetaAccountGame at 4 places, Settings button behind beta.json active, changelog v0.4.7.3 published in the tree. Neon saves review running (artifacts/trainworld/gemini/t5900-review.md). Then: delete the tree's stray untracked app/src/game/local-splits.json, commit on tw/t5900, release WASM, TW_LINK_PACKS=1 vite build, smoke, dry run (beta-release-plan.md), her yes. t5900 never lands on master: it is published from its own dist, so the watch's clash lines naming t5900 (it differs from master in thousands of files) are ignored. **t6198d** (Neon, tree t6198d): deploy.py preflight lets a --skip-data --version publish through without frozen.json; land before the 0.4.7.3 dry run.
- **T-6197** plan and check committed. Reading showed players already get the right result after T-6183 (a terminal station's quad end is a plain joint by the time a second piece is drawn), so it is now a refactor folding the two copies into one rule, no visible change: after the beta, launch on Neon after T-6189 lands (both edit draw.rs#branch_end).
- **T-6171** built (r-f4dcc963, Fate done); Opus review running -> artifacts/trainworld/claude-reviews/t6171.md, then land after t6180.
- **T-6180** landed 9e1737444 (changelog c542).
- **T-6191** (Opus tw-builder t6191 in orchestrator 16's session, new tree t6191, started 17:04; plan committed 9309580aa).
- **T-6181** (Opus tw-builder t6181 in orchestrator 16's session, new tree t6181, started 17:17; plan 78d9521ee). An edit_bench NYC is owed after it (bench builder, not the tree).
- T-6171 landed 17:09 (Opus review PASS, findings 1-2 fixed).
- T-6150's NYC figure diff: no change (12,947,054 rail trips both; 0 of 109 lines move).
- **T-6171** (Neon t6171, tree t6171, started 16:43, game on NYC): one pointer-read slot. Declared without clockClient.ts (t6180 holds it); its only change there is `export` on POLL_LOST_MS (line ~123, far from t6180's hunks), so the watch's clash line is settled: t6180 lands first, t6171 rebases.
- **T-6191** plan and Neon check done (notes/T-6191-plan.md with the check's fixes folded in, T-6191-check.md); not committed yet. Commit them after the landings, then launch an Opus builder after t6180 lands (docs/ui-panels.md overlap). 60-75 min.
- T-6163 landed by orchestrator 14 (6d61bddc4).
2. **T-6180** done (report r-a409fd68); Neon re-review artifacts/trainworld/gemini/t6180-review4.md: VERDICT land. Land right after T-6150's landing ends (changelog t6180-1 is in the tree). Was: fixing the third review (artifacts/trainworld/claude-reviews/t6180-review3.md: a view that finishes opening during Try again's wait lands on the start menu; check hold times out at 45 s; pending per tab id; go through endOpening). Saves: re-review its fix (Neon or Opus) before landing. If orchestrator 14's tab is gone, the builder ends with it: then start a new Opus builder on tree t6180 with the review as its brief's findings.

Queued, in order (plans committed and checked unless said):
- **T-6179** (P1, gates the next publish: her Asahikawa save hangs in lay_old_passing; live v0.4.7.2 lacks it, the next publish brings it). Brief artifacts/trainworld/scratch/orchestrator/t6179b-brief.md, Opus, `builder.py new` in existing tree t6179 (no --new-tree). Launch when t6150 releases wasm/saves.rs#load. --files: sim/src/track/passing.rs#lay_old_passing#passing_batch#lay_one_passing,sim/src/progress.rs#*,sim/src/lib.rs#progress,sim/src/track/wasm/saves.rs#load,sim/src/track/world/load.rs#reload_with,sim/src/track/wasm/mend.rs#mend_cycles,sim/src/track/loops.rs#lay_old_loops,sim/src/track/wasm.rs#*,app/src/workers/clockGround.ts#loadStep
- **T-6183** (P1, Neon, after T-6150: test first that a second double / more singles off a pushed quad end still carry on after T-6170; fix only if it fails; plus her wording issues.stationCurve -> "Track can't branch where a station is curving tracks apart.").
- **T-6186** (P2, Neon, after T-6150: two singles between the same tracks; ~95-110 min; her short repro first).
- **T-6189** (+T-6188, one landing, Neon, after T-6150 and T-6183: branch off any adjacent pair, copying the joined tracks' directions; R68, R69).
- **T-6191** (after T-6184: every progress bar counts down to one end time, deletes the patches; Opus ~90 min; needs its own plan from notes/T-6184-plan.md's landing 2).
- **T-6193** (check part 2, Sonnet ~20-30 min, trivial). **T-6195** (P3, after T-6150). **T-6187** (P3, ghost on tight curves, needs one repro). **T-6181** (T-6163 landed; its test should assert "no swing" on every step of shape 19). **T-6192** (P1, pre-beta profiling, once 0.5's features are nearly in).

Her calls today still to act on:
- 8800: rebuild once T-6191 and T-6179 have both landed (her 12-11 ~17:30, no rush); none before. When she asks: check her fake-crossover shape (artifacts/trainworld/review/her-8800-2026-12-11/fake-crossover-quad-branch.png) on the build and say if any remain. A second smaller rebuild when T-6179 lands.
- Release: she wants a beta deploy out tonight (12-11 ~17:50); track is good enough, clunky is fine for a beta. In the beta: T-6179, T-6183, T-6191, and T-6188+T-6189 (her ~18:00 "try to get 6188 and 6189 in"; launch T-6189 right after T-6183 lands: draw.rs#branch_end overlap). Visual track tasks (T-6166, T-6187, T-6176, T-6195) wait until after. Beta = v0.5 served beside live; live gets v0.4.7.3 with a Settings link to the beta plus the tram one-way stop fix. Plan: notes/beta-release-plan.md (live is v0.4.7.2; tram fixes T-4714/T-4817 hand-ported uncommitted in t5900 on 1270443ae; 0.4.7.3 also needs T-5217's save isolation; beta via deploy.py --channel beta; ship freeze 20261211-152850 (name it explicitly: `freeze.py build 20261211-152850`); world data holds all freezes and world runs until we message it that the beta's --verify passed). Neon checking the plan (artifacts/trainworld/gemini/beta-plan-check.md) and the strings (beta-strings-pass.md). Her asks a-69..72 open; strings and the return-to-0.4 button go to her after the Neon pass. Then a Sonnet builder in t5900 for 0.4.7.3. World data's publishable freeze: 20261211-090028.
- Strings to list to her (not yet "text acknowledged"): T-6069's "Direction", "Show track direction colors", "Automatic direction", "Direction set manually"; T-6111 toolNotes.linkLoadNotice; T-6126 issues.noLapBack and brokenNoLap; T-6127 issues.turnbackNeeded; T-6080's three; T-6102's noLoopEnd.
- Leftovers: ui-building.md noLoopEnd wording (:453, :1333); protocolState.ts F_MEMBER comment (T-6112 finding 5); track rules R54/R45 kept old wording, R53 omits the return-run preference (review S10).
- **Owed:** one Sonnet bench builder (bench_hold), now folded into T-6192: edit_bench NYC for T-6123; edit_bench + perf_bench NYC for T-6069/T-6137/T-6143, T-6076, T-6079, T-6077, T-6078, T-5683, T-6116; older: T-5971, T-5854, T-5875 edit_bench, T-5854 and T-5958 perf_bench.
- Standbys: A local_0b757ae4, B local_28e6a3f6 (both idle and unloaded; message by id). local_baefa2b5 became orchestrator 16.
- Trees made before 12-10 18:00 may lack the `test:ts` script (T-6097). Unread agent reports from before 14:30 (handoff.py status lists them) were not triaged; most are settled by later work.

## From the questions tab
(Her read-only questions tab writes her decisions here, one line each; the orchestrator acts on each at its next wakeup and deletes it.)

## From world data
Hand-overs from the world-data orchestrator (8800 or WASM rebuild needed, a sim/ or app/ change, a board answer to pass back); delete a line once acted on.
- 12-11 09:20 world data orch 17: for a publish (her 09:15: "publish is in view i think. maybe this evening"), use
  freeze **20261211-090028** (after Russia's census; freeze.py says publishable). Her call on Bangladesh: "im fine
  shipping with a 130k hole here" (Feni Sadar is in no zone until Bangladesh's rebuild ships, about a day). Thailand,
  Vietnam and Bangladesh rebuild all day; freezes taken while they run carry their rows, so prefer this one.
- 12-10 17:55 world data orch 17: T-5885 is an app/ change, so yours. Fix (Opus review artifacts/trainworld/t5885/opus-review.md,
  finding 1): replace Vite's `/noritetsu` proxy to 8800 in app/vite.config.ts with a configureServer middleware serving
  `<maps>/noritetsu/dist` (HEAD/GET/206 like serve.py). Neon's Playwright-route handler is a start: artifacts/trainworld/t5885/diff.patch,
  with findings 2-7. Not urgent (8800 restarts outside any session since T-6084). World data's t5885 tree is already gone.

## Only a person knows
- NYC figure diff scripts (scratch/fd6124/run.sh, fdtrack/run5.sh): add `git -C .tw-trees/<t> checkout -- trainworld/app/src/game/` before each tree remove line, or `agent-tree.mjs remove` refuses the dirty tree and it is left behind (orchestrator 8, 12-11).
- keep_hunks.py on TASKS.md after tasks.py moved a task block (launch, finish) can commit a duplicate or a dropped task (12-11, T-6164 twice): after staging, count the ids in `git show HEAD:trainworld/TASKS.md`.
- In the app (her 22:34 "ok all moved over"): Monitor and background commands work; a held cross-session message drops after 5 min, so keep sessions in one permission mode; never tick the app's Worktree box (trees only via agent-tree.mjs); the terminal `claude` must stay on PATH for claude_agent.py workers.
- Bench and measuring briefs: never tell a worker to run `reports.py show` (orchestrator-only; tree_guard refuses it). Twice on 12-08 (t5837b, t5835b) a bench worker stopped on it; brief only the commands it runs.
- Leftover worktrees with a data JUNCTION inside (never delete recursively; T-5804 cases): artifacts/trainworld/scratch/figdiff-t5668/A and B. A worktree entry for C:\Users\anita\AppData\Local\Temp\claude\s\996424601333\scratchpad\before remains though its folder is gone (`git worktree prune` clears it).
- gemini_agent.py stop keeps the conversation id since T-5867 (12-08), so `resume` after a stop should continue it; not yet proven live (T-6194's landing check proves it). Until then, a spinning worker may still get a new run on the same tree with the diagnosis in its brief.
- Persistent processes, don't kill: `serve.py` (8800), `rebuildq.py run`.
- Agent-tool subagents run with the orchestrator's permissions (can `git apply`, rebase); claude_agent.py workers rebase their own tree (T-5551).
- Agents keep adding task ids in code comments; landing's branch-delta gate catches it; a one-line fix via a small subagent.
- Uncommitted on purpose: `TODO.md` (hers), `notes/asks-log.jsonl`, `notes/board-live.json`, `notes/orch-messages.jsonl`, `changelog/roadmap.json`, `.claude/settings.json`, `app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json`, `pipeline/{world_plan,borders}.json`, `notes/T-4214.md`.

# Orchestrator handoff, trainworld

Orchestrator: session 38b095bf-0ae0-4440-bd61-eb44913736e3, name trainworld orchestrator 14, account 1, since 2026-12-11 14:30
Updated: 2026-12-11 16:38 (orchestrator 14 at 500k, handing over to standby A)

## Next (what is true now; rewritten in place, history is in git)
Neon workers can't write in their scratch folder (T-6136): scripts go in their notes under '## check script' and the orchestrator copies them with `venv\Scripts\python.exe artifacts/trainworld/scratch/orchestrator/extract_block.py .tw-trees/<t>/trainworld/notes/T-x.md "## check script" artifacts/trainworld/scratch/<t>/<file>`. Since T-6194 (landed 92821d2c9, live-checked 16:26), `gemini_agent.py say` reaches a running Neon worker within seconds of its current tool call ending, same conversation.

Running at 16:38 (orchestrator 14's session holds the tw-builder subagents; a builder ends with the session that started it):
1. **T-6150** (Neon t6150, tree t6150, resumed ~16:35): the call "## Call after the full-suite diagnosis" at the top of notes/T-6150-plan.md (odd extra track fixed in the wider piece's frame; fixture setups that relied on hidden switches; t4796's throats get crossovers; its stop rule). Diagnosis notes/T-6150-diagnosis.md (1819 pass / 9 fail before). On its report: close check, land, NYC figure diff (artifacts/trainworld/scratch/fd6170/run.sh pattern). It holds wasm/saves.rs#load and draw.rs#branch_end.
2. **T-6180** (Opus builder t6180 in orchestrator 14's session, tree t6180): fixing the third review (artifacts/trainworld/claude-reviews/t6180-review3.md: a view that finishes opening during Try again's wait lands on the start menu; check hold times out at 45 s; pending per tab id; go through endOpening). Saves: re-review its fix (Neon or Opus) before landing. If orchestrator 14's tab is gone, the builder ends with it: then start a new Opus builder on tree t6180 with the review as its brief's findings.
3. **T-6163** built (Opus, report in orchestrator 14's session: Fate left: her Times Sq wiggle stays until T-6181). Behind PACK_LINES (lineBands.ts; on in dev and 8800, off in published builds, her 12-11 "do 6163 in a reversibly way"). Land with `--left` or `--rest T-6181`; UI drawing behind a switch, no review needed. Its notes ask: DECISIONS line (the pack sits behind PACK_LINES, read once in lineBands); T-6181 should assert "no swing" on every step of shape 19. Its dump of her save with the pack on needs `node <scratch>/t6163/dump.mjs ... 8800` (refused for workers); optional.

Queued, in order (plans committed and checked unless said):
- **T-6179** (P1, gates the next publish: her Asahikawa save hangs in lay_old_passing; live v0.4.7.2 lacks it, the next publish brings it). Brief artifacts/trainworld/scratch/orchestrator/t6179b-brief.md, Opus, `builder.py new` in existing tree t6179 (no --new-tree). Launch when t6150 releases wasm/saves.rs#load. --files: sim/src/track/passing.rs#lay_old_passing#passing_batch#lay_one_passing,sim/src/progress.rs#*,sim/src/lib.rs#progress,sim/src/track/wasm/saves.rs#load,sim/src/track/world/load.rs#reload_with,sim/src/track/wasm/mend.rs#mend_cycles,sim/src/track/loops.rs#lay_old_loops,sim/src/track/wasm.rs#*,app/src/workers/clockGround.ts#loadStep
- **T-6183** (P1, Neon, after T-6150: test first that a second double / more singles off a pushed quad end still carry on after T-6170; fix only if it fails; plus her wording issues.stationCurve -> "Track can't branch where a station is curving tracks apart.").
- **T-6186** (P2, Neon, after T-6150: two singles between the same tracks; ~95-110 min; her short repro first).
- **T-6189** (+T-6188, one landing, Neon, after T-6150 and T-6183: branch off any adjacent pair, copying the joined tracks' directions; R68, R69).
- **T-6191** (after T-6184: every progress bar counts down to one end time, deletes the patches; Opus ~90 min; needs its own plan from notes/T-6184-plan.md's landing 2).
- **T-6193** (check part 2, Sonnet ~20-30 min, trivial). **T-6195** (P3, after T-6150). **T-6187** (P3, ghost on tight curves, needs one repro). **T-6181** after T-6163. **T-6192** (P1, pre-beta profiling, once 0.5's features are nearly in).

Her calls today still to act on:
- 8800: no rebuild until she asks (her 12-11 ~16:50: "ill just ask before i want it. im fine waiting for a build"). When she asks: check her fake-crossover shape (artifacts/trainworld/review/her-8800-2026-12-11/fake-crossover-quad-branch.png) on the build and say if any remain. A second smaller rebuild when T-6179 lands.
- Release: a beta; ask her how a beta differs before release prep. World data's publishable freeze: 20261211-090028.
- Strings to list to her (not yet "text acknowledged"): T-6069's "Direction", "Show track direction colors", "Automatic direction", "Direction set manually"; T-6111 toolNotes.linkLoadNotice; T-6126 issues.noLapBack and brokenNoLap; T-6127 issues.turnbackNeeded; T-6080's three; T-6102's noLoopEnd.
- Leftovers: ui-building.md noLoopEnd wording (:453, :1333); protocolState.ts F_MEMBER comment (T-6112 finding 5); track rules R54/R45 kept old wording, R53 omits the return-run preference (review S10).
- **Owed:** one Sonnet bench builder (bench_hold), now folded into T-6192: edit_bench NYC for T-6123; edit_bench + perf_bench NYC for T-6069/T-6137/T-6143, T-6076, T-6079, T-6077, T-6078, T-5683, T-6116; older: T-5971, T-5854, T-5875 edit_bench, T-5854 and T-5958 perf_bench.
- Standbys: A local_0b757ae4 (used for this handover), B local_baefa2b5 (started 16:30).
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

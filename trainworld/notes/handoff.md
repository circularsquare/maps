# Orchestrator handoff, trainworld

Orchestrator: session 715d726a-acb7-48d6-b603-0ae5c16d8232, name trainworld orchestrator 16, account 1, since 2026-12-15 16:50
Updated: 2026-12-15 17:20

## Next (one block, at most 60 lines, rewritten in place; history is in git)
**Core cap 14.** Her words: artifacts/trainworld/scratch/orchestrator/her-words-orch11.md (orch 11) and this block (orch 13). **Goals: trainworld/GOALS.md.** Her 12-15: stay focused, finish track rework and edit speed before other goals.
**Live:** beta 0.5.0.3 (12-15 ~09:30); the live game is 0.4.7.4. No hotfixes unless she calls one. Next release 0.5.0.4: notes/plan-0.5.0.4.md (rewrite it as things land).
**8800:** on c2ffa0f85; snap8800 on master (after T-6672, T-6675, T-6679) running from orch 16, log artifacts/trainworld/scratch/orchestrator/snapbuild.log. Rebuild again after T-6544 lands (save level 96: tell her a save made after may not load if reverted).
**Her calls 12-15** (orch 13/15, all recorded in DECISIONS, docs or asks): Goal Track 8 = 30% fewer track rules than 118; Goal Track 9 lists when a station may be refused (T-6661 P2, T-6660 P4). Track rules are approved at planning, never blocking a landing (docs/orchestrator/agents.md). Rule removals are her picks T-6664..T-6671. Passing tracks button is a thin wrapper over adding tracks (T-6672 landed, T-6674 next). a-38 new end loops start both ways; a-34 tight curves refuse passing tracks; a-40 exact lines keep adding a second stop (T-6669); a-41 yes T-6670. Keep planners going when builders are blocked; the watch should nag, minus redundant alerts. Worker trees are cleaned at each handover. Planner brief asks plans to avoid new rules (artifacts/trainworld/scratch/orchestrator/planner-brief.md).
**Landed 12-15:** T-6640, T-6658, T-6663, T-6649, T-6578, T-6579, T-6664, T-6676, T-6680, T-6675 (--left: later Asia clicks wait 120-136 ms behind the name patch), T-6672 (0cb0f2d6c; rules 117 rows, 5,697 -> 5,705 words, orch 15 told her), T-6679 (4e0e2e4f8). Commit each landing's TASKS/ARCHIVE hunks after it (keep_hunks, then commit with no paths).
**Running (orch 16):**
- t6544 T-6544 (Astra): rebased full suite, fixing its last failures with my answers on the plan (fixture turnaround 240 s; old return pins kept; dup exact stops counted per lap on two-way loops; two-piece loops reverse by piece in one shared ban function). Land with `--task T-6544,T-6677`. Pin Korea L93 from its rebased tree if the landing's held-saves step fails on it (`held-saves.mjs pin --lines <korea save>:93 --wasm <tree>/trainworld/app/src/wasm/track`). Judge at its report: service.rs round_trip_of doubles the slower lap plus end waits (orch 15 asked it to note); the 180 s gap (loop 814.7 s vs open 804.5 s) noted for T-6545; the I5 seam case in notes/T-6544.md "Seen, not fixed": file it.
- t6665 T-6665 (Neon), t6670 T-6670 (Neon): rule removals. Track lane full with t6544 (3).
- t6673 T-6673 (Astra, port 5197): lists redo only changed rows.
- t6646c is world data's.
**Waiting on T-6544's landing:** T-6562, T-6563, T-6580, T-6611 (overlap its files); T-6666 (shares exact_tests.rs); T-6668 (deletes one_way_old_rings; its plan splits off landing 2 'updates no longer retry old lines' ~45 min and landing 3 'v0.4 turning goes' ~100 min: file both as tasks). T-6667 after T-6666 (both edit drop_auto_crossover; plans say who owns which part). At T-6666's landing narrow T-6614 to CrossoverInUse and ExactStopInUse.
**Waiting on her:** T-6671 (a-42), R34 wording (a-43), a-35, a-37, a-22. T-6669 launches when a lane slot opens (asked her whether non-exact lines should also add a second stop; built exact-only meanwhile).
**Filed:** T-6682 (landing 2 of T-6679's plan: the idle nag names an owed NYC figure diff; plan in notes/T-6679-plan.md).
**Owed:** NYC figure diff covering T-6576 + T-6537 + T-6577 + T-6634 + T-6640 + T-6578 + T-6579 + T-6672.
**Trees kept, no agent:** t6176, t6553 (P1), t6570 (P1, passing.rs: likely conflicts with T-6672), t6534 all 300+ behind: each needs a fresh worker with a rebase and summary, or its work filed and the tree removed. t6366 paused (hers). t5900 holds the 0.4.7.4 backport until 0.5 ships. t6611 is an empty tree for T-6611. t6305/t6431/t6438 are 0 MB non-worktree folders (may be a data junction: never delete recursively).
**Watch:** had no look for 64 min at 16:50; T-6679 changed it, so restart serve.py after the 8800 build (tools/ops/restart_serve.py).
**Standbys:** A was used by orch 16 (16:50); only B remains. Start one on the next turn she begins (`next_orchestrator.py trainworld --standby`).
**Paused:** T-6366. **Server** live at 0e5d106. **Task ids:** next free T-6683. **Disk:** keep C: over 46 GB.


## From the questions tab
(Her read-only questions tab writes her decisions here, one line each; the orchestrator acts on each at its next wakeup and deletes it.)

## From world data
Hand-overs from the world-data orchestrator (8800 or WASM rebuild needed, a sim/ or app/ change, a board answer to pass back); delete a line once acted on.
- T-5960's two pinned Rust tests need your OK when its values land (world data, later, with one world market pass after Europe's re-solve). T-6327 landed 12-12 (c4354dc84).
- 12-11 09:20 world data orch 17: for a publish (her 09:15: "publish is in view i think. maybe this evening"), use
  freeze **20261211-090028** (after Russia's census; freeze.py says publishable). Her call on Bangladesh: "im fine
  shipping with a 130k hole here" (Feni Sadar is in no zone until Bangladesh's rebuild ships, about a day). Thailand,
  Vietnam and Bangladesh rebuild all day; freezes taken while they run carry their rows, so prefer this one.
- 12-10 17:55 world data orch 17: T-5885 is an app/ change, so yours. Fix (Opus review artifacts/trainworld/t5885/opus-review.md,
  finding 1): replace Vite's `/noritetsu` proxy to 8800 in app/vite.config.ts with a configureServer middleware serving
  `<maps>/noritetsu/dist` (HEAD/GET/206 like serve.py). Neon's Playwright-route handler is a start: artifacts/trainworld/t5885/diff.patch,
  with findings 2-7. Not urgent (8800 restarts outside any session since T-6084). World data's t5885 tree is already gone.

## Only a person knows
- Her 12-14: a goal in trainworld/GOALS.md is marked achieved only with her yes (`asks.py answer <ask> --yes <id>`); tasks close freely; nothing lands that makes a goal less true (T-6602, landed eb5bcac14). New goals go at the end of their section.
- Never clear trainworld/data/work/pre-T5548: Anita wants it kept indefinitely (12-14, through world data). The queue's disk limit is 40 GB now (T-6530).
- Release prep (12-13, 0.5.0.1): the freeze kept at the start of prep went stale when world data shipped Ecuador and synced master's game json to a newer freeze; snap8800 and freeze.py build then refuse the release commit. Re-run `freeze.py list` right before the final build and keep the freeze that matches the release commit's game json (snap8800 names the mismatch). Superseded by her 12-13 call (DECISIONS Tooling and process): next release cuts a short-lived release branch at the tested commit; world data asked to confirm its sync leaves it alone. Publish skill and orchestrator-ref "release prep" still need the step written in (skill edits go through the settings changer).
- NYC figure diff scripts (scratch/fd6124/run.sh, fdtrack/run5.sh): add `git -C .tw-trees/<t> checkout -- trainworld/app/src/game/` before each tree remove line, or `agent-tree.mjs remove` refuses the dirty tree and it is left behind (orchestrator 8, 12-11).
- keep_hunks.py on TASKS.md after tasks.py moved a task block (launch, finish) can commit a duplicate or a dropped task (12-11, T-6164 twice): after staging, count the ids in `git show HEAD:trainworld/TASKS.md`.
- `git commit -- <paths>` commits the paths' whole working copy, not the staged hunks: after keep_hunks, commit with no paths (12-12).
- tasks.py add: title at most 10 words, Context at most 60, Goal at most 30; a line whose open tasks are all done needs another line (`--section` matches two headings); ids: check TASKS.md and ARCHIVE.md for the next free one, world data files in the same range.
- In the app (her 22:34 "ok all moved over"): Monitor and background commands work; a held cross-session message drops after 5 min, so keep sessions in one permission mode; never tick the app's Worktree box (trees only via agent-tree.mjs); the terminal `claude` must stay on PATH for claude_agent.py workers.
- Bench and measuring briefs: never tell a worker to run `reports.py show` (orchestrator-only; tree_guard refuses it). Twice on 12-08 (t5837b, t5835b) a bench worker stopped on it; brief only the commands it runs.
- Leftover worktrees with a data JUNCTION inside (never delete recursively; T-5804 cases): artifacts/trainworld/scratch/figdiff-t5668/A and B. A worktree entry for C:\Users\anita\AppData\Local\Temp\claude\s\996424601333\scratchpad\before remains though its folder is gone (`git worktree prune` clears it).
- gemini_agent.py stop keeps the conversation id since T-5867 (12-08), so `resume` after a stop should continue it; not yet proven live (T-6194's landing check proves it). Until then, a spinning worker may still get a new run on the same tree with the diagnosis in its brief.
- agent_cargo.py's rerun-note check needs a NEW `## Before rerun N` section each time and parses its cause table only with leading pipes (`| cause | count | what to do |`); an Astra worker lost two resumes to it on 12-12 (T-6283). Say so in the resume note when a run had >10 failures.
- Persistent processes, don't kill: `serve.py` (8800), `rebuildq.py run`.
- Agent-tool subagents run with the orchestrator's permissions (can `git apply`, rebase); claude_agent.py workers rebase their own tree (T-5551).
- Agents keep adding task ids in code comments; landing's branch-delta gate catches it; a one-line fix via a small subagent.
- Uncommitted on purpose: `TODO.md` (hers), `notes/asks-log.jsonl`, `notes/board-live.json`, `notes/orch-messages.jsonl`, `notes/agent-rounds.json`, `changelog/roadmap.json`, `.claude/settings.json`, `app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json`, `pipeline/{world_plan,borders}.json`, `notes/T-4214.md`.
